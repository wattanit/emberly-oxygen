//! The prompt-pass kernels (plan tasks 6.1, 6.2, 27.1; S-6, S-17, Spec §2, §5.1): the Q4_0 matrix-matrix product on
//! `simdgroup_matrix`, RoPE over a span of positions, flash-style attention for a chunk of queries and the experts by
//! expert. Each is checked against a 64-bit CPU reference within a stated tolerance (the alpha.4 kernels add in
//! their own order and hold weights as 16-bit floats in the tiles, so they do not equal the decode kernels bit for
//! bit: the rule is S-17's, not the old exact order) and is bit-identical from run to run (S-6, no atomics).

use emberly_oxygen::gpu::kernels::Kernels;
use emberly_oxygen::gpu::{f32_to_f16, Arena, Arg, Gpu, Grid};

mod hardware;
mod support;
use hardware::{gpu, hardware};
use support::*;

struct Rig {
    gpu: Gpu,
    k: Kernels,
    arena: Arena,
}

fn rig() -> Option<Rig> {
    let gpu = gpu()?;
    let k = Kernels::new(&gpu).expect("the embedded kernel library compiles");
    let arena = Arena::new(&gpu, 64 << 20).unwrap();
    Some(Rig { gpu, k, arena })
}

impl Rig {
    fn run(&self, name: &str, args: &[Arg], grid: Grid) {
        let mut c = self.gpu.commands().unwrap();
        c.dispatch(self.k.get(name), args, grid);
        c.finish().unwrap();
    }
}

fn ulps(a: f32, b: f32) -> i32 {
    // distance in 16-bit steps between two values on the 16-bit grid (same sign or around zero)
    let (x, y) = (f32_to_f16(a) as i32, f32_to_f16(b) as i32);
    let key = |v: i32| if v & 0x8000 != 0 { -(v & 0x7fff) } else { v };
    (key(x) - key(y)).abs()
}

fn matmul_grid(rows: usize, n: usize) -> Grid {
    Grid::matmul(rows, n)
}

fn run_matmul(r: &mut Rig, bytes: &[u8], rows: usize, cols: usize, xs: &[f32], n: usize) -> Vec<f32> {
    r.arena.reset();
    let w = r.gpu.buffer_from(bytes).unwrap();
    let (x, y) = (r.arena.f16(n * cols).unwrap(), r.arena.f16(n * rows).unwrap());
    r.arena.write_f16(x, xs);
    let buf = r.arena.buffer();
    r.run("mm_q4_0_f16", &[Arg::Buf(&w), Arg::At(buf, x.offset), Arg::At(buf, y.offset), Arg::U32(rows as u32), Arg::U32(cols as u32), Arg::U32(n as u32)], matmul_grid(rows, n));
    r.arena.read_f16(y)
}

fn run_matvec_rows(r: &mut Rig, bytes: &[u8], rows: usize, cols: usize, xs: &[f32], n: usize) -> Vec<f32> {
    let mut out = Vec::new();
    for t in 0..n {
        r.arena.reset();
        let w = r.gpu.buffer_from(bytes).unwrap();
        let (x, y) = (r.arena.f16(cols).unwrap(), r.arena.f16(rows).unwrap());
        r.arena.write_f16(x, &xs[t * cols..(t + 1) * cols]);
        let buf = r.arena.buffer();
        r.run("matvec_q4_0_f16", &[Arg::Buf(&w), Arg::At(buf, x.offset), Arg::At(buf, y.offset), Arg::U32(rows as u32), Arg::U32(cols as u32)], Grid::simd_rows(rows));
        out.extend(r.arena.read_f16(y));
    }
    out
}

/// The most a 16-bit weight tile and a 16-bit result can differ from the exact product: the result's own rounding
/// (2^-10 of its size) plus 2e-3 of the root of the sum of the squared terms (a weight held in 16 bits is off by up to
/// 2^-11 of itself, at random, so the error of a sum follows the size of its terms, not of its result).
fn assert_product_close(got: &[f32], w: &[f64], rows: usize, cols: usize, xs: &[f32], n: usize, what: &str) {
    for t in 0..n {
        for r in 0..rows {
            let terms: Vec<f64> = (0..cols).map(|c| w[r * cols + c] * xs[t * cols + c] as f64).collect();
            let want: f64 = terms.iter().sum();
            let l2 = terms.iter().map(|v| v * v).sum::<f64>().sqrt();
            let tol = want.abs() / 1024.0 + 2e-3 * l2 + 1e-9;
            let g = got[t * rows + r] as f64;
            assert!((g - want).abs() <= tol, "{what}: token {t} row {r}: got {g}, want {want} (tolerance {tol})");
        }
    }
}

#[test]
fn s17_the_matrix_matrix_product_matches_the_64_bit_reference_within_tolerance_at_the_real_widths() {
    let _hw = hardware();
    let Some(mut r) = rig() else { return };
    let mut rng = Rng(61);
    // rows and tokens that are not multiples of the tile (64 by 32), one token, one row, the real widths (2,816 in,
    // 704 and 2,112 out), and more tokens than one chunk of the ring margin
    for (rows, cols, n) in [(1usize, 32usize, 1usize), (7, 160, 3), (8, 256, 8), (65, 256, 33), (130, 704, 17), (33, 2816, 64), (64, 256, 513), (704, 2816, 40), (2816, 2112, 31)] {
        for kind in [Blocks::Random, Blocks::Extremes, Blocks::ZeroScale, Blocks::SubnormalScale] {
            if rows * cols * n > 40_000_000 && kind != Blocks::Random {
                continue;
            }
            let xs = to_f16_grid(&(0..n * cols).map(|_| rng.sym(4.0)).collect::<Vec<_>>());
            let (bytes, w) = q4_matrix(rows, cols, kind, &mut rng);
            let got = run_matmul(&mut r, &bytes, rows, cols, &xs, n);
            assert_product_close(&got, &w, rows, cols, &xs, n, &format!("{rows}x{cols} n={n} {kind:?}"));
            if kind == Blocks::ZeroScale {
                assert!(got.iter().all(|&g| g == 0.0), "a scale of 0 gives exactly 0");
            }
        }
    }
}

#[test]
fn s17_the_product_tolerance_sees_a_scale_off_by_3_percent() {
    let _hw = hardware();
    let Some(mut r) = rig() else { return };
    let mut rng = Rng(66);
    let (rows, cols, n) = (96usize, 704usize, 40usize);
    let xs = to_f16_grid(&(0..n * cols).map(|_| rng.sym(4.0)).collect::<Vec<_>>());
    let (bytes, w) = q4_matrix(rows, cols, Blocks::Random, &mut rng);
    let got = run_matmul(&mut r, &bytes, rows, cols, &xs, n);
    // the same product against weights 3% too large in every block: some element must be outside the tolerance
    let wrong: Vec<f64> = w.iter().map(|v| v * 1.03).collect();
    let result = std::panic::catch_unwind(|| assert_product_close(&got, &wrong, rows, cols, &xs, n, "wrong"));
    assert!(result.is_err(), "a scale 3% off must fail the tolerance");
}

#[test]
fn s6_two_runs_of_the_matrix_matrix_product_are_bit_identical_and_a_token_does_not_depend_on_its_neighbours() {
    let _hw = hardware();
    let Some(mut r) = rig() else { return };
    let mut rng = Rng(62);
    let (rows, cols, n) = (48, 2816, 20);
    let xs = to_f16_grid(&(0..n * cols).map(|_| rng.sym(4.0)).collect::<Vec<_>>());
    let (bytes, _) = q4_matrix(rows, cols, Blocks::Random, &mut rng);
    let a = run_matmul(&mut r, &bytes, rows, cols, &xs, n);
    let b = run_matmul(&mut r, &bytes, rows, cols, &xs, n);
    assert_eq!(a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), b.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
    // token 11 alone, and in a chunk of 20: the same bits (the chunk's tiling does not change a token's sums)
    let alone = run_matmul(&mut r, &bytes, rows, cols, &xs[11 * cols..12 * cols], 1);
    assert_eq!(alone.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), a[11 * rows..12 * rows].iter().map(|x| x.to_bits()).collect::<Vec<_>>());
}

#[test]
fn s17_rope_over_a_span_equals_the_decode_rope_at_each_position() {
    let _hw = hardware();
    let Some(mut r) = rig() else { return };
    let mut rng = Rng(63);
    for (heads, hd) in [(4usize, 64usize), (2, 128), (8, 256), (2, 512)] {
        let inv: Vec<f32> = (0..hd / 2).map(|i| (10000f64.powf(-(2.0 * i as f64) / hd as f64)) as f32).collect();
        for (start, n) in [(0usize, 1usize), (0, 5), (13, 7), (30000, 4)] {
            let xs = to_f16_grid(&(0..n * heads * hd).map(|_| rng.sym(3.0)).collect::<Vec<_>>());
            r.arena.reset();
            let f = r.gpu.buffer_from(&inv).unwrap();
            let x = r.arena.f16(xs.len()).unwrap();
            r.arena.write_f16(x, &xs);
            let buf = r.arena.buffer();
            r.run("rope_span_f16", &[Arg::At(buf, x.offset), Arg::Buf(&f), Arg::U32(start as u32), Arg::U32(hd as u32), Arg::U32(heads as u32)], Grid::elements(n * heads * hd / 2));
            let got = r.arena.read_f16(x);
            for t in 0..n {
                r.arena.reset();
                let x1 = r.arena.f16(heads * hd).unwrap();
                r.arena.write_f16(x1, &xs[t * heads * hd..(t + 1) * heads * hd]);
                let buf = r.arena.buffer();
                r.run("rope_f16", &[Arg::At(buf, x1.offset), Arg::Buf(&f), Arg::U32((start + t) as u32), Arg::U32(hd as u32)], Grid { groups: heads * hd / 2 / 32, threads: 32 });
                let one = r.arena.read_f16(x1);
                assert_eq!(one.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), got[t * heads * hd..(t + 1) * heads * hd].iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "heads {heads} hd {hd} start {start} token {t}");
            }
        }
    }
}

/// 64-bit reference: scale 1.0, softmax over the keys a position may see (window 0 is all of them).
fn attend(q: &[f32], k: &[f32], v: &[f32], heads: usize, kv: usize, hd: usize, pos: usize, window: usize) -> Vec<f64> {
    let start = if window > 0 && pos + 1 > window { pos + 1 - window } else { 0 };
    let mut out = vec![0f64; heads * hd];
    for h in 0..heads {
        let kvh = h / (heads / kv);
        let at = |p: usize| (p * kv + kvh) * hd;
        let scores: Vec<f64> = (start..=pos).map(|p| (0..hd).map(|d| q[h * hd + d] as f64 * k[at(p) + d] as f64).sum()).collect();
        let m = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<f64> = scores.iter().map(|s| (s - m).exp()).collect();
        let z: f64 = e.iter().sum();
        for d in 0..hd {
            out[h * hd + d] = (start..=pos).zip(&e).map(|(p, w)| w / z * v[at(p) + d] as f64).sum();
        }
    }
    out
}

/// Attention for `total` positions, run in chunks of `chunk` queries over a cache already holding every position.
fn run_chunked(r: &mut Rig, heads: usize, kv: usize, hd: usize, total: usize, chunk: usize, window: usize, seed: u64) -> (Vec<f32>, Vec<f64>) {
    let mut rng = Rng(seed);
    let qs = to_f16_grid(&(0..total * heads * hd).map(|_| rng.sym(2.0)).collect::<Vec<_>>());
    let ks = to_f16_grid(&(0..total * kv * hd).map(|_| rng.sym(2.0)).collect::<Vec<_>>());
    let vs = to_f16_grid(&(0..total * kv * hd).map(|_| rng.sym(2.0)).collect::<Vec<_>>());
    r.arena.reset();
    let (q, k, v, o) = (r.arena.f16(qs.len()).unwrap(), r.arena.f16(ks.len()).unwrap(), r.arena.f16(vs.len()).unwrap(), r.arena.f16(qs.len()).unwrap());
    r.arena.write_f16(q, &qs);
    r.arena.write_f16(k, &ks);
    r.arena.write_f16(v, &vs);
    let buf = r.arena.buffer();
    let mut start = 0;
    while start < total {
        let n = chunk.min(total - start);
        r.run(
            &format!("attention_prompt_mma_{hd}_f16"),
            &[Arg::At(buf, q.offset + start * heads * hd * 2), Arg::At(buf, k.offset), Arg::At(buf, v.offset), Arg::At(buf, o.offset + start * heads * hd * 2), Arg::U32(heads as u32), Arg::U32(kv as u32), Arg::U32(hd as u32), Arg::U32(start as u32), Arg::U32(window as u32), Arg::U32(total as u32), Arg::U32(n as u32)],
            Grid::attention_prompt(n, heads),
        );
        start += n;
    }
    let want = (0..total).flat_map(|p| attend(&qs[p * heads * hd..(p + 1) * heads * hd], &ks, &vs, heads, kv, hd, p, window)).collect();
    (r.arena.read_f16(o), want)
}

#[test]
fn s17_prompt_attention_matches_the_reference_at_every_chunk_size_for_both_head_shapes_and_window_lengths() {
    let _hw = hardware();
    let Some(mut r) = rig() else { return };
    let window = 8;
    for (heads, kv, hd, sliding) in [(4usize, 2usize, 64usize, true), (4, 1, 128, false), (16, 8, 256, true), (16, 2, 512, false)] {
        // shorter than, equal to and longer than the window
        for total in [5usize, 8, 9, 29] {
            for chunk in [1usize, 3, 7, 512] {
                let w = if sliding { window } else { 0 };
                let (got, want) = run_chunked(&mut r, heads, kv, hd, total, chunk, w, 200 + total as u64);
                assert_f16_close(&got, &want, 1.0 / 512.0, 3e-3, &format!("{heads}/{kv}x{hd} sliding={sliding} total {total} chunk {chunk}"));
            }
        }
    }
}

#[test]
fn s6_prompt_attention_runs_are_bit_identical_and_the_chunk_size_changes_a_result_by_less_than_rounding() {
    let _hw = hardware();
    let Some(mut r) = rig() else { return };
    let (a, _) = run_chunked(&mut r, 4, 2, 64, 29, 3, 8, 9);
    let (b, _) = run_chunked(&mut r, 4, 2, 64, 29, 3, 8, 9);
    let (c, want) = run_chunked(&mut r, 4, 2, 64, 29, 512, 8, 9);
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&a), bits(&b), "S-6: the same chunks twice give the same bits");
    // the order of the key tiles depends on where a chunk starts, so two chunkings agree to rounding, not to the bit
    let a64: Vec<f64> = a.iter().map(|&x| x as f64).collect();
    assert_f16_close(&c, &a64, 1.0 / 512.0, 2e-3, "chunk 512 against chunk 3");
    assert_f16_close(&c, &want, 1.0 / 512.0, 2e-3, "chunk 512 against the reference");
}

#[test]
fn s17_prompt_attention_over_a_long_prompt_matches_the_reference_for_a_global_and_a_sliding_layer() {
    let _hw = hardware();
    let Some(mut r) = rig() else { return };
    // 1,025 positions (more than a tile of queries and of keys many times over), chunks of 1,025 and 512, the window
    // shorter than the prompt
    for (heads, kv, hd, window) in [(4usize, 2usize, 64usize, 0usize), (4, 2, 64, 100), (2, 1, 256, 0), (2, 1, 512, 300)] {
        for chunk in [1025usize, 512] {
            let (got, want) = run_chunked(&mut r, heads, kv, hd, 1025, chunk, window, 300 + hd as u64);
            assert_f16_close(&got, &want, 1.0 / 512.0, 3e-3, &format!("{heads}/{kv}x{hd} window {window} chunk {chunk}"));
        }
    }
}

#[test]
fn fr91_prompt_attention_reads_a_ring_where_position_p_lives_in_slot_p_mod_capacity() {
    let _hw = hardware();
    let Some(mut r) = rig() else { return };
    let (heads, kv, hd, window, capacity, total) = (4usize, 2usize, 64usize, 8usize, 12usize, 30usize);
    let mut rng = Rng(77);
    let qs = to_f16_grid(&(0..total * heads * hd).map(|_| rng.sym(2.0)).collect::<Vec<_>>());
    let ks = to_f16_grid(&(0..total * kv * hd).map(|_| rng.sym(2.0)).collect::<Vec<_>>());
    let vs = to_f16_grid(&(0..total * kv * hd).map(|_| rng.sym(2.0)).collect::<Vec<_>>());
    // chunks of margin + 1 = 5 queries: the chunk's own keys are written first, the ring still holds what they need
    let chunk = capacity - window + 1;
    let mut out = Vec::new();
    let (mut rk, mut rv) = (vec![0f32; capacity * kv * hd], vec![0f32; capacity * kv * hd]);
    let mut start = 0;
    while start < total {
        let n = chunk.min(total - start);
        for p in start..start + n {
            let (src, dst) = (p * kv * hd, (p % capacity) * kv * hd);
            rk[dst..dst + kv * hd].copy_from_slice(&ks[src..src + kv * hd]);
            rv[dst..dst + kv * hd].copy_from_slice(&vs[src..src + kv * hd]);
        }
        r.arena.reset();
        let (q, k, v, o) = (r.arena.f16(n * heads * hd).unwrap(), r.arena.f16(rk.len()).unwrap(), r.arena.f16(rv.len()).unwrap(), r.arena.f16(n * heads * hd).unwrap());
        r.arena.write_f16(q, &qs[start * heads * hd..(start + n) * heads * hd]);
        r.arena.write_f16(k, &rk);
        r.arena.write_f16(v, &rv);
        let buf = r.arena.buffer();
        r.run(
            &format!("attention_prompt_mma_{hd}_f16"),
            &[Arg::At(buf, q.offset), Arg::At(buf, k.offset), Arg::At(buf, v.offset), Arg::At(buf, o.offset), Arg::U32(heads as u32), Arg::U32(kv as u32), Arg::U32(hd as u32), Arg::U32(start as u32), Arg::U32(window as u32), Arg::U32(capacity as u32), Arg::U32(n as u32)],
            Grid::attention_prompt(n, heads),
        );
        out.extend(r.arena.read_f16(o));
        start += n;
    }
    let want: Vec<f64> = (0..total).flat_map(|p| attend(&qs[p * heads * hd..(p + 1) * heads * hd], &ks, &vs, heads, kv, hd, p, window)).collect();
    assert_f16_close(&out, &want, 1.0 / 512.0, 3e-3, "a wrapped ring, chunks of margin + 1");
}

/// The experts by expert on random data: `n` tokens each choosing `k` of the first `used_experts` of `experts` (so the
/// rest get no token), with a stretch of tokens that all choose expert 0 (one expert with many tokens). Checked against
/// the 64-bit reference for the activations (gelu(gate) * up) and the down products, then bit-identical on a second run.
fn run_experts(r: &mut Rig, n: usize, used_experts: usize, seed: u64) {
    let mut rng = Rng(seed);
    let (hidden, moe, experts, k) = (256usize, 96usize, 6usize, 2usize);
    let (gu_bytes, gu_w) = q4_matrix(experts * 2 * moe, hidden, Blocks::Random, &mut rng);
    let (down_bytes, down_w) = q4_matrix(experts * hidden, moe, Blocks::Random, &mut rng);
    let xs = to_f16_grid(&(0..n * hidden).map(|i| rng.sym(0.5) * [1.0, 0.01, 2.0, 0.3][i % 4]).collect::<Vec<_>>());
    let mut top_index = Vec::new();
    for t in 0..n {
        let a = if t % 5 == 0 { 0 } else { (rng.below(used_experts) + t) % used_experts };
        let b = (a + 1 + rng.below(used_experts - 1)) % used_experts;
        top_index.extend([a as u32, b as u32]);
    }
    r.arena.reset();
    let gu = r.gpu.buffer_from(&gu_bytes).unwrap();
    let down = r.gpu.buffer_from(&down_bytes).unwrap();
    let x = r.arena.f16(n * hidden).unwrap();
    let ti = r.arena.u32(n * k).unwrap();
    let act = r.arena.f16(n * k * moe).unwrap();
    let (count, list, dout) = (r.arena.u32(experts).unwrap(), r.arena.u32(n * experts).unwrap(), r.arena.f32(n * k * hidden).unwrap());
    r.arena.write_f16(x, &xs);
    r.arena.write_u32(ti, &top_index);
    let buf = r.arena.buffer();
    let u = |v: usize| Arg::U32(v as u32);
    let mut results = Vec::new();
    for _run in 0..2 {
        r.run("expert_lists_f16", &[Arg::At(buf, ti.offset), Arg::At(buf, count.offset), Arg::At(buf, list.offset), u(n), u(k), u(k), u(experts)], Grid::elements(experts));
        r.run(
            "experts_gate_up_mma_f16",
            &[Arg::Buf(&gu), Arg::At(buf, count.offset), Arg::At(buf, list.offset), Arg::At(buf, x.offset), Arg::At(buf, act.offset), u(hidden), u(moe), u(k), u(n)],
            Grid::experts_gate_up(experts, moe, n),
        );
        r.run(
            "experts_down_mma_f16",
            &[Arg::Buf(&down), Arg::At(buf, count.offset), Arg::At(buf, list.offset), Arg::At(buf, act.offset), Arg::At(buf, dout.offset), u(hidden), u(moe), u(n)],
            Grid::experts_down(experts, hidden, n),
        );
        results.push((r.arena.read_f16(act), r.arena.read_f32(dout)));
    }
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&results[0].0), bits(&results[1].0), "S-6: the activations twice");
    assert_eq!(bits(&results[0].1), bits(&results[1].1), "S-6: the down products twice");
    let counts = r.arena.read_u32(count);
    assert_eq!(counts.iter().sum::<u32>() as usize, n * k, "the lists hold every pair once");
    assert!(used_experts == experts || counts[experts - 1] == 0, "an expert with no token has an empty list");
    // the reference, per (token, slot)
    for t in 0..n {
        for s in 0..k {
            let e = top_index[t * k + s] as usize;
            let x_t = &xs[t * hidden..(t + 1) * hidden];
            let gate = matvec(&gu_w[e * 2 * moe * hidden..(e * 2 * moe + moe) * hidden], moe, hidden, x_t);
            let up = matvec(&gu_w[(e * 2 * moe + moe) * hidden..(e * 2 * moe + 2 * moe) * hidden], moe, hidden, x_t);
            let want_act: Vec<f64> = gate.iter().zip(&up).map(|(g, u)| gelu_tanh(*g) * u).collect();
            let got_act = &results[0].0[(t * k + s) * moe..(t * k + s + 1) * moe];
            let scale = want_act.iter().fold(0f64, |m, v| m.max(v.abs()));
            assert_f16_close(got_act, &want_act, 1.0 / 256.0, scale * 4e-3 + 1e-6, &format!("n={n} token {t} slot {s} (expert {e}) activations"));
            // the down product of the kernel's own (16-bit) activations, so that the two stages are judged apart
            let a16: Vec<f32> = got_act.to_vec();
            let want_down = matvec(&down_w[e * hidden * moe..(e + 1) * hidden * moe], hidden, moe, &a16);
            let got_down = &results[0].1[(t * k + s) * hidden..(t * k + s + 1) * hidden];
            for (i, (g, w)) in got_down.iter().zip(&want_down).enumerate() {
                let l2 = (0..moe).map(|c| (down_w[(e * hidden + i) * moe + c] * a16[c] as f64).powi(2)).sum::<f64>().sqrt();
                let tol = w.abs() * 1e-3 + 2e-3 * l2 + 1e-9;
                assert!((*g as f64 - w).abs() <= tol, "n={n} token {t} slot {s} (expert {e}) down[{i}]: got {g}, want {w} (tolerance {tol})");
            }
        }
    }
}

#[test]
fn s17_the_experts_by_expert_match_the_64_bit_reference_and_repeat_bit_for_bit() {
    let _hw = hardware();
    let Some(mut r) = rig() else { return };
    // one token, a few, a chunk with experts that get one token or none (the last expert is never chosen), and one
    // with more tokens per expert than a tile of 32
    run_experts(&mut r, 1, 5, 650);
    run_experts(&mut r, 7, 5, 651);
    run_experts(&mut r, 37, 5, 652);
    run_experts(&mut r, 130, 5, 653);
    run_experts(&mut r, 130, 6, 654);
}
