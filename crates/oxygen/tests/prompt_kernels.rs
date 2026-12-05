//! The prompt-pass kernels (plan tasks 6.1, 6.2; S-6, S-17, Spec §2, §5.1): the Q4_0 matrix-matrix product, RoPE
//! over a span of positions and attention for a chunk of queries. Each is checked against a 64-bit CPU reference
//! and against the decode kernel it generalizes; chunk boundaries change nothing beyond arithmetic order.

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
    Grid { groups: rows.div_ceil(8) * n.div_ceil(8), threads: 64 }
}

fn run_matmul(r: &mut Rig, bytes: &[u8], rows: usize, cols: usize, xs: &[f32], n: usize) -> Vec<f32> {
    r.arena.reset();
    let w = r.gpu.buffer_from(bytes).unwrap();
    let (x, y) = (r.arena.f16(n * cols).unwrap(), r.arena.f16(n * rows).unwrap());
    r.arena.write_f16(x, xs);
    let buf = r.arena.buffer();
    r.run("matmul_q4_0_f16", &[Arg::Buf(&w), Arg::At(buf, x.offset), Arg::At(buf, y.offset), Arg::U32(rows as u32), Arg::U32(cols as u32), Arg::U32(n as u32)], matmul_grid(rows, n));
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

#[test]
fn s6_the_matrix_matrix_product_matches_the_exact_reference_and_the_matvec_within_one_rounding() {
    let _hw = hardware();
    let Some(mut r) = rig() else { return };
    let mut rng = Rng(61);
    // rows and tokens that are not multiples of the tile, one token, one row, and the real widths
    for (rows, cols, n) in [(1usize, 32usize, 1usize), (7, 160, 3), (8, 256, 8), (9, 256, 9), (130, 704, 17), (33, 2816, 64), (64, 256, 513)] {
        for kind in [Blocks::Random, Blocks::Extremes, Blocks::ZeroScale, Blocks::SubnormalScale] {
            let xs = to_f16_grid(&(0..n * cols).map(|_| rng.sym(4.0)).collect::<Vec<_>>());
            let (bytes, w) = q4_matrix(rows, cols, kind, &mut rng);
            let got = run_matmul(&mut r, &bytes, rows, cols, &xs, n);
            let mut want = Vec::new();
            for t in 0..n {
                want.extend(matvec(&w, rows, cols, &xs[t * cols..(t + 1) * cols]));
            }
            let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            assert_f16_close(&got, &want, 1.0 / 1024.0, scale * 1e-5 + 1e-12, &format!("{rows}x{cols} n={n} {kind:?}"));
            if kind == Blocks::ZeroScale {
                assert!(got.iter().all(|&g| g == 0.0), "a scale of 0 gives exactly 0");
            }
            let mv = run_matvec_rows(&mut r, &bytes, rows, cols, &xs, n.min(9));
            for (i, (a, b)) in got.iter().zip(&mv).enumerate() {
                assert!(ulps(*a, *b) <= 1, "{rows}x{cols} n={n} {kind:?} element {i}: matmul {a}, matvec {b}");
            }
        }
    }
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
            "attention_prompt_f16",
            &[Arg::At(buf, q.offset + start * heads * hd * 2), Arg::At(buf, k.offset), Arg::At(buf, v.offset), Arg::At(buf, o.offset + start * heads * hd * 2), Arg::U32(heads as u32), Arg::U32(kv as u32), Arg::U32(hd as u32), Arg::U32(start as u32), Arg::U32(window as u32), Arg::U32(total as u32)],
            Grid::per_simd(n * heads),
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
                assert_f16_close(&got, &want, 1.0 / 1024.0, 2e-3, &format!("{heads}/{kv}x{hd} sliding={sliding} total {total} chunk {chunk}"));
            }
        }
    }
}

#[test]
fn s6_the_chunk_size_changes_nothing_in_prompt_attention_and_runs_are_bit_identical() {
    let _hw = hardware();
    let Some(mut r) = rig() else { return };
    let (a, _) = run_chunked(&mut r, 4, 2, 64, 29, 3, 8, 9);
    let (b, _) = run_chunked(&mut r, 4, 2, 64, 29, 3, 8, 9);
    let (c, _) = run_chunked(&mut r, 4, 2, 64, 29, 512, 8, 9);
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&a), bits(&b));
    assert_eq!(bits(&a), bits(&c), "each query's result does not depend on how the queries were chunked");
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
            "attention_prompt_f16",
            &[Arg::At(buf, q.offset), Arg::At(buf, k.offset), Arg::At(buf, v.offset), Arg::At(buf, o.offset), Arg::U32(heads as u32), Arg::U32(kv as u32), Arg::U32(hd as u32), Arg::U32(start as u32), Arg::U32(window as u32), Arg::U32(capacity as u32)],
            Grid::per_simd(n * heads),
        );
        out.extend(r.arena.read_f16(o));
        start += n;
    }
    let want: Vec<f64> = (0..total).flat_map(|p| attend(&qs[p * heads * hd..(p + 1) * heads * hd], &ks, &vs, heads, kv, hd, p, window)).collect();
    assert_f16_close(&out, &want, 1.0 / 1024.0, 2e-3, "a wrapped ring, chunks of margin + 1");
}
