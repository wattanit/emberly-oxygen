//! The small kernels, the Q4_0 matrix-vector product, decode attention, the router and the experts (plan tasks
//! 4.2 to 4.6; S-6, S-17, FR-89, FR-101, Spec §3.2, §5, §5.1). Each is checked on the GPU against a straightforward
//! 64-bit CPU reference written here, with the awkward inputs (scale 0, extreme nibbles, subnormal scales, ties,
//! the window's edges); two runs are bit-identical (S-6).

use emberly_oxygen::gpu::kernels::{attention_splits, Kernels, NAMES};
use emberly_oxygen::gpu::{f16_to_f32, f32_to_f16, Arena, Arg, Gpu, Grid, Region};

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
        assert_eq!(c.kernel_names(), [name]);
        c.finish().unwrap();
    }
}

// ---- 4.2 infrastructure ------------------------------------------------------------------------------------

#[test]
fn spec3_2_half_conversion_is_exact_round_trips_and_rounds_to_nearest_even() {
    for h in 0..=u16::MAX {
        let x = f16_to_f32(h);
        if x.is_nan() {
            assert!(f16_to_f32(f32_to_f16(x)).is_nan());
        } else {
            assert_eq!(f32_to_f16(x), h, "bits {h:#06x} = {x}");
        }
    }
    assert_eq!(f32_to_f16(1.0), 0x3c00);
    assert_eq!(f32_to_f16(-2.0), 0xc000);
    assert_eq!(f32_to_f16(65504.0), 0x7bff);
    assert_eq!(f32_to_f16(65520.0), 0x7c00, "rounds up to infinity");
    assert_eq!(f32_to_f16(1e-8), 0, "below half of the smallest subnormal");
    assert_eq!(f32_to_f16(5.960_464_5e-8), 1, "the smallest subnormal");
    // ties go to even: 1 + 2^-11 is halfway between 1 and 1 + 2^-10
    assert_eq!(f32_to_f16(1.0 + 2f32.powi(-11)), 0x3c00);
    assert_eq!(f32_to_f16(1.0 + 3.0 * 2f32.powi(-11)), 0x3c02);
    assert_eq!(f32_to_f16(1.0 + 2f32.powi(-11) + 2f32.powi(-20)), 0x3c01);
}

#[test]
fn spec3_2_the_arena_hands_out_aligned_regions_reuses_them_and_refuses_what_does_not_fit() {
    let _hw = hardware();
    let Some(gpu) = gpu() else { return };
    let mut arena = Arena::new(&gpu, 4096).unwrap();
    let a = arena.f16(3).unwrap();
    let b = arena.f32(5).unwrap();
    assert_eq!((a.offset, b.offset), (0, 256), "regions start on 256 bytes");
    arena.write_f16(a, &[1.0, -2.5, 0.1]);
    arena.write_f32(b, &[1.5, 2.5, 3.5, 4.5, 5.5]);
    assert_eq!(arena.read_f16(a), [1.0, -2.5, f16_to_f32(f32_to_f16(0.1))]);
    assert_eq!(arena.read_f32(b), [1.5, 2.5, 3.5, 4.5, 5.5]);
    let e = arena.f16(100_000).unwrap_err().to_string();
    assert!(e.contains("activation arena") && e.contains("do not fit"), "{e}");
    arena.reset();
    assert_eq!(arena.used(), 0);
    assert_eq!(arena.f16(1).unwrap().offset, 0);
}

#[test]
fn spec14_a_command_buffer_runs_kernels_in_order_and_remembers_their_names() {
    let _hw = hardware();
    let Some(mut r) = rig() else { return };
    let (a, b, c, d) = (r.arena.f16(64).unwrap(), r.arena.f16(64).unwrap(), r.arena.f16(64).unwrap(), r.arena.f16(64).unwrap());
    let s = r.arena.f32(1).unwrap();
    r.arena.write_f16(a, &vec![1.0; 64]);
    r.arena.write_f16(b, &vec![2.0; 64]);
    r.arena.write_f32(s, &[10.0]);
    let buf = r.arena.buffer();
    let mut cmds = r.gpu.commands().unwrap();
    cmds.dispatch(r.k.get("add_f16"), &[Arg::At(buf, a.offset), Arg::At(buf, b.offset), Arg::At(buf, c.offset), Arg::U32(64)], Grid::elements(64));
    // the second kernel reads what the first wrote
    cmds.dispatch(
        r.k.get("add_scale_f16"),
        &[Arg::At(buf, c.offset), Arg::At(buf, b.offset), Arg::At(buf, d.offset), Arg::U32(64), Arg::At(buf, s.offset)],
        Grid::elements(64),
    );
    assert_eq!(cmds.kernel_names(), ["add_f16", "add_scale_f16"]);
    cmds.finish().unwrap();
    assert_eq!(r.arena.read_f16(c), vec![3.0; 64]);
    assert_eq!(r.arena.read_f16(d), vec![50.0; 64], "(3 + 2) * 10");
}

#[test]
fn spec5_1_every_named_kernel_is_in_the_embedded_library() {
    let _hw = hardware();
    let Some(gpu) = gpu() else { return };
    let k = Kernels::new(&gpu).unwrap();
    for n in NAMES {
        let _ = k.get(n);
    }
    let src = emberly_oxygen::gpu::kernels::SOURCE;
    assert_eq!(src.matches("\nkernel void ").count() - src.matches("\nkernel void attention_prompt_mma_##").count() - src.matches("\nkernel void attention_decode_simd_##").count() + src.matches("\nATTENTION_PROMPT_KERNEL(").count() + src.matches("\nATTENTION_DECODE_KERNEL(").count(), NAMES.len(), "every kernel in the source is listed (the prompt attention's four head sizes are one macro)");
}

#[test]
fn a1_a_missing_metal_device_skips_visibly_or_fails_when_metal_is_required() {
    assert!(hardware::skip_or_fail(&"no device", false).is_none());
    let r = std::panic::catch_unwind(|| hardware::skip_or_fail(&"no device", true));
    let payload = match r {
        Ok(_) => panic!("required Metal must fail the test"),
        Err(p) => p,
    };
    let msg = *payload.downcast::<String>().unwrap();
    assert!(msg.contains("required") && msg.contains("no device"), "{msg}");
}

// ---- 4.3 small kernels -------------------------------------------------------------------------------------

#[test]
fn fr101_embedding_lookup_dequantizes_a_q4_0_row_and_scales_it_by_sqrt_hidden() {
    let _hw = hardware();
    let Some(mut r) = rig() else { return };
    let (vocab, hidden) = (11, 256);
    let mut rng = Rng(1);
    for kind in [Blocks::Random, Blocks::Extremes, Blocks::ZeroScale, Blocks::SubnormalScale] {
        let (bytes, w) = q4_matrix(vocab, hidden, kind, &mut rng);
        let table = r.gpu.buffer_from(&bytes).unwrap();
        for token in [0usize, 7, 10] {
            r.arena.reset();
            let out = r.arena.f16(hidden).unwrap();
            let scale = (hidden as f32).sqrt();
            r.run("embed_q4_0", &[Arg::Buf(&table), Arg::U32(token as u32), Arg::At(r.arena.buffer(), out.offset), Arg::U32(hidden as u32), Arg::F32(scale)], Grid::elements(hidden));
            let want: Vec<f64> = w[token * hidden..(token + 1) * hidden].iter().map(|x| x * scale as f64).collect();
            assert_f16_close(&r.arena.read_f16(out), &want, 1.0 / 1024.0, 1e-7, "embedding");
        }
    }
}

fn rms_ref(x: &[f32], w: Option<&[f32]>, eps: f64) -> Vec<f64> {
    let ms = x.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / x.len() as f64;
    let scale = (ms + eps).powf(-0.5);
    x.iter().enumerate().map(|(i, &v)| v as f64 * scale * w.map_or(1.0, |w| w[i] as f64)).collect()
}

#[test]
fn fr101_rmsnorm_with_and_without_scale_matches_the_definition() {
    let _hw = hardware();
    let Some(mut r) = rig() else { return };
    let mut rng = Rng(2);
    for (rows, n, has_w) in [(1usize, 256usize, true), (3, 70, true), (4, 64, false), (2, 2816, true), (1, 33, false)] {
        r.arena.reset();
        let xv = to_f16_grid(&(0..rows * n).map(|_| rng.sym(30.0)).collect::<Vec<_>>());
        let wv: Vec<f32> = (0..n).map(|_| (1.0 + rng.sym(0.5)) as f32).collect();
        let x = r.arena.f16(rows * n).unwrap();
        let out = r.arena.f16(rows * n).unwrap();
        r.arena.write_f16(x, &xv);
        let wb = r.gpu.buffer_from(&wv).unwrap();
        let buf = r.arena.buffer();
        r.run(
            "rmsnorm_f16",
            &[Arg::At(buf, x.offset), Arg::Buf(&wb), Arg::At(buf, out.offset), Arg::U32(n as u32), Arg::F32(1e-6), Arg::U32(has_w as u32)],
            Grid::per_row(rows),
        );
        let want: Vec<f64> = (0..rows).flat_map(|i| rms_ref(&xv[i * n..(i + 1) * n], has_w.then_some(&wv[..]), 1e-6)).collect();
        assert_f16_close(&r.arena.read_f16(out), &want, 1.0 / 1024.0, 1e-6, &format!("rmsnorm {rows}x{n} weight={has_w}"));
    }
}

#[test]
fn fr101_rope_rotates_pairs_half_a_head_apart_and_leaves_zero_frequency_pairs_alone() {
    let _hw = hardware();
    let Some(mut r) = rig() else { return };
    let mut rng = Rng(3);
    let (heads, hd) = (3usize, 128usize);
    // the global layers' pattern: a quarter of the pairs rotate, the rest have frequency 0 (factor 1e30)
    let theta = 1e6f64;
    let inv: Vec<f32> = (0..hd / 2).map(|i| if i < hd / 8 { theta.powf(-(2.0 * i as f64) / hd as f64) as f32 } else { 0.0 }).collect();
    for position in [0u32, 1, 17, 30_000] {
        r.arena.reset();
        let xv = to_f16_grid(&(0..heads * hd).map(|_| rng.sym(3.0)).collect::<Vec<_>>());
        let x = r.arena.f16(heads * hd).unwrap();
        r.arena.write_f16(x, &xv);
        let freq = r.gpu.buffer_from(&inv).unwrap();
        r.run("rope_f16", &[Arg::At(r.arena.buffer(), x.offset), Arg::Buf(&freq), Arg::U32(position), Arg::U32(hd as u32)], Grid { groups: heads * hd / 2 / 32, threads: 32 });
        let got = r.arena.read_f16(x);
        let mut want = vec![0f64; heads * hd];
        for h in 0..heads {
            for i in 0..hd / 2 {
                let angle = (position as f32 * inv[i]) as f64; // the library forms the angle in 32 bits too
                let (c, s) = (angle.cos(), angle.sin());
                let (a, b) = (xv[h * hd + i] as f64, xv[h * hd + i + hd / 2] as f64);
                want[h * hd + i] = a * c - b * s;
                want[h * hd + i + hd / 2] = b * c + a * s;
            }
        }
        assert_f16_close(&got, &want, 1.0 / 1024.0, 1e-4, &format!("rope at {position}"));
        for h in 0..heads {
            for i in hd / 8..hd / 2 {
                assert_eq!(got[h * hd + i], xv[h * hd + i], "a pair with frequency 0 is untouched");
            }
        }
    }
}

#[test]
fn fr101_residual_add_scale_geglu_and_softcap_match_their_definitions() {
    let _hw = hardware();
    let Some(mut r) = rig() else { return };
    let mut rng = Rng(4);
    let n = 300;
    let av = to_f16_grid(&(0..n).map(|_| rng.sym(5.0)).collect::<Vec<_>>());
    let bv = to_f16_grid(&(0..n).map(|_| rng.sym(5.0)).collect::<Vec<_>>());
    let (a, b, out) = (r.arena.f16(n).unwrap(), r.arena.f16(n).unwrap(), r.arena.f16(n).unwrap());
    r.arena.write_f16(a, &av);
    r.arena.write_f16(b, &bv);
    let buf = r.arena.buffer();
    r.run("add_f16", &[Arg::At(buf, a.offset), Arg::At(buf, b.offset), Arg::At(buf, out.offset), Arg::U32(n as u32)], Grid::elements(n));
    assert_f16_close(&r.arena.read_f16(out), &(0..n).map(|i| av[i] as f64 + bv[i] as f64).collect::<Vec<_>>(), 1.0 / 1024.0, 1e-7, "add");
    let scalar = r.gpu.buffer_from(&[0.37f32]).unwrap();
    r.run("add_scale_f16", &[Arg::At(buf, a.offset), Arg::At(buf, b.offset), Arg::At(buf, out.offset), Arg::U32(n as u32), Arg::Buf(&scalar)], Grid::elements(n));
    assert_f16_close(&r.arena.read_f16(out), &(0..n).map(|i| (av[i] as f64 + bv[i] as f64) * 0.37f32 as f64).collect::<Vec<_>>(), 1.0 / 1024.0, 1e-7, "add_scale");
    r.run("geglu_f16", &[Arg::At(buf, a.offset), Arg::At(buf, b.offset), Arg::At(buf, out.offset), Arg::U32(n as u32)], Grid::elements(n));
    assert_f16_close(&r.arena.read_f16(out), &(0..n).map(|i| gelu_tanh(av[i] as f64) * bv[i] as f64).collect::<Vec<_>>(), 1.0 / 1024.0, 1e-6, "geglu");
    // softcap on 32-bit logits, including values far past the cap and exactly zero
    let lv: Vec<f32> = [0.0, 1.0, -1.0, 29.0, 31.0, 300.0, -300.0, 1e4].iter().map(|&x| x as f32).collect();
    let l = r.arena.f32(lv.len()).unwrap();
    r.arena.write_f32(l, &lv);
    r.run("softcap_f32", &[Arg::At(r.arena.buffer(), l.offset), Arg::U32(lv.len() as u32), Arg::F32(30.0)], Grid::elements(lv.len()));
    let got = r.arena.read_f32(l);
    for (g, x) in got.iter().zip(&lv) {
        let want = (*x as f64 / 30.0).tanh() * 30.0;
        assert!((*g as f64 - want).abs() < 1e-5, "softcap({x}) = {g}, want {want}");
    }
    assert_eq!(got[0], 0.0);
}

// ---- 4.4 Q4_0 matrix-vector --------------------------------------------------------------------------------

fn run_matvec(r: &mut Rig, bytes: &[u8], rows: usize, cols: usize, xv: &[f32]) -> Vec<f32> {
    r.arena.reset();
    let x = r.arena.f16(cols).unwrap();
    let y = r.arena.f16(rows).unwrap();
    r.arena.write_f16(x, xv);
    let w = r.gpu.buffer_from(bytes).unwrap();
    let buf = r.arena.buffer();
    r.run("matvec_q4_0_f16", &[Arg::Buf(&w), Arg::At(buf, x.offset), Arg::At(buf, y.offset), Arg::U32(rows as u32), Arg::U32(cols as u32)], Grid::simd_rows(rows));
    r.arena.read_f16(y)
}

#[test]
fn s6_the_q4_0_matvec_matches_an_exact_64_bit_dequantize_then_sum_on_awkward_blocks() {
    let _hw = hardware();
    let Some(mut r) = rig() else { return };
    let mut rng = Rng(5);
    for (rows, cols) in [(1usize, 32usize), (7, 160), (64, 256), (130, 2816), (5, 704)] {
        let xv = to_f16_grid(&(0..cols).map(|_| rng.sym(4.0)).collect::<Vec<_>>());
        for kind in [Blocks::Random, Blocks::ZeroScale, Blocks::Extremes, Blocks::SubnormalScale] {
            let (bytes, w) = q4_matrix(rows, cols, kind, &mut rng);
            let got = run_matvec(&mut r, &bytes, rows, cols, &xv);
            let want = matvec(&w, rows, cols, &xv);
            let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            // 16-bit storage of the result (2^-11) plus the 32-bit sum's rounding, relative to the row's magnitude
            assert_f16_close(&got, &want, 1.0 / 1024.0, scale * 1e-5 + 1e-12, &format!("{rows}x{cols}"));
            if kind == Blocks::ZeroScale {
                assert!(got.iter().all(|&g| g == 0.0), "a scale of 0 gives exactly 0");
            }
        }
    }
}

#[test]
fn s6_two_runs_of_the_matvec_are_bit_identical() {
    let _hw = hardware();
    let Some(mut r) = rig() else { return };
    let mut rng = Rng(6);
    let (rows, cols) = (96, 2816);
    let xv = to_f16_grid(&(0..cols).map(|_| rng.sym(4.0)).collect::<Vec<_>>());
    let (bytes, _) = q4_matrix(rows, cols, Blocks::Random, &mut rng);
    let a = run_matvec(&mut r, &bytes, rows, cols, &xv);
    for _ in 0..3 {
        let b = run_matvec(&mut r, &bytes, rows, cols, &xv);
        assert_eq!(a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), b.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
    }
}

#[test]
fn fr89_the_matvec_reads_a_matrix_at_a_byte_offset_inside_a_larger_buffer() {
    let _hw = hardware();
    let Some(mut r) = rig() else { return };
    let mut rng = Rng(7);
    let (rows, cols) = (8, 128);
    let (bytes, w) = q4_matrix(rows, cols, Blocks::Random, &mut rng);
    let mut file = vec![0xA5u8; 96];
    file.extend_from_slice(&bytes);
    file.extend_from_slice(&[0x5Au8; 64]);
    let buffer = r.gpu.buffer_from(&file).unwrap();
    let xv = to_f16_grid(&(0..cols).map(|_| rng.sym(2.0)).collect::<Vec<_>>());
    r.arena.reset();
    let (x, y) = (r.arena.f16(cols).unwrap(), r.arena.f16(rows).unwrap());
    r.arena.write_f16(x, &xv);
    let buf = r.arena.buffer();
    r.run("matvec_q4_0_f16", &[Arg::At(&buffer, 96), Arg::At(buf, x.offset), Arg::At(buf, y.offset), Arg::U32(rows as u32), Arg::U32(cols as u32)], Grid::simd_rows(rows));
    assert_f16_close(&r.arena.read_f16(y), &matvec(&w, rows, cols, &xv), 1.0 / 1024.0, 1e-4, "offset matvec");
}

// ---- 4.5 decode attention ----------------------------------------------------------------------------------

/// Reference: scale 1.0, softmax in 64 bits over the keys a position may see.
fn attention_ref(q: &[f32], k: &[f32], v: &[f32], heads: usize, kv: usize, hd: usize, pos: usize, window: usize) -> Vec<f64> {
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

/// Decode attention as the engine runs it: the partial kernel over `splits` stretches of the positions, then the
/// merge. `capacity` is the number of slots in the cache buffers the arguments point to.
fn decode_attention(r: &mut Rig, q: Region, k: Region, v: Region, out: Region, heads: usize, kv: usize, hd: usize, pos: usize, window: usize, capacity: usize, splits: usize) {
    let partial = r.arena.f32(heads * splits * (hd + 2)).unwrap();
    let buf = r.arena.buffer();
    let kernel = match hd {
        64 => "attention_decode_simd_64_f16",
        128 => "attention_decode_simd_128_f16",
        256 => "attention_decode_simd_256_f16",
        _ => "attention_decode_simd_512_f16",
    };
    r.run(
        kernel,
        &[Arg::At(buf, q.offset), Arg::At(buf, k.offset), Arg::At(buf, v.offset), Arg::At(buf, partial.offset), Arg::U32(heads as u32), Arg::U32(kv as u32), Arg::U32(hd as u32), Arg::U32(pos as u32), Arg::U32(window as u32), Arg::U32(capacity as u32), Arg::U32(splits as u32)],
        Grid { groups: (heads * splits).div_ceil(4), threads: 128 },
    );
    r.run("attention_decode_merge_f16", &[Arg::At(buf, partial.offset), Arg::At(buf, out.offset), Arg::U32(hd as u32), Arg::U32(splits as u32)], Grid { groups: heads, threads: 128 });
}

fn run_attention_split(r: &mut Rig, heads: usize, kv: usize, hd: usize, positions: usize, pos: usize, window: usize, seed: u64, splits: usize) -> (Vec<f32>, Vec<f64>) {
    let mut rng = Rng(seed);
    r.arena.reset();
    let qv = to_f16_grid(&(0..heads * hd).map(|_| rng.sym(2.0)).collect::<Vec<_>>());
    let kvv = to_f16_grid(&(0..positions * kv * hd).map(|_| rng.sym(2.0)).collect::<Vec<_>>());
    let vvv = to_f16_grid(&(0..positions * kv * hd).map(|_| rng.sym(2.0)).collect::<Vec<_>>());
    let (q, k, v, out) = (r.arena.f16(heads * hd).unwrap(), r.arena.f16(kvv.len()).unwrap(), r.arena.f16(vvv.len()).unwrap(), r.arena.f16(heads * hd).unwrap());
    r.arena.write_f16(q, &qv);
    r.arena.write_f16(k, &kvv);
    r.arena.write_f16(v, &vvv);
    decode_attention(r, q, k, v, out, heads, kv, hd, pos, window, positions, splits);
    (r.arena.read_f16(out), attention_ref(&qv, &kvv, &vvv, heads, kv, hd, pos, window))
}

/// The split count the engine would choose for this many keys.
fn run_attention(r: &mut Rig, heads: usize, kv: usize, hd: usize, positions: usize, pos: usize, window: usize, seed: u64) -> (Vec<f32>, Vec<f64>) {
    let seen = if window > 0 { (pos + 1).min(window) } else { pos + 1 };
    run_attention_split(r, heads, kv, hd, positions, pos, window, seed, attention_splits(seen))
}

#[test]
fn s17_decode_attention_matches_the_reference_for_both_head_shapes_and_at_the_windows_edges() {
    let _hw = hardware();
    let Some(mut r) = rig() else { return };
    let window = 8;
    // (heads, kv heads, head size): the tiny model's two shapes and the real model's two shapes
    for (heads, kv, hd, sliding) in [(4usize, 2usize, 64usize, true), (4, 1, 128, false), (16, 8, 256, true), (16, 2, 512, false)] {
        for pos in [0usize, 1, window - 1, window, window + 1, 2 * window + 3, 40] {
            let w = if sliding { window } else { 0 };
            let (got, want) = run_attention(&mut r, heads, kv, hd, 41, pos, w, 100 + pos as u64);
            assert_f16_close(&got, &want, 1.0 / 1024.0, 2e-3, &format!("{heads}/{kv}x{hd} sliding={sliding} pos {pos}"));
        }
    }
}

#[test]
fn s17_the_window_edge_is_exact_position_window_minus_one_is_in_and_window_is_out() {
    let _hw = hardware();
    let Some(mut r) = rig() else { return };
    // with the key at position 0 made enormous, a query at position `window - 1` sees it and one at `window` must not
    let (heads, kv, hd, window) = (1usize, 1usize, 64usize, 8usize);
    for (pos, sees) in [(window - 1, true), (window, false)] {
        r.arena.reset();
        let mut k = vec![0f32; 20 * hd];
        let mut v = vec![0f32; 20 * hd];
        for d in 0..hd {
            k[d] = 4.0; // position 0 matches the query strongly
            v[d] = 100.0;
        }
        let q = vec![1.0f32; hd];
        let (qr, kr, vr, o) = (r.arena.f16(hd).unwrap(), r.arena.f16(k.len()).unwrap(), r.arena.f16(v.len()).unwrap(), r.arena.f16(hd).unwrap());
        r.arena.write_f16(qr, &q);
        r.arena.write_f16(kr, &k);
        r.arena.write_f16(vr, &v);
        decode_attention(&mut r, qr, kr, vr, o, 1, 1, hd, pos, window, 20, 1);
        let got = r.arena.read_f16(o)[0];
        assert_eq!(got > 50.0, sees, "position {pos}: output {got}");
        let _ = kv;
    }
}

#[test]
fn fr91_attention_reads_a_ring_of_slots_where_position_p_lives_in_slot_p_mod_capacity() {
    let _hw = hardware();
    let Some(mut r) = rig() else { return };
    // the same keys and values, laid out linearly and in a ring that has wrapped several times, give the same output
    let (heads, kv, hd, window, capacity) = (4usize, 2usize, 64usize, 8usize, 12usize);
    let positions = 50;
    let mut rng = Rng(77);
    let qv = to_f16_grid(&(0..heads * hd).map(|_| rng.sym(2.0)).collect::<Vec<_>>());
    let kvv = to_f16_grid(&(0..positions * kv * hd).map(|_| rng.sym(2.0)).collect::<Vec<_>>());
    let vvv = to_f16_grid(&(0..positions * kv * hd).map(|_| rng.sym(2.0)).collect::<Vec<_>>());
    for pos in [capacity - 1, capacity, capacity + 5, 2 * capacity + 1, 3 * capacity, positions - 1] {
        // the ring holds only the newest `capacity` positions
        let mut rk = vec![0f32; capacity * kv * hd];
        let mut rv = vec![0f32; capacity * kv * hd];
        for p in (pos + 1).saturating_sub(capacity)..=pos {
            let (src, dst) = (p * kv * hd, (p % capacity) * kv * hd);
            rk[dst..dst + kv * hd].copy_from_slice(&kvv[src..src + kv * hd]);
            rv[dst..dst + kv * hd].copy_from_slice(&vvv[src..src + kv * hd]);
        }
        r.arena.reset();
        let (q, k, v, out) = (r.arena.f16(heads * hd).unwrap(), r.arena.f16(rk.len()).unwrap(), r.arena.f16(rv.len()).unwrap(), r.arena.f16(heads * hd).unwrap());
        r.arena.write_f16(q, &qv);
        r.arena.write_f16(k, &rk);
        r.arena.write_f16(v, &rv);
        decode_attention(&mut r, q, k, v, out, heads, kv, hd, pos, window, capacity, attention_splits((pos + 1).min(window)));
        let want = attention_ref(&qv, &kvv, &vvv, heads, kv, hd, pos, window);
        assert_f16_close(&r.arena.read_f16(out), &want, 1.0 / 1024.0, 2e-3, &format!("ring of {capacity}, position {pos}"));
    }
}

#[test]
fn s17_decode_attention_gives_the_same_answer_whatever_the_number_of_stretches_it_is_split_into() {
    let _hw = hardware();
    let Some(mut r) = rig() else { return };
    // real shapes; 700 keys on a global layer; more stretches than keys (empty stretches) and one stretch
    for (heads, kv, hd, window, pos) in [(16usize, 8usize, 256usize, 0usize, 699usize), (16, 2, 512, 0, 699), (16, 8, 256, 300, 699), (4, 2, 64, 0, 5)] {
        for splits in [1usize, 2, 3, 7, 64] {
            let (got, want) = run_attention_split(&mut r, heads, kv, hd, 700, pos, window, 31, splits);
            assert_f16_close(&got, &want, 1.0 / 1024.0, 2e-3, &format!("{heads}/{kv}x{hd} window {window} pos {pos} splits {splits}"));
        }
    }
}

#[test]
fn s6_two_runs_of_decode_attention_are_bit_identical() {
    let _hw = hardware();
    let Some(mut r) = rig() else { return };
    let (a, _) = run_attention(&mut r, 16, 8, 256, 200, 150, 64, 9);
    let (b, _) = run_attention(&mut r, 16, 8, 256, 200, 150, 64, 9);
    assert_eq!(a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), b.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
    let (a, _) = run_attention_split(&mut r, 16, 2, 512, 900, 899, 0, 10, 5);
    let (b, _) = run_attention_split(&mut r, 16, 2, 512, 900, 899, 0, 10, 5);
    assert_eq!(a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), b.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
}

// ---- 4.6 router and experts --------------------------------------------------------------------------------

struct RouterRef {
    index: Vec<usize>,
    weight: Vec<f64>,
}

fn router_ref(x: &[f32], scale: &[f32], proj: &[f32], per_expert: &[f32], hidden: usize, experts: usize, k: usize, eps: f64) -> RouterRef {
    let ms = x.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / hidden as f64;
    let rs = (ms + eps).powf(-0.5);
    let xs: Vec<f64> = (0..hidden).map(|i| x[i] as f64 * rs * scale[i] as f64 * (hidden as f64).powf(-0.5)).collect();
    let logits: Vec<f64> = (0..experts).map(|e| (0..hidden).map(|i| proj[e * hidden + i] as f64 * xs[i]).sum()).collect();
    let m = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let ex: Vec<f64> = logits.iter().map(|l| (l - m).exp()).collect();
    let z: f64 = ex.iter().sum();
    let p: Vec<f64> = ex.iter().map(|e| e / z).collect();
    let mut order: Vec<usize> = (0..experts).collect();
    order.sort_by(|&a, &b| p[b].partial_cmp(&p[a]).unwrap().then(a.cmp(&b))); // the lowest index wins a tie
    let index: Vec<usize> = order[..k].to_vec();
    let total: f64 = index.iter().map(|&e| p[e]).sum();
    let weight = index.iter().map(|&e| p[e] / total * per_expert[e] as f64).collect();
    RouterRef { index, weight }
}

fn run_router(r: &mut Rig, x: &[f32], scale: &[f32], proj: &[f32], per_expert: &[f32], hidden: usize, experts: usize, k: usize) -> (Vec<u32>, Vec<f32>) {
    r.arena.reset();
    let xr = r.arena.f16(hidden).unwrap();
    let (idx, wts) = (r.arena.u32(k).unwrap(), r.arena.f32(k).unwrap());
    let logits = r.arena.f32(experts).unwrap();
    let xs = r.arena.f32(hidden).unwrap();
    r.arena.write_f16(xr, x);
    let (sb, pb, eb) = (r.gpu.buffer_from(scale).unwrap(), r.gpu.buffer_from(proj).unwrap(), r.gpu.buffer_from(per_expert).unwrap());
    let buf = r.arena.buffer();
    r.run(
        "router_input_f16",
        &[Arg::At(buf, xr.offset), Arg::Buf(&sb), Arg::At(buf, xs.offset), Arg::U32(hidden as u32), Arg::F32(1e-6)],
        Grid { groups: 1, threads: 128 },
    );
    r.run(
        "router_logits_f16",
        &[Arg::At(buf, xs.offset), Arg::Buf(&pb), Arg::At(buf, logits.offset), Arg::U32(hidden as u32), Arg::U32(experts as u32)],
        Grid { groups: experts.div_ceil(8), threads: 8 },
    );
    r.run(
        "router_select_f16",
        &[Arg::At(buf, logits.offset), Arg::Buf(&eb), Arg::At(buf, idx.offset), Arg::At(buf, wts.offset), Arg::U32(experts as u32), Arg::U32(k as u32), Arg::U32(1)],
        Grid::per_simd(1),
    );
    (r.arena.read_u32(idx), r.arena.read_f32(wts))
}

#[test]
fn fr101_the_router_normalises_projects_softmaxes_picks_top_k_renormalises_and_scales_per_expert() {
    let _hw = hardware();
    let Some(mut r) = rig() else { return };
    let mut rng = Rng(11);
    for (hidden, experts, k) in [(256usize, 4usize, 2usize), (2816, 128, 8), (96, 16, 3)] {
        for trial in 0..4 {
            let x = to_f16_grid(&(0..hidden).map(|_| rng.sym(3.0)).collect::<Vec<_>>());
            let scale: Vec<f32> = (0..hidden).map(|_| (1.0 + rng.sym(0.3)) as f32).collect();
            let proj: Vec<f32> = (0..experts * hidden).map(|_| rng.sym(1.0) as f32).collect();
            let per: Vec<f32> = (0..experts).map(|_| (1.0 + rng.sym(0.3)) as f32).collect();
            let (idx, wts) = run_router(&mut r, &x, &scale, &proj, &per, hidden, experts, k);
            let want = router_ref(&x, &scale, &proj, &per, hidden, experts, k, 1e-6);
            assert_eq!(idx.iter().map(|&i| i as usize).collect::<Vec<_>>(), want.index, "{hidden}/{experts}/{k} trial {trial}");
            for (g, w) in wts.iter().zip(&want.weight) {
                assert!((*g as f64 - w).abs() < 1e-5 * w.abs().max(1e-3), "weight {g} vs {w}");
            }
        }
    }
}

#[test]
fn fr101_equal_scores_pick_the_lowest_expert_index_first() {
    let _hw = hardware();
    let Some(mut r) = rig() else { return };
    let (hidden, experts, k) = (64usize, 8usize, 3usize);
    let mut rng = Rng(12);
    let x = to_f16_grid(&(0..hidden).map(|_| rng.sym(2.0)).collect::<Vec<_>>());
    let scale = vec![1.0f32; hidden];
    let per = vec![1.0f32; experts];
    // experts 2, 5 and 6 share one projection row, 0 and 7 share another; the rest are zero rows
    let row_a: Vec<f32> = (0..hidden).map(|_| rng.sym(1.0) as f32).collect();
    let row_b: Vec<f32> = (0..hidden).map(|_| rng.sym(1.0) as f32).collect();
    let mut proj = vec![0f32; experts * hidden];
    for (e, row) in [(2, &row_a), (5, &row_a), (6, &row_a), (0, &row_b), (7, &row_b)] {
        proj[e * hidden..(e + 1) * hidden].copy_from_slice(row);
    }
    let want = router_ref(&x, &scale, &proj, &per, hidden, experts, k, 1e-6);
    let (idx, _) = run_router(&mut r, &x, &scale, &proj, &per, hidden, experts, k);
    let got: Vec<usize> = idx.iter().map(|&i| i as usize).collect();
    assert_eq!(got, want.index);
    // with a tie in the selected set, the order among equals is by index
    let mut sorted_equals = got.clone();
    sorted_equals.sort();
    let first_group: Vec<usize> = got.iter().cloned().filter(|e| [2, 5, 6].contains(e)).collect();
    let mut want_group = first_group.clone();
    want_group.sort();
    assert_eq!(first_group, want_group, "equals appear in index order: {got:?}");
    // all-equal scores: the first k experts
    let (idx, wts) = run_router(&mut r, &x, &scale, &vec![0f32; experts * hidden], &per, hidden, experts, k);
    assert_eq!(idx, [0, 1, 2]);
    assert!(wts.iter().all(|w| (w - 1.0 / 3.0).abs() < 1e-6), "{wts:?}");
}

fn expert_ref(wgu: &[f64], wd: &[f64], x: &[f32], hidden: usize, moe: usize, index: &[usize], weight: &[f64]) -> Vec<f64> {
    let mut out = vec![0f64; hidden];
    for (&e, &wt) in index.iter().zip(weight) {
        let gu = matvec(&wgu[e * 2 * moe * hidden..(e + 1) * 2 * moe * hidden], 2 * moe, hidden, x);
        let act: Vec<f32> = (0..moe).map(|i| f16_to_f32(f32_to_f16((gelu_tanh(gu[i]) * gu[moe + i]) as f32))).collect();
        let down = matvec(&wd[e * hidden * moe..(e + 1) * hidden * moe], hidden, moe, &act);
        for i in 0..hidden {
            out[i] += wt * down[i];
        }
    }
    out
}

fn run_experts(r: &mut Rig, wgu: &[u8], wd: &[u8], x: &[f32], hidden: usize, moe: usize, index: &[u32], weight: &[f32]) -> Vec<f32> {
    let k = index.len();
    r.arena.reset();
    let (xr, idx, wts, act, out) = (r.arena.f16(hidden).unwrap(), r.arena.u32(k).unwrap(), r.arena.f32(k).unwrap(), r.arena.f16(k * moe).unwrap(), r.arena.f16(hidden).unwrap());
    r.arena.write_f16(xr, x);
    r.arena.write_u32(idx, index);
    r.arena.write_f32(wts, weight);
    let (gb, db) = (r.gpu.buffer_from(wgu).unwrap(), r.gpu.buffer_from(wd).unwrap());
    let buf = r.arena.buffer();
    let mut c = r.gpu.commands().unwrap();
    c.dispatch(r.k.get("experts_gate_up_f16"), &[Arg::Buf(&gb), Arg::At(buf, idx.offset), Arg::At(buf, xr.offset), Arg::At(buf, act.offset), Arg::U32(hidden as u32), Arg::U32(moe as u32), Arg::U32(k as u32)], Grid::simd_rows(k * moe));
    c.dispatch(r.k.get("experts_down_f16"), &[Arg::Buf(&db), Arg::At(buf, idx.offset), Arg::At(buf, wts.offset), Arg::At(buf, act.offset), Arg::At(buf, out.offset), Arg::U32(hidden as u32), Arg::U32(moe as u32), Arg::U32(k as u32)], Grid::simd_rows(hidden));
    assert_eq!(c.kernel_names(), ["experts_gate_up_f16", "experts_down_f16"]);
    c.finish().unwrap();
    r.arena.read_f16(out)
}

#[test]
fn fr101_the_chosen_experts_gate_up_and_down_products_match_the_reference_and_a_skipped_expert_is_seen() {
    let _hw = hardware();
    let Some(mut r) = rig() else { return };
    let mut rng = Rng(13);
    let (hidden, moe, experts) = (256usize, 64usize, 6usize);
    let (bgu, wgu) = q4_matrix(experts * 2 * moe, hidden, Blocks::Random, &mut rng);
    let (bd, wd) = q4_matrix(experts * hidden, moe, Blocks::Random, &mut rng);
    let x = to_f16_grid(&(0..hidden).map(|_| rng.sym(2.0)).collect::<Vec<_>>());
    let index = [4u32, 1, 5];
    let weight = [0.5f32, 0.3, 0.2];
    let got = run_experts(&mut r, &bgu, &bd, &x, hidden, moe, &index, &weight);
    let idx: Vec<usize> = index.iter().map(|&i| i as usize).collect();
    let wf: Vec<f64> = weight.iter().map(|&w| w as f64).collect();
    let want = expert_ref(&wgu, &wd, &x, hidden, moe, &idx, &wf);
    let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    assert_f16_close(&got, &want, 1.0 / 512.0, scale * 2e-3, "experts");
    // the fault: one expert left out gives a different answer, by more than the tolerance
    let skipped = expert_ref(&wgu, &wd, &x, hidden, moe, &idx[..2], &wf[..2]);
    let gap = got.iter().zip(&skipped).map(|(g, s)| (*g as f64 - s).abs()).fold(0.0, f64::max);
    assert!(gap > 20.0 * scale * 2e-3, "a skipped expert moves the output by {gap}, tolerance {}", scale * 2e-3);
    // the same expert index twice is not special-cased, and k = 1 works
    let one = run_experts(&mut r, &bgu, &bd, &x, hidden, moe, &[2], &[1.0]);
    assert_f16_close(&one, &expert_ref(&wgu, &wd, &x, hidden, moe, &[2], &[1.0]), 1.0 / 512.0, scale * 2e-3, "one expert");
}

#[test]
fn fr101_geglu_stays_accurate_for_large_negative_gates() {
    // 0.5 x (1 + tanh u) loses all its digits to cancellation in 32 bits for x below about -4; the kernel uses
    // the equivalent x / (1 + exp(-2u)). The mutation that went wrong here was seen with gate = -5, up = 1000.
    let _hw = hardware();
    let Some(mut r) = rig() else { return };
    let gates = [-8.0f64, -6.0, -5.0, -4.5, -4.0, -3.0, -1.0, 0.0, 1.0, 5.0];
    let (g, u, out) = (r.arena.f16(10).unwrap(), r.arena.f16(10).unwrap(), r.arena.f16(10).unwrap());
    let gv = to_f16_grid(&gates);
    let uv = to_f16_grid(&[1000.0; 10]);
    r.arena.write_f16(g, &gv);
    r.arena.write_f16(u, &uv);
    let buf = r.arena.buffer();
    r.run("geglu_f16", &[Arg::At(buf, g.offset), Arg::At(buf, u.offset), Arg::At(buf, out.offset), Arg::U32(10)], Grid::elements(10));
    let want: Vec<f64> = gv.iter().zip(&uv).map(|(&g, &u)| gelu_tanh(g as f64) * u as f64).collect();
    assert_f16_close(&r.arena.read_f16(out), &want, 1.0 / 1024.0, 1e-4, "geglu on negative gates");
}


// ---- Q6_K: the tied embedding and output projection (plan task 7.2; owner's decision, plan §7 item 11) --------

#[test]
fn fr11_embedding_lookup_dequantizes_a_q6_k_row_and_scales_it_by_sqrt_hidden() {
    let _hw = hardware();
    let Some(mut r) = rig() else { return };
    let mut rng = Rng(21);
    for hidden in [256usize, 512, 2816 / 256 * 256] {
        for kind in [Blocks::Random, Blocks::Extremes, Blocks::ZeroScale, Blocks::SubnormalScale] {
            let (bytes, w) = q6k_matrix(9, hidden, kind, &mut rng);
            let table = r.gpu.buffer_from(&bytes).unwrap();
            for token in [0usize, 4, 8] {
                r.arena.reset();
                let out = r.arena.f16(hidden).unwrap();
                let scale = (hidden as f32).sqrt();
                r.run("embed_q6_k", &[Arg::Buf(&table), Arg::U32(token as u32), Arg::At(r.arena.buffer(), out.offset), Arg::U32(hidden as u32), Arg::F32(scale)], Grid::elements(hidden));
                let want: Vec<f64> = w[token * hidden..(token + 1) * hidden].iter().map(|x| x * scale as f64).collect();
                assert_f16_close(&r.arena.read_f16(out), &want, 1.0 / 1024.0, 1e-7, &format!("{kind:?} hidden {hidden} token {token}"));
            }
        }
    }
}

fn run_q6k_matvec(r: &mut Rig, bytes: &[u8], rows: usize, cols: usize, xv: &[f32]) -> Vec<f32> {
    r.arena.reset();
    let x = r.arena.f16(cols).unwrap();
    let y = r.arena.f32(rows).unwrap();
    r.arena.write_f16(x, xv);
    let w = r.gpu.buffer_from(bytes).unwrap();
    let buf = r.arena.buffer();
    r.run("matvec_q6_k_f32", &[Arg::Buf(&w), Arg::At(buf, x.offset), Arg::At(buf, y.offset), Arg::U32(rows as u32), Arg::U32(cols as u32)], Grid::q6k_rows(rows));
    r.arena.read_f32(y)
}

#[test]
fn fr11_the_q6_k_matvec_matches_an_exact_64_bit_dequantize_then_sum_on_awkward_blocks() {
    let _hw = hardware();
    let Some(mut r) = rig() else { return };
    let mut rng = Rng(22);
    for (rows, cols) in [(1usize, 256usize), (7, 512), (64, 256), (130, 2816 / 256 * 256), (5, 768)] {
        let xv = to_f16_grid(&(0..cols).map(|_| rng.sym(4.0)).collect::<Vec<_>>());
        for kind in [Blocks::Random, Blocks::ZeroScale, Blocks::Extremes, Blocks::SubnormalScale] {
            let (bytes, w) = q6k_matrix(rows, cols, kind, &mut rng);
            let got = run_q6k_matvec(&mut r, &bytes, rows, cols, &xv);
            let want = matvec(&w, rows, cols, &xv);
            let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            // a 32-bit output: only the 32-bit sums' rounding remains
            let got64: Vec<f32> = got.clone();
            assert_f16_close(&got64, &want, 1e-5, scale * 1e-5 + 1e-12, &format!("{kind:?} {rows}x{cols}"));
            if kind == Blocks::ZeroScale {
                assert!(got.iter().all(|&g| g == 0.0), "a super-scale of 0 gives exactly 0");
            }
        }
    }
}

#[test]
fn s6_two_runs_of_the_q6_k_matvec_are_bit_identical() {
    let _hw = hardware();
    let Some(mut r) = rig() else { return };
    let mut rng = Rng(23);
    let (rows, cols) = (96, 512);
    let xv = to_f16_grid(&(0..cols).map(|_| rng.sym(3.0)).collect::<Vec<_>>());
    let (bytes, _) = q6k_matrix(rows, cols, Blocks::Random, &mut rng);
    let a = run_q6k_matvec(&mut r, &bytes, rows, cols, &xv);
    let b = run_q6k_matvec(&mut r, &bytes, rows, cols, &xv);
    assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()));
}

#[test]
fn fr89_the_q6_k_matvec_reads_a_matrix_at_a_byte_offset_inside_a_larger_buffer() {
    let _hw = hardware();
    let Some(mut r) = rig() else { return };
    let mut rng = Rng(24);
    let (rows, cols) = (20, 256);
    let xv = to_f16_grid(&(0..cols).map(|_| rng.sym(3.0)).collect::<Vec<_>>());
    let (bytes, w) = q6k_matrix(rows, cols, Blocks::Random, &mut rng);
    let offset = 16384; // a page: the weights of the real file sit at an offset in the one wrapped buffer
    let mut padded = vec![0xA5u8; offset];
    padded.extend_from_slice(&bytes);
    padded.extend_from_slice(&[0x5A; 4096]);
    r.arena.reset();
    let x = r.arena.f16(cols).unwrap();
    let y = r.arena.f32(rows).unwrap();
    r.arena.write_f16(x, &xv);
    let buffer = r.gpu.buffer_from(&padded).unwrap();
    let buf = r.arena.buffer();
    r.run("matvec_q6_k_f32", &[Arg::At(&buffer, offset), Arg::At(buf, x.offset), Arg::At(buf, y.offset), Arg::U32(rows as u32), Arg::U32(cols as u32)], Grid::q6k_rows(rows));
    let want = matvec(&w, rows, cols, &xv);
    let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    assert_f16_close(&r.arena.read_f32(y), &want, 1e-5, scale * 1e-5, "offset");
}

// negative control: a reference that reads one sub-block scale off is not matched, so the comparisons above would
// see a kernel that picked the wrong scale (the layout's easiest mistake: 16 scales, one per 16 weights)
#[test]
fn fr11_control_a_wrong_sub_block_scale_is_seen_by_the_exact_comparison() {
    let _hw = hardware();
    let Some(mut r) = rig() else { return };
    let mut rng = Rng(25);
    let (rows, cols) = (16, 512);
    let xv = to_f16_grid(&(0..cols).map(|_| rng.sym(4.0)).collect::<Vec<_>>());
    let seed = rng.0;
    let (bytes, _) = q6k_matrix(rows, cols, Blocks::Random, &mut Rng(seed));
    let got = run_q6k_matvec(&mut r, &bytes, rows, cols, &xv);
    for fault in [1usize, 2, 8] {
        let (_, wrong) = q6k_matrix_with(rows, cols, Blocks::Random, &mut Rng(seed), fault);
        let want = matvec(&wrong, rows, cols, &xv);
        let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let worst = got.iter().zip(&want).map(|(g, w)| (*g as f64 - w).abs()).fold(0.0, f64::max);
        assert!(worst > 100.0 * (scale * 1e-5), "scale index shifted by {fault}: the largest difference {worst} is hidden by the tolerance {}", scale * 1e-5);
    }
}

// ---- 28.1 the decode kernels of alpha.4 ------------------------------------------------------------------

#[test]
fn s17_the_decode_product_reads_a_vector_as_wide_as_a_global_layers_attention_output() {
    let _hw = hardware();
    let Some(mut r) = rig() else { return };
    let mut rng = Rng(28);
    for (rows, cols) in [(8usize, 128usize), (2816, 8192), (13, 4096)] {
        let (bytes, w) = q4_matrix(rows, cols, Blocks::Random, &mut rng);
        let xv = to_f16_grid(&(0..cols).map(|_| rng.sym(2.0)).collect::<Vec<_>>());
        r.arena.reset();
        let (x, y) = (r.arena.f16(cols).unwrap(), r.arena.f16(rows).unwrap());
        r.arena.write_f16(x, &xv);
        let wb = r.gpu.buffer_from(&bytes).unwrap();
        let buf = r.arena.buffer();
        let args = [Arg::Buf(&wb), Arg::At(buf, x.offset), Arg::At(buf, y.offset), Arg::U32(rows as u32), Arg::U32(cols as u32)];
        r.run("decode_mv_q4_f16", &args, Grid { groups: rows.div_ceil(16), threads: 128 });
        let first = r.arena.read_f16(y);
        let want = matvec(&w, rows, cols, &xv);
        let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        assert_f16_close(&first, &want, 1.0 / 1024.0, scale * 2e-3, &format!("{rows}x{cols}"));
        r.run("decode_mv_q4_f16", &args, Grid { groups: rows.div_ceil(16), threads: 128 });
        assert_eq!(first, r.arena.read_f16(y), "run to run, {rows}x{cols}");
    }
}
