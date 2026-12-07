//! The profile mode (plan task 20.1; FR-99, S-6, S-8, Spec §14): every dispatch of a decode step is timed on the
//! GPU under its kernel's name, bytes read are counted from the kernel's arguments, the logits of a profiled step are
//! bit-identical to an unprofiled step (profiling changes timing only), and a normal step records where its
//! wall time went. On the tiny model; the real model's profile is `emberly-oxygen profile`.

use std::path::PathBuf;

use emberly_oxygen::gpu::kernels::{bytes_read, Kernels};
use emberly_oxygen::gpu::{Arg, Gpu};
use emberly_oxygen::model::{Decoder, DecoderOptions, LayerKind, Weights};
use emberly_oxygen::profile::{summarize, KernelTime};

mod hardware;
use hardware::{gpu, hardware};

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/tiny/tiny-q40")
}

struct Fixture {
    gpu: Gpu,
    kernels: Kernels,
    weights: Weights,
}

fn fixture() -> Option<Fixture> {
    let gpu = gpu()?;
    let weights = Weights::load(&dir(), &gpu).unwrap();
    let kernels = Kernels::new(&gpu).unwrap();
    Some(Fixture { gpu, kernels, weights })
}

impl Fixture {
    fn decoder(&self) -> Decoder<'_> {
        Decoder::new(&self.gpu, &self.kernels, &self.weights, DecoderOptions { context: 64, margin: 8, budget: None }).unwrap()
    }
}

/// The dispatches of one decode step (alpha.4 Phase 28, plan task 28.1): the embedding, 11 per layer (the attention
/// input with its norm and the three products; the heads' norms, RoPE and cache write; attention in two; the output
/// product; the post-attention norm and the three norms after it; the dense gate and up with the router's logits; the
/// dense down product with the router's choice; the experts' gate and up; their down; the layer's end), then the final
/// norm, the output projection and the soft-cap: 334 on the 30-layer model. A fusion that is lost shows here.
fn expected_dispatches(w: &Weights) -> usize {
    4 + 11 * w.config.layer_kinds.len()
}

#[test]
fn fr99_a_profiled_step_times_every_dispatch_under_its_kernels_name() {
    let _hw = hardware();
    let Some(f) = fixture() else { return };
    let mut d = f.decoder();
    f.gpu.set_profile(true);
    d.step(5).unwrap();
    f.gpu.set_profile(false);
    let entries = f.gpu.take_profile();
    assert_eq!(entries.len(), expected_dispatches(&f.weights), "one entry per dispatch");
    let layers = f.weights.config.layer_kinds.len();
    let count = |name: &str| entries.iter().filter(|e| e.name == name).count();
    let attention = ["attention_decode_simd_64_f16", "attention_decode_simd_128_f16", "attention_decode_simd_256_f16", "attention_decode_simd_512_f16"];
    assert_eq!(attention.iter().map(|n| count(n)).sum::<usize>(), layers);
    assert_eq!(count("attention_decode_merge_f16"), layers);
    for fused in ["decode_qkv_f16", "decode_qk_rope_f16", "decode_mv_q4_f16", "decode_post_attention_f16", "decode_dense_gate_up_router_f16", "decode_dense_down_select_f16", "experts_gate_up_f16", "experts_down_f16", "decode_layer_end_f16"] {
        assert_eq!(count(fused), layers, "{fused}");
    }
    assert_eq!(count("softcap_f32"), 1);
    assert!(entries.iter().all(|e| e.seconds.is_finite() && e.seconds >= 0.0), "every time is a finite number of seconds");
    assert!(entries.iter().map(|e| e.seconds).sum::<f64>() > 0.0, "the step took some GPU time");
    assert!(f.gpu.take_profile().is_empty(), "taking the profile empties it");
}

#[test]
fn s8_a_profiled_step_gives_the_logits_of_an_unprofiled_step_bit_for_bit() {
    let _hw = hardware();
    let Some(f) = fixture() else { return };
    let tokens = [3u32, 9, 1, 7, 7, 2, 11, 5];
    let plain: Vec<Vec<u32>> = {
        let mut d = f.decoder();
        tokens.iter().map(|&t| d.step(t).unwrap().iter().map(|v| v.to_bits()).collect()).collect()
    };
    f.gpu.set_profile(true);
    let profiled: Vec<Vec<u32>> = {
        let mut d = f.decoder();
        tokens.iter().map(|&t| d.step(t).unwrap().iter().map(|v| v.to_bits()).collect()).collect()
    };
    f.gpu.set_profile(false);
    f.gpu.take_profile();
    assert_eq!(plain, profiled, "profiling changes timing only");
}

#[test]
fn fr99_bytes_read_follow_the_shapes_in_the_kernels_arguments() {
    let _hw = hardware();
    let Some(f) = fixture() else { return };
    let b = f.gpu.buffer(16).unwrap();
    // a Q4_0 matrix of 8 rows and 64 columns: 2 blocks of 18 bytes per row
    let q4 = [Arg::Buf(&b), Arg::Buf(&b), Arg::Buf(&b), Arg::U32(8), Arg::U32(64)];
    assert_eq!(bytes_read("matvec_q4_0_f16", &q4), 8 * 2 * 18);
    assert_eq!(bytes_read("matvec_q4_0_f32", &q4), 8 * 2 * 18);
    // a Q6_K matrix of 8 rows and 512 columns: 2 blocks of 210 bytes per row
    let q6 = [Arg::Buf(&b), Arg::Buf(&b), Arg::Buf(&b), Arg::U32(8), Arg::U32(512)];
    assert_eq!(bytes_read("matvec_q6_k_f32", &q6), 8 * 2 * 210);
    // 8 experts' gate and up (2 * moe rows each) over hidden 64: 8 * 2 * 4 rows * 2 blocks * 18
    let gu = [Arg::Buf(&b), Arg::Buf(&b), Arg::Buf(&b), Arg::Buf(&b), Arg::U32(64), Arg::U32(4), Arg::U32(8)];
    assert_eq!(bytes_read("experts_gate_up_f16", &gu), 8 * 2 * 4 * 2 * 18);
    // 8 experts' down: hidden 64 rows over moe 32 (one block): 8 * 64 * 18
    let dn = [Arg::Buf(&b), Arg::Buf(&b), Arg::Buf(&b), Arg::Buf(&b), Arg::Buf(&b), Arg::U32(64), Arg::U32(32), Arg::U32(8)];
    assert_eq!(bytes_read("experts_down_f16", &dn), 8 * 64 * 18);
    // decode attention at position 99 on a sliding layer of window 16, 2 kv heads of 8: 16 keys and 16 values
    let at = [Arg::Buf(&b), Arg::Buf(&b), Arg::Buf(&b), Arg::Buf(&b), Arg::U32(4), Arg::U32(2), Arg::U32(8), Arg::U32(99), Arg::U32(16), Arg::U32(24), Arg::U32(4)];
    assert_eq!(bytes_read("attention_decode_partial_f16", &at), 16 * 2 * 8 * 2 * 2);
    // a kernel whose reads are not counted says 0, not a guess
    assert_eq!(bytes_read("add_f16", &[Arg::Buf(&b)]), 0);
}

#[test]
fn fr99_a_normal_step_records_where_its_wall_time_went() {
    let _hw = hardware();
    let Some(f) = fixture() else { return };
    let mut d = f.decoder();
    d.step(5).unwrap();
    let t = f.gpu.last_timing().expect("a finished command buffer leaves its timing");
    assert_eq!(t.dispatches, expected_dispatches(&f.weights));
    assert!(t.gpu_seconds > 0.0 && t.encode_seconds >= 0.0);
    assert!(t.wall_seconds >= t.gpu_seconds, "the wall time covers the GPU's: {t:?}");
}

#[test]
fn fr99_the_summary_groups_by_kernel_sorts_by_time_and_gives_bandwidth() {
    let entries = vec![
        KernelTime { name: "a".into(), seconds: 0.002, bytes: 4_000_000 },
        KernelTime { name: "b".into(), seconds: 0.010, bytes: 0 },
        KernelTime { name: "a".into(), seconds: 0.002, bytes: 4_000_000 },
    ];
    let rows = summarize(&entries);
    assert_eq!(rows.iter().map(|r| r.name.as_str()).collect::<Vec<_>>(), ["b", "a"], "longest first");
    assert_eq!((rows[1].calls, rows[1].bytes), (2, 8_000_000));
    assert!((rows[1].seconds - 0.004).abs() < 1e-12);
    assert!((rows[1].gb_per_s().unwrap() - 2.0).abs() < 1e-9, "8 MB in 4 ms is 2 GB/s");
    assert_eq!(rows[0].gb_per_s(), None, "no bytes counted, no bandwidth claimed");
}
