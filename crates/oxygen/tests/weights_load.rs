//! Loading the pinned model: checked, mapped and wrapped for the GPU without a copy (FR-89, FR-91, Spec §3.1).
//! The real-file test is the fast tier's loading smoke; it reads the directory only, so it takes about a second.

use std::path::PathBuf;
use std::time::Instant;

mod hardware;
use hardware::hardware;

use emberly_oxygen::gpu::Gpu;
use emberly_oxygen::meter::memory_footprint;
use emberly_oxygen::model::{LoadError, Weights};

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/gemma-4-26b-a4b-it")
}

const SUM_F32: &str = r#"
#include <metal_stdlib>
using namespace metal;
kernel void sum_f32(device const float* data [[buffer(0)]], device float* out [[buffer(1)]],
                    constant uint& n [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    if (t != 0) { return; }
    float s = 0.0f;
    for (uint i = 0; i < n; i++) { s += data[i]; }
    out[0] = s;
}
"#;

#[test]
fn fr91_the_real_model_loads_as_one_wrapped_buffer_and_costs_no_second_copy() {
    let _hw = hardware();
    let gpu = Gpu::new().unwrap();
    let before = memory_footprint().unwrap();
    let t = Instant::now();
    let w = Weights::load(&dir(), &gpu).expect("the pinned model loads");
    let total = t.elapsed();
    let cost = memory_footprint().unwrap().saturating_sub(before);
    println!(
        "load {total:?} (map+parse {:?}, validate {:?}, wrap {:?}); footprint +{} MiB; {} tensors, buffer {} MiB",
        w.times.map_and_parse, w.times.validate, w.times.wrap, cost >> 20, w.tensor_count(), w.buffer().len() >> 20
    );
    assert_eq!(w.tensor_count(), 658);
    assert_eq!(w.summary.vision, 0);
    assert_eq!(w.mapped_bytes(), 14_439_363_584);
    assert!(w.buffer().len() >= w.mapped_bytes() && w.buffer().len() - w.mapped_bytes() < 16384, "one buffer over the whole file");
    // the weights cost their file size once, and loading reads the directory only: far less than the file
    assert!(cost < 1 << 30, "footprint grew {} MiB", cost >> 20);
    assert!(total.as_secs() < 30, "{total:?}");
    assert!(w.tensor("v.patch_embd.weight").is_none(), "vision tensors have no entry (FR-90)");
}

#[test]
fn spec3_1_a_tensor_read_by_the_gpu_at_its_offset_equals_the_file_bytes() {
    let _hw = hardware();
    let gpu = Gpu::new().unwrap();
    let w = Weights::load(&dir(), &gpu).unwrap();
    let t = w.tensor("output_norm.weight").unwrap();
    assert_eq!(t.info.dims, [2816]);
    let n = 2816usize;
    let file = emberly_oxygen::gguf::MappedFile::open(&dir().join("gemma-4-26B_q4_0-it.gguf")).unwrap();
    let want: Vec<f32> = file.bytes()[t.offset..t.offset + n * 4].chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    assert!(want.iter().any(|&x| x != 0.0) && want.iter().all(|x| x.is_finite()), "real norm weights");
    let kernel = gpu.kernel(&gpu.library(SUM_F32).unwrap(), "sum_f32").unwrap();
    let out = gpu.buffer(4).unwrap();
    let count = gpu.buffer_from(&[n as u32]).unwrap();
    gpu.run_bound(&kernel, &[(w.buffer(), t.offset), (&out, 0), (&count, 0)], 1, 1).unwrap();
    let mut cpu = 0f32;
    for x in &want {
        cpu += x;
    }
    assert_eq!(out.read::<f32>(1)[0], cpu, "the GPU summed the file's bytes at the tensor's offset");
}

#[test]
fn fr12_a_directory_without_the_model_is_an_error_naming_the_file() {
    let gpu = Gpu::new().unwrap();
    let Err(e) = Weights::load(&std::env::temp_dir().join("no-such-model-dir"), &gpu) else { panic!("loaded") };
    assert!(matches!(e, LoadError::Io { .. }) && e.to_string().contains("config.json"), "{e}");
}

#[test]
fn fr89_the_pin_file_lists_the_files_in_the_model_directory_with_their_sizes() {
    let pin = std::fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../model-pin.toml")).expect("model-pin.toml");
    let (mut path, mut files, mut own_dir, mut seen_files) = (String::new(), 0, None::<String>, false);
    for line in pin.lines() {
        if line == "[[files]]" {
            (own_dir, seen_files) = (None, true); // a file may name its own directory under models/ (the unquantized weights)
        }
        if let (true, Some(d)) = (seen_files, line.strip_prefix("directory = ")) {
            own_dir = Some(d.trim_matches('"').to_string());
        }
        if let Some(p) = line.strip_prefix("path = ") {
            path = p.trim_matches('"').to_string();
        }
        if let Some(b) = line.strip_prefix("bytes = ") {
            let want: u64 = b.parse().unwrap();
            let at = match &own_dir {
                Some(d) => dir().parent().expect("models/").join(d).join(&path),
                None => dir().join(&path),
            };
            let got = std::fs::metadata(&at).unwrap_or_else(|e| panic!("{}: {e}", at.display())).len();
            assert_eq!(got, want, "{path}");
            files += 1;
        }
    }
    assert_eq!(files, 12, "the six files of the engine and the oracle, the three of the unquantized weights and the three of the optional drafter");
    assert!(pin.contains("d1c082be9cf3c8a514acf63b8761f4b41935842e") && pin.contains("4d7ae4984b7db7de8f8457170b3f1a419ee76d52"));
}
