//! One layer of each kind on the tiny models, token by token, against the oracle's 32-bit per-layer outputs
//! (plan task 4.7; S-17, FR-101, Spec §5, §17). Each layer is fed the *oracle's* output of the layer before it
//! (the scaled embedding for layer 0) rounded to 16 bits, so an error is the layer's own and not an accumulation;
//! its key/value cache is built from those inputs as the sequence goes. The prompts include one longer than the
//! sliding window, so the window's edge is exercised in the layers that have one.

use std::path::PathBuf;

use emberly_oxygen::gpu::kernels::Kernels;
use emberly_oxygen::gpu::{Arena, Gpu};
use emberly_oxygen::model::{Layer, Scratch, Weights};
use emberly_oxygen::safetensors::SafeTensors;

#[path = "common/quality.rs"]
mod quality;
mod hardware;
use hardware::{gpu, hardware};
use quality::{tensor_error, TensorError};

fn model_dir(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/tiny").join(name)
}

struct Reference {
    st: SafeTensors,
    prompts: usize,
}

impl Reference {
    fn open(name: &str) -> Self {
        let st = SafeTensors::open(&model_dir(name).join("reference.safetensors")).unwrap();
        let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(model_dir(name).join("reference.json")).unwrap()).unwrap();
        Self { st, prompts: meta["prompts"].as_array().unwrap().len() }
    }
    /// [positions, hidden] values of `p{k}.{what}`.
    fn rows(&self, k: usize, what: &str) -> (usize, Vec<f32>) {
        let name = format!("p{k}.{what}");
        let n = self.st.shape(&name).unwrap()[0];
        (n, self.st.tensor(&name).unwrap().data().to_vec())
    }
}

/// Run layer `index` over a prompt, token by token, from the reference inputs; returns the engine's outputs.
fn run_layer(gpu: &Gpu, kernels: &Kernels, weights: &Weights, index: usize, inputs: &[f32], n: usize, configure: impl FnOnce(&mut Layer)) -> Vec<f32> {
    let h = weights.config.hidden as usize;
    let mut arena = Arena::new(gpu, 8 << 20).unwrap();
    let scratch = Scratch::new(&mut arena, &weights.config).unwrap();
    let (input, output) = (arena.f16(h).unwrap(), arena.f16(h).unwrap());
    let mut layer = Layer::new(gpu, kernels, weights, index, n).unwrap();
    configure(&mut layer);
    let mut out = Vec::with_capacity(n * h);
    for p in 0..n {
        arena.write_f16(input, &inputs[p * h..(p + 1) * h]);
        let mut cmds = gpu.commands().unwrap();
        layer.encode(&mut cmds, &arena, &scratch, input, output, p);
        cmds.finish().unwrap();
        out.extend(arena.read_f16(output));
    }
    out
}

/// Errors of every layer over every prompt: worst (largest relative-to-max) per layer.
fn measure(model: &str, layers: &[usize], configure: &dyn Fn(usize, &mut Layer, &Gpu)) -> Vec<(usize, TensorError)> {
    let Some(gpu) = gpu() else { return vec![] };
    let weights = Weights::load(&model_dir(model), &gpu).unwrap();
    let kernels = Kernels::new(&gpu).unwrap();
    let reference = Reference::open(model);
    let mut worst: Vec<(usize, TensorError)> = Vec::new();
    for &i in layers {
        let mut w = TensorError { largest: 0.0, median: 0.0, relative_to_max: 0.0 };
        for k in 0..reference.prompts {
            let (n, inputs) = reference.rows(k, &if i == 0 { "embed".to_string() } else { format!("layer{}", i - 1) });
            let (_, want) = reference.rows(k, &format!("layer{i}"));
            let got = run_layer(&gpu, &kernels, &weights, i, &inputs, n, |l| configure(i, l, &gpu));
            let e = tensor_error(&want, &got);
            w = TensorError { largest: w.largest.max(e.largest), median: w.median.max(e.median), relative_to_max: w.relative_to_max.max(e.relative_to_max) };
        }
        worst.push((i, w));
    }
    worst
}

/// The bound on a layer's error relative to the largest value it produces (16-bit storage and 32-bit sums).
const BOUND: f64 = 0.01;

#[test]
fn s17_every_layer_kind_matches_the_32_bit_reference_on_both_tiny_models() {
    let _hw = hardware();
    for model in ["tiny-q40", "tiny-q6k"] {
        let errors = measure(model, &[0, 1, 2, 3, 4, 5], &|_, _, _| {});
        for (i, e) in &errors {
            println!("{model} layer {i}: largest {:.3e}, median {:.3e}, relative to the largest value {:.3e}", e.largest, e.median, e.relative_to_max);
            assert!(e.relative_to_max < BOUND, "{model} layer {i}: {e:?}");
        }
    }
}

// ---- negative controls (task 4.7): faults the tests above must see ----------------------------------------

#[cfg(feature = "negative-controls")]
mod controls {
    use super::*;
    use emberly_oxygen::model::Fault;

    fn faulty(layer: usize, fault: Fault) -> TensorError {
        let errors = measure("tiny-q40", &[layer], &|_, l, gpu| l.inject(gpu, fault).unwrap());
        errors[0].1
    }

    #[test]
    fn s17_a_wrong_rope_base_on_a_sliding_layer_is_seen() {
        let _hw = hardware();
        // the global layers' base used on a sliding layer
        let e = faulty(1, Fault::RopeBase(1_000_000.0));
        println!("sliding layer, base 1e6 instead of 1e4: {e:?}");
        assert!(e.relative_to_max > BOUND, "{e:?}");
    }

    #[test]
    fn s17_a_wrong_rope_base_on_the_global_layer_is_seen() {
        let _hw = hardware();
        // the sliding layers' base used on the global layer
        let e = faulty(5, Fault::RopeBase(10_000.0));
        println!("global layer, base 1e4 instead of 1e6: {e:?}");
        assert!(e.relative_to_max > BOUND, "{e:?}");
    }

    #[test]
    fn s17_a_skipped_expert_is_seen_in_every_kind_of_layer() {
        let _hw = hardware();
        for layer in [0, 4, 5] {
            let e = faulty(layer, Fault::SkipExpert);
            println!("layer {layer}, last expert skipped: {e:?}");
            assert!(e.relative_to_max > BOUND, "layer {layer}: {e:?}");
        }
    }
}

#[test]
fn fr101_the_embedding_kernels_match_the_oracles_scaled_embedding_for_every_prompt_token_on_both_tiny_models() {
    use emberly_oxygen::gpu::{Arg, Grid};
    let _hw = hardware();
    let Some(gpu) = gpu() else { return };
    for (name, kernel) in [("tiny-q40", "embed_q4_0"), ("tiny-q6k", "embed_q6_k")] {
        let weights = Weights::load(&model_dir(name), &gpu).unwrap();
        let kernels = Kernels::new(&gpu).unwrap();
        let reference = Reference::open(name);
        let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(model_dir(name).join("reference.json")).unwrap()).unwrap();
        let h = weights.config.hidden as usize;
        let table = weights.tensor("token_embd.weight").unwrap().offset;
        let mut arena = Arena::new(&gpu, 1 << 20).unwrap();
        let out = arena.f16(h).unwrap();
        let mut worst = 0.0f64;
        for k in 0..reference.prompts {
            let (n, want) = reference.rows(k, "embed");
            let tokens = meta["prompts"][k]["prompt"].as_array().unwrap();
            assert_eq!(tokens.len(), n);
            let mut got = Vec::new();
            for t in tokens {
                let mut c = gpu.commands().unwrap();
                c.dispatch(kernels.get(kernel), &[Arg::At(weights.buffer(), table), Arg::U32(t.as_u64().unwrap() as u32), Arg::At(arena.buffer(), out.offset), Arg::U32(h as u32), Arg::F32((h as f32).sqrt())], Grid::elements(h));
                c.finish().unwrap();
                got.extend(arena.read_f16(out));
            }
            worst = worst.max(tensor_error(&want, &got).relative_to_max);
        }
        println!("embedding, worst relative-to-max error {worst:.3e}");
        assert!(worst < 1.0 / 1024.0, "{worst}");

    }
}
