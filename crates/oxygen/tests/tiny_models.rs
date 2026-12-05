//! The tiny Gemma-4-shaped test models (plan 1.0.0-alpha.1, task 3.2): both load through the same checks as the
//! real model, and the 32-bit references written beside them are readable by the engine's own safetensors reader.
//! The models and references are made by `oracle/tiny_models.py` (`scripts/make-tiny-models.sh`).

use std::path::PathBuf;

mod hardware;
use hardware::hardware;

use emberly_oxygen::gguf::{GgmlType, Gguf};
use emberly_oxygen::gpu::Gpu;
use emberly_oxygen::model::{validate_tensors, TextConfig, Weights};
use emberly_oxygen::safetensors::SafeTensors;

fn dir(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/tiny").join(name)
}

#[test]
fn fr12_both_tiny_models_pass_the_loaders_checks_with_the_real_models_layout() {
    let _hw = hardware();
    let gpu = Gpu::new().unwrap();
    for name in ["tiny-q6k", "tiny-q40"] {
        let w = Weights::load(&dir(name), &gpu).unwrap_or_else(|e| panic!("{name}: {e}"));
        // 5 sliding layers of 22 tensors, one global layer of 21 (no attn_v), and three tensors outside the layers
        assert_eq!(w.tensor_count(), 5 * 22 + 21 + 3, "{name}");
        assert_eq!(w.summary.vision, 0);
        assert_eq!(w.config.layers(), 6);
    }
}

#[test]
fn spec6_the_two_models_differ_in_the_embedding_type_only() {
    let kinds = |name: &str| {
        let bytes = std::fs::read(dir(name).join("model.gguf")).unwrap();
        let g = Gguf::parse(&bytes).unwrap();
        g.tensors().iter().map(|t| (t.name.clone(), t.kind)).collect::<std::collections::BTreeMap<_, _>>()
    };
    let (mut a, mut b) = (kinds("tiny-q6k"), kinds("tiny-q40"));
    assert_eq!(a.remove("token_embd.weight"), Some(GgmlType::Q6K));
    assert_eq!(b.remove("token_embd.weight"), Some(GgmlType::Q4_0));
    assert_eq!(a, b);
    assert!(a.values().any(|&k| k == GgmlType::Q4_0) && a.values().any(|&k| k == GgmlType::F32));
}

#[test]
fn fr12_the_embedding_may_be_q6k_or_q4_0_and_nothing_else() {
    let bytes = std::fs::read(dir("tiny-q6k").join("model.gguf")).unwrap();
    let tensors = Gguf::parse(&bytes).unwrap().tensors().to_vec();
    let text = std::fs::read_to_string(dir("tiny-q6k").join("config.json")).unwrap();
    let config = TextConfig::from_json(&text).unwrap();
    validate_tensors(&config, &tensors).unwrap();
    let mut t = tensors.clone();
    t.iter_mut().find(|x| x.name == "token_embd.weight").unwrap().kind = GgmlType::Q4_0;
    validate_tensors(&config, &t).expect("Q4_0 is a type the loader already takes");
    t.iter_mut().find(|x| x.name == "token_embd.weight").unwrap().kind = GgmlType::F16;
    let e = validate_tensors(&config, &t).unwrap_err().to_string();
    assert!(e.contains("token_embd.weight") && e.contains("F16"), "{e}");
}

#[test]
fn spec10_the_32_bit_references_are_readable_and_shaped_as_the_prompts_say() {
    for name in ["tiny-q6k", "tiny-q40"] {
        let st = SafeTensors::open(&dir(name).join("reference.safetensors")).unwrap();
        let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir(name).join("reference.json")).unwrap()).unwrap();
        let prompts = meta["prompts"].as_array().unwrap();
        assert_eq!(prompts.len(), 6);
        for (k, p) in prompts.iter().enumerate() {
            let n = p["prompt"].as_array().unwrap().len();
            assert_eq!(p["continuation"].as_array().unwrap().len(), 64);
            assert_eq!(st.shape(&format!("p{k}.logits")).unwrap(), [n, 512]);
            for l in 0..6 {
                assert_eq!(st.shape(&format!("p{k}.layer{l}")).unwrap(), [n, 256]);
            }
        }
        let logits = st.tensor("p2.logits").unwrap();
        assert!(logits.data().iter().all(|x| x.is_finite() && x.abs() <= 30.0), "soft-capped logits are within ±30");
    }
}
