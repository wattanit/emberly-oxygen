//! The benchmark's two workloads are 32 and 512 tokens under each model's own tokenizer (Spec §12,
//! FR-68): `benches/prompts.json` keeps SmolLM2's texts as they are and holds a text of each length
//! tagged for Qwen2.5. The benchmark itself refuses to run on a wrong count; this fails first.

mod common;

use common::fixtures::{require_model_dir, workspace_root};
use emberly_oxygen::Tokenizer;
use serde_json::Value;

fn entries() -> Vec<Value> {
    let text = std::fs::read_to_string(workspace_root().join("crates/oxygen/benches/prompts.json")).unwrap();
    serde_json::from_str::<Value>(&text).unwrap()["workloads"].as_array().unwrap().clone()
}

fn counts(model: &str) -> Vec<(String, usize, usize)> {
    let dir = workspace_root().join("models").join(model);
    require_model_dir(&dir).unwrap_or_else(|e| panic!("{e}"));
    let tokenizer = Tokenizer::load(&dir).unwrap();
    let all = entries();
    let mut out = Vec::new();
    for id in ["short", "long"] {
        let own = all.iter().find(|w| w["id"] == id && w["model"] == model);
        let shared = all.iter().find(|w| w["id"] == id && w.get("model").is_none());
        let w = own.or(shared).expect("a text for the workload");
        let n = tokenizer.encode(w["text"].as_str().unwrap()).unwrap().len();
        out.push((id.to_string(), n, w["prompt_tokens"].as_u64().unwrap() as usize));
    }
    out
}

#[test]
fn qwen_workloads_are_32_and_512_tokens() {
    assert_eq!(counts("qwen2.5-0.5b-instruct"), [("short".to_string(), 32, 32), ("long".to_string(), 512, 512)]);
}

#[test]
fn smollm2_workloads_are_unchanged_at_32_and_512_tokens() {
    assert_eq!(counts("smollm2-135m"), [("short".to_string(), 32, 32), ("long".to_string(), 512, 512)]);
}

// SmolLM2's texts are not edited (a changed text starts a new series): the shared entries still hold
// the 0.5.0 texts' first words and lengths.
#[test]
fn the_shared_texts_are_the_ones_of_the_series() {
    let all = entries();
    let shared = |id: &str| all.iter().find(|w| w["id"] == id && w.get("model").is_none()).unwrap()["text"].as_str().unwrap().len();
    assert_eq!((shared("short"), shared("long")), (158, 2376));
}
