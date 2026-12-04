//! S-9 on Qwen2.5 can fail (FR-65, Spec §17): the sampling distribution check that passes on the
//! real model fails when the order of the controls is swapped or the penalty's sign is inverted.

mod common;

use common::fixtures::{discover, require_model_dir, workspace_root};
use common::harness::{check_sampling, run_engine, SamplingResult};
use emberly_oxygen::{Fault, Model};

const PROMPT: &str = "thai-medium";

fn sampling_run(fault: Option<Fault>) -> Vec<SamplingResult> {
    let root = workspace_root();
    let fixtures = discover(&root.join("fixtures"))
        .unwrap_or_else(|e| panic!("{e}"))
        .into_iter()
        .find(|f| f.manifest.model_id.starts_with("qwen2.5"))
        .expect("no Qwen fixtures");
    let dir = root.join("models").join(&fixtures.manifest.model_id);
    require_model_dir(&dir).unwrap_or_else(|e| panic!("{e}"));
    let model = Model::load(&dir).unwrap_or_else(|e| panic!("{e}"));
    let prompt = fixtures.manifest.prompts.iter().find(|p| p.id == PROMPT).expect("prompt missing");
    let stored = fixtures.load_sampling(prompt).unwrap_or_else(|e| panic!("{e}"));
    let engine = run_engine(&model, &prompt.token_ids).unwrap_or_else(|e| panic!("{e}"));
    let distribution = move |l: &[f32], c: &[u32], s: &emberly_oxygen::Sampling| match fault {
        Some(fault) => emberly_oxygen::distribution_with_fault(l, c, s, fault),
        None => emberly_oxygen::distribution(l, c, s),
    };
    check_sampling(&fixtures, prompt, &stored, &engine, &distribution).unwrap_or_else(|e| panic!("{e}"))
}

fn failing(results: &[SamplingResult]) -> Vec<&str> {
    results.iter().filter(|r| r.verdict.is_failure()).map(|r| r.setting.as_str()).collect()
}

#[test]
fn s9_every_setting_passes_on_qwen() {
    let results = sampling_run(None);
    assert!(results.len() >= 5);
    assert!(failing(&results).is_empty(), "{:?}", failing(&results));
}

#[test]
fn s9_a_swapped_order_fails_on_qwen() {
    let results = sampling_run(Some(Fault::SwappedSamplingOrder));
    assert_eq!(failing(&results), ["combined"]);
}

#[test]
fn s9_an_inverted_penalty_fails_on_qwen() {
    let results = sampling_run(Some(Fault::PenaltyWrongSign));
    let f = failing(&results);
    assert!(f.contains(&"penalty-1.3") && f.contains(&"combined"), "{f:?}");
}
