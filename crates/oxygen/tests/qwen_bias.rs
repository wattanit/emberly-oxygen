//! Negative control for the Q/K/V bias (FR-61, FR-65, Spec §17): on Qwen2.5 the dropped-bias
//! fault must fail the logits (S-1) and the top-token (S-3) checks in every prompt category, and
//! the same prompts pass with no fault, so a fault that did nothing would itself be caught.

mod common;

use common::compare::Verdict;
use common::fixtures::{discover, require_model_dir, workspace_root};
use common::harness::{check_prompt, Check, CheckResult};
use emberly_oxygen::{Fault, Model, Tokenizer};

/// One prompt per category, the shortest of each, so the control takes seconds.
const PROMPTS: [(&str, &str); 5] = [
    ("english", "english-short"),
    ("thai", "thai-short"),
    ("code", "code-rust"),
    ("utf8-split", "utf8-split-emoji"),
    ("long", "long-prose"),
];

fn run(prompt_id: &str, fault: Option<Fault>) -> Vec<CheckResult> {
    let root = workspace_root();
    let fixtures = discover(&root.join("fixtures"))
        .unwrap_or_else(|e| panic!("{e}"))
        .into_iter()
        .find(|f| f.manifest.model_id.starts_with("qwen2.5"))
        .expect("no Qwen fixtures");
    let dir = root.join("models").join(&fixtures.manifest.model_id);
    require_model_dir(&dir).unwrap_or_else(|e| panic!("{e}"));
    let mut model = Model::load(&dir).unwrap_or_else(|e| panic!("{e}"));
    if let Some(fault) = fault {
        model.inject_fault(fault);
    }
    let tokenizer = Tokenizer::load(&dir).unwrap_or_else(|e| panic!("{e}"));
    let prompt = fixtures.manifest.prompts.iter().find(|p| p.id == prompt_id).expect("prompt missing");
    let reference = fixtures.load_reference(prompt).unwrap_or_else(|e| panic!("{e}"));
    let f32_reference = fixtures.load_tensors(prompt).unwrap_or_else(|e| panic!("{e}"));
    check_prompt(&fixtures, prompt, &reference, &f32_reference, &tokenizer, &model)
}

fn verdict(results: &[CheckResult], check: Check) -> &Verdict {
    &results.iter().find(|r| r.check == check).expect("check missing").verdict
}

#[test]
fn without_a_fault_every_category_passes_on_qwen() {
    for (category, id) in PROMPTS {
        let results = run(id, None);
        for check in [Check::Logits, Check::Top1, Check::Intermediates] {
            assert_eq!(*verdict(&results, check), Verdict::Pass, "{category}/{id}: {} should pass", check.name());
        }
    }
}

#[test]
fn a_dropped_bias_fails_the_logits_and_the_top_token_in_every_category() {
    for (category, id) in PROMPTS {
        let results = run(id, Some(Fault::DroppedBias));
        for check in [Check::Logits, Check::Top1] {
            assert!(
                matches!(verdict(&results, check), Verdict::Fail { .. }),
                "{category}/{id}: {} should fail with the bias dropped, got {:?}",
                check.name(),
                verdict(&results, check)
            );
        }
        // The first wrong tensor is in layer 0, where the bias is first added.
        match verdict(&results, Check::Intermediates) {
            Verdict::Fail { message, .. } => {
                assert!(message.starts_with("layer 0"), "{category}/{id}: {message}")
            }
            other => panic!("{category}/{id}: intermediates should fail, got {other:?}"),
        }
    }
}
