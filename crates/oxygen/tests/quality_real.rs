//! The quality harness on the real model: the slow tier (Spec §17; plan task 11.4, 11.1). `#[ignore]`d: it needs the
//! Q6_K kernel and the real model running (Phase 7, plan §7 item 11), the oracle's finished references under
//! `references/` (same-weights/ and unquantized/, each with reference.json and reference.safetensors, and a
//! manifest.json recorded when they were finished) and about 20 to 45 minutes. It runs once, in Phase 13, with
//! `scripts/slow-tests.sh` or `cargo test --release --test quality_real -- --ignored --nocapture`. It prints the report
//! and asserts only that the report is complete and its references are intact: the thresholds are the owner's.

use std::path::{Path, PathBuf};

use emberly_oxygen::quality::{self, Hooks, Inputs, Manifest, Options, ReferenceSet};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
#[ignore = "slow tier, pending Phase 7 and the oracle's finished references (plan §7 item 11 and the owner's go): run once in Phase 13"]
fn s17_to_s19_and_s11_the_real_model_against_both_real_references() {
    let references = std::env::var_os("OXYGEN_REFERENCES").map_or_else(|| root().join("references"), PathBuf::from);
    let model = root().join("models/gemma-4-26b-a4b-it");
    let same = ReferenceSet::open(&references.join("same-weights")).unwrap_or_else(|e| panic!("{e}; the oracle writes the references (plan task 3.8, on the owner's go)"));
    let unquantized = ReferenceSet::open(&references.join("unquantized")).ok();
    let manifest = Manifest::read(&references.join("manifest.json")).ok();
    let longest = same.entries().iter().map(|e| e.prompt.len() + e.continuation.len()).max().unwrap();
    let chat = root().join("crates/oxygen/tests/data/chat/gemma-4-26b-a4b-it.json");
    let inputs = Inputs { model_dir: &model, same: &same, unquantized: unquantized.as_ref(), manifest: manifest.as_ref(), conversations: Some((chat.as_path(), Some(Path::new(&model)))) };
    let report = quality::evaluate(&inputs, &Options { context: longest, margin: 511 }, &Hooks::default()).unwrap();
    let text = report.render();
    println!("{text}");
    assert!(report.problems.is_empty(), "the stored references have problems: {:?}", report.problems);
    for category in ["english", "thai", "code", "utf8-split"] {
        assert!(report.categories.iter().any(|c| c.category == category), "category {category} is missing (FR-3)");
    }
    assert!(text.contains("No threshold is set"));
}
