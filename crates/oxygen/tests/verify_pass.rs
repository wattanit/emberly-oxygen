//! The verify pass (FR-72, S-13, Spec §7, §11): `verify` of the last `m` tokens of a prompt, after
//! the rest has gone through `prefill`, gives every row's logits equal bit for bit to `step` one
//! token at a time, and leaves a cache that the next step cannot tell from the one-token path's.
//! The bound is exactly 0, in both weight formats, at 1 thread and at the default, for the row
//! counts of a round (`k` of 1, 4 and 8), on every prompt of every model that has fixtures.

mod common;

use common::fixtures::{discover, require_model_dir, workspace_root};
use emberly_oxygen::{Logits, Model, WeightFormat};

/// Rows per window: `k` + 1 for `k` of 1, 4 and 8.
const ROWS: [usize; 3] = [2, 5, 9];

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// The first prompt position at which a window of `m` rows starts, and the verify and step results
/// for it, compared. Returns the first difference found, if any.
fn difference(model: &Model, ids: &[u32], m: usize) -> Option<String> {
    let p = ids.len() - m;
    let vocab = model.config().vocab_size;
    let mut verified = model.session(false);
    verified.prefill(&ids[..p], Logits::Last).unwrap();
    let got = verified.verify(&ids[p..]).unwrap();
    let mut stepped = model.session(false);
    stepped.prefill(&ids[..p], Logits::Last).unwrap();
    for (row, &token) in ids[p..].iter().enumerate() {
        let expected = stepped.step(token).unwrap();
        if bits(&got[row * vocab..(row + 1) * vocab]) != bits(&expected) {
            return Some(format!("row {row} of {m} after {p} positions"));
        }
    }
    // The cache the pass left: the next step reads every position of every layer.
    let next = (ids[0] + 1) % vocab as u32;
    if bits(&verified.step(next).unwrap()) != bits(&stepped.step(next).unwrap()) {
        return Some(format!("the step after a window of {m}: the cache differs"));
    }
    None
}

fn model_dirs() -> Vec<(String, std::path::PathBuf, Vec<(String, Vec<u32>)>)> {
    let root = workspace_root();
    discover(&root.join("fixtures"))
        .unwrap_or_else(|e| panic!("{e}"))
        .into_iter()
        .map(|f| {
            let dir = root.join("models").join(&f.manifest.model_id);
            require_model_dir(&dir).unwrap_or_else(|e| panic!("{e}"));
            let prompts = f.manifest.prompts.iter().map(|p| (p.id.clone(), p.token_ids.clone())).collect();
            (f.manifest.model_id.clone(), dir, prompts)
        })
        .collect()
}

/// Prompt positions kept before the window: enough for a real context with every category's text,
/// short enough that the whole group runs in minutes. The longest prompt of the 135M also runs whole,
/// where the cache is long enough for the threaded attention (FR-43).
const PREFIX: usize = 40;

// FR-72, FR-43, FR-57, S-13 in the fast tier (owner's directive 2026-12-04): the small model, the 135M,
// four prompts (the first three and the longest, which also runs whole), every window,
// both formats, at 1 thread and at the default.
#[test]
fn s13_verify_equals_steps_bit_for_bit_on_four_prompts_of_the_small_model() {
    sweep(|id| id == "smollm2-135m", true);
}

// FR-72, FR-43, FR-57, S-13: every prompt of every model, every window, both formats; the 135M at 1
// thread and at the default (and its longest prompt whole), the others at the default. The slow tier.
#[test]
#[ignore = "slow: real pair"]
fn s13_verify_equals_steps_bit_for_bit_on_every_prompt_of_every_model() {
    sweep(|_| true, false);
}

fn sweep(wanted: impl Fn(&str) -> bool, few: bool) {
    let mut failures = Vec::new();
    for (model_id, dir, prompts) in model_dirs() {
        if !wanted(&model_id) {
            continue;
        }
        let small = model_id == "smollm2-135m";
        let counts: Vec<Option<usize>> = if small { vec![Some(1), None] } else { vec![None] };
        let longest = prompts.iter().map(|(_, ids)| ids.len()).max().unwrap();
        for format in [WeightFormat::F32, WeightFormat::Int8] {
            for &threads in &counts {
                let model = match threads {
                    Some(n) => Model::load_with_format(&dir, n, format),
                    None => Model::load_with_default_threads(&dir, format),
                }
                .unwrap_or_else(|e| panic!("{e}"));
                for (id, ids) in &prompts {
                    // The fast tier: the first three prompts and the longest.
                    if few && prompts.iter().position(|(i, _)| i == id).unwrap() >= 3 && ids.len() != longest {
                        continue;
                    }
                    let whole = small && ids.len() == longest && threads.is_none();
                    let ids = if whole { &ids[..] } else { &ids[..ids.len().min(PREFIX + 9)] };
                    for m in ROWS {
                        if ids.len() <= m {
                            continue;
                        }
                        if let Some(what) = difference(&model, ids, m) {
                            failures.push(format!("{model_id} {format:?} threads={threads:?} {id}: {what}"));
                        }
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{} windows differ (S-13):\n{}", failures.len(), failures.join("\n"));
}

// S-13's negative controls (Spec §17): the gate must be seen to fail. A verify pass with its rotary
// positions off by one, and the batched pass's unmasked attention applied through `verify`, both
// differ from the one-token steps on the real 135M.
#[cfg(feature = "negative-controls")]
#[test]
fn s13_fails_on_a_verify_pass_that_is_wrong() {
    use emberly_oxygen::Fault;
    let (_, dir, prompts) = model_dirs().into_iter().next().expect("no fixtures");
    let (_, ids) = prompts.iter().find(|(id, _)| id == "english-medium").expect("english-medium");
    let clean = Model::load_with_threads(&dir, 1).unwrap();
    for m in ROWS {
        assert_eq!(difference(&clean, ids, m), None, "the clean model must pass before a fault can be shown to fail");
    }
    for fault in [Fault::VerifyPositionOffset, Fault::UnmaskedAttention] {
        let mut model = Model::load_with_threads(&dir, 1).unwrap();
        model.inject_fault(fault);
        for m in ROWS {
            let p = ids.len() - m;
            let vocab = model.config().vocab_size;
            let mut verified = model.session(false);
            verified.prefill(&ids[..p], Logits::Last).unwrap();
            let got = verified.verify(&ids[p..]).unwrap();
            let mut stepped = clean.session(false);
            stepped.prefill(&ids[..p], Logits::Last).unwrap();
            let mut differs = false;
            for (row, &token) in ids[p..].iter().enumerate() {
                differs |= bits(&got[row * vocab..(row + 1) * vocab]) != bits(&stepped.step(token).unwrap());
            }
            assert!(differs, "{fault:?} with {m} rows passed S-13");
        }
    }
}
