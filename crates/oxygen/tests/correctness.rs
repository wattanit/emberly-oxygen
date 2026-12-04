//! The correctness harness (Spec §11): compares the engine against every
//! stored expected output. Verifies FR-5 (full comparison), FR-13 to FR-15
//! (tokenizer: encoding, decoding and streaming), S-1 to S-4 and S-5 (a release
//! passes only if every prompt category passes).
//!
//! A failing run shows the table in its failure message; a passing run prints
//! it only with `cargo test -- --nocapture`.
//!
//! Each prompt's checks run in a thread of their own. This is test code only:
//! the engine stays single-threaded, each thread has its own session, and
//! results are collected in prompt order, so the table is the same as a
//! sequential run's (checked below).

mod common;

use std::thread;

use common::compare::greedy_check;
use common::fixtures::{discover, discover_chat, require_model_dir, workspace_root, Fixtures, Prompt};
use common::harness::{
    check_chat_template, check_prompt, check_prompt_with_run, check_sampling, report_chat, run_engine, Check, CheckResult,
    ChatReported, ChatResult, SamplingResult,
};
use common::report::{render, render_chat, render_with_sampling};
use emberly_oxygen::{distribution, generate, render as render_template, Message, Model, Tokenizer};

#[test]
fn correctness_harness() {
    let (results, sampling) = check_all(|_| true, true);

    let report = render_with_sampling(&results, &sampling);
    assert!(
        report.failed.is_empty(),
        "{} of {} categories failed (S-5)\n\n{}",
        report.failed.len(),
        distinct_categories(&results),
        report.text
    );
    println!("{}", report.text);
}

/// S-11, FR-39: the chat template and its token ids equal the reference's for every
/// stored conversation, and the instruct model's logit difference and greedy reply
/// agreement are printed beside it, reported only (they judge nothing).
#[test]
fn chat_harness() {
    let (results, reported) = check_chat();
    let report = render_chat(&results, &reported);
    assert!(
        report.failed.is_empty(),
        "{} conversations failed S-11\n\n{}",
        report.failed.len(),
        report.text
    );
    assert!(!results.is_empty() && results.len() == reported.len(), "every conversation is checked and reported");
    println!("{}", report.text);
}

/// FR-5, S-5: running the prompts in parallel changes nothing in the table,
/// errors included. Checked on the three shortest prompts to keep it quick.
#[test]
fn parallel_table_equals_sequential_table() {
    let short = |p: &Prompt| ["english-short", "utf8-split-emoji", "english-medium"].contains(&p.id.as_str());
    let (sequential, sequential_sampling) = check_all(short, false);
    let models = discover(&workspace_root().join("fixtures")).unwrap_or_else(|e| panic!("{e}")).len();
    assert_eq!(sequential.len(), models * 3 * Check::ALL.len(), "three prompts per model, every check");
    let (parallel, parallel_sampling) = check_all(short, true);
    assert_eq!(
        render_with_sampling(&parallel, &parallel_sampling).text,
        render_with_sampling(&sequential, &sequential_sampling).text
    );
}

/// FR-6, S-4: a continuation shifted by one token fails at its first token,
/// and the table's failure line names the position and both tokens.
#[test]
fn a_shifted_continuation_names_the_first_diverging_position() {
    let root = workspace_root();
    let all = discover(&root.join("fixtures")).unwrap_or_else(|e| panic!("{e}"));
    let fixtures = &all[0];
    let prompt = fixtures.manifest.prompts.iter().find(|p| p.id == "english-short").unwrap();
    let (model, tokenizer) = load(&root, fixtures);

    let n = prompt.f64_continuation_ids.len();
    let ids = generate(&model, &tokenizer, &prompt.text, n + 1, &mut |_| {}).unwrap().ids;
    let gaps = &prompt.f64_continuation_top2_gaps;
    assert!(!greedy_check(&ids[..n], &prompt.f64_continuation_ids, gaps).is_failure(), "unshifted passes");

    let verdict = greedy_check(&ids[1..], &prompt.f64_continuation_ids, gaps);
    let result = CheckResult {
        model_id: fixtures.manifest.model_id.clone(),
        prompt: prompt.id.clone(),
        category: prompt.category.clone(),
        check: Check::Greedy,
        verdict,
        max_error: None,
        f32_error: None,
    };
    // The first index where the shifted sequence differs: not always 0, since a
    // continuation can repeat a token (english-short's starts with two newlines).
    let at = (0..n).find(|&i| ids[i + 1] != ids[i]).unwrap();
    let line = format!(
        "english-short / greedy: first diverges at position {at}: token {} at continuation index {at}, reference {}",
        ids[at + 1], ids[at]
    );
    let text = render(&[result]).text;
    assert!(text.contains(&line), "expected {line:?} in:\n{text}");
}

/// FR-5: the distance to the f32 reference is reported and judges nothing. The
/// f32 logits of a real prompt are moved by 0.5, 500 times S-1's limit: the
/// prompt must still pass against the f64 reference, and the report must show
/// the large f32 distance.
#[test]
fn fr5_the_f32_distance_is_reported_and_never_fails_a_prompt() {
    let root = workspace_root();
    let all = discover(&root.join("fixtures")).unwrap_or_else(|e| panic!("{e}"));
    let fixtures = &all[0];
    let prompt = fixtures.manifest.prompts.iter().find(|p| p.id == "english-short").unwrap();
    let (model, tokenizer) = load(&root, fixtures);
    let reference = fixtures.load_reference(prompt).unwrap();
    let mut f32_reference = fixtures.load_tensors(prompt).unwrap();
    f32_reference.logits.data.iter_mut().for_each(|v| *v += 0.5);

    let results = check_prompt(fixtures, prompt, &reference, &f32_reference, &tokenizer, &model);
    let logits = results.iter().find(|r| r.check == Check::Logits).unwrap();
    assert!(!logits.verdict.is_failure(), "judged against f64: {:?}", logits.verdict);
    assert!(logits.max_error.unwrap() < common::compare::LOGIT_TOLERANCE);
    let reported = logits.f32_error.unwrap();
    assert!(reported > 0.49 && reported < 0.51, "reported f32 distance {reported:e}");
    assert!(results.iter().all(|r| !r.verdict.is_failure()), "no check fails because of the f32 distance");

    let report = render(&results);
    assert!(report.failed.is_empty());
    assert!(report.text.contains("against the f32 reference (reported, never judged)"), "{}", report.text);
}

/// Runs every check, and S-9's sampling check, on the prompts `keep` selects, one
/// thread per prompt when `parallel`, and returns the results in manifest order
/// either way.
fn check_all(keep: impl Fn(&Prompt) -> bool, parallel: bool) -> (Vec<CheckResult>, Vec<SamplingResult>) {
    let root = workspace_root();
    let all = discover(&root.join("fixtures")).unwrap_or_else(|e| panic!("{e}"));

    let mut results: Vec<CheckResult> = Vec::new();
    let mut sampling: Vec<SamplingResult> = Vec::new();
    for fixtures in &all {
        let (model, tokenizer) = load(&root, fixtures);
        let prompts: Vec<&Prompt> = fixtures.manifest.prompts.iter().filter(|p| keep(p)).collect();
        let check = |prompt: &Prompt| {
            let reference = fixtures.load_reference(prompt).unwrap_or_else(|e| panic!("{e}"));
            let f32_reference = fixtures.load_tensors(prompt).unwrap_or_else(|e| panic!("{e}"));
            let stored = fixtures.load_sampling(prompt).unwrap_or_else(|e| panic!("{e}"));
            // One engine run serves every check, S-9's included.
            let run = run_engine(&model, &prompt.token_ids);
            let checks = check_prompt_with_run(fixtures, prompt, &reference, &f32_reference, &tokenizer, &model, &run);
            let sampled = match &run {
                Ok(run) => check_sampling(fixtures, prompt, &stored, run, &distribution).unwrap_or_else(|e| panic!("{e}")),
                // The failed run already fails every numeric check of this prompt.
                Err(_) => Vec::new(),
            };
            (checks, sampled)
        };
        if parallel {
            thread::scope(|s| {
                let handles: Vec<_> = prompts.iter().map(|&p| s.spawn(move || check(p))).collect();
                for handle in handles {
                    let (checks, sampled) = handle.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic));
                    results.extend(checks);
                    sampling.extend(sampled);
                }
            });
        } else {
            for prompt in prompts {
                let (checks, sampled) = check(prompt);
                results.extend(checks);
                sampling.extend(sampled);
            }
        }
    }
    (results, sampling)
}

fn load(root: &std::path::Path, fixtures: &Fixtures) -> (Model, Tokenizer) {
    let model_dir = root.join("models").join(&fixtures.manifest.model_id);
    require_model_dir(&model_dir).unwrap_or_else(|e| panic!("{e}"));
    let model = Model::load(&model_dir).unwrap_or_else(|e| panic!("{e}"));
    let tokenizer = Tokenizer::load(&model_dir).unwrap_or_else(|e| panic!("{e}"));
    (model, tokenizer)
}

fn distinct_categories(results: &[CheckResult]) -> usize {
    let mut seen: Vec<(&str, &str)> = Vec::new();
    for r in results {
        if !seen.contains(&(r.model_id.as_str(), r.category.as_str())) {
            seen.push((&r.model_id, &r.category));
        }
    }
    seen.len()
}

/// S-11 with the real renderer and encoder, and the reported-only figures, for
/// every stored conversation of every chat fixture folder.
fn check_chat() -> (Vec<ChatResult>, Vec<ChatReported>) {
    let root = workspace_root();
    let all = discover_chat(&root.join("fixtures")).unwrap_or_else(|e| panic!("{e}"));
    let (mut results, mut reported) = (Vec::new(), Vec::new());
    for fixtures in &all {
        let dir = root.join("models").join(&fixtures.chat.model_id);
        require_model_dir(&dir).unwrap_or_else(|e| panic!("{e}"));
        let model = Model::load(&dir).unwrap_or_else(|e| panic!("{e}"));
        let tokenizer = Tokenizer::load(&dir).unwrap_or_else(|e| panic!("{e}"));
        for conversation in &fixtures.chat.conversations {
            results.push(check_chat_template(
                &fixtures.chat.model_id,
                conversation,
                &|messages: &[Message], generation_prompt: bool| render_template(model.config().family, messages, generation_prompt),
                &|text| tokenizer.encode(text),
            ));
            reported.push(report_chat(&model, &tokenizer, fixtures, conversation).unwrap_or_else(|e| panic!("{e}")));
        }
    }
    (results, reported)
}
