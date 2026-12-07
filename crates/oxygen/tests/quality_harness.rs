//! The quality harness on the tiny models (plan tasks 11.1 to 11.5; FR-101, FR-3, FR-4, FR-6, FR-7, FR-13, S-5, S-11,
//! S-17 to S-19, Spec §11, §17): the measures with known answers, the stored references read and checked, the whole
//! harness run on `tiny-q40` against its stored references, and negative controls at the harness level: a fault
//! injected into the engine is reported by category and by layer, and a tampered reference is detected. The harness
//! sets no threshold (Requirements §11); the bounds asserted here are the tiny model's own, about twice what was
//! measured, as in the earlier phases.

use std::path::{Path, PathBuf};

use emberly_oxygen::model::{Decoder, Layer};
use emberly_oxygen::gpu::Gpu;
use emberly_oxygen::quality::{self, conversations, DivergenceBounds, Hooks, Inputs, Manifest, Options, Report, ReferenceSet};
use emberly_oxygen::SpmTokenizer;
use serde_json::Value;

#[path = "common/quality.rs"]
mod helper;
mod hardware;
use hardware::{gpu, hardware};

fn tiny() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/tiny/tiny-q40")
}

/// A temporary copy of the tiny model's reference files, for the tests that change them.
fn copy_of_reference(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("oxygen-quality-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for f in ["reference.json", "reference.safetensors"] {
        std::fs::copy(tiny().join(f), dir.join(f)).unwrap();
    }
    dir
}

/// Adds `delta` to one logit of row `row` of the stored tensor `name`, in the copy's safetensors file.
fn change_logit(dir: &Path, name: &str, row: usize, column: usize, delta: f32) {
    let path = dir.join("reference.safetensors");
    let mut bytes = std::fs::read(&path).unwrap();
    let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&bytes[8..8 + n]).unwrap();
    let t = &header[name];
    let start = 8 + n + t["data_offsets"][0].as_u64().unwrap() as usize;
    let cols = t["shape"][1].as_u64().unwrap() as usize;
    let at = start + (row * cols + column) * 4;
    let value = f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) + delta;
    bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
    std::fs::write(&path, bytes).unwrap();
}

// ---- the measures -------------------------------------------------------------------------------------------------

#[test]
fn s17_identical_logits_measure_zero_and_a_known_shift_measures_as_computed_by_hand() {
    let reference = vec![vec![0.0f32, 0.0], vec![3.0, 1.0]];
    let m = quality::position_measures(&[0, 1], &reference, &reference);
    let s = quality::summarize(&m);
    assert_eq!((s.positions, s.top_token_share, s.largest_logit_error, s.median_logit_error, s.mean_kl, s.largest_kl), (2, 1.0, 0.0, 0.0, 0.0, 0.0));
    // two equal logits against [d, 0]: p = (1/2, 1/2), q = (e^d, 1) / (e^d + 1)
    let d = 2.0f64;
    let other = vec![vec![d as f32, 0.0], vec![3.0, 1.0]];
    let m = quality::position_measures(&[0, 1], &reference, &other);
    let q0 = d.exp() / (d.exp() + 1.0);
    let kl = 0.5 * (0.5 / q0).ln() + 0.5 * (0.5 / (1.0 - q0)).ln();
    assert!((m[0].kl - kl).abs() < 1e-12, "{} against {kl}", m[0].kl);
    assert_eq!(m[0].largest_error, 2.0);
    assert!(!m[0].top_matches || reference[0][0] == reference[0][1], "the shift moved the top token (a tie goes to the lowest ID)");
    assert_eq!(m[1].kl, 0.0);
    let s = quality::summarize(&m);
    assert_eq!(s.largest_logit_error, 2.0);
    assert_eq!(s.median_logit_error, 1.0, "the median of 2 and 0");
    assert!((s.mean_kl - kl / 2.0).abs() < 1e-12);
    assert_eq!(m[1].reference_gap, 2.0, "the gap between the reference's two highest logits");
}

#[test]
fn s17_a_logit_that_is_not_finite_is_an_infinite_error_never_a_zero() {
    // found by the ring-wrap control of task 7.3: an engine that returns NaN after the ring wraps looked exact, because
    // a running maximum skips NaN
    let reference = vec![vec![0.0f32, 1.0, 2.0]; 2];
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let other = vec![vec![0.0f32, 1.0, 2.0], vec![0.0, bad, 2.0]];
        let m = quality::position_measures(&[0, 1], &reference, &other);
        assert_eq!(m[0].largest_error, 0.0);
        assert!(m[1].largest_error.is_infinite() && m[1].kl.is_infinite() && !m[1].top_matches, "{bad}: {:?}", m[1]);
        let s = quality::summarize(&m);
        assert!(s.largest_logit_error.is_infinite() && s.mean_kl.is_infinite() && s.top_token_share == 0.5, "{s:?}");
        assert_eq!(quality::first_position_beyond(&m, 1e6), Some(1));
    }
    // the same for a layer output
    let e = quality::tensor_error(&[1.0, 2.0], &[1.0, f32::NAN]);
    assert!(e.largest.is_infinite() && e.relative_to_max.is_infinite(), "{e:?}");
}

#[test]
fn s17_the_pooled_measures_equal_the_phase_4_helper_on_random_logits() {
    let mut x = 12345u64;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 11) as f32 / (1u64 << 53) as f32 * 8.0 - 4.0
    };
    let reference: Vec<Vec<f32>> = (0..40).map(|_| (0..64).map(|_| next()).collect()).collect();
    let other: Vec<Vec<f32>> = reference.iter().map(|r| r.iter().map(|v| v + next() * 0.05).collect()).collect();
    let positions: Vec<usize> = (0..40).collect();
    let got = quality::summarize(&quality::position_measures(&positions, &reference, &other));
    let want = helper::compare(&reference, &other);
    assert_eq!(got.top_token_share, want.top_token_share);
    assert!((got.largest_logit_error - want.largest_logit_error).abs() < 1e-12);
    assert!((got.median_logit_error - want.median_logit_error).abs() < 1e-12);
    assert!((got.mean_kl - want.mean_kl).abs() < 1e-12);
    assert!((got.largest_kl - want.largest_kl).abs() < 1e-12);
}

#[test]
fn s19_perplexity_of_uniform_logits_is_the_vocabulary_size_and_of_even_odds_is_two() {
    let uniform = vec![vec![0.0f32; 50]; 3];
    assert!((quality::perplexity(&uniform, &[1, 2, 3]) - 50.0).abs() < 1e-9);
    let odds = vec![vec![0.0f32, 0.0, -1e9]; 4];
    assert!((quality::perplexity(&odds, &[0, 1, 0, 1]) - 2.0).abs() < 1e-9);
    // a confident right answer is near 1 and a confident wrong one is large
    let sure = vec![vec![20.0f32, 0.0]];
    assert!(quality::perplexity(&sure, &[0]) < 1.0001);
    assert!(quality::perplexity(&sure, &[1]) > 1e8);
}

#[test]
fn s18_greedy_agreement_reports_the_first_difference_and_the_reference_gap_there() {
    let same = quality::greedy_agreement(&[5, 6, 7], &[5, 6, 7], &[1.0, 2.0, 3.0]);
    assert_eq!((same.generated, same.agreed, same.first_difference), (3, 3, None));
    let g = quality::greedy_agreement(&[5, 6, 7, 8], &[5, 6, 9, 8], &[1.0, 2.0, 0.25, 3.0]);
    assert_eq!((g.generated, g.agreed), (4, 2));
    let d = g.first_difference.unwrap();
    assert_eq!((d.index, d.reference_token, d.engine_token, d.reference_gap), (2, 7, 9, 0.25), "tokens after the first difference are not compared");
    let short = quality::greedy_agreement(&[5, 6, 7], &[5, 6], &[1.0, 1.0, 1.0]);
    assert_eq!(short.first_difference.unwrap().index, 2, "an engine that stops early differs where it stopped");
}

#[test]
fn fr6_a_position_far_above_its_prompts_typical_error_is_an_outlier_and_a_neighbour_is_not() {
    let reference = vec![vec![0.0f32, 1.0]; 10];
    let mut other = reference.clone();
    for (i, row) in other.iter_mut().enumerate() {
        row[0] += 0.01 * (i as f32 + 1.0);
    }
    other[6][0] += 10.0;
    let m = quality::position_measures(&(0..10).collect::<Vec<_>>(), &reference, &other);
    assert_eq!(quality::outlier_positions(&m, 5.0), vec![6]);
    let none = quality::position_measures(&(0..10).collect::<Vec<_>>(), &reference, &reference);
    assert!(quality::outlier_positions(&none, 5.0).is_empty(), "no error is no outlier");
}

#[test]
fn fr6_the_first_layer_that_stands_out_is_named_and_a_flat_profile_names_none() {
    let e = |r: f64| quality::TensorError { largest: r, median: r / 10.0, relative_to_max: r };
    let flat: Vec<_> = [1e-3, 2e-3, 1.5e-3, 1e-3].iter().map(|&r| e(r)).collect();
    assert_eq!(quality::standout_layer(&flat, 10.0), None);
    let faulty: Vec<_> = [1e-3, 1.2e-3, 5e-2, 3e-2].iter().map(|&r| e(r)).collect();
    assert_eq!(quality::standout_layer(&faulty, 10.0), Some(2), "the first, not the largest");
}

// ---- the stored references ------------------------------------------------------------------------------------------

#[test]
fn fr4_the_tiny_references_open_with_their_categories_positions_and_finite_values() {
    let r = ReferenceSet::open(&tiny()).unwrap();
    let e = r.entries();
    assert_eq!(e.len(), 6);
    let categories: Vec<&str> = e.iter().map(|x| x.category.as_str()).collect();
    assert_eq!(categories, ["short", "short", "medium", "beyond-window", "beyond-window", "repeated-run"]);
    assert_eq!(e[3].id, "forty-tokens");
    assert_eq!(e[3].prompt.len(), 40);
    assert_eq!(e[3].continuation.len(), 64);
    // the logits of prompt + continuation but the last token: one row per position, every position stored
    let rows = r.rows(3).unwrap();
    assert_eq!(rows.len(), 40 + 64 - 1);
    assert_eq!(r.positions(3), (0..103).collect::<Vec<_>>());
    assert_eq!(rows[0].len(), 512);
    let v = r.verify(None).unwrap();
    assert!(v.problems.is_empty(), "{:?}", v.problems);
    assert_eq!(v.files.len(), 2);
    assert!(v.files.iter().all(|f| f.bytes > 0 && f.fnv64.len() == 16), "{:?}", v.files);
    assert!(r.layer_rows(3, "layer5").is_some() && r.layer_rows(3, "layer6").is_none());
}

#[test]
fn fr4_a_recorded_manifest_detects_a_changed_value_a_missing_file_and_a_value_that_is_not_finite() {
    let dir = copy_of_reference("manifest");
    let manifest = ReferenceSet::open(&dir).unwrap().verify(None).unwrap().manifest();
    manifest.write(&dir.join("manifest.json")).unwrap();
    let manifest = Manifest::read(&dir.join("manifest.json")).unwrap();
    let clean = ReferenceSet::open(&dir).unwrap().verify(Some(&manifest)).unwrap();
    assert!(clean.problems.is_empty(), "{:?}", clean.problems);

    change_logit(&dir, "p1.seq_logits", 2, 7, 1e-3);
    let v = ReferenceSet::open(&dir).unwrap().verify(Some(&manifest)).unwrap();
    assert!(v.problems.iter().any(|p| p.contains("reference.safetensors") && p.contains("differs")), "{:?}", v.problems);
    assert!(!v.problems.iter().any(|p| p.contains("not finite")), "a small change is finite");

    change_logit(&dir, "p1.seq_logits", 2, 7, f32::NAN);
    let v = ReferenceSet::open(&dir).unwrap().verify(None).unwrap();
    assert!(v.problems.iter().any(|p| p.contains("p1.seq_logits") && p.contains("not finite")), "{:?}", v.problems);

    std::fs::remove_file(dir.join("reference.json")).unwrap();
    let e = ReferenceSet::open(&dir).unwrap_err().to_string();
    assert!(e.contains("reference.json"), "{e}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn fr13_stored_prompts_are_checked_against_the_tokenizer_and_a_prompt_without_text_says_so() {
    let model = tiny();
    let tokenizer = SpmTokenizer::load(&model).unwrap();
    let cases: Value = serde_json::from_str(&std::fs::read_to_string(model.join("tokenizer-cases.json")).unwrap()).unwrap();
    let case = &cases.as_array().unwrap()[2]; // "hello world"
    let ids: Vec<u32> = std::iter::once(2).chain(case["ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32)).collect();
    let dir = copy_of_reference("tokens");
    let mut meta: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("reference.json")).unwrap()).unwrap();
    meta["prompts"][0]["text"] = case["text"].clone();
    meta["prompts"][0]["prompt"] = serde_json::json!(ids);
    meta["prompts"][1]["text"] = serde_json::json!("hello");
    std::fs::write(dir.join("reference.json"), meta.to_string()).unwrap();
    let r = ReferenceSet::open(&dir).unwrap();
    let checks = quality::check_prompt_tokens(&r, &tokenizer, 2);
    assert_eq!(checks.len(), 6);
    assert!(matches!(checks[0], quality::TokenCheck::Equal), "{:?}", checks[0]);
    match &checks[1] {
        quality::TokenCheck::Different { first_difference, .. } => assert_eq!(*first_difference, 1, "the stored prompt has other tokens after <bos>"),
        other => panic!("{other:?}"),
    }
    assert!(matches!(checks[2], quality::TokenCheck::NoText));
    std::fs::remove_dir_all(&dir).unwrap();
}

// ---- S-11: the rendered conversations ---------------------------------------------------------------------------------

fn chat_reference() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/chat/gemma-4-26b-a4b-it.json")
}

fn gemma_files() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/gemma-4-26b-a4b-it")
}

#[test]
fn s11_every_stored_conversation_renders_and_encodes_as_the_reference_does_and_a_changed_text_is_found() {
    let tokenizer = SpmTokenizer::load(&gemma_files()).unwrap_or_else(|e| panic!("{e}; fetch the pinned files with `cd oracle && uv run python download.py gemma-4-26b-a4b-it`"));
    let result = conversations::check(&chat_reference(), Some(&tokenizer)).unwrap();
    assert_eq!(result.records, 116);
    assert_eq!((result.text_differences.len(), result.id_differences.len()), (0, 0), "{result:?}");
    assert!(result.ids_checked);

    // a reference whose stored text was changed in one record is found, and by that record's name
    let mut meta: Value = serde_json::from_str(&std::fs::read_to_string(chat_reference()).unwrap()).unwrap();
    let id = meta["records"][7]["id"].as_str().unwrap().to_owned();
    let text = meta["records"][7]["text"].as_str().unwrap().replace("<turn|>", "<turn |>");
    meta["records"][7]["text"] = Value::String(text);
    let path = std::env::temp_dir().join(format!("oxygen-chat-tampered-{}.json", std::process::id()));
    std::fs::write(&path, meta.to_string()).unwrap();
    let bad = conversations::check(&path, Some(&tokenizer)).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(bad.text_differences.len(), 1, "{bad:?}");
    assert!(bad.text_differences[0].contains(&id), "{:?}", bad.text_differences);

    // without a tokenizer the text is judged and the report says the IDs were not
    let text_only = conversations::check(&chat_reference(), None).unwrap();
    assert!(!text_only.ids_checked && text_only.text_differences.is_empty());
}

// ---- the whole harness on the tiny model --------------------------------------------------------------------------------

fn options() -> Options {
    Options { context: 160, margin: 8, bounds: None }
}

fn evaluate(same: &ReferenceSet, hooks: &Hooks) -> Option<Report> {
    let gpu = gpu()?; // a machine without Metal skips here, and fails when OXYGEN_REQUIRE_METAL is set
    drop(gpu);
    let inputs = Inputs { model_dir: &tiny(), same, unquantized: None, manifest: None, conversations: None };
    Some(quality::evaluate(&inputs, &options(), hooks).unwrap())
}

fn clean_report() -> Option<Report> {
    evaluate(&ReferenceSet::open(&tiny()).unwrap(), &Hooks::default())
}

#[test]
fn s17_the_harness_reports_every_category_against_the_stored_reference_and_hides_no_outlier() {
    let _hw = hardware();
    let Some(r) = clean_report() else { return };
    println!("{}", r.render());
    let names: Vec<&str> = r.categories.iter().map(|c| c.category.as_str()).collect();
    assert_eq!(names, ["short", "medium", "beyond-window", "repeated-run"], "one row per category, never merged (S-5)");
    for c in &r.categories {
        let m = &c.measures;
        assert!(m.top_token_share >= 0.97 && m.median_logit_error <= 0.65 && m.mean_kl <= 5e-3, "{}: {m:?}", c.category);
    }
    // a flipped expert at a router near-tie is a known single-position divergence (plan §5, Phase 6): the report lists
    // every position beyond the Phase 5 bound of 3.5 so that none is hidden, and there are only a few
    let mut beyond = 0;
    for d in &r.divergence {
        for m in d.position_measures.iter().filter(|m| m.largest_error > 3.5) {
            beyond += 1;
            assert!(r.outliers.iter().any(|o| o.prompt == d.prompt && o.position == m.position), "{} position {} is beyond 3.5 and not listed", d.prompt, m.position);
        }
    }
    let total: usize = r.categories.iter().map(|c| c.measures.positions).sum();
    println!("{beyond} of {total} positions beyond 3.5, {} listed as outliers", r.outliers.len());
    assert!(beyond * 100 <= 3 * total, "{beyond} of {total} positions");
    for o in &r.outliers {
        assert!(o.position < 200 && !o.prompt.is_empty() && o.reference_gap >= 0.0);
    }
}

#[test]
fn s18_the_engines_greedy_continuation_equals_the_stored_one_on_every_tiny_prompt_until_a_near_tie() {
    let _hw = hardware();
    let Some(r) = clean_report() else { return };
    assert_eq!(r.greedy.len(), 6);
    for g in &r.greedy {
        // S-18 (alpha.4: the kernels add in their own order): the continuation may leave the stored one only where the
        // reference's top two logits were closer than the category's margin
        match &g.greedy.first_difference {
            None => assert_eq!((g.greedy.generated, g.greedy.agreed), (64, 64), "{}", g.prompt),
            Some(d) => assert!(d.reference_gap < 2.0 * g.category_largest_error, "{}: {d:?} is not at a near-tie (margin {})", g.prompt, 2.0 * g.category_largest_error),
        }
    }
}

#[test]
fn s19_beside_the_same_weights_reference_the_unquantized_figures_are_reported_per_category() {
    let _hw = hardware();
    let Some(_) = gpu() else { return };
    let same = ReferenceSet::open(&tiny()).unwrap();
    // the tiny models have no unquantized weights (their weights are exact on the Q4_0 grid): the stand-in is the
    // same reference with every logit of one prompt moved by a fixed pattern, to see that the figures differ
    let dir = copy_of_reference("unquantized");
    for row in 0..30 {
        change_logit(&dir, "p3.seq_logits", row, row % 512, 2.5);
    }
    let unq = ReferenceSet::open(&dir).unwrap();
    let inputs = Inputs { model_dir: &tiny(), same: &same, unquantized: Some(&unq), manifest: None, conversations: None };
    let r = quality::evaluate(&inputs, &options(), &Hooks::default()).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    let rows = r.cost_of_4_bit.as_ref().expect("S-19 rows when an unquantized reference is given");
    assert_eq!(rows.len(), 4, "per category");
    for row in rows {
        assert!(row.engine.perplexity > 1.0 && row.same_weights.perplexity > 1.0);
        assert!(row.engine.measures.top_token_share <= 1.0 && row.same_weights.measures.top_token_share <= 1.0);
    }
    let beyond = rows.iter().find(|x| x.category == "beyond-window").unwrap();
    assert!(beyond.same_weights.measures.mean_kl > 0.0, "the stand-in differs from the same-weights reference in this category");
    let short = rows.iter().find(|x| x.category == "short").unwrap();
    assert_eq!(short.same_weights.measures.mean_kl, 0.0, "and is the same elsewhere");
    assert_eq!(short.same_weights.measures.top_token_share, 1.0);
    // without one the section says it was not run
    let none = clean_report().unwrap();
    assert!(none.cost_of_4_bit.is_none());
    assert!(none.render().contains("S-19") && none.render().contains("not run"), "{}", none.render());
}

#[test]
fn fr6_the_first_diverging_position_and_layer_are_located_where_intermediates_are_stored() {
    let _hw = hardware();
    let Some(r) = clean_report() else { return };
    assert_eq!(r.divergence.len(), 6);
    for d in &r.divergence {
        let layers = d.layers.as_ref().unwrap_or_else(|| panic!("{}: the tiny references keep every prompt's layer outputs", d.prompt));
        assert_eq!(layers.len(), 6, "{}", d.prompt);
        assert_eq!(d.first_layer, None, "{}: no layer stands out in a correct engine ({layers:?})", d.prompt);
        assert!(d.largest_error_position < 200);
    }
}

#[test]
fn fr7_the_report_states_that_no_threshold_is_set_and_never_says_pass_or_fail() {
    let _hw = hardware();
    let Some(r) = clean_report() else { return };
    let text = r.render();
    assert!(text.contains("No threshold is set"), "{text}");
    let lower = text.to_lowercase();
    for word in ["pass", "fail", "ok:", "within bounds", "accept"] {
        assert!(!lower.contains(word), "{word:?} in the report:\n{text}");
    }
    for section in ["S-17", "S-18", "S-19", "S-11", "FR-6", "FR-13", "FR-4"] {
        assert!(text.contains(section), "{section} missing from\n{text}");
    }
    assert!(text.contains("router near-tie"), "the known source of single-position divergence is named");
}

#[test]
fn fr4_a_tampered_reference_is_reported_before_the_figures_and_changes_them_where_it_was_touched() {
    let _hw = hardware();
    let Some(_) = gpu() else { return };
    let dir = copy_of_reference("tamper");
    let clean = ReferenceSet::open(&dir).unwrap();
    let manifest = clean.verify(None).unwrap().manifest();
    let before = clean_report().unwrap();
    change_logit(&dir, "p4.seq_logits", 33, 100, 30.0);
    let tampered = ReferenceSet::open(&dir).unwrap();
    let inputs = Inputs { model_dir: &tiny(), same: &tampered, unquantized: None, manifest: Some(&manifest), conversations: None };
    let after = quality::evaluate(&inputs, &options(), &Hooks::default()).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(after.problems.iter().any(|p| p.contains("reference.safetensors") && p.contains("differs")), "{:?}", after.problems);
    assert!(after.render().find("differs").unwrap() < after.render().find("S-17").unwrap(), "problems come first");
    let (b, a) = (&before.categories[2], &after.categories[2]);
    assert_eq!(b.category, "beyond-window");
    assert!(a.measures.largest_logit_error > b.measures.largest_logit_error + 4.0, "{:?} against {:?}", a.measures, b.measures);
    assert!(after.outliers.iter().any(|o| o.prompt == "seventy-tokens" && o.position == 33), "{:?}", after.outliers);
}

// ---- negative controls (task 11.5): a fault in the engine is reported by category and by layer -----------------------------

#[cfg(feature = "negative-controls")]
mod controls {
    use super::*;
    use emberly_oxygen::model::Fault;

    /// The fault in every layer of the decoder, and in one layer of the per-layer pass.
    fn with_fault(fault: Fault, layer: Option<usize>) -> Option<Report> {
        let decoder_hook = move |d: &mut Decoder| d.inject(fault).unwrap();
        let layer_hook = move |i: usize, l: &mut Layer, g: &Gpu| {
            if Some(i) == layer {
                l.inject(g, fault).unwrap();
            }
        };
        let hooks = Hooks { decoder: Some(&decoder_hook), layer: Some(&layer_hook) };
        evaluate(&ReferenceSet::open(&tiny()).unwrap(), &hooks)
    }

    fn seen_by_category(clean: &Report, faulty: &Report) -> Vec<String> {
        clean
            .categories
            .iter()
            .zip(&faulty.categories)
            .filter(|(c, f)| f.measures.largest_logit_error > 5.0 * c.measures.largest_logit_error.max(0.5) || f.measures.top_token_share < c.measures.top_token_share - 0.05 || f.measures.mean_kl > 10.0 * c.measures.mean_kl.max(1e-4))
            .map(|(c, _)| c.category.clone())
            .collect()
    }

    #[test]
    fn s17_each_injected_fault_changes_the_figures_of_the_categories_it_touches_and_names_its_layer() {
        let _hw = hardware();
        let Some(clean) = clean_report() else { return };
        let cases: [(&str, Fault, usize, bool); 4] = [
            ("a wrong RoPE base on a sliding layer", Fault::RopeBase(1_000_000.0), 1, true),
            ("a skipped expert", Fault::SkipExpert, 4, true),
            ("a cache position off by one", Fault::CachePosition, 3, true),
            ("a ring capacity read one too large", Fault::RingWrap, 2, false), // only after the ring wraps: no single-layer pass
        ];
        for (what, fault, layer, per_layer) in cases {
            let Some(faulty) = with_fault(fault, per_layer.then_some(layer)) else { return };
            let seen = seen_by_category(&clean, &faulty);
            println!("{what}: reported in categories {seen:?}; first diverging layers {:?}", faulty.divergence.iter().map(|d| d.first_layer).collect::<Vec<_>>());
            assert!(!seen.is_empty(), "{what}: no category shows it\n{}", faulty.render());
            if per_layer {
                let named: Vec<Option<usize>> = faulty.divergence.iter().map(|d| d.first_layer).collect();
                assert!(named.iter().filter(|l| **l == Some(layer)).count() >= 4, "{what}: layer {layer} named for too few prompts: {named:?}");
                assert!(named.iter().all(|l| l.is_none() || *l == Some(layer)), "{what}: another layer named: {named:?}");
            }
        }
    }

    #[test]
    fn s17_a_wrong_rope_base_in_every_layer_changes_every_category_and_the_greedy_continuation() {
        let _hw = hardware();
        let Some(clean) = clean_report() else { return };
        let Some(faulty) = with_fault(Fault::RopeBase(1_000_000.0), None) else { return };
        assert_eq!(seen_by_category(&clean, &faulty).len(), 4, "{}", faulty.render());
        assert!(faulty.greedy.iter().any(|g| g.greedy.first_difference.is_some()), "the continuation differs for some prompt");
    }
}


// ---- task 7.3: the first-divergence tool (FR-6) ----------------------------------------------------------------------------

#[test]
fn fr6_the_first_position_and_layer_beyond_a_bound_are_the_first_not_the_largest() {
    let reference = vec![vec![0.0f32, 1.0]; 8];
    let mut other = reference.clone();
    other[3][0] += 4.0;
    other[5][0] += 9.0;
    let m = quality::position_measures(&(10..18).collect::<Vec<_>>(), &reference, &other);
    assert_eq!(quality::first_position_beyond(&m, 3.5), Some(13), "positions are the stored ones, the first beyond the bound");
    assert_eq!(quality::first_position_beyond(&m, 100.0), None);
    let e = |r: f64| quality::TensorError { largest: r, median: r, relative_to_max: r };
    let layers = [e(1e-3), e(2e-2), e(5e-1), e(3e-3)];
    assert_eq!(quality::first_layer_beyond(&layers, 0.01), Some(1));
    assert_eq!(quality::first_layer_beyond(&layers, 1.0), None);
}

#[test]
fn fr6_a_correct_engine_has_no_layer_beyond_the_phase_4_bound_and_the_report_says_so() {
    let _hw = hardware();
    let Some(_) = gpu() else { return };
    let inputs = Inputs { model_dir: &tiny(), same: &ReferenceSet::open(&tiny()).unwrap(), unquantized: None, manifest: None, conversations: None };
    let options = Options { bounds: Some(DivergenceBounds { position: 3.5, layer: 0.01 }), ..options() };
    let r = quality::evaluate(&inputs, &options, &Hooks::default()).unwrap();
    assert!(r.divergence.iter().all(|d| d.first_layer_beyond.is_none()), "{:?}", r.divergence.iter().map(|d| d.first_layer_beyond).collect::<Vec<_>>());
    let text = r.render();
    assert!(text.contains("beyond the bounds you gave") && text.contains("3.5") && text.contains("0.01"), "{text}");
    // without bounds the report does not mention them
    assert!(clean_report().is_some_and(|r| !r.render().contains("beyond the bounds you gave")));
}

#[cfg(feature = "negative-controls")]
mod locating {
    use super::*;
    use emberly_oxygen::model::Fault;

    fn located(fault: Fault, layer: Option<usize>) -> Report {
        let decoder_hook = move |d: &mut Decoder| d.inject(fault).unwrap();
        let layer_hook = move |i: usize, l: &mut Layer, g: &Gpu| {
            if Some(i) == layer {
                l.inject(g, fault).unwrap();
            }
        };
        let hooks = Hooks { decoder: Some(&decoder_hook), layer: Some(&layer_hook) };
        let inputs = Inputs { model_dir: &tiny(), same: &ReferenceSet::open(&tiny()).unwrap(), unquantized: None, manifest: None, conversations: None };
        let options = Options { bounds: Some(DivergenceBounds { position: 3.5, layer: 0.01 }), ..options() };
        quality::evaluate(&inputs, &options, &hooks).unwrap()
    }

    #[test]
    fn fr6_a_fault_put_in_a_chosen_layer_is_named_by_its_layer_for_every_prompt_that_shows_it() {
        let _hw = hardware();
        let Some(_) = gpu() else { return };
        for (what, fault, layer) in [("a wrong RoPE base", Fault::RopeBase(1_000_000.0), 1usize), ("a skipped expert", Fault::SkipExpert, 4), ("a cache position off by one", Fault::CachePosition, 3)] {
            let r = located(fault, Some(layer));
            let named: Vec<Option<usize>> = r.divergence.iter().map(|d| d.first_layer_beyond).collect();
            println!("{what} in layer {layer}: first layer beyond the bound per prompt {named:?}");
            // the two shortest prompts (1 and 5 positions) leave too little for a RoPE fault to show in a layer
            assert!(named.iter().filter(|l| **l == Some(layer)).count() >= 4, "{what}: {named:?}");
            assert!(named.iter().all(|l| l.is_none() || *l == Some(layer)), "{what}: another layer named: {named:?}");
        }
    }

    #[test]
    fn fr6_a_ring_read_one_slot_too_wide_is_located_at_the_first_position_that_wraps_it() {
        let _hw = hardware();
        let Some(_) = gpu() else { return };
        // the ring holds 16 + 8 = 24 positions: right until position 24, wrong from the first one that wraps
        let r = located(Fault::RingWrap, None);
        let firsts: Vec<Option<usize>> = r.divergence.iter().map(|d| d.first_position_beyond).collect();
        println!("a ring capacity read one too large: first position beyond 3.5 per prompt {firsts:?}");
        for (d, first) in r.divergence.iter().zip(&firsts) {
            let long = d.position_measures.len() > 24;
            match first {
                // the prompt attention stages the keys of a whole chunk together (positions 18 to 26 are the chunk that
                // wraps), so the fault, which reads past the ring, shows from the first position of that chunk
                Some(p) => assert!((18..=26).contains(p), "{}: position {p}", d.prompt),
                None => assert!(!long || d.prompt == "repeated-run", "{}: a prompt past the wrap shows nothing", d.prompt),
            }
        }
        assert!(firsts.iter().filter(|f| f.is_some()).count() >= 3, "{firsts:?}");
    }
}
