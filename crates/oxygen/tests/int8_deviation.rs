//! The int8 deviation group (FR-58, S-12, Spec §11): the model loaded with
//! `WeightFormat::Int8`, judged per prompt category against the 64-bit reference, with the
//! f32 mode's values beside it. The measures are in `common/deviation.rs`.
//!
//! The thresholds are the owner's, set from the first measurement (plan 0.5.0 task 35.3); any
//! category over one fails the run (S-5).

mod common;

use common::deviation::{deviation, judge, pool, render, render_misses, CategoryDeviation, Deviation, Thresholds};
use common::fixtures::{discover, require_model_dir, workspace_root, Fixtures};
use emberly_oxygen::{generate, Logits, Model, Tokenizer, WeightFormat};

/// The owner's thresholds (S-12), set on 2026-12-02 from the first measurement (plan 0.5.0 §7) by
/// the rule used for S-1: about twice the worst measured value, the same for every category. The
/// greedy departure is reported and not judged: the earliest, index 7, is too close to the 0 to 6 a
/// scale fault gives to threshold safely.
const THRESHOLDS: Thresholds = Thresholds {
    max_error: Some(20.0),
    max_error_after_first: Some(6.0),
    median_error: Some(1.1),
    min_top1_share: Some(0.95),
    min_first_departure: None,
};

/// THE ONE SWITCH (plan 0.6.0 §9, §10): the one measurement judged as "pending owner ruling on
/// S-12". Each entry names a model, a category and the one metric (the top-1 share) that is not
/// judged for that pair; the miss is still measured, printed and listed in the failure-free
/// report. Everything else stays judged. Phase 42 removes the entry (empty this list), or the
/// owner's ruling changes the threshold; either way this list ends up empty.
const PENDING_OWNER_RULING: &[(&str, &str)] = &[("qwen2.5-0.5b-instruct", "utf8-split")];

/// The thresholds one category of one model is judged by, and whether the exception applies.
fn thresholds_for(model: &str, category: &str, pending: &[(&str, &str)]) -> (Thresholds, bool) {
    if pending.contains(&(model, category)) {
        (Thresholds { min_top1_share: None, ..THRESHOLDS }, true)
    } else {
        (THRESHOLDS, false)
    }
}

/// One prompt in one weight format: its logits over every position and its greedy continuation
/// as long as the reference's, measured against the 64-bit reference.
fn measure_prompt(
    fixtures: &Fixtures,
    prompt: &common::fixtures::Prompt,
    model: &Model,
    tokenizer: &Tokenizer,
) -> Result<Deviation, String> {
    let reference = fixtures.load_reference(prompt)?;
    let logits = model
        .session(false)
        .prefill(&prompt.token_ids, Logits::All)
        .map_err(|e| format!("{}: {e}", prompt.id))?;
    let ids = generate(model, tokenizer, &prompt.text, prompt.f64_continuation_ids.len(), &mut |_| {})
        .map_err(|e| format!("{}: {e}", prompt.id))?
        .ids;
    deviation(
        &logits,
        &reference.logits.data,
        fixtures.manifest.dims.vocab,
        &prompt.f64_prompt_top2_gaps,
        &ids,
        &prompt.f64_continuation_ids,
        &prompt.f64_continuation_top2_gaps,
    )
    .map_err(|e| format!("{}: {e}", prompt.id))
}

/// Every category of one fixture folder in one weight format, in manifest order.
fn measure(fixtures: &Fixtures, format: WeightFormat) -> Result<Vec<CategoryDeviation>, String> {
    let root = workspace_root();
    let dir = root.join("models").join(&fixtures.manifest.model_id);
    require_model_dir(&dir)?;
    let model = Model::load_with_format(&dir, 4, format).map_err(|e| e.to_string())?;
    let tokenizer = Tokenizer::load(&dir).map_err(|e| e.to_string())?;
    let mut categories: Vec<(String, Vec<Deviation>)> = Vec::new();
    for prompt in &fixtures.manifest.prompts {
        let measured = measure_prompt(fixtures, prompt, &model, &tokenizer)?;
        match categories.iter_mut().find(|(c, _)| *c == prompt.category) {
            Some((_, list)) => list.push(measured),
            None => categories.push((prompt.category.clone(), vec![measured])),
        }
    }
    Ok(categories.iter().map(|(c, list)| pool(c, list)).collect())
}

/// FR-58, S-12: the int8 mode per category beside the f32 mode's, against the 64-bit reference.
/// Any category over a threshold fails the run (S-5).
#[test]
fn int8_deviation_harness() {
    let root = workspace_root();
    let all = discover(&root.join("fixtures")).unwrap_or_else(|e| panic!("{e}"));
    let mut failures = Vec::new();
    for fixtures in &all {
        let int8 = measure(fixtures, WeightFormat::Int8).unwrap_or_else(|e| panic!("{e}"));
        let f32 = measure(fixtures, WeightFormat::F32).unwrap_or_else(|e| panic!("{e}"));
        println!("model {}\n{}", fixtures.manifest.model_id, render(&int8, &f32));
        for category in &int8 {
            let (thresholds, exempt) = thresholds_for(&fixtures.manifest.model_id, &category.category, PENDING_OWNER_RULING);
            if exempt {
                // Visible in the report, with the size behind it; only the top-1 share is excused.
                let unjudged = THRESHOLDS.min_top1_share.is_some_and(|least| category.top1_share() < least);
                println!(
                    "PENDING OWNER RULING ON S-12 ({} / {} / top-1 share, {}): {}",
                    fixtures.manifest.model_id,
                    category.category,
                    if unjudged { "under the threshold, not judged" } else { "over the threshold" },
                    render_misses(category)
                );
            }
            failures.extend(judge(category, &thresholds));
        }
        if fixtures.manifest.model_id.starts_with("qwen") {
            for category in &int8 {
                println!("{}", render_misses(category));
            }
        }
    }
    assert!(failures.is_empty(), "{} categories over their thresholds (S-5):\n{}", failures.len(), failures.join("\n"));
}

mod unit {
    use super::common::deviation::*;
    use super::{thresholds_for, PENDING_OWNER_RULING, THRESHOLDS};

    const VOCAB: usize = 3;

    fn flat(rows: &[[f64; VOCAB]]) -> Vec<f64> {
        rows.iter().flatten().copied().collect()
    }
    fn engine(rows: &[[f64; VOCAB]]) -> Vec<f32> {
        rows.iter().flatten().map(|&v| v as f32).collect()
    }
    // Gaps wide enough to count (the near-tie gap is 1e-3).
    fn wide(n: usize) -> Vec<f64> {
        vec![1.0; n]
    }

    fn measure(e: &[[f64; VOCAB]], r: &[[f64; VOCAB]], gaps: &[f64]) -> Deviation {
        deviation(&engine(e), &flat(r), VOCAB, gaps, &[], &[], &[]).unwrap()
    }

    #[test]
    fn an_exact_run_has_no_error_and_every_top_token_matches() {
        let rows = [[0.0, 1.0, 0.5], [2.0, 0.0, 1.0]];
        let d = measure(&rows, &rows, &wide(2));
        assert_eq!(d.position_errors, vec![0.0, 0.0]);
        assert_eq!((d.top1_compared, d.top1_matched), (2, 2));
        assert_eq!(d.departure, None);
    }

    #[test]
    fn the_error_is_taken_per_position_and_reported_with_and_without_the_first() {
        let r = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        // Largest differences 6, 0.5 and 2 at positions 0, 1 and 2.
        let e = [[6.0, -1.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, -2.0]];
        let d = measure(&e, &r, &wide(3));
        assert_eq!(d.position_errors, vec![6.0, 0.5, 2.0]);
        let c = pool("c", &[d]);
        assert_eq!(c.max_error, 6.0);
        assert_eq!(c.max_error_after_first, 2.0);
        assert_eq!(c.median_error, 2.0);
    }

    #[test]
    fn a_prompt_of_one_position_has_nothing_after_the_first() {
        let c = pool("c", &[measure(&[[5.0, 0.0, 0.0]], &[[0.0, 0.0, 0.0]], &wide(1))]);
        assert_eq!((c.max_error, c.max_error_after_first), (5.0, 0.0));
    }

    #[test]
    fn a_top_token_mismatch_counts_unless_the_reference_has_a_near_tie() {
        let r = [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
        let e = [[0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]];
        // Position 1 is a near-tie in the reference (gap 5e-4 < 1e-3): not compared.
        let d = measure(&e, &r, &[1.0, 5e-4, 1.0]);
        assert_eq!((d.top1_compared, d.top1_matched), (2, 1));
    }

    #[test]
    fn the_lowest_index_wins_an_exact_tie_as_in_the_reference() {
        let r = [[1.0, 1.0, 0.0]];
        let e = [[1.0, 1.0, 0.0]];
        assert_eq!(measure(&e, &r, &wide(1)).top1_matched, 1);
    }

    fn departure(engine_ids: &[u32], reference_ids: &[u32], gaps: &[f64]) -> Option<usize> {
        let rows = [[0.0; VOCAB]];
        deviation(&engine(&rows), &flat(&rows), VOCAB, &wide(1), engine_ids, reference_ids, gaps).unwrap().departure
    }

    #[test]
    fn the_first_departure_is_the_first_differing_token() {
        assert_eq!(departure(&[1, 2, 3, 4], &[1, 2, 9, 4], &wide(4)), Some(2));
        assert_eq!(departure(&[1, 2, 3], &[1, 2, 3], &wide(3)), None);
        // An engine that stops early departs where it stops.
        assert_eq!(departure(&[1, 2], &[1, 2, 3], &wide(3)), Some(2));
        // An engine that goes on past the reference departs where the reference ends.
        assert_eq!(departure(&[1, 2, 3, 4], &[1, 2, 3], &wide(3)), Some(3));
    }

    #[test]
    fn the_comparison_stops_at_a_near_tie() {
        // The tokens differ at index 2, but the reference's gap before it is a near-tie.
        assert_eq!(departure(&[1, 2, 7], &[1, 2, 3], &[1.0, 1.0, 5e-4]), None);
        // A difference before the near-tie still counts.
        assert_eq!(departure(&[1, 7, 3], &[1, 2, 3], &[1.0, 1.0, 5e-4]), Some(1));
    }

    #[test]
    fn a_bad_shape_or_a_non_finite_logit_is_an_error_not_a_panic() {
        let rows = [[0.0; VOCAB]];
        assert!(deviation(&[0.0; 2], &flat(&rows), VOCAB, &wide(1), &[], &[], &[]).is_err());
        assert!(deviation(&engine(&rows), &flat(&rows), VOCAB, &wide(2), &[], &[], &[]).is_err());
        let mut nan = engine(&rows);
        nan[1] = f32::NAN;
        assert!(deviation(&nan, &flat(&rows), VOCAB, &wide(1), &[], &[], &[]).is_err());
        // Fewer continuation gaps than reference tokens.
        assert!(deviation(&engine(&rows), &flat(&rows), VOCAB, &wide(1), &[1], &[1, 2], &[1.0]).is_err());
    }

    #[test]
    fn missed_positions_are_counted_with_their_reference_gaps() {
        // Two positions: the engine's top token is index 0 at both; the reference's is 0, then 1.
        let e = [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
        let r = [[1.0, 0.0, 0.0], [0.0, 0.25, 0.0]];
        let d = measure(&e, &r, &[0.7, 0.25]);
        assert_eq!((d.top1_compared, d.top1_matched), (2, 1));
        assert_eq!(d.missed_gaps, vec![0.25]);
        let c = pool("x", &[d]);
        assert_eq!(c.missed_gaps, vec![0.25]);
        assert!(render_misses(&c).contains("1 of 2 compared positions missed"));
    }

    #[test]
    fn the_pending_exception_is_narrow() {
        let pending = [("m", "c")];
        let (t, exempt) = thresholds_for("m", "c", &pending);
        assert!(exempt);
        assert_eq!(t.min_top1_share, None);
        // Every other metric of that pair is still judged.
        assert_eq!((t.max_error, t.max_error_after_first, t.median_error), (THRESHOLDS.max_error, THRESHOLDS.max_error_after_first, THRESHOLDS.median_error));
        // Another category of the model, another model with the category, and an empty list.
        for (m, c, list) in [("m", "other", &pending[..]), ("other", "c", &pending[..]), ("m", "c", &[][..])] {
            let (t, exempt) = thresholds_for(m, c, list);
            assert!(!exempt);
            assert_eq!(t, THRESHOLDS);
        }
    }

    #[test]
    fn the_switch_names_only_the_one_pair() {
        assert_eq!(PENDING_OWNER_RULING, &[("qwen2.5-0.5b-instruct", "utf8-split")]);
    }

    fn prompt_with_errors(errors: &[f64]) -> Deviation {
        Deviation {
            position_errors: errors.to_vec(),
            top1_compared: errors.len(),
            top1_matched: errors.len(),
            missed_gaps: Vec::new(),
            departure: None,
            continuation: 4,
        }
    }

    #[test]
    fn a_category_pools_its_prompts_positions() {
        let mut a = prompt_with_errors(&[8.0, 1.0, 1.0]);
        a.top1_matched = 2;
        a.departure = Some(3);
        let b = prompt_with_errors(&[2.0, 0.5, 0.5, 0.5]);
        let c = pool("code", &[a, b]);
        assert_eq!(c.category, "code");
        assert_eq!(c.prompts, 2);
        assert_eq!(c.max_error, 8.0);
        assert_eq!(c.max_error_after_first, 1.0);
        // Seven positions sorted: 0.5 0.5 0.5 1 1 2 8; the middle one (index 3) is 1.
        assert_eq!(c.median_error, 1.0);
        assert_eq!((c.top1_compared, c.top1_matched), (7, 6));
        assert_eq!(c.departures, vec![Some(3), None]);
    }

    fn category(max: f64, after: f64, median: f64, compared: usize, matched: usize, departures: Vec<Option<usize>>) -> CategoryDeviation {
        CategoryDeviation {
            category: "x".into(),
            prompts: departures.len(),
            max_error: max,
            max_error_after_first: after,
            median_error: median,
            top1_compared: compared,
            top1_matched: matched,
            missed_gaps: Vec::new(),
            departures,
        }
    }

    #[test]
    fn without_thresholds_nothing_is_judged() {
        let bad = category(1e9, 1e9, 1e9, 100, 0, vec![Some(0)]);
        assert!(judge(&bad, &Thresholds::default()).is_empty());
    }

    #[test]
    fn each_threshold_fails_its_own_measure_and_names_it() {
        let c = category(8.0, 3.0, 0.6, 100, 90, vec![None, Some(5)]);
        let ok = Thresholds {
            max_error: Some(8.0),
            max_error_after_first: Some(3.0),
            median_error: Some(0.6),
            min_top1_share: Some(0.9),
            min_first_departure: Some(5),
        };
        assert!(judge(&c, &ok).is_empty(), "values at their thresholds pass");
        for (name, t) in [
            ("max_error", Thresholds { max_error: Some(7.9), ..ok }),
            ("after", Thresholds { max_error_after_first: Some(2.9), ..ok }),
            ("median", Thresholds { median_error: Some(0.5), ..ok }),
            ("top-1", Thresholds { min_top1_share: Some(0.91), ..ok }),
            ("departure", Thresholds { min_first_departure: Some(6), ..ok }),
        ] {
            let why = judge(&c, &t);
            assert_eq!(why.len(), 1, "{name}: {why:?}");
        }
    }

    #[test]
    fn a_category_over_a_threshold_fails_though_the_others_are_fine() {
        // S-5: no averages. One bad category fails whatever the rest do.
        let t = Thresholds { max_error: Some(5.0), ..Thresholds::default() };
        let good = category(1.0, 1.0, 0.1, 10, 10, vec![None]);
        let bad = category(9.0, 1.0, 0.1, 10, 10, vec![None]);
        assert!(judge(&good, &t).is_empty());
        assert_eq!(judge(&bad, &t).len(), 1);
    }

    #[test]
    fn the_table_shows_both_modes_by_category() {
        let int8 = [category(8.0, 3.0, 0.6, 100, 90, vec![None, Some(5)])];
        let f32 = [category(1e-5, 1e-5, 1e-6, 100, 100, vec![None, None])];
        let text = render(&int8, &f32);
        assert!(text.contains("x"), "{text}");
        assert!(text.contains("int8") && text.contains("f32"), "{text}");
        assert!(text.contains("8.000") && text.contains("90.0%") && text.contains("5"), "{text}");
        assert!(text.contains("1.000e-5") || text.contains("0.000"), "{text}");
    }
}

/// Every category of the fixture folder of the model whose id starts with `model` in the int8 mode
/// with `fault` injected (or none).
#[cfg(feature = "negative-controls")]
fn faulted(model: &str, fault: Option<emberly_oxygen::Fault>) -> Vec<CategoryDeviation> {
    let root = workspace_root();
    let all = discover(&root.join("fixtures")).unwrap_or_else(|e| panic!("{e}"));
    let fixtures = all.iter().find(|f| f.manifest.model_id.starts_with(model)).expect("no fixtures for the model");
    let dir = root.join("models").join(&fixtures.manifest.model_id);
    let mut model = Model::load_with_format(&dir, 4, WeightFormat::Int8).unwrap();
    if let Some(fault) = fault {
        model.inject_fault(fault);
    }
    let tokenizer = Tokenizer::load(&dir).unwrap();
    let mut categories: Vec<(String, Vec<Deviation>)> = Vec::new();
    for prompt in &fixtures.manifest.prompts {
        let measured = measure_prompt(fixtures, prompt, &model, &tokenizer).unwrap_or_else(|e| panic!("{e}"));
        match categories.iter_mut().find(|(c, _)| *c == prompt.category) {
            Some((_, list)) => list.push(measured),
            None => categories.push((prompt.category.clone(), vec![measured])),
        }
    }
    categories.iter().map(|(c, list)| pool(c, list)).collect()
}

/// FR-58, S-12, Spec §17: with every scale of the middle layer's `down_proj` doubled the int8 group
/// fails, in every category, on the median error and the top-1 share, and names them; without the
/// fault the same measurement passes, so a fault that did nothing would be caught too.
#[cfg(feature = "negative-controls")]
#[test]
fn a_wrong_scale_fails_every_category() {
    let clean = faulted("smollm2", None);
    assert!(clean.iter().all(|c| judge(c, &THRESHOLDS).is_empty()), "the unfaulted int8 mode passes S-12");
    let wrong = faulted("smollm2", Some(emberly_oxygen::Fault::WrongScale));
    for category in &wrong {
        let why = judge(category, &THRESHOLDS).join("\n");
        assert!(why.contains("median logit error"), "{}: {why}", category.category);
        assert!(why.contains("top-1 match"), "{}: {why}", category.category);
    }
    assert_eq!(wrong.len(), clean.len());
}

/// FR-67, FR-58, Spec §17: the same control on Qwen2.5, with the thresholds as they are. The clean
/// mode is judged as the harness judges it (the one pending pair excepted); with the scales wrong
/// every category fails the median error and the top-1 share, whatever the exception says.
#[cfg(feature = "negative-controls")]
#[test]
fn a_wrong_scale_fails_every_category_on_qwen() {
    let model = "qwen2.5-0.5b-instruct";
    let clean = faulted("qwen2.5", None);
    for c in &clean {
        let (t, _) = thresholds_for(model, &c.category, PENDING_OWNER_RULING);
        assert!(judge(c, &t).is_empty(), "the unfaulted int8 mode passes S-12 on Qwen2.5: {:?}", judge(c, &t));
    }
    let wrong = faulted("qwen2.5", Some(emberly_oxygen::Fault::WrongScale));
    assert_eq!(wrong.len(), clean.len());
    for category in &wrong {
        let why = judge(category, &THRESHOLDS).join("\n");
        println!("wrong scale, {}: top-1 {:.1}%, {why:?}", category.category, 100.0 * category.top1_share());
        assert!(why.contains("median logit error"), "{}: {why}", category.category);
    }
    // The top-1 share is not a measure that catches it everywhere on Qwen2.5: `code` keeps 95.3%
    // under the fault (plan 0.6.0 §9, §10); the categories that lose it are named here.
    let top1_failures: Vec<&str> =
        wrong.iter().filter(|c| judge(c, &THRESHOLDS).join("\n").contains("top-1 match")).map(|c| c.category.as_str()).collect();
    assert!(top1_failures.contains(&"english") && top1_failures.contains(&"thai"), "{top1_failures:?}");
}

/// FR-61, FR-58, Spec §17: with the bias dropped the int8 mode on Qwen2.5 fails S-12 in every category
/// (the bias is f32 in both modes, so the harness must see it missing in either).
#[cfg(feature = "negative-controls")]
#[test]
fn a_dropped_bias_fails_every_category_in_int8_on_qwen() {
    let wrong = faulted("qwen2.5", Some(emberly_oxygen::Fault::DroppedBias));
    assert!(!wrong.is_empty());
    for category in &wrong {
        let why = judge(category, &THRESHOLDS).join("\n");
        assert!(why.contains("top-1 match") || why.contains("median logit error"), "{}: {why}", category.category);
    }
}
