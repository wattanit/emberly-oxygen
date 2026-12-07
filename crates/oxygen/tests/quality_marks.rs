//! The alpha.1 marks (plan task 13.4 prerequisite; Requirements §11, owner's decision of 2026-12-07): S-17's per
//! category thresholds, S-18's near-tie rule, S-11's zero differences, S-6 and FR-28 exact, and S-19 with no mark.
//! The harness scores a report against them. The stored sweep report of 2026-12-06 is re-scored here, not rerun.

use std::path::PathBuf;

use emberly_oxygen::quality::{CategoryFigures, ConversationFigure, GreedyFigure, Marks, Observed, Status};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// One category's figures exactly at the worst measured values of the sweep.
fn english() -> CategoryFigures {
    CategoryFigures { category: "english".into(), top_token_share: 0.9770, largest_error: 7.7285, median_error: 0.4728, mean_kl: 1.18e-2, largest_kl: 7.64e-1 }
}

/// The six categories with one replaced by `c` (a category is judged only when all the marked ones are present, S-5).
fn replacing(c: CategoryFigures) -> Observed {
    let mut all = all_categories();
    let i = all.iter().position(|x| x.category == c.category).unwrap();
    all[i] = c;
    observed(all)
}

fn observed(categories: Vec<CategoryFigures>) -> Observed {
    Observed { categories, greedy: vec![], conversations: Some(ConversationFigure { records: 116, text_differences: 0, id_differences: 0, ids_checked: true }), s6: vec![], s6_not_run: vec![], fr28: None, tasks: None }
}

fn all_categories() -> Vec<CategoryFigures> {
    let row = |c: &str, share, largest, median, kl, lkl| CategoryFigures { category: c.into(), top_token_share: share, largest_error: largest, median_error: median, mean_kl: kl, largest_kl: lkl };
    vec![
        row("english", 0.9770, 7.7285, 0.4728, 1.18e-2, 7.64e-1),
        row("thai", 1.0000, 9.0388, 0.2974, 4.93e-3, 1.52e-1),
        row("code", 0.9854, 7.1680, 0.7731, 7.19e-3, 3.62e-1),
        row("long", 0.9702, 12.5596, 0.5270, 1.50e-2, 1.72),
        row("utf8-split", 0.8873, 27.7822, 1.1992, 8.96e-2, 1.18e1),
        row("xlong", 0.9370, 11.5177, 0.9433, 2.35e-2, 1.68),
    ]
}

#[test]
fn the_alpha1_marks_are_the_owners_table_with_thai_at_0_995() {
    let m = Marks::alpha1();
    let c = |name: &str| *m.category(name).unwrap_or_else(|| panic!("no marks for {name}"));
    assert_eq!(m.categories().len(), 6);
    let english = c("english");
    assert_eq!((english.top_token_floor, english.largest_error, english.median_error, english.mean_kl, english.largest_kl), (0.9540, 15.46, 0.946, 2.36e-2, 1.53));
    assert_eq!(c("thai").top_token_floor, 0.995, "the owner's floor for Thai, not the rule's 1.0000");
    assert_eq!(c("code").top_token_floor, 0.9708);
    assert_eq!((c("long").largest_error, c("long").largest_kl), (25.12, 3.44));
    assert_eq!((c("utf8-split").top_token_floor, c("utf8-split").largest_error, c("utf8-split").mean_kl), (0.7746, 55.56, 1.79e-1));
    assert_eq!((c("xlong").median_error, c("xlong").largest_kl), (1.887, 3.36));
}

#[test]
fn the_sweeps_own_worst_values_meet_every_s17_mark() {
    let card = observed(all_categories()).score(&Marks::alpha1());
    assert!(card.passed(), "{}", card.render());
    assert_eq!(card.checks().iter().filter(|c| c.id == "S-17").count(), 6 * 5, "five measures in each of six categories");
}

#[test]
fn each_s17_measure_fails_on_its_own_when_it_crosses_its_mark() {
    let mut cases: Vec<(&str, Box<dyn Fn(&mut CategoryFigures)>)> = Vec::new();
    cases.push(("top-token share", Box::new(|c| c.top_token_share = 0.9539)));
    cases.push(("largest error", Box::new(|c| c.largest_error = 15.47)));
    cases.push(("median error", Box::new(|c| c.median_error = 0.947)));
    cases.push(("mean KL", Box::new(|c| c.mean_kl = 2.37e-2)));
    cases.push(("largest KL", Box::new(|c| c.largest_kl = 1.54)));
    for (measure, change) in cases {
        let mut e = english();
        change(&mut e);
        let card = replacing(e).score(&Marks::alpha1());
        let failed: Vec<_> = card.checks().iter().filter(|c| c.status == Status::Fail).collect();
        assert_eq!(failed.len(), 1, "{measure}: {}", card.render());
        assert!(failed[0].subject.contains("english") && failed[0].subject.contains(measure), "{measure}: {:?}", failed[0]);
        assert!(!card.passed());
    }
    // exactly at a mark is a pass: the marks are "at least" and "within"
    let mut e = english();
    e.largest_error = 15.46;
    e.top_token_share = 0.9540;
    assert!(replacing(e).score(&Marks::alpha1()).passed());
}

#[test]
fn thai_at_the_rules_1_0000_is_met_and_one_position_in_214_is_still_within_0_995() {
    let thai = |share| CategoryFigures { category: "thai".into(), top_token_share: share, largest_error: 9.0, median_error: 0.3, mean_kl: 5e-3, largest_kl: 0.15 };
    assert!(replacing(thai(1.0)).score(&Marks::alpha1()).passed());
    assert!(replacing(thai(213.0 / 214.0)).score(&Marks::alpha1()).passed());
    assert!(!replacing(thai(0.99)).score(&Marks::alpha1()).passed());
}

#[test]
fn a_category_without_marks_fails_and_a_marked_category_that_is_absent_fails_s5() {
    let mut odd = english();
    odd.category = "emoji".into();
    let card = observed(vec![odd]).score(&Marks::alpha1());
    let text = card.render();
    assert!(!card.passed(), "{text}");
    assert!(text.contains("emoji") && text.contains("no mark"), "{text}");
    assert!(text.contains("thai") && text.contains("missing"), "a category with marks and no result is a failure (S-5): {text}");
}

#[test]
fn s18_allows_a_difference_only_where_the_reference_was_closer_than_the_margin() {
    let g = |gap: f64, margin: f64, differs: bool| GreedyFigure { prompt: "p".into(), category: "code".into(), differs, gap, margin };
    let mut o = observed(all_categories());
    o.greedy = vec![g(f64::NAN, 14.0, false), g(1.14, 14.336, true)];
    assert!(o.score(&Marks::alpha1()).passed());
    o.greedy = vec![g(15.0, 14.336, true)];
    let card = o.score(&Marks::alpha1());
    assert!(!card.passed() && card.render().contains("S-18"), "{}", card.render());
    o.greedy = vec![g(f64::NAN, 14.336, true)];
    assert!(!o.score(&Marks::alpha1()).passed(), "a difference whose gap is not stored cannot be excused");
}

#[test]
fn s11_has_no_difference_allowed_and_not_running_it_is_not_a_pass() {
    let mut o = observed(all_categories());
    o.conversations = Some(ConversationFigure { records: 116, text_differences: 0, id_differences: 1, ids_checked: true });
    assert!(!o.score(&Marks::alpha1()).passed());
    o.conversations = Some(ConversationFigure { records: 116, text_differences: 0, id_differences: 0, ids_checked: false });
    let card = o.score(&Marks::alpha1());
    assert!(card.checks().iter().any(|c| c.id == "S-11" && c.status == Status::NotRun), "{}", card.render());
    o.conversations = None;
    assert!(observed(all_categories()).score(&Marks::alpha1()).passed());
    assert!(o.score(&Marks::alpha1()).checks().iter().any(|c| c.id == "S-11" && c.status == Status::NotRun));
}

#[test]
fn s6_and_fr28_are_exact_and_a_prompt_not_run_is_named_as_not_run() {
    let mut o = observed(all_categories());
    o.s6 = vec![("a".into(), true), ("b".into(), true)];
    o.s6_not_run = vec!["long-32k-gemma".into()];
    o.fr28 = Some(true);
    let card = o.score(&Marks::alpha1());
    assert!(card.passed(), "{}", card.render());
    let text = card.render();
    assert!(text.contains("long-32k-gemma") && text.contains("not run"), "{text}");
    o.s6 = vec![("a".into(), true), ("b".into(), false)];
    assert!(!o.score(&Marks::alpha1()).passed());
    o.s6 = vec![("a".into(), true)];
    o.fr28 = Some(false);
    assert!(!o.score(&Marks::alpha1()).passed());
}

#[test]
fn s19_has_no_mark() {
    let card = observed(all_categories()).score(&Marks::alpha1());
    assert!(!card.checks().iter().any(|c| c.id == "S-19"));
    assert!(card.render().contains("S-19") && card.render().contains("reported only"), "{}", card.render());
}

#[test]
fn the_stored_sweep_report_is_re_scored_without_rerunning_it() {
    let report = std::fs::read_to_string(root().join("docs/references/quality-real-sweep-report.txt")).unwrap();
    let notes = std::fs::read_to_string(root().join("docs/references/sweep-s6-fr28.txt")).unwrap();
    let o = Observed::from_text(&report, Some(&notes)).unwrap();
    assert_eq!(o.categories.len(), 6);
    assert_eq!(o.greedy.len(), 13);
    assert_eq!(o.greedy.iter().filter(|g| g.differs).count(), 5);
    assert_eq!(o.conversations.as_ref().map(|c| c.records), Some(116));
    assert_eq!(o.s6.len(), 12);
    assert!(o.s6.iter().all(|(_, same)| *same));
    assert_eq!(o.s6_not_run, vec!["long-32k-gemma".to_string()]);
    assert_eq!(o.fr28, Some(true));
    let card = o.score(&Marks::alpha1());
    assert!(card.passed(), "{}", card.render());
    // the control: a figure of the stored report made worse than its mark is caught
    let worse = report.replacen("7.7285", "16.0000", 1);
    assert_ne!(worse, report);
    let card = Observed::from_text(&worse, Some(&notes)).unwrap().score(&Marks::alpha1());
    assert!(!card.passed() && card.render().contains("largest error"), "{}", card.render());
    // and a text that is not a report is refused, not scored as empty
    assert!(Observed::from_text("hello", None).is_err());
}

// ---- the alpha.4 marks (plan §7, Phase 26): English share at least 0.93, Thai at least 0.95; the rest are alpha.1's ----

#[test]
fn the_alpha4_marks_loosen_only_the_english_and_thai_shares_and_thais_median_and_mean_kl() {
    let (a1, a4) = (Marks::alpha1(), Marks::alpha4());
    assert_eq!(a4.name(), "alpha4");
    assert_eq!(a1.name(), "alpha1");
    assert_eq!(a4.category("english").unwrap().top_token_floor, 0.93);
    assert_eq!(a4.category("thai").unwrap().top_token_floor, 0.95);
    for m in a1.categories() {
        let n = a4.category(m.category).unwrap();
        if m.category != "english" && m.category != "thai" && m.category != "code" {
            assert_eq!(n.top_token_floor, m.top_token_floor, "{}", m.category);
        }
        // the other changes: Thai's median logit error and mean KL, from the first measurement on the reordered kernels
        // and code's share floor, mean KL and largest KL, set after the Phase 30 run (plan §7 item 1a)
        let (median, kl, largest_kl) = match m.category {
            "thai" => (1.50, 2.10e-2, m.largest_kl),
            "code" => (m.median_error, 6.2e-2, 11.0),
            _ => (m.median_error, m.mean_kl, m.largest_kl),
        };
        assert_eq!((n.largest_error, n.median_error, n.mean_kl, n.largest_kl), (m.largest_error, median, kl, largest_kl), "{}", m.category);
        if m.category == "code" {
            assert_eq!(n.top_token_floor, 0.94);
        }
    }
    assert!(Marks::named("alpha4").is_some() && Marks::named("alpha1").is_some() && Marks::named("alpha9").is_none());
}

#[test]
fn a_share_between_the_old_and_new_floors_fails_alpha1_and_passes_alpha4() {
    let mut e = english();
    e.top_token_share = 0.94;
    let mut t = all_categories().into_iter().find(|c| c.category == "thai").unwrap();
    t.top_token_share = 0.96;
    for (c, name) in [(e, "english"), (t, "thai")] {
        assert!(!replacing(c.clone()).score(&Marks::alpha1()).passed(), "{name} under alpha1");
        assert!(replacing(c).score(&Marks::alpha4()).passed(), "{name} under alpha4");
    }
}

#[test]
fn below_the_alpha4_floors_the_share_still_fails() {
    let mut e = english();
    e.top_token_share = 0.92;
    let card = replacing(e).score(&Marks::alpha4());
    assert!(!card.passed());
    let mut t = all_categories().into_iter().find(|c| c.category == "thai").unwrap();
    t.top_token_share = 0.94;
    assert!(!replacing(t).score(&Marks::alpha4()).passed());
}

#[test]
fn the_scorecard_names_the_marks_it_used() {
    assert!(observed(all_categories()).score(&Marks::alpha4()).render().contains("alpha.4 marks"));
    assert!(observed(all_categories()).score(&Marks::alpha1()).render().contains("alpha.1 marks"));
}

#[test]
fn the_stored_alpha3_report_passes_the_alpha4_marks() {
    let text = std::fs::read_to_string(root().join("docs/references/alpha3-quality-report.txt")).expect("the stored alpha.3 report");
    let card = Observed::from_text(&text, None).unwrap().score(&Marks::alpha4());
    assert!(card.passed(), "{}", card.render());
}

#[test]
fn the_stored_alpha4_report_passes_the_alpha4_marks_with_the_code_floors_set_after_the_run() {
    // plan §7 item 1a: the code category fell under its alpha.1 floors on the first measurement of the new kernels, and the
    // lead set its floors by the old rule (about twice the worst measured): 0.94, 6.2e-2 and 11
    let text = std::fs::read_to_string(root().join("docs/references/alpha4-quality-report.txt")).expect("the stored alpha.4 report");
    let card = Observed::from_text(&text, None).unwrap().score(&Marks::alpha4());
    assert!(card.passed(), "{}", card.render());
    // and the floors still bite: the alpha.1 code floors are not what passes
    let strict = Observed::from_text(&text, None).unwrap().score(&Marks::alpha1());
    assert!(!strict.passed());
}
