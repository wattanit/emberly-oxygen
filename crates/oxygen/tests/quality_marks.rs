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
