//! The task check (plan tasks 18.1 to 18.3; S-20, FR-102, FR-7, FR-3): the task file is well formed and every task
//! has an answer, the matcher accepts and rejects what it should, a scripted run is scored and reported, and the
//! scorecard names the release it was not run in.

use std::path::PathBuf;

use emberly_oxygen::quality::tasks::{matches, normalize, run, Answer, Task, TaskSet, MAX_NEW_TOKENS};

fn file() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../oracle/tasks.json")
}

fn task(accept: &[&str], unordered: bool, case_sensitive: bool) -> Task {
    Task { id: "t".into(), kind: "fact".into(), system: None, user: "q".into(), accept: accept.iter().map(|s| s.to_string()).collect(), unordered, case_sensitive, max_new_tokens: 8 }
}

#[test]
fn s20_the_task_file_has_about_forty_tasks_of_every_kind_each_with_an_answer_and_a_token_limit() {
    let set = TaskSet::load(&file()).unwrap();
    assert!((38..=44).contains(&set.tasks.len()), "{} tasks", set.tasks.len());
    for kind in ["arithmetic", "fact", "thai", "code", "format", "list"] {
        assert!(set.tasks.iter().filter(|t| t.kind == kind).count() >= 5, "{kind}");
    }
    let mut ids: Vec<_> = set.tasks.iter().map(|t| t.id.clone()).collect();
    ids.sort();
    ids.dedup();
    assert_eq!(ids.len(), set.tasks.len(), "unique ids");
    for t in &set.tasks {
        assert!(!t.accept.is_empty() && t.accept.iter().all(|a| !a.trim().is_empty()), "{} has an answer", t.id);
        assert!(t.max_new_tokens >= 1 && t.max_new_tokens <= MAX_NEW_TOKENS, "{}", t.id);
        // the file's own answers are what its matcher accepts
        for a in &t.accept {
            assert!(matches(t, a), "{}: the answer `{a}` is not accepted by the matcher", t.id);
        }
    }
    // the Thai tasks are Thai, and at least one answer is Thai
    let thai: Vec<_> = set.tasks.iter().filter(|t| t.kind == "thai").collect();
    assert!(thai.iter().all(|t| t.user.chars().any(|c| ('\u{0e00}'..='\u{0e7f}').contains(&c))));
    assert!(thai.iter().any(|t| t.accept.iter().any(|a| a.chars().any(|c| ('\u{0e00}'..='\u{0e7f}').contains(&c)))));
}

#[test]
fn s20_a_malformed_task_file_is_refused_with_the_task_named() {
    let dir = std::env::temp_dir().join(format!("oxygen-tasks-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let write = |name: &str, body: &str| {
        let p = dir.join(name);
        std::fs::write(&p, body).unwrap();
        p
    };
    let err = |p: PathBuf| TaskSet::load(&p).unwrap_err().to_string();
    assert!(err(write("none.json", r#"{"tasks":[{"id":"a","kind":"fact","user":"q","accept":[]}]}"#)).contains("task a has no answer"));
    assert!(err(write("kind.json", r#"{"tasks":[{"id":"a","kind":"poem","user":"q","accept":["x"]}]}"#)).contains("unknown kind `poem`"));
    assert!(err(write("long.json", r#"{"tasks":[{"id":"a","kind":"fact","user":"q","accept":["x"],"max_new_tokens":500}]}"#)).contains("max_new_tokens 500"));
    assert!(err(write("twice.json", r#"{"tasks":[{"id":"a","kind":"fact","user":"q","accept":["x"]},{"id":"a","kind":"fact","user":"q","accept":["x"]}]}"#)).contains("two tasks are called a"));
    assert!(err(dir.join("missing.json")).contains("missing.json"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn s20_the_matcher_accepts_the_answer_however_it_is_dressed_and_rejects_a_different_one() {
    let t = task(&["42"], false, false);
    for ok in ["42", " 42 ", "42.", "**42**", "\"42\"", "42\n"] {
        assert!(matches(&t, ok), "`{ok}`");
    }
    for bad in ["43", "42 apples", "The answer is 42", "", "4 2"] {
        assert!(!matches(&t, bad), "`{bad}`");
    }
    // case: folded unless the task is about it
    assert!(matches(&task(&["paris"], false, false), "Paris."));
    assert!(matches(&task(&["DONE"], false, true), "DONE"));
    assert!(!matches(&task(&["DONE"], false, true), "done"));
    // white space and the space around commas do not matter, a missing comma does
    assert!(matches(&task(&["monday, tuesday, wednesday"], false, false), "Monday,Tuesday,  Wednesday"));
    assert!(!matches(&task(&["monday, tuesday, wednesday"], false, false), "monday tuesday wednesday"));
    assert!(matches(&task(&["0 1 2"], false, false), "0\n1\n2"));
    // an unordered list is a set: any order, but not a missing or an extra item
    let seasons = task(&["spring, summer, autumn, winter", "spring, summer, fall, winter"], true, false);
    assert!(matches(&seasons, "Winter, Summer, Fall, Spring"));
    assert!(matches(&seasons, "autumn\nwinter\nspring\nsummer"));
    assert!(!matches(&seasons, "spring, summer, winter"));
    assert!(!matches(&seasons, "spring, summer, autumn, winter, monsoon"));
    // Thai text is compared as written
    assert!(matches(&task(&["กรุงเทพมหานคร", "กรุงเทพ"], false, false), "กรุงเทพ"));
    assert!(!matches(&task(&["กรุงเทพมหานคร"], false, false), "เชียงใหม่"));
    assert_eq!(normalize("  A  b\n", false), "a b");
}

#[test]
fn s20_a_scripted_run_is_scored_per_task_and_per_kind_and_reports_what_was_cut_and_the_verdict() {
    let set = TaskSet::load(&file()).unwrap();
    // answer the first half right, the arithmetic ones wrong on purpose, cut one, refuse one
    let n = set.tasks.len();
    let mut i = 0;
    let report = run(&set, &mut |t| {
        i += 1;
        match i {
            3 => Ok(Answer { text: "I think the answer is".into(), cut: true }),
            5 => Err("a conversation of 99 tokens does not fit".into()),
            _ if i <= n / 2 && t.kind != "arithmetic" => Ok(Answer { text: t.accept[0].clone(), cut: false }),
            _ => Ok(Answer { text: "no idea".into(), cut: false }),
        }
    });
    assert_eq!(report.outcomes.len(), n);
    let arithmetic = report.by_kind().into_iter().find(|k| k.0 == "arithmetic").unwrap();
    assert_eq!((arithmetic.1, arithmetic.2), (0, 8));
    let correct = report.outcomes.iter().filter(|o| o.correct).count();
    assert_eq!(report.correct(), correct);
    assert!(correct > 0 && correct < n);
    let text = report.render();
    assert!(text.contains(&format!("answered correctly: {correct} of {n}")), "{text}");
    assert!(text.contains("cut at the token limit: 1"), "{text}");
    assert!(text.contains("WRONG (cut at the token limit)") && text.contains("ERROR") && text.contains("does not fit"), "{text}");
    assert!(text.contains("arithmetic: 0 of 8"), "{text}");
    assert!(text.contains("FAIL    S-20  task agreement: ") && text.contains("(mark: at least 95%)"), "{text}");
}

#[test]
fn s17_the_scorecard_names_the_release_a_check_was_not_run_in_and_not_alpha_one() {
    let src = std::fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/quality/marks.rs")).unwrap();
    assert!(!src.contains("not run in alpha.1"), "the release is not hard-coded");
    assert!(src.contains("not run in this release ({})"));
}

#[test]
fn s20_the_mark_is_95_percent_of_the_tasks_38_of_40_pass_37_fail_and_none_run_is_no_pass() {
    use emberly_oxygen::quality::tasks::{meets_s20, S20_MARK_PERCENT};
    assert_eq!(S20_MARK_PERCENT, 95);
    assert!(meets_s20(40, 40) && meets_s20(39, 40) && meets_s20(38, 40));
    assert!(!meets_s20(37, 40) && !meets_s20(0, 40) && !meets_s20(0, 0));
    // other sizes: 19 of 20 is 95%, 18 of 20 is not
    assert!(meets_s20(19, 20) && !meets_s20(18, 20));
}

#[test]
fn s20_a_stored_report_with_the_task_check_gets_an_s20_line_in_its_scorecard() {
    use emberly_oxygen::quality::{Marks, Observed};
    let report = std::fs::read_to_string(std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../docs/references/alpha3-quality-report.txt")).unwrap();
    let card = Observed::from_text(&report, None).unwrap().score(&Marks::alpha1()).render();
    assert!(card.contains("PASS    S-20  task agreement: 40 of 40 (at least 95%)"), "{card}");
    // the same report with 3 misses fails the mark and the scorecard
    let worse = report.replace("answered correctly: 40 of 40", "answered correctly: 37 of 40");
    let card = Observed::from_text(&worse, None).unwrap().score(&Marks::alpha1());
    assert!(card.render().contains("FAIL    S-20  task agreement: 37 of 40") && !card.passed());
}
