//! Speculation through the built binary (FR-77, FR-80, FR-81, S-8, Spec §9, §14): the two options and
//! their validation, a pair that fails the check, the statistics line, standard output holding text only,
//! output equal at every verbosity level, and the round events. Most tests run the 135M-Instruct model as
//! its own drafter (a pair by construction: fast, every proposal accepted); the one real-pair test is the
//! 360M-Instruct drafted by the 135M-Instruct, with `k` of 4.

mod common;

use std::time::Duration;

use common::{root, run, Run};

fn dir(id: &str) -> String {
    let dir = root().join("models").join(id);
    assert!(dir.exists(), "{}: missing; run `cd oracle && uv run python download.py {id}`", dir.display());
    dir.to_str().unwrap().to_owned()
}

const PROMPT: &str = "The capital of France is";

/// `generate` on `target` with `extra` options and the prompt.
fn generate_on(target: &str, extra: &[&str]) -> Run {
    let model = dir(target);
    let mut args = vec!["generate", "--model", &model];
    args.extend(extra);
    args.push(PROMPT);
    run(&args, None)
}

/// `generate` on the 135M-Instruct with itself as the drafter.
fn selfpair(extra: &[&str]) -> Run {
    let drafter = dir("smollm2-135m-instruct");
    let mut args = vec!["--draft-model", &drafter];
    args.extend(extra);
    generate_on("smollm2-135m-instruct", &args)
}

fn plain(extra: &[&str]) -> Run {
    generate_on("smollm2-135m-instruct", extra)
}

fn assert_error(r: &Run, names: &[&str]) {
    assert_eq!(r.code, 1, "{}", r.stderr);
    assert!(r.stdout.is_empty(), "standard output: {:?}", String::from_utf8_lossy(&r.stdout));
    assert!(r.stderr.starts_with("error: "), "{}", r.stderr);
    for name in names {
        assert!(r.stderr.contains(name), "{name:?} not in {:?}", r.stderr);
    }
}

/// The value after `label` on the stats line that starts with `speculation:`.
fn speculation_line(r: &Run) -> String {
    r.stderr.lines().find(|l| l.starts_with("speculation:")).unwrap_or_else(|| panic!("no speculation line: {}", r.stderr)).to_owned()
}

fn after<'a>(line: &'a str, label: &str) -> &'a str {
    let at = line.find(label).unwrap_or_else(|| panic!("{label:?} not in {line:?}")) + label.len();
    line[at..].trim_start().split([',', ' ']).next().unwrap()
}

// FR-80, FR-73, FR-20: with a draft model the command speculates, and its standard output is exactly the
// text the target alone writes (greedy), with nothing on standard error at the default level.
#[test]
fn fr80_fr73_a_draft_model_does_not_change_the_text() {
    let alone = plain(&["--max-new-tokens", "40"]);
    assert_eq!(alone.code, 0, "{}", alone.stderr);
    assert!(!alone.stdout.is_empty());
    for k in [None, Some("1"), Some("4"), Some("16")] {
        let mut args = vec!["--max-new-tokens", "40"];
        if let Some(k) = k {
            args.extend(["--draft-length", k]);
        }
        let r = selfpair(&args);
        assert_eq!(r.code, 0, "k={k:?}: {}", r.stderr);
        assert_eq!(r.stdout, alone.stdout, "k={k:?}");
        assert_eq!(r.stderr, "", "k={k:?}");
    }
}

// FR-80, FR-55: --weights applies to both models; the int8 text with a drafter equals the int8 text alone.
#[test]
fn fr80_weights_and_threads_apply_to_both_models() {
    let alone = plain(&["--max-new-tokens", "24", "--weights", "int8", "--threads", "3"]);
    let r = selfpair(&["--max-new-tokens", "24", "--weights", "int8", "--threads", "3", "--draft-length", "3"]);
    assert_eq!((alone.code, r.code), (0, 0), "{}{}", alone.stderr, r.stderr);
    assert_eq!(r.stdout, alone.stdout);
    // -v shows both models loaded with the weight format and thread count asked for.
    let v = selfpair(&["--max-new-tokens", "4", "--weights", "int8", "--threads", "3", "-v"]);
    let loaded: Vec<&str> = v.stderr.lines().filter(|l| l.contains("model loaded")).collect();
    assert_eq!(loaded.len(), 2, "{}", v.stderr);
    for line in loaded {
        assert!(line.contains(" threads=3") && line.contains("weights=Int8"), "{line}");
    }
}

// FR-77, Spec §9: a draft length outside 1 to 16 is an error exit naming the option and the value, before
// the models are loaded; a value that is not a whole number is a usage error.
#[test]
fn fr77_a_draft_length_outside_the_range_is_rejected_naming_the_option_and_value() {
    for bad in ["0", "17", "100"] {
        let r = selfpair(&["--max-new-tokens", "4", "--draft-length", bad, "-v"]);
        assert_error(&r, &["--draft-length", bad, "16"]);
        assert!(!r.stderr.contains("model loaded"), "rejected only after loading: {}", r.stderr);
        assert!(r.elapsed < Duration::from_secs(5), "{bad}: took {:?}", r.elapsed);
    }
    for bad in ["many", "-1", "2.5"] {
        let r = selfpair(&["--max-new-tokens", "4", "--draft-length", bad]);
        assert_eq!(r.code, 2, "{bad}: {}", r.stderr);
        assert!(r.stdout.is_empty());
    }
}

// FR-80, Spec §9: --draft-length without --draft-model is a usage error naming both options.
#[test]
fn fr80_draft_length_alone_is_a_usage_error_naming_both_options() {
    let r = generate_on("smollm2-135m-instruct", &["--max-new-tokens", "4", "--draft-length", "4"]);
    assert_eq!(r.code, 2, "{}", r.stderr);
    assert!(r.stdout.is_empty());
    assert!(r.stderr.contains("--draft-length") && r.stderr.contains("--draft-model"), "{}", r.stderr);
}

// FR-80, §2.2: the chat command takes neither option in this release.
#[test]
fn fr80_chat_takes_neither_option() {
    let model = dir("smollm2-135m-instruct");
    for option in [["--draft-model", model.as_str()], ["--draft-length", "4"]] {
        let r = run(&["chat", "--model", &model, option[0], option[1]], Some(b""));
        assert_eq!(r.code, 2, "{option:?}: {}", r.stderr);
        assert!(r.stdout.is_empty());
    }
}

// FR-71, FR-12, Spec §9: a pair that fails the check exits with code 1 and the message of FR-12, naming
// what differs and both directories, before either model's weights are read (no "model loaded" at -v, and
// quickly), with nothing on standard output.
#[test]
fn fr71_fr12_a_pair_that_fails_the_check_is_rejected_before_any_weights_load() {
    // The base model and the instruct model are not a pair (here their end-of-sequence IDs differ, 0 and 2).
    let drafter = dir("smollm2-135m");
    let model = dir("smollm2-135m-instruct");
    let r = run(&["generate", "--model", &model, "--max-new-tokens", "4", "--draft-model", &drafter, "-v", PROMPT], None);
    assert_error(&r, &["eos_token_id", "--draft-model", &drafter, "--model", &model]);
    assert!(!r.stderr.contains("model loaded"), "weights were read: {}", r.stderr);
    assert!(r.elapsed < Duration::from_secs(3), "took {:?}", r.elapsed);
    // Another family: the vocabulary size differs.
    let qwen = dir("qwen2.5-0.5b-instruct");
    let r = run(&["generate", "--model", &model, "--max-new-tokens", "4", "--draft-model", &qwen, PROMPT], None);
    assert_error(&r, &["vocab_size"]);
    // A drafter directory that does not exist is named.
    let r = run(&["generate", "--model", &model, "--max-new-tokens", "4", "--draft-model", "/nonexistent-drafter", PROMPT], None);
    assert_error(&r, &["/nonexistent-drafter"]);
}

// FR-18, FR-78: a request beyond the context is rejected before any computation, speculation or not.
#[test]
fn fr78_a_request_beyond_the_context_is_rejected_with_a_draft_model() {
    let r = selfpair(&["--max-new-tokens", "100000"]);
    assert_error(&r, &["100000", "8192"]);
}

// FR-81, FR-21, Spec §9: --stats adds one line on standard error with the drafter, k, rounds, proposals,
// acceptances, the acceptance rate and the tokens per target pass; standard output is unchanged.
#[test]
fn fr81_stats_report_the_speculation_on_standard_error() {
    let alone = plain(&["--max-new-tokens", "33"]);
    let r = selfpair(&["--max-new-tokens", "33", "--draft-length", "4", "--stats"]);
    assert_eq!(r.code, 0, "{}", r.stderr);
    assert_eq!(r.stdout, alone.stdout);
    assert!(r.stderr.lines().any(|l| l.starts_with("model load:")), "{}", r.stderr);
    let line = speculation_line(&r);
    assert!(line.contains(&dir("smollm2-135m-instruct")), "{line}");
    assert_eq!(after(&line, "k "), "4", "{line}");
    // 32 tokens after the first: a drafter equal to the target is accepted on every proposal, so 7 rounds
    // of 4 proposals and the token after them commit 5 each (35 > 32: the last round proposes fewer).
    let n = |label: &str| -> usize { after(&line, label).parse().unwrap_or_else(|_| panic!("{label} in {line}")) };
    assert!(n("rounds ") >= 7 && n("rounds ") <= 8, "{line}");
    assert_eq!(n("accepted "), n("proposed "), "{line}");
    let acceptance: f64 = after(&line, "acceptance ").parse().unwrap();
    assert!((acceptance - 1.0).abs() < 1e-9, "{line}");
    let per_pass: f64 = after(&line, "tokens per pass ").parse().unwrap();
    assert!(per_pass > 4.0 && per_pass <= 5.0, "{line}");
    // Without a draft model there is no speculation line.
    let no = plain(&["--max-new-tokens", "4", "--stats"]);
    assert!(!no.stderr.contains("speculation:"), "{}", no.stderr);
}

// FR-76, FR-28, Spec §9: sampled speculation reports its seed before the text, replays for the seed and
// differs for another; without a seed one is taken from the clock and printed, as for any sampled run.
#[test]
fn fr76_fr28_sampled_speculation_reports_its_seed_and_replays() {
    let args = |seed: &'static str| ["--max-new-tokens", "30", "--temperature", "1", "--top-k", "40", "--seed", seed];
    let a = selfpair(&args("7"));
    let b = selfpair(&args("7"));
    let c = selfpair(&args("8"));
    assert_eq!((a.code, b.code, c.code), (0, 0, 0), "{}", a.stderr);
    assert!(!a.stdout.is_empty());
    assert_eq!(a.stdout, b.stdout);
    assert_ne!(a.stdout, c.stdout);
    assert!(a.stderr.lines().any(|l| l == "seed: 7"), "{}", a.stderr);
    let clock = selfpair(&["--max-new-tokens", "6", "--temperature", "1"]);
    assert_eq!(clock.code, 0, "{}", clock.stderr);
    assert!(clock.stderr.lines().any(|l| l.starts_with("seed: ")), "{}", clock.stderr);
    // Replay with the printed seed.
    let seed = clock.stderr.lines().find_map(|l| l.strip_prefix("seed: ")).unwrap().to_owned();
    let again = selfpair(&["--max-new-tokens", "6", "--temperature", "1", "--seed", &seed]);
    assert_eq!(again.stdout, clock.stdout);
    // An invalid sampling setting is rejected naming it, as without a draft model.
    assert_error(&selfpair(&["--max-new-tokens", "4", "--temperature", "1", "--top-p", "0"]), &["top"]);
}

// S-8, FR-81, FR-20: standard output is byte-identical at the default level, -v, -vv and -vvv, for greedy
// and for sampled speculation, and the default level writes nothing to standard error.
#[test]
fn s8_fr81_speculation_output_is_identical_at_every_level() {
    for sampling in [&["--max-new-tokens", "12"][..], &["--max-new-tokens", "12", "--temperature", "1", "--seed", "3"][..]] {
        let outs: Vec<Run> = ["", "-v", "-vv", "-vvv"]
            .iter()
            .map(|flag| {
                let mut args = sampling.to_vec();
                args.extend(["--draft-length", "3"]);
                if !flag.is_empty() {
                    args.push(flag);
                }
                let r = selfpair(&args);
                assert_eq!(r.code, 0, "{flag}: {}", r.stderr);
                r
            })
            .collect();
        assert!(!outs[0].stdout.is_empty());
        for (flag, r) in ["-v", "-vv", "-vvv"].iter().zip(&outs[1..]) {
            assert_eq!(r.stdout, outs[0].stdout, "{flag} {sampling:?}");
        }
        assert!(outs[0].stderr.is_empty() || outs[0].stderr == "seed: 3\n", "{}", outs[0].stderr);
    }
}

/// The value of `name=` on a formatted log line, up to the next space.
fn field<'a>(line: &'a str, name: &str) -> Option<&'a str> {
    let at = line.find(&format!(" {name}="))? + name.len() + 2;
    Some(line[at..].split(' ').next().unwrap())
}

// FR-81, Spec §14: -v names the seed, k and the speculation statistics in the run summary and shows both
// models loaded; -vv gives one `round{n}` span and one event per round with its proposals, the number
// accepted, the round's own token and its kind and time; -vvv adds the layers of the drafter's steps and
// of the verify pass.
#[test]
fn fr81_each_level_shows_the_speculation_it_promises() {
    let base = ["--max-new-tokens", "12", "--draft-length", "3", "--temperature", "1", "--seed", "5"];
    let with = |flag: &str| {
        let mut args = base.to_vec();
        args.push(flag);
        let r = selfpair(&args);
        assert_eq!(r.code, 0, "{flag}: {}", r.stderr);
        r
    };
    let (v, vv, vvv) = (with("-v"), with("-vv"), with("-vvv"));
    assert_eq!(v.stderr.lines().filter(|l| l.contains("model loaded")).count(), 2, "{}", v.stderr);
    let summary = v.stderr.lines().find(|l| l.contains("run summary")).unwrap_or_else(|| panic!("{}", v.stderr));
    assert_eq!(field(summary, "generated_tokens"), Some("12"), "{summary}");
    assert_eq!(field(summary, "draft_length"), Some("3"), "{summary}");
    assert_eq!(field(summary, "seed"), Some("5"), "{summary}");
    for name in ["rounds", "proposed", "accepted", "tokens_per_pass", "acceptance"] {
        assert!(field(summary, name).is_some(), "{name} missing: {summary}");
    }
    assert!(!v.stderr.contains(" DEBUG ") && !v.stderr.contains(" TRACE "), "{}", v.stderr);

    let rounds = field(summary, "rounds").unwrap().parse::<usize>().unwrap();
    let events: Vec<&str> = vv.stderr.lines().filter(|l| l.contains(" DEBUG ") && l.contains(": round proposals=")).collect();
    assert_eq!(events.len(), rounds, "{}", vv.stderr);
    for (i, e) in events.iter().enumerate() {
        assert!(e.contains(&format!(" generate:round{{n={}}}: ", i + 1)), "{e}");
        for name in ["proposals", "accepted", "own", "kind", "round_ms"] {
            assert!(field(e, name).is_some(), "{name} missing: {e}");
        }
        assert!(matches!(field(e, "kind"), Some("\"correction\"" | "\"after_all_proposals\"")), "{e}");
    }
    assert!(!vv.stderr.contains(" TRACE "));
    // -vvv: layer events inside the verify pass and inside a drafter step: both are spans of the round.
    assert!(vvv.stderr.contains(":round{n=1}:verify{rows=") && vvv.stderr.contains(":layer{idx=0}"), "{}", vvv.stderr);
    assert!(vvv.stderr.lines().any(|l| l.contains(" TRACE ") && l.contains(":round{n=1}:step{pos=") && l.contains(":layer{idx=")), "{}", vvv.stderr);
}

// FR-81: the same log goes to --log-file, leaving standard error empty.
#[test]
fn fr81_the_log_file_takes_the_round_events() {
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("cli-spec-log.txt");
    let _ = std::fs::remove_file(&path);
    let log = path.to_str().unwrap();
    let r = selfpair(&["--max-new-tokens", "8", "-vv", "--log-file", log]);
    assert_eq!(r.code, 0, "{}", r.stderr);
    assert_eq!(r.stderr, "");
    let written = std::fs::read_to_string(&path).unwrap();
    assert!(written.contains("round{n=1}") && written.contains("run summary"), "{written}");
}

// S-14 through the command, FR-82, Spec §9, M37: the real pair. The 360M-Instruct drafted by the
// 135M-Instruct writes exactly the text the 360M-Instruct writes alone (greedy, f32, k of 4, 24 tokens),
// with speculation statistics on standard error. The fast tier's one real-pair smoke of this phase.
#[test]
fn s14_the_real_pair_through_the_command_writes_the_targets_own_text() {
    let drafter = dir("smollm2-135m-instruct");
    let alone = generate_on("smollm2-360m-instruct", &["--max-new-tokens", "24"]);
    let spec = generate_on("smollm2-360m-instruct", &["--max-new-tokens", "24", "--draft-model", &drafter, "--draft-length", "4", "--stats"]);
    assert_eq!((alone.code, spec.code), (0, 0), "{}{}", alone.stderr, spec.stderr);
    assert!(!alone.stdout.is_empty());
    assert_eq!(spec.stdout, alone.stdout);
    let line = speculation_line(&spec);
    let per_pass: f64 = after(&line, "tokens per pass ").parse().unwrap();
    assert!((1.0..=5.0).contains(&per_pass), "{line}");
}
