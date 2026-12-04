//! Chat with a drafter through the built binary (FR-84 to FR-87, FR-81, S-8, S-16, Spec §9, §14): the
//! options and their validation, a pair that fails the check before any weights load, standard output
//! holding the replies and nothing else, the statistics per turn, greedy chat equal to chat without a
//! drafter, a seeded chat that replays, and the log. Most tests run the 135M-Instruct as its own drafter
//! (a pair by construction: fast, every proposal accepted); one is the real pair, the 360M-Instruct drafted
//! by the 135M-Instruct, and one a Qwen2.5 chat drafted by itself.

mod common;

use std::time::Duration;

use common::{root, run, Run};

fn dir(id: &str) -> String {
    let dir = root().join("models").join(id);
    assert!(dir.exists(), "{}: missing; run `cd oracle && uv run python download.py {id}`", dir.display());
    dir.to_str().unwrap().to_owned()
}

const SMOL: &str = "smollm2-135m-instruct";
const TURNS: &str = "What is the capital of France?\nAnd of Italy?\nThanks. What about Spain?\n";

/// `chat` on `target` with `extra` options, the turns on standard input.
fn chat_on(target: &str, extra: &[&str], input: &str) -> Run {
    let model = dir(target);
    let mut args = vec!["chat", "--model", &model];
    args.extend(extra);
    run(&args, Some(input.as_bytes()))
}

/// The 135M-Instruct chatting with itself as the drafter.
fn selfpair(extra: &[&str], input: &str) -> Run {
    let drafter = dir(SMOL);
    let mut args = vec!["--draft-model", &drafter];
    args.extend(extra);
    chat_on(SMOL, &args, input)
}

fn plain(extra: &[&str], input: &str) -> Run {
    chat_on(SMOL, extra, input)
}

fn assert_error(r: &Run, names: &[&str]) {
    assert_eq!(r.code, 1, "{}", r.stderr);
    assert!(r.stdout.is_empty(), "standard output: {:?}", String::from_utf8_lossy(&r.stdout));
    assert!(r.stderr.starts_with("error: "), "{}", r.stderr);
    for name in names {
        assert!(r.stderr.contains(name), "{name:?} not in {:?}", r.stderr);
    }
}

fn lines_starting(r: &Run, prefix: &str) -> usize {
    r.stderr.lines().filter(|l| l.trim_start_matches("> ").starts_with(prefix)).count()
}

const GREEDY: [&str; 4] = ["--temperature", "0", "--max-new-tokens", "24"];

// FR-84, FR-77, Spec §9: `--draft-length` alone is a usage error naming both options; a value outside
// 1 to 16 is exit code 1 naming the option and the value, before any model loads; a value that is not a
// whole number is a usage error.
#[test]
fn fr84_the_draft_length_is_validated_like_the_generate_commands() {
    let model = dir(SMOL);
    let r = run(&["chat", "--model", &model, "--draft-length", "4"], Some(b""));
    assert_eq!(r.code, 2, "{}", r.stderr);
    assert!(r.stdout.is_empty());
    assert!(r.stderr.contains("--draft-length") && r.stderr.contains("--draft-model"), "{}", r.stderr);
    for bad in ["0", "17"] {
        let r = selfpair(&["--draft-length", bad, "-v"], "");
        assert_error(&r, &["--draft-length", bad]);
        assert!(!r.stderr.contains("model loaded"), "weights were read: {}", r.stderr);
    }
    let r = selfpair(&["--draft-length", "abc"], "");
    assert_eq!(r.code, 2, "{}", r.stderr);
    assert!(r.stderr.contains("--draft-length") && r.stderr.contains("abc"), "{}", r.stderr);
}

// FR-71, FR-12, FR-84, Spec §9: a pair that fails the check exits with code 1 and the message of FR-12 before
// any weights load, with nothing on standard output and no seed line. A Qwen2.5 target with a SmolLM2
// drafter fails on the vocabulary size.
#[test]
fn fr71_fr84_a_pair_that_fails_the_check_is_refused_before_any_weights_load() {
    let qwen = dir("qwen2.5-0.5b-instruct");
    let smol = dir(SMOL);
    let r = chat_on("qwen2.5-0.5b-instruct", &["--draft-model", &smol, "-v"], TURNS);
    assert_error(&r, &["vocab_size", "--draft-model", &smol, "--model", &qwen]);
    assert!(!r.stderr.contains("model loaded") && !r.stderr.contains("seed:"), "{}", r.stderr);
    assert!(r.elapsed < Duration::from_secs(3), "took {:?}", r.elapsed);
    // The base model and the instruct model are not a pair either (end-of-sequence IDs differ).
    let base = dir("smollm2-135m");
    let r = chat_on(SMOL, &["--draft-model", &base, "-v"], TURNS);
    assert_error(&r, &["eos_token_id", "--draft-model"]);
    assert!(!r.stderr.contains("model loaded"), "{}", r.stderr);
}

// FR-85, FR-20, FR-38, S-16: greedy chat with a drafter writes exactly the replies the chat without one
// writes, turn for turn, in both weight modes and at 1 and 3 threads, with the replies and their newlines
// alone on standard output and nothing else on standard error but the prompt markers.
#[test]
fn fr85_greedy_chat_with_a_drafter_equals_chat_without_one() {
    for weights in ["f32", "int8"] {
        let base = plain(&[&GREEDY[..], &["--weights", weights]].concat(), TURNS);
        assert_eq!(base.code, 0, "{}", base.stderr);
        let text = String::from_utf8(base.stdout.clone()).unwrap();
        assert_eq!(text.lines().count(), 3, "{text:?}");
        for threads in ["1", "3"] {
            for k in ["2", "4"] {
                let r = selfpair(&[&GREEDY[..], &["--weights", weights, "--threads", threads, "--draft-length", k]].concat(), TURNS);
                assert_eq!(r.code, 0, "{}", r.stderr);
                assert_eq!(r.stdout, base.stdout, "{weights} threads={threads} k={k}");
                assert_eq!(r.stderr.replace("> ", "").trim(), "", "standard error: {:?}", r.stderr);
            }
        }
    }
}

// FR-86, FR-28, S-16: a sampled chat with a drafter reports its seed once, before the first marker, and
// replays: the same seed, drafter, k and messages give the same replies; another seed does not.
#[test]
fn fr86_a_seeded_chat_with_a_drafter_replays() {
    let args = |seed: &'static str| ["--temperature", "0.9", "--top-p", "0.95", "--max-new-tokens", "24", "--seed", seed, "--draft-length", "3"];
    let (a, b, c) = (selfpair(&args("7"), TURNS), selfpair(&args("7"), TURNS), selfpair(&args("8"), TURNS));
    for r in [&a, &b, &c] {
        assert_eq!(r.code, 0, "{}", r.stderr);
    }
    assert_eq!(a.stdout, b.stdout, "the same seed replays");
    assert_ne!(a.stdout, c.stdout, "another seed gives other replies");
    assert_eq!(lines_starting(&a, "seed: 7"), 1, "{}", a.stderr);
    assert!(a.stderr.starts_with("seed: 7\n> "), "the seed comes before the first marker: {:?}", a.stderr);
    // The seed given by the clock is printed too.
    let r = selfpair(&["--temperature", "0.9", "--max-new-tokens", "6"], "hello\n");
    assert!(r.stderr.starts_with("seed: "), "{}", r.stderr);
}

// FR-87, FR-36, FR-84: a turn that cannot fit is rejected before anything is generated, the error goes to
// standard error and the chat continues, with a drafter as without.
#[test]
fn fr87_a_rejected_turn_prints_its_error_and_the_chat_continues() {
    let r = selfpair(&["--temperature", "0", "--max-new-tokens", "100000"], TURNS);
    assert_eq!(r.code, 0, "{}", r.stderr);
    assert!(r.stdout.is_empty(), "{:?}", String::from_utf8_lossy(&r.stdout));
    assert_eq!(lines_starting(&r, "error: "), 3, "{}", r.stderr);
    assert!(r.stderr.contains("100000") && r.stderr.contains("8192"), "{}", r.stderr);
}

// FR-81, FR-21, Spec §9: --stats writes the load time once and, after each reply, the turn's statistics and
// (with a drafter) its speculation line, all on standard error; standard output is unchanged. Without a
// drafter the turn's statistics are there and the speculation line is not.
#[test]
fn fr81_stats_are_written_per_turn_on_standard_error() {
    let base = selfpair(&GREEDY, TURNS);
    let r = selfpair(&[&GREEDY[..], &["--stats", "--draft-length", "3"]].concat(), TURNS);
    assert_eq!(r.code, 0, "{}", r.stderr);
    assert_eq!(r.stdout, base.stdout);
    assert_eq!(lines_starting(&r, "model load:"), 1, "{}", r.stderr);
    assert_eq!(lines_starting(&r, "---------- turn stats"), 3, "{}", r.stderr);
    assert_eq!(lines_starting(&r, "speculation:"), 3, "{}", r.stderr);
    let first = r.stderr.lines().position(|l| l.starts_with("model load:")).unwrap();
    let marker = r.stderr.lines().position(|l| l.starts_with("> ")).unwrap_or(usize::MAX);
    assert!(first < marker, "the load line comes before the first prompt marker: {}", r.stderr);
    let line = r.stderr.lines().find(|l| l.starts_with("speculation:")).unwrap();
    assert!(line.contains("k 3") && line.contains(&dir(SMOL)) && line.contains("tokens per pass"), "{line}");
    let none = plain(&[&GREEDY[..], &["--stats"]].concat(), TURNS);
    assert_eq!(none.code, 0, "{}", none.stderr);
    assert_eq!(lines_starting(&none, "---------- turn stats"), 3);
    assert_eq!(lines_starting(&none, "speculation:"), 0);
    assert_eq!(none.stdout, base.stdout);
}

// S-8, FR-81, Spec §14: replies are identical at every verbosity level; -v shows both models loaded and
// the run summary with k and the seed; -vv has one round event set per turn with the rounds numbered from 1
// in each turn.
#[test]
fn s8_fr81_replies_are_identical_at_every_level_and_the_log_is_per_turn() {
    let base = ["--temperature", "1", "--seed", "5", "--max-new-tokens", "12", "--draft-length", "3"];
    let with = |flag: &str| {
        let mut a = base.to_vec();
        if !flag.is_empty() {
            a.push(flag);
        }
        let r = selfpair(&a, TURNS);
        assert_eq!(r.code, 0, "{flag}: {}", r.stderr);
        r
    };
    let (none, v, vv, vvv) = (with(""), with("-v"), with("-vv"), with("-vvv"));
    for (flag, r) in [("-v", &v), ("-vv", &vv), ("-vvv", &vvv)] {
        assert_eq!(r.stdout, none.stdout, "{flag}");
    }
    assert_eq!(v.stderr.lines().filter(|l| l.contains("model loaded")).count(), 2, "{}", v.stderr);
    let summaries: Vec<&str> = v.stderr.lines().filter(|l| l.contains("run summary")).collect();
    assert_eq!(summaries.len(), 3, "one run summary per turn: {}", v.stderr);
    assert!(summaries.iter().all(|l| l.contains("draft_length=3") && l.contains("seed=5")), "{summaries:?}");
    let first_rounds = vv.stderr.lines().filter(|l| l.contains(" DEBUG ") && l.contains("generate:round{n=1}:") && l.contains(": round proposals=")).count();
    assert_eq!(first_rounds, 3, "round 1 of each of the three turns: {}", vv.stderr);
    assert!(vvv.stderr.contains(":round{n=1}:verify{rows="), "{}", vvv.stderr);
}

// FR-81: the log goes to --log-file, leaving standard error with the prompt markers and the seed only.
#[test]
fn fr81_the_log_file_takes_the_chat_events() {
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("cli-chat-spec-log.txt");
    let _ = std::fs::remove_file(&path);
    let r = selfpair(&[&GREEDY[..], &["-vv", "--log-file", path.to_str().unwrap()]].concat(), "hello\n");
    assert_eq!(r.code, 0, "{}", r.stderr);
    assert_eq!(r.stderr.replace("> ", "").trim(), "", "{}", r.stderr);
    let written = std::fs::read_to_string(&path).unwrap();
    assert!(written.contains("round{n=1}") && written.contains("run summary"), "{written}");
}

// FR-84, FR-71, Requirements §13 (a model named as its own drafter): a Qwen2.5 chat drafted by Qwen2.5 passes
// the pair check, as in the generate command, and its greedy replies equal the chat without a drafter. If
// the owner decides to refuse a same-model pair, this test is the one to change.
#[test]
fn fr84_a_model_named_as_its_own_drafter_is_accepted_for_qwen_too() {
    let qwen = dir("qwen2.5-0.5b-instruct");
    let args = ["--temperature", "0", "--max-new-tokens", "16"];
    let base = chat_on("qwen2.5-0.5b-instruct", &args, "Say hi.\nAnd bye.\n");
    let spec = chat_on("qwen2.5-0.5b-instruct", &[&args[..], &["--draft-model", &qwen]].concat(), "Say hi.\nAnd bye.\n");
    assert_eq!(spec.code, 0, "{}", spec.stderr);
    assert_eq!(spec.stdout, base.stdout);
}

// S-16 through the command, FR-85: the real pair. The 360M-Instruct drafted by the 135M-Instruct writes
// exactly the replies the 360M-Instruct writes alone (greedy, f32, k of 4, two turns). The fast tier's one
// real-pair smoke of this phase.
#[test]
fn s16_the_real_pair_through_the_command_writes_the_targets_own_replies() {
    let drafter = dir(SMOL);
    let args = ["--temperature", "0", "--max-new-tokens", "20"];
    let input = "What is the capital of France?\nAnd of Italy?\n";
    let alone = chat_on("smollm2-360m-instruct", &args, input);
    let spec = chat_on("smollm2-360m-instruct", &[&args[..], &["--draft-model", &drafter, "--draft-length", "4"]].concat(), input);
    assert_eq!(alone.code, 0, "{}", alone.stderr);
    assert_eq!(spec.code, 0, "{}", spec.stderr);
    assert_eq!(spec.stdout, alone.stdout);
    assert!(!spec.stdout.is_empty());
}
