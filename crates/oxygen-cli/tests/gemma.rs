//! The `generate` and `chat` commands on a tiny Gemma-shaped model, through the built binary (plan tasks 9.4 to 9.6;
//! FR-17, FR-19 to FR-24, FR-28, FR-30, FR-36, FR-38, S-8, Spec §8.1, §14): standard output carries text only,
//! logging and statistics change nothing, a value out of range or a missing model is an error naming it, a rejected
//! turn prints its error and the chat goes on. The real-model smoke and transcripts wait for Phase 7 (ignored
//! placeholders at the end).

mod common;

use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};

use common::{root, run, Run};
use emberly_oxygen::chat::{Session, SessionOptions, Stops};
use emberly_oxygen::engine::{Engine, EngineOptions, Request};
use emberly_oxygen::{Sampling, SpmTokenizer};

fn model() -> String {
    root().join("crates/oxygen/tests/data/tiny/tiny-q40").to_str().unwrap().to_owned()
}

/// The tests start processes that use the GPU: one at a time keeps their timings and the machine's state steady.
fn one_at_a_time() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|p| p.into_inner())
}

fn generate(extra: &[&str]) -> Run {
    let model = model();
    let mut args = vec!["generate", "--model-dir", &model, "--max-new-tokens", "24"];
    args.extend_from_slice(extra);
    run(&args, None)
}

fn chat(extra: &[&str], input: &str) -> Run {
    let model = model();
    let mut args = vec!["chat", "--model-dir", &model, "--max-new-tokens", "12"];
    args.extend_from_slice(extra);
    run(&args, Some(input.as_bytes()))
}

fn assert_error(r: &Run, names: &[&str]) {
    assert_eq!(r.code, 1, "{}", r.stderr);
    assert!(r.stdout.is_empty(), "standard output: {:?}", String::from_utf8_lossy(&r.stdout));
    let last = r.stderr.lines().last().unwrap_or_default();
    assert!(last.starts_with("error: "), "{}", r.stderr);
    for name in names {
        assert!(r.stderr.contains(name), "{name:?} not in {:?}", r.stderr);
    }
}

fn library_engine() -> (Engine, SpmTokenizer, Stops) {
    let dir = PathBuf::from(model());
    let engine = Engine::start(&dir, EngineOptions { context: 160, margin: 8, kv_budget: None }).unwrap();
    let tokenizer = SpmTokenizer::load(&dir).unwrap();
    let stops = Stops::load(&dir, &tokenizer).unwrap();
    (engine, tokenizer, stops)
}

/// What the library produces for a raw prompt: `<bos>`, the text, greedy, 24 tokens at most.
fn library_generate(prompt: &str) -> String {
    let (engine, tokenizer, stops) = library_engine();
    let mut ids = vec![stops.bos];
    ids.extend(tokenizer.encode(prompt).unwrap());
    let req = Request { prompt: ids, max_new_tokens: 24, sampling: Sampling::default(), generator: None, stops: stops.stop_ids(), cancel: Default::default() };
    let mut stream = tokenizer.stream_decoder();
    let mut text = String::new();
    engine.run(req, &mut |t| {
        text.push_str(&stream.push(t).unwrap());
        true
    })
    .unwrap();
    text.push_str(&stream.finish());
    text
}

// FR-19, FR-17, FR-20: standard output is exactly the generated text; at the default level standard error is empty.
#[test]
fn fr19_generate_prints_the_generated_text_and_nothing_else_and_stderr_is_empty_by_default() {
    let _g = one_at_a_time();
    let r = generate(&["hello world"]);
    assert_eq!(r.code, 0, "{}", r.stderr);
    assert_eq!(r.stderr, "", "nothing on standard error at the default level");
    let out = String::from_utf8(r.stdout).unwrap();
    assert!(!out.is_empty());
    assert_eq!(out, library_generate("hello world"), "the command equals the library's greedy generation");
}

#[test]
fn fr19_the_prompt_comes_from_standard_input_when_not_given_as_an_argument() {
    let _g = one_at_a_time();
    let model = model();
    let from_stdin = run(&["generate", "--model-dir", &model, "--max-new-tokens", "24"], Some(b"hello world"));
    assert_eq!(from_stdin.code, 0, "{}", from_stdin.stderr);
    assert_eq!(String::from_utf8(from_stdin.stdout).unwrap(), library_generate("hello world"));
}

// S-8, FR-23, FR-21, FR-24: output identical at every verbosity level and with or without statistics.
#[test]
fn s8_the_output_is_identical_at_every_verbosity_with_statistics_and_with_a_log_file() {
    let _g = one_at_a_time();
    let plain = generate(&["--temperature", "8", "--seed", "4", "hello world"]);
    assert_eq!(plain.code, 0, "{}", plain.stderr);
    let log = std::env::temp_dir().join(format!("oxygen-log-{}.txt", std::process::id()));
    for extra in [vec!["-v"], vec!["-vv"], vec!["-vvv"], vec!["--stats"], vec!["-vvv", "--stats"], vec!["-vv", "--log-file", log.to_str().unwrap()]] {
        let mut args = vec!["--temperature", "8", "--seed", "4"];
        args.extend(&extra);
        args.push("hello world");
        let r = generate(&args);
        assert_eq!(r.code, 0, "{extra:?}: {}", r.stderr);
        assert_eq!(r.stdout, plain.stdout, "{extra:?}");
    }
    // what each level adds goes to standard error
    let v = generate(&["-v", "hello world"]);
    assert!(v.stderr.contains("request finished"), "{}", v.stderr);
    assert!(!v.stderr.contains("token chosen"), "-v is the summary only");
    let vv = generate(&["-vv", "hello world"]);
    assert!(vv.stderr.contains("token chosen"), "-vv logs each step");
    let vvv = generate(&["-vvv", "hello world"]);
    assert!(vvv.stderr.contains("layer encoded"), "-vvv logs each layer");
    let file = std::fs::read_to_string(&log).unwrap();
    assert!(file.contains("token chosen"), "the log went to the file");
    let _ = std::fs::remove_file(&log);
}

#[test]
fn fr21_stats_go_to_standard_error_after_the_reply_and_say_what_the_system_cannot_give() {
    let _g = one_at_a_time();
    let r = generate(&["--stats", "hello world"]);
    assert_eq!(r.code, 0, "{}", r.stderr);
    for needle in ["stats: ", "prompt tokens", "time to first token", "package power", "thermal state", "memory", "binding limit: none"] {
        assert!(r.stderr.contains(needle), "{needle}: {}", r.stderr);
    }
    assert!(!String::from_utf8_lossy(&r.stdout).contains("stats:"), "statistics never reach standard output");
}

// FR-28: a sampled run without a seed takes one and prints it; the same seed replays.
#[test]
fn fr28_a_sampled_run_prints_the_seed_it_took_and_the_same_seed_gives_the_same_text() {
    let _g = one_at_a_time();
    let a = generate(&["--temperature", "8", "hello world"]);
    assert_eq!(a.code, 0, "{}", a.stderr);
    let seed = a.stderr.lines().find_map(|l| l.strip_prefix("seed: ")).unwrap_or_else(|| panic!("no seed line: {}", a.stderr)).trim().to_owned();
    let b = generate(&["--temperature", "8", "--seed", &seed, "hello world"]);
    assert_eq!(b.stdout, a.stdout, "the printed seed reproduces the run");
    assert_eq!(b.stderr, "", "a seed given is not printed");
    let c = generate(&["--temperature", "8", "--seed", "999", "hello world"]);
    assert_ne!(c.stdout, a.stdout);
    let greedy = generate(&["hello world"]);
    assert!(!greedy.stderr.contains("seed"), "a greedy run has no seed");
}

// FR-30: a value out of range names the option and the value; nothing is printed to standard output.
#[test]
fn fr30_a_value_out_of_range_is_an_error_naming_the_option_and_the_value() {
    let _g = one_at_a_time();
    assert_error(&generate(&["--temperature=-1", "hi"]), &["temperature", "-1"]);
    assert_error(&generate(&["--top-p", "0", "hi"]), &["top-p", "0"]);
    assert_error(&generate(&["--top-p", "1.5", "hi"]), &["top-p", "1.5"]);
    assert_error(&generate(&["--repetition-penalty", "0", "hi"]), &["repetition-penalty", "0"]);
    assert_error(&generate(&["--context", "0", "hi"]), &["--context", "0"]);
    assert_error(&generate(&["--context", "999999", "hi"]), &["--context", "999999"]);
}

#[test]
fn fr18_a_prompt_that_does_not_fit_the_context_is_rejected_before_anything_is_computed() {
    let _g = one_at_a_time();
    let r = generate(&["--context", "30", &"word ".repeat(40)]);
    assert_error(&r, &["30", "24"]);
}

#[test]
fn fr12_a_missing_model_is_an_error_naming_the_expected_files() {
    let _g = one_at_a_time();
    let r = run(&["generate", "--model-dir", "/no/such/model", "--max-new-tokens", "4", "hi"], None);
    assert_error(&r, &["/no/such/model", ".gguf", "config.json", "tokenizer.json"]);
    let empty = std::env::temp_dir().join(format!("oxygen-empty-{}", std::process::id()));
    std::fs::create_dir_all(&empty).unwrap();
    let r = run(&["chat", "--model-dir", empty.to_str().unwrap()], None);
    assert_error(&r, &["config.json"]);
    std::fs::remove_dir_all(&empty).unwrap();
}

// ---- chat -----------------------------------------------------------------------------------------------------------

/// What the library's session says for these lines, greedy.
fn library_chat(lines: &[&str], max_new: usize) -> String {
    library_chat_with(lines, max_new, None, Sampling::default())
}

fn library_chat_with(lines: &[&str], max_new: usize, system: Option<&str>, sampling: Sampling) -> String {
    let (engine, tokenizer, stops) = library_engine();
    let mut session = Session::new(system, SessionOptions { context: 160, max_new_tokens: max_new, sampling, thinking: false }).unwrap();
    let mut out = String::new();
    for line in lines {
        session.turn(&engine, &tokenizer, &stops, line, &mut |t| out.push_str(t)).unwrap();
        out.push('\n');
    }
    out
}

#[test]
fn fr38_chat_reads_one_message_per_line_streams_each_reply_and_ends_at_slash_exit() {
    let _g = one_at_a_time();
    let r = chat(&["--temperature", "0", "--context", "160"], "hello world\nand more\n/exit\nnever read\n");
    assert_eq!(r.code, 0, "{}", r.stderr);
    assert_eq!(r.stderr, "");
    assert_eq!(String::from_utf8(r.stdout).unwrap(), library_chat(&["hello world", "and more"], 12), "the conversation is the library's, turn for turn");
    // end of input also ends it
    let r = chat(&["--temperature", "0", "--context", "160"], "hello world\n");
    assert_eq!(String::from_utf8(r.stdout).unwrap(), library_chat(&["hello world"], 12));
}

#[test]
fn fr36_a_rejected_turn_prints_its_error_and_the_chat_continues_with_the_conversation_as_it_was() {
    let _g = one_at_a_time();
    let long = "a long message ".repeat(40);
    let input = format!("{long}\nhello world\n");
    let r = chat(&["--temperature", "0", "--context", "160"], &input);
    assert_eq!(r.code, 0, "{}", r.stderr);
    assert!(r.stderr.contains("error:") && r.stderr.contains("160"), "{}", r.stderr);
    assert_eq!(String::from_utf8(r.stdout).unwrap(), library_chat(&["hello world"], 12), "only the second line was answered, as if the first had not been said");
}

#[test]
fn fr28_a_sampled_chat_prints_its_seed_once_before_the_first_reply_and_a_seed_given_replays_it() {
    let _g = one_at_a_time();
    let a = chat(&["--temperature", "8", "--context", "160"], "hello world\nmore\n");
    assert_eq!(a.stderr.lines().filter(|l| l.starts_with("seed: ")).count(), 1, "{}", a.stderr);
    let seed = a.stderr.lines().find_map(|l| l.strip_prefix("seed: ")).unwrap().trim().to_owned();
    let b = chat(&["--temperature", "8", "--seed", &seed, "--context", "160"], "hello world\nmore\n");
    assert_eq!(b.stdout, a.stdout);
}

#[test]
fn fr21_chat_stats_follow_each_reply_on_standard_error() {
    let _g = one_at_a_time();
    let r = chat(&["--temperature", "0", "--stats", "--context", "160"], "hello world\nmore\n");
    assert_eq!(r.stderr.matches("binding limit: none").count(), 2, "{}", r.stderr);
    let plain = chat(&["--temperature", "0", "--context", "160"], "hello world\nmore\n");
    assert_eq!(r.stdout, plain.stdout, "statistics change nothing (S-8)");
}

#[test]
fn fr38_a_system_message_is_part_of_the_conversation() {
    let _g = one_at_a_time();
    let sampled = Sampling { temperature: 8.0, seed: Some(4), ..Sampling::default() };
    let args = ["--temperature", "8", "--seed", "4", "--context", "160"];
    let with = chat(&[&args[..], &["--system", "Be brief."]].concat(), "hello world\n");
    assert_eq!(with.code, 0, "{}", with.stderr);
    assert_eq!(String::from_utf8(with.stdout.clone()).unwrap(), library_chat_with(&["hello world"], 12, Some("Be brief."), sampled));
    let without = chat(&args, "hello world\n");
    assert_ne!(with.stdout, without.stdout, "the system turn changes the prompt, so the reply");
}

// ---- quality (Phase 11): the harness through the binary --------------------------------------------------------------

#[test]
fn fr7_the_quality_command_prints_the_report_offline_with_no_verdict_and_exits_zero() {
    let _g = one_at_a_time();
    let model = model();
    let r = run(&["quality", "--model-dir", &model, "--reference", &model, "--margin", "8", "--context", "160"], None);
    assert_eq!(r.code, 0, "{}", r.stderr);
    let out = String::from_utf8(r.stdout).unwrap();
    assert!(out.contains("No threshold is set"), "{out}");
    for section in ["S-17", "S-18", "S-19", "S-11", "FR-6", "FR-13", "FR-4"] {
        assert!(out.contains(section), "{section}");
    }
    let lower = out.to_lowercase();
    assert!(!lower.contains("pass") && !lower.contains("fail"), "the report gives no verdict");
    assert!(out.contains("short") && out.contains("beyond-window"), "per category");
    let missing = run(&["quality", "--model-dir", &model, "--reference", "/no/such/reference"], None);
    assert_error(&missing, &["/no/such/reference", "reference.json"]);
}

// ---- pending for the real model (Phase 7) ---------------------------------------------------------------------------

#[test]
#[ignore = "pending Phase 7: needs the real model running on the GPU and the owner's go for its references"]
fn real_model_one_chat_turn_through_the_binary_is_greedy_and_equals_the_stored_references_reply() {
    unreachable!("written when the real model runs: plan task 9.7");
}

#[test]
#[ignore = "pending Phase 7: needs the real model running on the GPU and the owner's go for its references"]
fn real_model_transcripts_of_a_greedy_and_a_sampled_chat_in_english_and_thai_are_saved_for_the_owner() {
    unreachable!("written when the real model runs: plan task 9.7");
}
