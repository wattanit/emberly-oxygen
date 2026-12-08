//! The `generate` and `chat` commands on a tiny Gemma-shaped model, through the built binary (plan tasks 9.4 to 9.6;
//! FR-17, FR-19 to FR-24, FR-28, FR-30, FR-36 to FR-38, S-8, Spec §8.1, §14): standard output carries text only,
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
    let engine = Engine::start(&dir, EngineOptions { context: 160, margin: 8, kv_budget: None, idle_unload: None, reuse: true, comfort: None }).unwrap();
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
// ---- the powermetrics cross-check (plan task 12.5; FR-99): the parts that need no administrator rights ----

fn script(args: &[&str]) -> (i32, String, String) {
    let out = std::process::Command::new("bash").arg(root().join("scripts/powermetrics-crosscheck.sh")).args(args).output().unwrap();
    (out.status.code().unwrap_or(-1), String::from_utf8_lossy(&out.stdout).into_owned(), String::from_utf8_lossy(&out.stderr).into_owned())
}

#[test]
fn fr99_the_crosscheck_script_averages_a_saved_powermetrics_output() {
    let fixture = root().join("scripts/testdata/powermetrics-sample.txt");
    let (code, out, err) = script(&["--parse", fixture.to_str().unwrap()]);
    assert_eq!(code, 0, "{err}");
    // three samples: CPU 1200, 1400 and 1000 mW; GPU 10500, 11500 and 9500 mW; the GPU line printed twice per sample counts once
    assert!(out.contains("3 samples"), "{out}");
    assert!(out.contains("CPU 1.20 W, GPU 10.50 W, ANE 0.00 W, package (CPU + GPU + ANE) 11.70 W"), "{out}");
    let (code, _, err) = script(&["--parse", "/nonexistent/powermetrics.txt"]);
    assert_eq!(code, 1);
    assert!(err.contains("no such file"), "{err}");
    let empty = std::env::temp_dir().join(format!("oxygen-empty-powermetrics-{}.txt", std::process::id()));
    std::fs::write(&empty, "nothing here\n").unwrap();
    let (code, _, err) = script(&["--parse", empty.to_str().unwrap()]);
    std::fs::remove_file(&empty).ok();
    assert_eq!(code, 1);
    assert!(err.contains("no samples"), "{err}");
}

#[test]
fn fr99_the_crosscheck_script_stops_without_administrator_rights_and_a_dry_run_runs_nothing() {
    let (code, out, err) = script(&["--dry-run", "--model-dir", "models/x"]);
    assert_eq!(code, 0, "{err}");
    assert!(out.contains("powermetrics --samplers cpu_power,gpu_power -i 1000") && out.contains("generate --model-dir models/x"), "{out}");
    if running_as_root() {
        return; // as root the script would really sample; this test does not run it
    }
    let (code, _, err) = script(&["--model-dir", "models/x"]);
    assert_eq!(code, 2);
    assert!(err.contains("administrator rights") && err.contains("sudo"), "{err}");
    let (code, _, err) = script(&[]);
    assert_eq!(code, 1);
    assert!(err.contains("--model-dir"), "{err}");
}

fn running_as_root() -> bool {
    std::process::Command::new("id").arg("-u").output().map(|o| String::from_utf8_lossy(&o.stdout).trim() == "0").unwrap_or(false)
}

// ---- the bench command (plan task 12.4; FR-10) ----

#[test]
fn fr10_the_bench_command_refuses_a_build_with_debug_assertions_and_names_the_fix() {
    // the test build keeps debug assertions on, so the binary under test is such a build
    let model = model();
    let r = run(&["bench", "--model-dir", &model, "--engine", "oxygen", "--dry-run"], None);
    assert_error(&r, &["debug assertions", "--release"]);
}

#[test]
fn the_bench_command_rejects_what_cannot_run_before_anything_starts() {
    let model = model();
    let both = run(&["bench", "--model-dir", &model, "--dry-run", "--record"], None);
    assert_eq!(both.code, 2, "{}", both.stderr);
    assert!(both.stderr.contains("--record"), "{}", both.stderr);
    let engine = run(&["bench", "--model-dir", &model, "--engine", "vllm"], None);
    assert_eq!(engine.code, 2, "{}", engine.stderr);
    assert!(engine.stderr.contains("vllm"), "{}", engine.stderr);
}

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

// FR-94, FR-95: the presets and the limits on the command line; the preset and the binding limit in the statistics.
#[test]
fn fr94_fr97_the_comfort_options_are_checked_change_no_token_and_the_statistics_name_the_preset_and_the_limit() {
    let _g = one_at_a_time();
    let base = generate(&["hello world"]);
    assert_eq!(base.code, 0, "{}", base.stderr);
    for preset in ["balanced", "cool", "battery", "max"] {
        let r = generate(&["--preset", preset, "--stats", "hello world"]);
        assert_eq!(r.code, 0, "{}", r.stderr);
        assert_eq!(r.stdout, base.stdout, "preset {preset}: the same text");
        assert!(r.stderr.contains(&format!("preset {preset}; binding limit: ")), "{}", r.stderr);
    }
    let e = generate(&["--preset", "turbo", "hi"]);
    assert_error(&e, &["--preset", "turbo", "balanced", "cool", "battery", "max"]);
    assert_error(&generate(&["--thermal-limit", "hot", "hi"]), &["--thermal-limit", "hot", "serious"]);
    assert_error(&generate(&["--power-limit", "0", "hi"]), &["--power-limit", "0"]);
    assert_error(&generate(&["--speed-cap", "-3", "hi"]), &["--speed-cap", "-3"]);
    // a cap binds, is named, and the text is the same
    let r = generate(&["--speed-cap", "30", "--stats", "hello world"]);
    assert_eq!(r.code, 0, "{}", r.stderr);
    assert_eq!(r.stdout, base.stdout);
    assert!(r.stderr.contains("binding limit: speed cap held the reply back"), "{}", r.stderr);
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
fn fr96_chat_thinking_runs_the_thinking_conversation_with_the_reply_on_standard_output_and_no_marker_text_in_it() {
    let _g = one_at_a_time();
    // the tiny model never writes a thought, so its reply is all reply: standard output is the library's thinking
    // session turn for turn and standard error is empty; the splitting itself is tested on scripted turns
    // (crates/oxygen/tests/thinking.rs)
    let r = chat(&["--temperature", "0", "--context", "160", "--thinking"], "hello world\nand more\n");
    assert_eq!(r.code, 0, "{}", r.stderr);
    assert_eq!(r.stderr, "");
    let (engine, tokenizer, stops) = library_engine();
    let mut session = Session::new(None, SessionOptions { context: 160, max_new_tokens: 12, sampling: Sampling::default(), thinking: true }).unwrap();
    let mut expected = String::new();
    for line in ["hello world", "and more"] {
        session.turn(&engine, &tokenizer, &stops, line, &mut |t| expected.push_str(t)).unwrap();
        expected.push('\n');
    }
    assert_eq!(String::from_utf8(r.stdout).unwrap(), expected);
    assert!(session.history().prompt().unwrap().contains("<|think|>"), "the conversation is the thinking one");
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

// FR-37: with no sampling option a chat samples with the model's published defaults (temperature 1.0, top-k 64, top-p
// 0.95), takes a seed and prints it once; spelling the defaults out with that seed gives the same replies.
#[test]
fn fr37_a_chat_with_no_sampling_option_samples_with_the_published_defaults() {
    let _g = one_at_a_time();
    let a = chat(&["--context", "160"], "hello world\nmore\n");
    assert_eq!(a.code, 0, "{}", a.stderr);
    assert_eq!(a.stderr.lines().filter(|l| l.starts_with("seed: ")).count(), 1, "sampled by default, one seed line: {}", a.stderr);
    let seed = a.stderr.lines().find_map(|l| l.strip_prefix("seed: ")).unwrap().trim().to_owned();
    let spelled = chat(&["--temperature", "1", "--top-k", "64", "--top-p", "0.95", "--seed", &seed, "--context", "160"], "hello world\nmore\n");
    assert_eq!(spelled.stdout, a.stdout, "the defaults are the file's: spelling them out changes nothing");
    assert_eq!(spelled.stderr, "", "a seed given is not printed");
    let published = Sampling { temperature: 1.0, top_k: 64, top_p: 0.95, seed: Some(seed.parse().unwrap()), ..Sampling::default() };
    assert_eq!(String::from_utf8(a.stdout).unwrap(), library_chat_with(&["hello world", "more"], 12, None, published));
    let other = chat(&["--top-p", "0.3", "--seed", &seed, "--context", "160"], "hello world\nmore\n");
    assert_eq!(other.stderr, "", "an option replaces only its own default and the seed given is not printed");
}

// FR-37, Spec §9: `--temperature 0` alone is greedy, with no seed and nothing on standard error.
#[test]
fn fr37_temperature_zero_alone_is_a_greedy_chat_with_no_seed_and_no_warning() {
    let _g = one_at_a_time();
    let r = chat(&["--temperature", "0", "--context", "160"], "hello world\n");
    assert_eq!(r.code, 0, "{}", r.stderr);
    assert_eq!(r.stderr, "");
    assert_eq!(String::from_utf8(r.stdout).unwrap(), library_chat(&["hello world"], 12));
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
    // a chat's top-k and top-p are the published defaults (FR-37) when not given
    let sampled = Sampling { temperature: 8.0, top_k: 64, top_p: 0.95, seed: Some(4), ..Sampling::default() };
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

#[test]
fn s20_the_quality_command_with_tasks_runs_the_task_check_on_the_engine_and_reports_the_share_against_the_95_percent_mark() {
    let _g = one_at_a_time();
    let model = model();
    let tasks = root().join("oracle/tasks.json");
    let r = run(&["quality", "--model-dir", &model, "--reference", &model, "--margin", "8", "--context", "160", "--tasks", tasks.to_str().unwrap()], None);
    assert_eq!(r.code, 0, "{}", r.stderr);
    let out = String::from_utf8(r.stdout).unwrap();
    let at = out.find("S-20 the task check").unwrap_or_else(|| panic!("no task check section: {out}"));
    let section = &out[at..];
    assert!(section.contains("arithmetic-1") && section.contains("thai-6") && section.contains("list-5"), "{section}");
    assert!(section.contains("answered correctly:") && section.contains("of 40"), "{section}");
    assert!(section.contains("S-20  task agreement: 0 of 40 (mark: at least 95%)") && section.contains("FAIL"), "{section}");
    let missing = run(&["quality", "--model-dir", &model, "--reference", &model, "--tasks", "/no/such/tasks.json"], None);
    assert_error(&missing, &["/no/such/tasks.json"]);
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

// ---- the alpha.1 marks (Requirements §11, owner's decision of 2026-12-07) ---------------------------------------------

#[test]
fn s17_the_score_command_re_scores_the_stored_sweep_report_against_the_marks_and_exits_zero() {
    let report = root().join("docs/references/quality-real-sweep-report.txt");
    let notes = root().join("docs/references/sweep-s6-fr28.txt");
    let r = run(&["score", report.to_str().unwrap(), "--sweep-notes", notes.to_str().unwrap()], None);
    assert_eq!(r.code, 0, "{}", r.stderr);
    let out = String::from_utf8(r.stdout).unwrap();
    assert!(out.contains("RESULT: PASS"), "{out}");
    assert!(out.contains("Marks: the alpha.4 marks"), "the default marks are this release's: {out}");
    assert!(out.contains("0 failed"), "{out}");
    assert!(out.contains("long-32k-gemma") && out.contains("not run in this release ("), "{out}");
    assert!(out.contains("S-19") && out.contains("reported only"), "{out}");
}

#[test]
fn s17_the_score_command_fails_a_report_whose_figure_crosses_a_mark_and_names_it() {
    let dir = std::env::temp_dir().join(format!("oxygen-score-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let text = std::fs::read_to_string(root().join("docs/references/quality-real-sweep-report.txt")).unwrap();
    let worse = dir.join("worse.txt");
    std::fs::write(&worse, text.replacen("7.7285", "16.0000", 1)).unwrap();
    let r = run(&["score", worse.to_str().unwrap()], None);
    assert_eq!(r.code, 1, "{}", r.stderr);
    let out = String::from_utf8(r.stdout).unwrap();
    assert!(out.contains("FAIL") && out.contains("english largest error") && out.contains("RESULT: FAIL"), "{out}");
    assert!(r.stderr.lines().last().unwrap_or_default().starts_with("error: "), "{}", r.stderr);
    let not_a_report = dir.join("not-a-report.txt");
    std::fs::write(&not_a_report, "hello").unwrap();
    assert_error(&run(&["score", not_a_report.to_str().unwrap()], None), &["not a quality report"]);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn s17_the_quality_command_with_marks_prints_the_scorecard_and_the_tiny_model_does_not_meet_the_real_models_marks() {
    let _g = one_at_a_time();
    let model = model();
    let r = run(&["quality", "--model-dir", &model, "--reference", &model, "--margin", "8", "--context", "160", "--marks", "alpha1"], None);
    let out = String::from_utf8(r.stdout).unwrap();
    assert!(out.contains("Marks: the alpha.1 marks") && out.contains("RESULT: FAIL"), "{out}");
    assert!(!out.contains("No threshold is set"), "{out}");
    assert_eq!(r.code, 1, "marks not met is an exit status of 1: {}", r.stderr);
    assert!(r.stderr.contains("marks"), "{}", r.stderr);
}

// ---- the power cross-check's reader (plan task 13.4) -------------------------------------------------------------

#[test]
fn fr99_the_power_check_command_sets_powermetrics_beside_the_engines_own_figures_and_refuses_a_wrong_file() {
    let d = root().join("scripts/testdata");
    let (pm, eng) = (d.join("powermetrics-sample.txt"), d.join("power-engine-stats-sample.txt"));
    let r = run(&["power-check", "--powermetrics", pm.to_str().unwrap(), "--engine-stats", eng.to_str().unwrap()], None);
    assert_eq!(r.code, 0, "{}", r.stderr);
    let out = String::from_utf8(r.stdout).unwrap();
    assert!(out.contains("run 1") && out.contains("10.50 W") && out.contains("3 samples"), "{out}");
    assert_error(&run(&["power-check", "--powermetrics", eng.to_str().unwrap(), "--engine-stats", eng.to_str().unwrap()], None), &["no powermetrics samples"]);
    assert_error(&run(&["power-check", "--powermetrics", pm.to_str().unwrap(), "--engine-stats", pm.to_str().unwrap()], None), &["no window line"]);
    assert_error(&run(&["power-check", "--powermetrics", "/no/such/file", "--engine-stats", eng.to_str().unwrap()], None), &["/no/such/file"]);
}

// ---- the spot-check chats (Phase 26) -------------------------------------------------------------------------------------

#[test]
fn the_spot_chats_script_writes_nine_sections_with_every_turn_on_the_tiny_model() {
    let _g = one_at_a_time();
    let out = std::env::temp_dir().join(format!("oxygen-spot-{}.md", std::process::id()));
    let p = std::process::Command::new("python3")
        .args(["-I", "scripts/spot-chats.py", env!("CARGO_BIN_EXE_emberly-oxygen"), &model(), out.to_str().unwrap(), "--max-new-tokens", "4"])
        .current_dir(root())
        .output()
        .unwrap();
    assert!(p.status.success(), "{}", String::from_utf8_lossy(&p.stderr));
    let text = std::fs::read_to_string(&out).unwrap();
    let chats: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(root().join("oracle/spot_chats.json")).unwrap()).unwrap();
    let chats = chats.as_array().unwrap();
    assert_eq!(chats.len(), 9);
    assert_eq!(text.matches("\n## ").count(), 9, "{text}");
    let languages = |l: &str| chats.iter().filter(|c| c["language"] == l).count();
    assert_eq!((languages("English"), languages("Thai"), languages("Code")), (3, 3, 3));
    for c in chats {
        assert!(text.contains(&format!("## {} (", c["id"].as_str().unwrap())));
        for turn in c["turns"].as_array().unwrap() {
            assert!(text.contains(&format!("**User:** {}", turn.as_str().unwrap())), "{turn}");
        }
        if c["language"] != "English" {
            assert_eq!(c["turns"].as_array().unwrap().len(), 2, "Thai and code chats have a second turn");
        }
    }
    assert_eq!(text.matches("**Reply:**").count(), 3 + 12);
    std::fs::remove_file(out).unwrap();
}
