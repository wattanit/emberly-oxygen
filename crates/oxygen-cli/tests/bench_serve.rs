//! Our engine through the benchmark loop (plan task 25.4; FR-8, FR-9, FR-10, Spec §12): the harness starts
//! `emberly-oxygen serve` on the tiny model, measures it with the HTTP client the baselines are measured with, and
//! stops it; the rows are well formed. No baseline is started and nothing of the real model is measured.

mod common;

use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use common::root;
use emberly_oxygen::bench::drivers::{count_tokens, oxygen_serve, Driver};
use emberly_oxygen::bench::row::{self, Conditions, Machine};
use emberly_oxygen::bench::run::{self, Plan};
use emberly_oxygen::bench::workload::build;
use emberly_oxygen::meter::Meter;
use emberly_oxygen::SpmTokenizer;
use serde_json::Value;

fn tiny() -> PathBuf {
    root().join("crates/oxygen/tests/data/tiny/tiny-q40")
}

fn one_at_a_time() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|p| p.into_inner())
}

fn conditions() -> Conditions {
    Conditions {
        version: "1.0.0-alpha.3".into(),
        commit: Some("abc123".into()),
        dirty: Some(false),
        timestamp: row::rfc3339(1_700_000_000),
        machine: Machine { cpu: Some("Apple M5".into()), cores: Some(10), performance_cores: None, efficiency_cores: None, memory_bytes: Some(32 << 30), os: "macos".into(), os_version: None, arch: "aarch64".into() },
        power_source: Some("ac".into()),
        battery_percent: Some(100),
        thermal_start: "nominal".into(),
        profile: "release".into(),
        debug_assertions: false,
        warmup_runs: 1,
        recorded_runs: 3,
    }
}

#[test]
fn fr8_our_engine_answers_through_serve_and_the_loop_and_every_row_is_well_formed() {
    let _g = one_at_a_time();
    let log = std::env::temp_dir().join(format!("oxygen-bench-serve-{}.log", std::process::id()));
    let mut ours = oxygen_serve(std::path::Path::new(env!("CARGO_BIN_EXE_emberly-oxygen")), &tiny(), 400, &log).unwrap();
    let tokenizer = SpmTokenizer::load(&tiny()).unwrap();
    let count = |m: &[emberly_oxygen::bench::openai::Msg]| count_tokens(&tokenizer, m).unwrap();
    let w = build("short-chat", &[24, 48], 8, &count).unwrap();
    let first = ours.chat(&w.messages(0), 8).unwrap();
    assert!(first.tokens > 0 && first.first_token > Duration::ZERO);
    assert_eq!(first.prompt_tokens, Some(count(&w.messages(0))), "the prompt is the one the workload was sized with");
    assert_eq!(first.text, ours.chat(&w.messages(0), 8).unwrap().text, "greedy: the same text twice");
    let mut meter = Meter::system();
    let plan = Plan { warmup: 1, runs: 3, idle: Duration::from_millis(100) };
    let rows = run::run_workload(&mut ours, &mut meter, &w, plan, &conditions()).unwrap();
    assert_eq!(rows.len(), 2);
    for (i, r) in rows.iter().enumerate() {
        assert_eq!(r["engine"], "oxygen");
        assert_eq!(r["turn"], i + 1);
        assert_eq!(r["recorded_runs"], 3);
        let results = r["results"].as_object().unwrap();
        for metric in ["time_to_first_token_s", "completion_tokens", "memory_bytes"] {
            let m = &results[metric];
            let (lo, mid, hi) = (m["min"].as_f64().unwrap(), m["median"].as_f64().unwrap(), m["max"].as_f64().unwrap());
            assert!(mid > 0.0 && lo <= mid && mid <= hi, "{metric}: {m}");
        }
        assert_eq!(r["text_identical_across_runs"], true);
        assert!(r["prompt_tokens"].as_u64().unwrap() >= r["target_prompt_tokens"].as_u64().unwrap());
        assert_eq!(r["reasoning_seen"], false);
        serde_json::from_str::<Value>(&r.to_string()).unwrap();
    }
    assert!(rows[1]["prompt_tokens"].as_u64() > rows[0]["prompt_tokens"].as_u64(), "the second turn's prompt is longer");
    assert!(rows[0]["engine_version"].as_str().unwrap().starts_with("emberly-oxygen "));
    assert_eq!(rows[0]["settings"]["context"], 400);
    assert_eq!(rows[0]["settings"]["through"], "serve");
    drop(ours);
    std::fs::remove_file(&log).ok();
}
