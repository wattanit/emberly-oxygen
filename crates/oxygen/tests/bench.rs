//! The benchmark harness (plan tasks 12.2 to 12.4; FR-8, FR-9, FR-10, FR-99, S-7, Spec §12): the row builder and the
//! refusal of a debug build, the spread, the HTTP and event-stream client against a fake local server, the request and
//! the events of the baselines' API, the workloads' sizes, the process guard, and (our engine through `serve` is tested with the command line, in the CLI crate). Nothing here starts a baseline or measures anything of the real model.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::time::{Duration, Instant};

use emberly_oxygen::bench::drivers::{Driver, Http, Reply, Server, Tally};
use emberly_oxygen::bench::http::{self, Chunked};
use emberly_oxygen::bench::openai::{parse_event, request_body, Event, Msg};
use emberly_oxygen::bench::row::{self, spread, Conditions, EngineFacts, Machine};
use emberly_oxygen::bench::run::{self, Idle, Measurement};
use emberly_oxygen::bench::workload::{self, build, passage, CANNED_REPLY};
use emberly_oxygen::meter::Energy;
use serde_json::{json, Value};

fn conditions() -> Conditions {
    Conditions {
        version: "1.0.0-alpha.1".into(),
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

fn facts() -> EngineFacts {
    EngineFacts { engine: "fake".into(), engine_version: "1".into(), settings: json!({"context": 8192}), model: "m".into(), weights: "gguf".into(), model_file: json!({"size_bytes": 1}) }
}

fn reply(first_ms: u64, decode_ms: u64, tokens: usize, text: &str) -> Reply {
    Reply { first_token: Duration::from_millis(first_ms), decode: Duration::from_millis(decode_ms), tokens, prompt_tokens: Some(40), text: text.into(), reasoning_seen: false }
}

fn energy(gpu: Option<f64>, cpu: Option<f64>, seconds: f64) -> Energy {
    Energy { cpu, gpu, ane: None, dram: None, seconds, system_watts: Some(50.0) }
}

fn measurement(first_ms: u64, tokens: usize, energy: Result<Energy, String>, thermal: &str) -> Measurement {
    Measurement { reply: reply(first_ms, 1000, tokens, "hello"), energy, thermal_end: thermal.into(), memory_bytes: Some(1 << 30) }
}

fn words(messages: &[Msg]) -> usize {
    messages.iter().map(|m| m.text.split_whitespace().count() + 3).sum()
}

const NO_IDLE: Idle = Idle { gpu_watts: None, system_watts: None };

// ---- rows and the record ----

#[test]
fn s7_the_spread_is_median_min_max_and_refuses_what_is_not_a_number() {
    let s = spread(&[3.0, 1.0, 2.0]).unwrap();
    assert_eq!((s.median, s.min, s.max), (2.0, 1.0, 3.0));
    assert_eq!(spread(&[1.0, 2.0, 3.0, 10.0]).unwrap().median, 2.5);
    assert!(spread(&[]).is_none());
    assert!(spread(&[1.0, f64::NAN]).is_none());
}

#[test]
fn fr9_the_timestamp_is_rfc3339_utc() {
    assert_eq!(row::rfc3339(0), "1970-01-01T00:00:00Z");
    assert_eq!(row::rfc3339(1_700_000_000), "2023-11-14T22:13:20Z");
    assert_eq!(row::rfc3339(1_709_164_800 - 1), "2024-02-28T23:59:59Z");
    assert_eq!(row::rfc3339(1_709_164_800), "2024-02-29T00:00:00Z");
}

#[test]
fn fr9_the_power_source_and_charge_come_from_pmset_output() {
    let ac = "Now drawing from 'AC Power'\n -InternalBattery-0 (id=35782755)\t100%; charged; 0:00 remaining present: true\n";
    assert_eq!(row::parse_pmset(ac), (Some("ac".into()), Some(100)));
    let battery = "Now drawing from 'Battery Power'\n -InternalBattery-0 (id=1)\t57%; discharging; 3:10 remaining present: true\n";
    assert_eq!(row::parse_pmset(battery), (Some("battery".into()), Some(57)));
    assert_eq!(row::parse_pmset("a desktop without a battery"), (None, None));
}

#[test]
fn fr10_a_debug_build_is_refused_and_a_release_build_is_not() {
    let why = row::refuse_debug_build(true).unwrap_err();
    assert!(why.contains("debug assertions"), "{why}");
    assert!(row::refuse_debug_build(false).is_ok());
}

#[test]
fn fr9_a_row_carries_the_conditions_the_engine_and_each_metric_as_median_min_max() {
    let fields = json!({"workload": "short-chat", "turn": 2});
    let r = row::row(&conditions(), &facts(), fields, &[("tokens_per_second", spread(&[10.0, 12.0, 11.0]).unwrap())]);
    for key in [
        "version", "commit", "dirty", "timestamp", "machine", "power_source", "battery_percent", "thermal_start", "build", "warmup_runs", "recorded_runs", "group", "engine",
        "engine_version", "settings", "model", "weights", "model_file", "workload", "turn", "results",
    ] {
        assert!(r.get(key).is_some(), "the row has no {key}: {r}");
    }
    assert_eq!(r["version"], "1.0.0-alpha.1");
    assert_eq!(r["build"]["debug_assertions"], false);
    assert_eq!(r["machine"]["performance_cores"], Value::Null, "a field the system did not give is null");
    assert_eq!(r["results"]["tokens_per_second"], json!({"median": 11.0, "min": 10.0, "max": 12.0}));
    assert_eq!(r["recorded_runs"], 3);
}

#[test]
fn fr99_a_metric_the_meter_did_not_give_is_named_unavailable_and_never_a_zero() {
    let w = build("short-chat", &[20, 40], 16, &words).unwrap();
    let gpu_only = |first, t| measurement(first, 33, Ok(energy(Some(20.0), None, 2.0)), t); // the GPU alone: no package power
    let runs = [gpu_only(500, "nominal"), gpu_only(600, "fair"), gpu_only(550, "nominal")];
    let refs: Vec<&Measurement> = runs.iter().collect();
    let r = run::turn_row(&conditions(), &facts(), &w, 1, Idle { gpu_watts: Some(0.1), system_watts: Some(8.0) }, &refs);
    let results = r["results"].as_object().unwrap();
    assert!(!results.contains_key("package_watts"), "{r}");
    assert!(r["unavailable"].as_array().unwrap().contains(&json!("package_watts")));
    assert_eq!(results["gpu_joules"]["median"], 20.0);
    assert_eq!(results["gpu_watts"]["median"], 10.0);
    assert_eq!(results["time_to_first_token_s"], json!({"median": 0.55, "min": 0.5, "max": 0.6}));
    assert_eq!(results["tokens_per_second"]["median"], 32.0, "32 tokens after the first over one second");
    assert_eq!(r["thermal_end"], "fair", "the hottest state at the end of any run");
    assert_eq!(r["turn"], 2);
    assert_eq!(r["idle_system_watts"], 8.0);
    assert_eq!(r["text_identical_across_runs"], true);
    // with the CPU too, the package is there
    let both = |t| measurement(500, 33, Ok(energy(Some(20.0), Some(10.0), 2.0)), t);
    let runs = [both("nominal"), both("nominal"), both("nominal")];
    let refs: Vec<&Measurement> = runs.iter().collect();
    let r = run::turn_row(&conditions(), &facts(), &w, 0, NO_IDLE, &refs);
    assert_eq!(r["results"]["package_watts"]["median"], 15.0);
    assert_eq!(r["idle_gpu_watts"], Value::Null);
    // a meter that failed in one run leaves the metric out altogether
    let mixed = [both("nominal"), measurement(500, 33, Err("no source".into()), "nominal"), both("nominal")];
    let refs: Vec<&Measurement> = mixed.iter().collect();
    let r = run::turn_row(&conditions(), &facts(), &w, 0, NO_IDLE, &refs);
    assert!(r["results"].get("gpu_joules").is_none() && r["unavailable"].as_array().unwrap().contains(&json!("gpu_joules")));
}

#[test]
fn fr9_a_dry_run_prints_the_rows_and_appends_nothing_and_a_real_run_appends_one_line_each() {
    let dir = std::env::temp_dir().join(format!("oxygen-bench-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("benchmarks.jsonl");
    let rows = vec![json!({"a": 1}), json!({"b": 2})];
    let said = run::write_rows(&rows, &path, true).unwrap();
    assert!(said.starts_with("dry run, not appended to"), "{said}");
    assert!(said.contains("{\"a\":1}"));
    assert!(!path.exists(), "a dry run wrote the record");
    run::write_rows(&rows, &path, false).unwrap();
    run::write_rows(&rows[..1], &path, false).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    assert_eq!(text.lines().count(), 3);
    assert!(text.lines().all(|l| serde_json::from_str::<Value>(l).is_ok()));
    std::fs::remove_dir_all(&dir).ok();
}

// ---- the API of the baselines ----

#[test]
fn the_request_is_streamed_greedy_and_uncached_and_keeps_the_messages_in_order() {
    let messages = vec![Msg { role: "user", text: "hi".into() }, Msg { role: "assistant", text: "hello".into() }, Msg { role: "user", text: "more".into() }];
    let body: Value = serde_json::from_str(&request_body(Some("m"), &messages, 64, json!({"cache_prompt": false}))).unwrap();
    assert_eq!(body["stream"], true);
    assert_eq!(body["temperature"], 0.0);
    assert_eq!(body["max_tokens"], 64);
    assert_eq!(body["model"], "m");
    assert_eq!(body["cache_prompt"], false);
    assert_eq!(body["stream_options"]["include_usage"], true);
    let roles: Vec<&str> = body["messages"].as_array().unwrap().iter().map(|m| m["role"].as_str().unwrap()).collect();
    assert_eq!(roles, ["user", "assistant", "user"]);
    let without: Value = serde_json::from_str(&request_body(None, &messages, 8, json!({}))).unwrap();
    assert!(without.get("model").is_none());
}

#[test]
fn the_events_are_text_reasoning_usage_and_the_end() {
    let text = parse_event(r#"{"choices":[{"delta":{"content":"Par"}}]}"#).unwrap();
    assert_eq!(text, vec![Event::Text("Par".into())]);
    let thought = parse_event(r#"{"choices":[{"delta":{"reasoning_content":"hm"}}]}"#).unwrap();
    assert_eq!(thought, vec![Event::Reasoning("hm".into())]);
    let usage = parse_event(r#"{"choices":[],"usage":{"prompt_tokens":40,"completion_tokens":7}}"#).unwrap();
    assert_eq!(usage, vec![Event::Usage { prompt_tokens: 40, completion_tokens: 7 }]);
    assert_eq!(parse_event("[DONE]").unwrap(), vec![Event::Done]);
    assert_eq!(parse_event(r#"{"choices":[{"delta":{"role":"assistant"}}]}"#).unwrap(), vec![Event::Other]);
    assert_eq!(parse_event(r#"{"choices":[{"delta":{"content":""}}]}"#).unwrap(), vec![Event::Other], "an empty text is not a token");
    assert!(parse_event("not json").is_err());
    assert!(parse_event(r#"{"error":{"message":"overloaded"}}"#).unwrap_err().contains("overloaded"));
}

#[test]
fn s7_the_tally_times_from_the_request_to_the_first_token_and_from_the_first_to_the_last() {
    let started = Instant::now();
    let at = |ms: u64| started + Duration::from_millis(ms);
    let mut t = Tally::default();
    t.push(Event::Other, at(10));
    t.push(Event::Text("a".into()), at(200));
    t.push(Event::Text("b".into()), at(300));
    t.push(Event::Text("c".into()), at(1200));
    t.push(Event::Usage { prompt_tokens: 40, completion_tokens: 3 }, at(1210));
    let r = t.finish(started).unwrap();
    assert_eq!(r.first_token, Duration::from_millis(200));
    assert_eq!(r.decode, Duration::from_millis(1000));
    assert_eq!((r.tokens, r.prompt_tokens, r.text.as_str()), (3, Some(40), "abc"));
    assert_eq!(r.tokens_per_second(), Some(2.0), "two tokens after the first, in one second");
    // without a usage block one event is one token
    let mut t = Tally::default();
    t.push(Event::Text("a".into()), at(5));
    assert_eq!(t.finish(started).unwrap().tokens_per_second(), None, "one token has no speed");
    // no token at all is a failure, not a fast answer
    assert!(Tally::default().finish(started).unwrap_err().contains("no token"));
}

// ---- the client ----

/// Serves one connection with the pieces of a response, pausing after each; returns the address and, when joined,
/// the request the client sent.
fn fake_server(pieces: Vec<(Vec<u8>, u64)>) -> (String, std::thread::JoinHandle<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let handle = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut seen = Vec::new();
        let mut buf = [0u8; 4096];
        loop {
            let n = stream.read(&mut buf).unwrap();
            seen.extend_from_slice(&buf[..n]);
            let text = String::from_utf8_lossy(&seen);
            if let Some(split) = text.find("\r\n\r\n") {
                let length: usize = text.lines().find_map(|l| l.to_ascii_lowercase().strip_prefix("content-length:").and_then(|v| v.trim().parse().ok())).unwrap_or(0);
                if seen.len() >= split + 4 + length {
                    break;
                }
            }
        }
        for (bytes, pause) in pieces {
            stream.write_all(&bytes).unwrap();
            stream.flush().unwrap();
            std::thread::sleep(Duration::from_millis(pause));
        }
        String::from_utf8_lossy(&seen).into_owned()
    });
    (addr, handle)
}

fn chunk(data: &str) -> Vec<u8> {
    format!("{:x}\r\n{data}\r\n", data.len()).into_bytes()
}

#[test]
fn a_chunked_body_is_decoded_even_when_a_chunk_splits_an_event() {
    let wire = b"4\r\ndata\r\n6\r\n: one\n\r\n0\r\n\r\n".to_vec();
    let mut out = String::new();
    Chunked::new(std::io::BufReader::new(&wire[..])).read_to_string(&mut out).unwrap();
    assert_eq!(out, "data: one\n");
}

#[test]
fn the_client_reads_server_sent_events_as_they_arrive_and_the_request_is_well_formed() {
    let head = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n".to_vec();
    let first = chunk("data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\n\n");
    let second = chunk("data: {\"choices\":[{\"delta\":{\"content\":\" there\"}}]}\n\ndata: {\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":2}}\n\n");
    let last = [chunk("data: [DONE]\n\n"), b"0\r\n\r\n".to_vec()].concat();
    let (addr, server) = fake_server(vec![(head, 0), (first, 300), (second, 0), (last, 0)]);
    let body = request_body(None, &[Msg { role: "user", text: "hi".into() }], 4, json!({}));
    let started = Instant::now();
    let mut tally = Tally::default();
    let mut payloads = 0;
    http::post_events(&addr, "/v1/chat/completions", &body, Duration::from_secs(10), &mut |data, at| {
        payloads += 1;
        for e in parse_event(data).unwrap() {
            tally.push(e, at);
        }
        true
    })
    .unwrap();
    let r = tally.finish(started).unwrap();
    assert_eq!((payloads, r.tokens, r.text.as_str(), r.prompt_tokens), (4, 2, "Hi there", Some(5)));
    assert!(r.decode >= Duration::from_millis(250), "the second token was sent 300 ms after the first and arrived {:?} after it", r.decode);
    let request = server.join().unwrap();
    assert!(request.starts_with("POST /v1/chat/completions HTTP/1.1\r\n"), "{request}");
    assert!(request.to_ascii_lowercase().contains("connection: close"));
    assert!(request.ends_with(&body));
}

#[test]
fn a_status_other_than_200_is_an_error_with_the_servers_words() {
    let bad = b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 17\r\n\r\n{\"error\":\"load\"}\n".to_vec();
    let (addr, server) = fake_server(vec![(bad, 0)]);
    let err = http::post_events(&addr, "/v1/chat/completions", "{}", Duration::from_secs(5), &mut |_, _| true).unwrap_err();
    server.join().unwrap();
    assert!(err.contains("503") && err.contains("load"), "{err}");
    let (addr, server) = fake_server(vec![(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok".to_vec(), 0)]);
    assert_eq!(http::get(&addr, "/health", Duration::from_secs(5)).unwrap(), (200, "ok".to_owned()));
    server.join().unwrap();
    assert!(http::get("127.0.0.1:1", "/", Duration::from_secs(1)).unwrap_err().contains("connecting"));
}

// ---- workloads ----

#[test]
fn fr8_each_turn_is_the_shortest_passage_that_reaches_its_target() {
    let w = build("short-chat", &workload::SHORT_TARGETS, 128, &words).unwrap();
    assert_eq!(w.turns.len(), 3);
    for (i, turn) in w.turns.iter().enumerate() {
        let size = words(&w.messages(i));
        assert!(size >= turn.target_tokens && size < turn.target_tokens + 2, "turn {}: {size} against {}", i + 1, turn.target_tokens);
    }
    // one word fewer would fall short
    let mut shorter = w.clone();
    let user = &mut shorter.turns[2].user;
    *user = user.rsplit_once(' ').unwrap().0.to_owned();
    assert!(words(&shorter.messages(2)) < 512);
    assert_eq!(passage(3), "The harbour town");
    assert_eq!(passage(0), "");
    assert_eq!(passage(500).split(' ').count(), 500);
}

#[test]
fn fr8_earlier_turns_carry_fixed_replies_so_every_engine_gets_the_same_prompt() {
    let w = build("short-chat", &[20, 30, 40], 16, &words).unwrap();
    let m = w.messages(2);
    let roles: Vec<&str> = m.iter().map(|m| m.role).collect();
    assert_eq!(roles, ["user", "assistant", "user", "assistant", "user"]);
    assert_eq!(m[1].text, CANNED_REPLY);
    assert_eq!(m[0].text, w.turns[0].user);
    assert_eq!(m[4].text, w.turns[2].user);
    assert_eq!(w.messages(0).len(), 1);
}

#[test]
fn fr8_a_target_no_passage_reaches_is_an_error_and_a_target_already_passed_is_the_instruction_alone() {
    let err = build("long", &[1_000_000], 8, &|_| 10).unwrap_err();
    assert!(err.contains("reaches"), "{err}");
    let w = build("w", &[5], 8, &|_| 100).unwrap();
    assert!(!w.turns[0].user.contains("harbour"));
}

// ---- the process guard ----

fn alive(pid: u32) -> bool {
    std::process::Command::new("kill").args(["-0", &pid.to_string()]).stderr(std::process::Stdio::null()).status().unwrap().success()
}

#[test]
fn a_server_that_never_answers_is_an_error_with_its_log_in_the_message() {
    let log = std::env::temp_dir().join(format!("oxygen-guard-{}.log", std::process::id()));
    let err = Server::start("sh", &["-c".into(), "echo starting up; sleep 60".into()], "127.0.0.1:1", "/health", &log, Duration::from_millis(1200)).err().unwrap();
    assert!(err.contains("not ready") && err.contains("starting up"), "{err}");
    std::fs::remove_file(&log).ok();
}

#[test]
fn a_server_that_exits_at_once_is_reported_with_its_last_words() {
    let log = std::env::temp_dir().join(format!("oxygen-guard-exit-{}.log", std::process::id()));
    let err = Server::start("sh", &["-c".into(), "echo model not found; exit 3".into()], "127.0.0.1:1", "/health", &log, Duration::from_secs(20)).err().unwrap();
    assert!(err.contains("exited") && err.contains("model not found"), "{err}");
    std::fs::remove_file(&log).ok();
}

#[test]
fn a_started_server_is_killed_when_it_goes_out_of_scope() {
    // a fake server that answers /health
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    std::thread::spawn(move || {
        for mut stream in listener.incoming().flatten() {
            let mut buf = [0u8; 1024];
            let _ = stream.read(&mut buf);
            let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok");
        }
    });
    let log = std::env::temp_dir().join(format!("oxygen-guard-drop-{}.log", std::process::id()));
    let server = Server::start("sleep", &["60".into()], &addr, "/health", &log, Duration::from_secs(10)).unwrap();
    let pid = server.pid();
    assert!(alive(pid));
    drop(server);
    assert!(!alive(pid), "the server process outlived its guard");
    std::fs::remove_file(&log).ok();
}

// ---- the cache flush ----

/// A server that answers every request with one token and keeps the bodies of the POSTs it was sent.
fn recording_server() -> (String, std::sync::Arc<std::sync::Mutex<Vec<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let bodies = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let kept = bodies.clone();
    std::thread::spawn(move || {
        for mut stream in listener.incoming().flatten() {
            let mut seen = Vec::new();
            let mut buf = [0u8; 4096];
            loop {
                let n = stream.read(&mut buf).unwrap_or(0);
                seen.extend_from_slice(&buf[..n]);
                let text = String::from_utf8_lossy(&seen).into_owned();
                if let Some(split) = text.find("\r\n\r\n") {
                    let length: usize = text.lines().find_map(|l| l.to_ascii_lowercase().strip_prefix("content-length:").and_then(|v| v.trim().parse().ok())).unwrap_or(0);
                    if seen.len() >= split + 4 + length || n == 0 {
                        if text.starts_with("POST") {
                            kept.lock().unwrap().push(text[split + 4..].to_owned());
                            let events = [chunk("data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\n\n"), chunk("data: [DONE]\n\n"), b"0\r\n\r\n".to_vec()].concat();
                            let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n");
                            let _ = stream.write_all(&events);
                        } else {
                            let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok");
                        }
                        break;
                    }
                }
                if n == 0 {
                    break;
                }
            }
        }
    });
    (addr, bodies)
}

#[test]
fn fr9_a_server_with_a_cache_it_cannot_switch_off_gets_an_unrelated_request_before_each_timed_one() {
    for flush in [true, false] {
        let (addr, bodies) = recording_server();
        let log = std::env::temp_dir().join(format!("oxygen-flush-{flush}-{}.log", std::process::id()));
        let server = Server::start("sleep", &["60".into()], &addr, "/health", &log, Duration::from_secs(10)).unwrap();
        let mut http = Http::new(server, facts(), json!({}), flush);
        let ask = [Msg { role: "user", text: "the real question".into() }];
        let reply = http.chat(&ask, 5).unwrap();
        assert_eq!(reply.tokens, 1);
        let bodies = bodies.lock().unwrap().clone();
        if flush {
            assert_eq!(bodies.len(), 2, "{bodies:?}");
            assert!(bodies[0].contains("\"max_tokens\":1") && !bodies[0].contains("the real question"), "{}", bodies[0]);
            assert!(bodies[1].contains("the real question") && bodies[1].contains("\"max_tokens\":5"));
        } else {
            assert_eq!(bodies.len(), 1);
            assert!(bodies[0].contains("the real question"));
        }
        std::fs::remove_file(&log).ok();
    }
}

// ---- the sustained chat ----

#[test]
fn fr8_a_sustained_row_compares_the_first_and_last_minutes_and_says_why_it_stopped() {
    let w = build("sustained", &[20, 40], 16, &words).unwrap();
    let hot = |first_ms: u64, tokens: usize, thermal: &str| measurement(first_ms, tokens, Ok(energy(Some(20.0), Some(5.0), 2.0)), thermal);
    // 100 tokens per 1 s decode at the start, 50 at the end: the machine slowed as it heated
    let samples = vec![(0.0, 1, hot(100, 101, "nominal")), (10.0, 2, hot(100, 101, "nominal")), (50.0, 1, hot(100, 51, "fair")), (60.0, 2, hot(100, 51, "serious"))];
    let r = run::sustained_row(&conditions(), &facts(), &w, Duration::from_secs(90), Duration::from_secs(15), "nominal", "the thermal state reached critical after 61 s", Duration::from_secs(61), &samples);
    assert_eq!(r["workload"], "sustained");
    assert_eq!(r["requests"], 4);
    assert_eq!(r["stopped_because"], "the thermal state reached critical after 61 s");
    assert_eq!(r["thermal_hottest"], "serious");
    assert_eq!(r["requests_ending_at_state"]["nominal"], 2);
    assert_eq!(r["samples"].as_array().unwrap().len(), 4);
    let res = &r["results"];
    assert_eq!(res["first_window_tokens_per_second"]["median"].as_f64().unwrap(), 100.0);
    assert_eq!(res["last_window_tokens_per_second"]["median"].as_f64().unwrap(), 50.0);
    assert_eq!(res["tokens_per_second"]["min"].as_f64().unwrap(), 50.0);
    assert_eq!(r["group"], "engines");
}
