//! The HTTP API over a real local socket, on the tiny model (plan tasks 17.2 to 17.5; FR-103, FR-104, FR-90, FR-96,
//! FR-99, FR-28, HC-5, A-2, S-8, S-22, Spec §8.2): shape and validation, whole and streamed replies, the statistics
//! extension, the conversation's cache reused, a client that goes away while queued or while generating, requests
//! served in arrival order, and the loopback-only address.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::{Duration, Instant};

use emberly_oxygen::chat::{render_ids, GenerationDefaults, Message, RenderOptions, Role, Stops};
use emberly_oxygen::engine::{Engine, EngineOptions, Request};
use emberly_oxygen::server::{Server, ServerOptions};
use emberly_oxygen::{Sampling, SpmTokenizer};
use serde_json::{json, Value};

mod hardware;
use hardware::{gpu, hardware};

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/tiny/tiny-q40")
}

const CONTEXT: usize = 480;

struct World {
    engine: Arc<Engine>,
    tokenizer: Arc<SpmTokenizer>,
    stops: Arc<Stops>,
    server: Server,
}

fn serve_on(engine: &Arc<Engine>, tokenizer: &Arc<SpmTokenizer>, stops: &Arc<Stops>, statistics: bool) -> Server {
    let defaults = GenerationDefaults::load(&dir()).unwrap();
    Server::start(engine.clone(), tokenizer.clone(), stops.clone(), defaults, ServerOptions { model_name: "tiny".into(), statistics, thinking: false, port: 0, default_controls: Default::default(), prefill_reply: false }).unwrap()
}

fn world(statistics: bool) -> Option<World> {
    gpu()?;
    let engine = Arc::new(Engine::start(&dir(), EngineOptions { context: CONTEXT, margin: 24, kv_budget: None, idle_unload: None, reuse: true, comfort: None }).unwrap());
    let tokenizer = Arc::new(SpmTokenizer::load(&dir()).unwrap());
    let stops = Arc::new(Stops::load(&dir(), &tokenizer).unwrap());
    let server = serve_on(&engine, &tokenizer, &stops, statistics);
    Some(World { engine, tokenizer, stops, server })
}

struct Reply {
    status: u16,
    headers: Vec<(String, String)>,
    body: String,
}

impl Reply {
    fn json(&self) -> Value {
        serde_json::from_str(&self.body).unwrap_or_else(|e| panic!("{e}: {}", self.body))
    }
    fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    }
}

fn read_reply(stream: &mut TcpStream) -> Reply {
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).unwrap();
    let text = String::from_utf8_lossy(&raw).into_owned();
    let (head, body) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
    let mut lines = head.lines();
    let status = lines.next().unwrap().split_whitespace().nth(1).unwrap().parse().unwrap();
    let headers = lines.filter_map(|l| l.split_once(':')).map(|(k, v)| (k.trim().to_owned(), v.trim().to_owned())).collect();
    Reply { status, headers, body: body.to_owned() }
}

fn send(server: &Server, method: &str, path: &str, body: Option<&str>) -> Reply {
    let mut s = TcpStream::connect(server.local_addr()).unwrap();
    let body = body.unwrap_or("");
    s.write_all(format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()).as_bytes()).ok();
    read_reply(&mut s)
}

fn chat(server: &Server, body: Value) -> Reply {
    send(server, "POST", "/v1/chat/completions", Some(&body.to_string()))
}

fn user(text: &str) -> Value {
    json!({"role": "user", "content": text})
}

/// What the engine says for these messages, greedy: the text the server must return.
fn expected(w: &World, messages: &[Message], max_new: usize, thinking: bool) -> (String, usize) {
    let prompt = render_ids(&w.tokenizer, messages, RenderOptions { thinking, generation_prompt: true }).unwrap();
    let req = Request { prompt, max_new_tokens: max_new, sampling: Sampling::default(), generator: None, stops: w.stops.stop_ids(), cancel: Arc::new(AtomicBool::new(false)) };
    let mut stream = w.tokenizer.stream_decoder();
    let mut text = String::new();
    let f = w.engine.run(req, &mut |t| {
        text.push_str(&stream.push(t).unwrap());
        true
    });
    text.push_str(&stream.finish());
    (text, f.unwrap().generated_tokens)
}

fn msg(role: Role, text: &str) -> Message {
    Message { role, content: text.to_owned(), reasoning: None }
}

#[test]
fn fr103_models_lists_the_one_model_and_other_paths_and_methods_are_json_errors() {
    let _hw = hardware();
    let Some(w) = world(false) else { return };
    let r = send(&w.server, "GET", "/v1/models", None);
    assert_eq!(r.status, 200);
    let j = r.json();
    assert_eq!((j["object"].as_str(), j["data"].as_array().map(Vec::len), j["data"][0]["id"].as_str()), (Some("list"), Some(1), Some("tiny")));
    let r = send(&w.server, "GET", "/v1/nothing", None);
    assert_eq!(r.status, 404);
    assert!(r.json()["error"]["message"].as_str().unwrap().contains("/v1/nothing"));
    let r = send(&w.server, "GET", "/v1/chat/completions", None);
    assert_eq!(r.status, 405);
    let r = send(&w.server, "POST", "/v1/models", Some("{}"));
    assert_eq!(r.status, 405);
}

#[test]
fn fr103_a_whole_reply_has_openais_shape_and_the_engines_text_and_a_streamed_one_adds_up_to_the_same() {
    let _hw = hardware();
    let Some(w) = world(false) else { return };
    let messages = [msg(Role::System, "be brief"), msg(Role::User, "hello world")];
    let (text, n) = expected(&w, &messages, 8, false);
    let body = json!({"model": "tiny", "messages": [{"role": "system", "content": "be brief"}, user("hello world")], "temperature": 0, "max_tokens": 8});
    let r = chat(&w.server, body.clone());
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.header("content-type"), Some("application/json"));
    let j = r.json();
    assert_eq!(j["object"], "chat.completion");
    assert_eq!(j["model"], "tiny");
    assert_eq!(j["choices"][0]["message"]["role"], "assistant");
    assert_eq!(j["choices"][0]["message"]["content"].as_str().unwrap(), text);
    assert_eq!(j["usage"]["completion_tokens"].as_u64().unwrap() as usize, n);
    assert_eq!(j["usage"]["total_tokens"].as_u64().unwrap(), j["usage"]["prompt_tokens"].as_u64().unwrap() + n as u64);
    assert!(j["choices"][0]["finish_reason"] == "length" || j["choices"][0]["finish_reason"] == "stop");
    assert!(j.get("x_oxygen").is_none(), "no statistics unless the setting is on");
    assert!(j["choices"][0]["message"].get("reasoning_content").is_none(), "no reasoning field without thinking");
    // the same, streamed
    let mut streamed = body.clone();
    streamed["stream"] = json!(true);
    let r = chat(&w.server, streamed);
    assert_eq!(r.status, 200);
    assert_eq!(r.header("content-type"), Some("text/event-stream"));
    let events: Vec<&str> = r.body.split("\n\n").filter(|e| !e.is_empty()).collect();
    assert_eq!(*events.last().unwrap(), "data: [DONE]");
    let chunks: Vec<Value> = events[..events.len() - 1].iter().map(|e| serde_json::from_str(e.strip_prefix("data: ").unwrap()).unwrap()).collect();
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    let joined: String = chunks.iter().filter_map(|c| c["choices"][0]["delta"]["content"].as_str()).collect();
    assert_eq!(joined, text);
    let last = chunks.last().unwrap();
    assert!(last["choices"][0]["finish_reason"].is_string());
    assert_eq!(last["usage"]["completion_tokens"].as_u64().unwrap() as usize, n);
    assert!(chunks.iter().all(|c| c["object"] == "chat.completion.chunk"));
}

#[test]
fn fr103_a_request_with_a_field_the_engine_does_not_support_is_a_json_error_naming_it() {
    let _hw = hardware();
    let Some(w) = world(false) else { return };
    let ok = json!([user("hi")]);
    let cases: Vec<(Value, u16, &str)> = vec![
        (json!({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]}), 400, "image_url"),
        (json!({"messages": ok, "tools": [{"type": "function"}]}), 400, "tools"),
        (json!({"messages": ok, "n": 3}), 400, "n"),
        (json!({"messages": ok, "temperature": -2}), 400, "temperature"),
        (json!({"messages": ok, "top_p": 5}), 400, "top_p"),
        (json!({"messages": ok, "max_tokens": 0}), 400, "max_tokens"),
        (json!({"model": "tiny"}), 400, "messages"),
        (json!({"messages": [{"role": "tool", "content": "x"}]}), 400, "tool"),
    ];
    for (body, status, name) in cases {
        let r = chat(&w.server, body.clone());
        assert_eq!(r.status, status, "{body}: {}", r.body);
        let e = &r.json()["error"];
        assert!(e["message"].as_str().unwrap().contains(name) || e["param"].as_str().is_some_and(|p| p.contains(name)), "{name} not named: {e}");
        assert_eq!(e["type"], "invalid_request_error");
    }
    let r = send(&w.server, "POST", "/v1/chat/completions", Some("{not json"));
    assert_eq!(r.status, 400);
    assert!(r.json()["error"]["message"].as_str().unwrap().contains("JSON"));
    // a conversation that does not fit the context (FR-18, FR-36)
    let long = "word ".repeat(600);
    let r = chat(&w.server, json!({"messages": [user(&long)]}));
    assert_eq!(r.status, 400);
    assert_eq!(r.json()["error"]["code"], "context_length_exceeded");
    let r = chat(&w.server, json!({"messages": [user("hi")], "max_tokens": 5000}));
    assert_eq!(r.status, 400);
    assert_eq!(r.json()["error"]["param"], "max_tokens");
    // and the server goes on
    assert_eq!(chat(&w.server, json!({"messages": [user("hi")], "max_tokens": 2, "temperature": 0})).status, 200);
}

#[test]
fn fr103_a_body_over_the_limit_is_refused_and_chunked_and_expect_continue_requests_are_read() {
    let _hw = hardware();
    let Some(w) = world(false) else { return };
    let big = format!("{{\"messages\":[{{\"role\":\"user\",\"content\":\"{}\"}}]}}", "a".repeat(1_100_000));
    let r = send(&w.server, "POST", "/v1/chat/completions", Some(&big));
    assert_eq!(r.status, 413);
    // a chunked body
    let mut s = TcpStream::connect(w.server.local_addr()).unwrap();
    let body = json!({"messages": [user("hello")], "max_tokens": 3, "temperature": 0}).to_string();
    let (a, b) = body.split_at(10);
    write!(s, "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{a}\r\n{:x}\r\n{b}\r\n0\r\n\r\n", a.len(), b.len()).unwrap();
    let r = read_reply(&mut s);
    assert_eq!(r.status, 200, "{}", r.body);
    // Expect: 100-continue, as curl sends for a larger body
    let mut s = TcpStream::connect(w.server.local_addr()).unwrap();
    write!(s, "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nExpect: 100-continue\r\nContent-Length: {}\r\n\r\n", body.len()).unwrap();
    let mut line = String::new();
    BufReader::new(s.try_clone().unwrap()).read_line(&mut line).unwrap();
    assert!(line.contains("100"), "{line}");
    s.write_all(body.as_bytes()).unwrap();
    let rest = read_reply(&mut s);
    assert!(rest.body.contains("chat.completion"), "{}", rest.body);
}

#[test]
fn fr104_a_conversation_continued_over_http_computes_only_its_new_turn_and_replies_as_from_an_empty_cache() {
    let _hw = hardware();
    let Some(w) = world(true) else { return };
    let seeded = |messages: Value| json!({"messages": messages, "temperature": 4.0, "seed": 31, "max_tokens": 6});
    let first = chat(&w.server, seeded(json!([user("hello world")]))).json();
    let reply = first["choices"][0]["message"]["content"].as_str().unwrap().to_owned();
    let conversation = json!([user("hello world"), {"role": "assistant", "content": reply}, user("and then")]);
    let reused = chat(&w.server, seeded(conversation.clone())).json();
    let stats = &reused["x_oxygen"];
    assert!(stats["prompt_tokens_reused"].as_u64().unwrap() > 0, "{stats}");
    assert_eq!(stats["prompt_tokens_computed"].as_u64().unwrap() + stats["prompt_tokens_reused"].as_u64().unwrap(), reused["usage"]["prompt_tokens"].as_u64().unwrap());
    // an unrelated request in between empties what matches; the same conversation is then a cold pass
    chat(&w.server, json!({"messages": [user("something else entirely")], "max_tokens": 2}));
    let cold = chat(&w.server, seeded(conversation)).json();
    assert_eq!(cold["x_oxygen"]["prompt_tokens_reused"].as_u64().unwrap() <= 1, true, "{}", cold["x_oxygen"]);
    assert_eq!(reused["choices"][0]["message"]["content"], cold["choices"][0]["message"]["content"], "S-22: the same seed, the same text, with and without reuse");
    assert_eq!(reused["x_oxygen"]["seed"], 31);
}

#[test]
fn fr99_the_statistics_setting_adds_x_oxygen_and_changes_no_byte_of_the_text_s8() {
    let _hw = hardware();
    let Some(w) = world(false) else { return };
    let with = serve_on(&w.engine, &w.tokenizer, &w.stops, true);
    let body = json!({"messages": [user("hello world")], "temperature": 0, "max_tokens": 8});
    let off = chat(&w.server, body.clone()).json();
    let on = chat(&with, body).json();
    assert!(off.get("x_oxygen").is_none());
    let x = &on["x_oxygen"];
    for key in ["prompt_tokens_computed", "prompt_tokens_reused", "time_to_first_token_s", "thermal_state_start", "memory_bytes"] {
        assert!(x.get(key).is_some(), "{key} in {x}");
    }
    assert_eq!(off["choices"][0]["message"]["content"], on["choices"][0]["message"]["content"]);
    assert_eq!(off["usage"], on["usage"]);
}

#[test]
fn fr96_the_thinking_extension_switches_the_thinking_prompt_on_and_returns_the_reasoning_apart() {
    let _hw = hardware();
    let Some(w) = world(false) else { return };
    let messages = [msg(Role::User, "hello world")];
    let (text, _) = expected(&w, &messages, 8, true);
    let r = chat(&w.server, json!({"messages": [user("hello world")], "temperature": 0, "max_tokens": 8, "thinking": true})).json();
    assert!(r["choices"][0]["message"].get("reasoning_content").is_some_and(Value::is_string), "{r}");
    let content = r["choices"][0]["message"]["content"].as_str().unwrap();
    let reasoning = r["choices"][0]["message"]["reasoning_content"].as_str().unwrap();
    // the tiny model writes no thought: its whole text is the reply, as the engine says for the thinking prompt (the
    // splitting of a real thought is tested on scripted turns, crates/oxygen/tests/thinking.rs)
    assert_eq!((content, reasoning), (text.as_str(), ""));
}

#[test]
fn fr28_a_sampled_request_without_a_seed_returns_the_seed_it_took_and_that_seed_replays_it() {
    let _hw = hardware();
    let Some(w) = world(false) else { return };
    let body = json!({"messages": [user("hello world")], "temperature": 4.0, "max_tokens": 8});
    let r = chat(&w.server, body.clone());
    let seed: u64 = r.header("x-oxygen-seed").expect("the seed is returned").parse().unwrap();
    let mut again = body;
    again["seed"] = json!(seed);
    let r2 = chat(&w.server, again);
    assert_eq!(r.json()["choices"][0]["message"]["content"], r2.json()["choices"][0]["message"]["content"]);
    let greedy = chat(&w.server, json!({"messages": [user("hi")], "temperature": 0, "max_tokens": 2}));
    assert!(greedy.header("x-oxygen-seed").is_none(), "a greedy request has no seed");
}

#[test]
fn hc5_the_server_listens_on_the_loopback_address_only() {
    let _hw = hardware();
    let Some(w) = world(false) else { return };
    let addr = w.server.local_addr();
    assert!(addr.ip().is_loopback() && addr.is_ipv4(), "{addr}");
    assert_ne!(addr.port(), 0);
}

/// Occupies the engine for a while: requests of many tokens, queued directly.
fn busy(w: &World, n: usize) -> Vec<std::sync::mpsc::Receiver<emberly_oxygen::engine::Event>> {
    (0..n)
        .map(|k| {
            let req = Request { prompt: vec![1, 40 + k as u32, 41, 42], max_new_tokens: CONTEXT - 8, sampling: Sampling::default(), generator: None, stops: vec![], cancel: Arc::new(AtomicBool::new(false)) };
            w.engine.submit(req).unwrap()
        })
        .collect()
}

fn wait_for(what: &str, limit: Duration, mut done: impl FnMut() -> bool) {
    let start = Instant::now();
    while !done() {
        assert!(start.elapsed() < limit, "gave up waiting for {what}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn fr103_a_client_that_closes_while_its_request_is_queued_is_dropped_and_never_computed() {
    let _hw = hardware();
    let Some(w) = world(false) else { return };
    let before = w.engine.computed_requests();
    let blockers = busy(&w, 6);
    // a client queues behind them and leaves
    let mut s = TcpStream::connect(w.server.local_addr()).unwrap();
    let body = json!({"messages": [user("hello")], "max_tokens": 4}).to_string();
    write!(s, "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
    std::thread::sleep(Duration::from_millis(100));
    drop(s);
    wait_for("the drop", Duration::from_secs(20), || w.server.dropped_requests() == 1);
    // let the blockers finish; the dropped request must not have been computed
    for rx in blockers {
        while let Ok(e) = rx.recv() {
            if matches!(e, emberly_oxygen::engine::Event::Finished(_) | emberly_oxygen::engine::Event::Failed(_)) {
                break;
            }
        }
    }
    assert_eq!(w.engine.computed_requests() - before, 6, "only the six blockers were computed");
}

#[test]
fn fr103_a_client_that_closes_during_a_stream_stops_the_generation_and_one_that_stays_gets_it_all() {
    let _hw = hardware();
    let Some(w) = world(false) else { return };
    let long = json!({"messages": [user("hello")], "max_tokens": CONTEXT - 30, "stream": true, "temperature": 0});
    // the control: a client that reads to the end sees a complete stream and nothing is dropped
    let r = chat(&w.server, json!({"messages": [user("hello")], "max_tokens": 5, "stream": true, "temperature": 0}));
    assert!(r.body.ends_with("data: [DONE]\n\n"));
    assert_eq!(w.server.dropped_requests(), 0);
    // a client that reads one chunk and goes
    let mut s = TcpStream::connect(w.server.local_addr()).unwrap();
    let text = long.to_string();
    write!(s, "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{text}", text.len()).unwrap();
    let mut reader = BufReader::new(s.try_clone().unwrap());
    let mut line = String::new();
    while !line.starts_with("data:") {
        line.clear();
        reader.read_line(&mut line).unwrap();
    }
    drop(reader);
    drop(s);
    wait_for("the drop", Duration::from_secs(20), || w.server.dropped_requests() == 1);
    // the engine is free again at once: a short request is answered promptly
    let start = Instant::now();
    let r = chat(&w.server, json!({"messages": [user("hi")], "max_tokens": 2, "temperature": 0}));
    assert_eq!(r.status, 200);
    assert!(start.elapsed() < Duration::from_secs(10), "{:?}", start.elapsed());
}

#[test]
fn a2_requests_are_served_one_at_a_time_in_arrival_order_and_the_wait_is_time_to_first_token() {
    let _hw = hardware();
    let Some(w) = world(true) else { return };
    let blockers = busy(&w, 2);
    let addr = w.server.local_addr();
    let start = Instant::now();
    let mut clients = Vec::new();
    for k in 0..3 {
        std::thread::sleep(Duration::from_millis(150)); // arrival order
        clients.push(std::thread::spawn(move || {
            let mut s = TcpStream::connect(addr).unwrap();
            let body = json!({"messages": [{"role": "user", "content": format!("request {k}")}], "max_tokens": 3, "temperature": 0}).to_string();
            write!(s, "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
            let r = read_reply(&mut s);
            (start.elapsed(), r)
        }));
    }
    let done: Vec<(Duration, Reply)> = clients.into_iter().map(|c| c.join().unwrap()).collect();
    for (_, r) in &done {
        assert_eq!(r.status, 200, "{}", r.body);
    }
    assert!(done[0].0 <= done[1].0 && done[1].0 <= done[2].0, "served in arrival order: {:?}", done.iter().map(|d| d.0).collect::<Vec<_>>());
    let waited = done[0].1.json()["x_oxygen"]["time_to_first_token_s"].as_f64().unwrap();
    println!("first request's time to first token with two long requests ahead of it: {waited:.3} s (its own work is a few ms)");
    drop(blockers);
}
