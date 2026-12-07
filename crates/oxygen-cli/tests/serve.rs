//! The `serve` command through the built binary on the tiny model (plan task 17.7; FR-103, FR-105, C-1, S-8, HC-5):
//! it starts, answers an OpenAI-shaped request over 127.0.0.1 with the text `chat` gives, reads its settings from the
//! file and the command line, changes no byte of the text with the log level or the statistics setting, and says so
//! when it cannot listen. The API's shape and behaviour are tested in `crates/oxygen/tests/server.rs`.

mod common;

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::channel;
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use common::{root, run};
use serde_json::{json, Value};

fn model() -> String {
    root().join("crates/oxygen/tests/data/tiny/tiny-q40").to_str().unwrap().to_owned()
}

fn one_at_a_time() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|p| p.into_inner())
}

struct Serving {
    child: Child,
    port: u16,
    /// The lines the server wrote before it said where it listens (the settings, with -v).
    startup: Vec<String>,
    /// Kept so that the reader thread keeps draining standard error: a closed pipe would make the server's logging fail.
    _stderr: std::sync::mpsc::Receiver<String>,
}

impl Drop for Serving {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn serve(extra: &[&str]) -> Serving {
    let model = model();
    let mut args = vec!["serve", "--model-dir", &model, "--port", "0", "--context", "400"];
    args.extend_from_slice(extra);
    let mut child = Command::new(env!("CARGO_BIN_EXE_emberly-oxygen")).args(&args).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    let stderr = child.stderr.take().unwrap();
    let (tx, rx) = channel();
    std::thread::spawn(move || {
        for line in BufReader::new(stderr).lines().map_while(Result::ok) {
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    let (mut port, mut startup) = (None, Vec::new());
    while port.is_none() {
        let line = rx.recv_timeout(Duration::from_secs(60)).expect("the server says where it listens");
        startup.push(line.clone());
        if let Some(rest) = line.strip_prefix("listening on http://127.0.0.1:") {
            port = rest.split_whitespace().next().and_then(|p| p.parse().ok());
        }
    }
    Serving { child, port: port.unwrap(), startup, _stderr: rx }
}

fn post(s: &Serving, body: Value) -> Value {
    let mut c = TcpStream::connect(("127.0.0.1", s.port)).unwrap();
    let body = body.to_string();
    write!(c, "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
    let mut raw = String::new();
    c.read_to_string(&mut raw).unwrap();
    let (_, body) = raw.split_once("\r\n\r\n").unwrap_or_else(|| panic!("no HTTP reply: {raw:?}"));
    serde_json::from_str(body).unwrap_or_else(|e| panic!("{e}: {body:?}"))
}

#[test]
fn fr103_serve_answers_a_request_with_the_text_chat_gives_and_writes_nothing_to_standard_output() {
    let _g = one_at_a_time();
    let mut s = serve(&[]);
    let reply = post(&s, json!({"messages": [{"role": "user", "content": "hello world"}], "temperature": 0, "max_tokens": 8}));
    let content = reply["choices"][0]["message"]["content"].as_str().unwrap().to_owned();
    let chat = run(&["chat", "--model-dir", &model(), "--max-new-tokens", "8", "--temperature", "0", "--context", "400"], Some(b"hello world\n"));
    assert_eq!(String::from_utf8(chat.stdout).unwrap(), format!("{content}\n"), "the server and the chat command say the same");
    // standard output stays empty: the address and the logs are on standard error
    s.child.kill().unwrap();
    let mut out = String::new();
    s.child.stdout.take().unwrap().read_to_string(&mut out).unwrap();
    assert_eq!(out, "");
}

#[test]
fn s8_the_log_level_changes_no_byte_of_the_text_and_the_statistics_setting_only_adds_a_field() {
    let _g = one_at_a_time();
    let body = json!({"messages": [{"role": "user", "content": "hello world"}], "temperature": 0, "max_tokens": 8});
    let plain = post(&serve(&[]), body.clone());
    let loud = post(&serve(&["-vv"]), body.clone());
    let stats = post(&serve(&["--stats"]), body.clone());
    assert_eq!(plain["choices"], loud["choices"], "{loud}");
    assert_eq!(plain["usage"], loud["usage"]);
    assert_eq!(plain["choices"], stats["choices"], "{stats}");
    assert!(plain.get("x_oxygen").is_none() && stats.get("x_oxygen").is_some());
}

#[test]
fn c1_serve_reads_its_port_idle_period_and_defaults_from_the_file_and_the_command_line_wins() {
    let _g = one_at_a_time();
    let dir = std::env::temp_dir().join(format!("oxygen-serve-config-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("config.toml");
    std::fs::write(&file, "port = 9999\nidle_unload_minutes = 3\nstatistics = true\n[sampling]\ntemperature = 0\n").unwrap();
    let s = serve(&["-v", "--config", file.to_str().unwrap(), "--idle-unload", "7"]);
    let line = s.startup.iter().find(|l| l.contains("settings in effect")).cloned();
    let line = line.expect("the settings are logged with -v");
    for needle in ["idle_unload_minutes = 7 (command line)", "port = 0 (command line)", "statistics = true (config file)"] {
        // the port: serve() passes --port 0 on the command line in these tests
        assert!(line.contains(needle), "{needle:?} not in {line}");
    }
    // the file's statistics setting and temperature are in force: statistics present, greedy so the same text twice
    let body = json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4});
    let (a, b) = (post(&s, body.clone()), post(&s, body));
    assert!(a.get("x_oxygen").is_some());
    assert_eq!(a["choices"], b["choices"]);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn hc5_serve_says_so_when_it_cannot_listen_and_a_bad_setting_is_an_error_before_the_model_loads() {
    let _g = one_at_a_time();
    let taken = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = taken.local_addr().unwrap().port().to_string();
    let r = run(&["serve", "--model-dir", &model(), "--port", &port, "--context", "400"], None);
    assert_eq!(r.code, 1, "{}", r.stderr);
    assert!(r.stdout.is_empty());
    assert!(r.stderr.contains(&format!("cannot listen on 127.0.0.1:{port}")), "{}", r.stderr);
    let dir = std::env::temp_dir().join(format!("oxygen-serve-bad-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("config.toml");
    std::fs::write(&file, "port = 0\n").unwrap();
    let r = run(&["serve", "--model-dir", &model(), "--config", file.to_str().unwrap()], None);
    assert_eq!(r.code, 1);
    assert!(r.stderr.contains("`port`") && r.stderr.contains("config.toml"), "{}", r.stderr);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn fr105_a_request_cannot_change_the_comfort_settings_and_x_oxygen_names_the_preset_and_the_limit() {
    let _g = one_at_a_time();
    let s = serve(&["--stats", "--preset", "cool"]);
    let body = json!({"messages": [{"role": "user", "content": "hello world"}], "temperature": 0, "max_tokens": 6});
    let a = post(&s, body.clone());
    assert_eq!(a["x_oxygen"]["preset"], "cool");
    assert!(a["x_oxygen"].get("binding_limit").is_some() && a["x_oxygen"].get("tokens_per_second_lost").is_some(), "{a}");
    // a request that asks for another preset or a limit is refused, naming the field; the settings stay as they were
    for (field, value) in [("preset", json!("max")), ("speed_cap", json!(1000)), ("thermal_limit", json!("critical")), ("power_limit", json!(100))] {
        let mut asked = body.clone();
        asked[field] = value;
        let r = post(&s, asked);
        assert_eq!(r["error"]["param"], field, "{r}");
    }
    let b = post(&s, body.clone());
    assert_eq!(b["x_oxygen"]["preset"], "cool", "{b}");
    assert_eq!(a["choices"], b["choices"]);
    let bad = serve_fails(&["--preset", "turbo"]);
    assert!(bad.contains("turbo") && bad.contains("balanced") && bad.contains("battery"), "{bad}");
}

fn serve_fails(extra: &[&str]) -> String {
    let model = model();
    let mut args = vec!["serve", "--model-dir", &model, "--port", "0"];
    args.extend_from_slice(extra);
    let r = run(&args, None);
    assert_eq!(r.code, 1, "{}", r.stderr);
    r.stderr
}
