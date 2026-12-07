//! The three engines behind one interface: ours in-process, llama.cpp and MLX through the HTTP servers the harness
//! starts and stops itself. Each request is timed at the client: from sending it to the first token that arrives,
//! and from the first token to the last.

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use super::http;
use super::openai::{parse_event, request_body, Event, Msg};
use super::row::EngineFacts;
use crate::chat::{History, Stops};
use crate::engine::{Engine, EngineOptions, Request};
use crate::{Sampling, SpmTokenizer};

/// What one request cost at the client.
#[derive(Debug, Clone, PartialEq)]
pub struct Reply {
    /// From sending the request to the first token reaching the client.
    pub first_token: Duration,
    /// From the first token to the last.
    pub decode: Duration,
    pub tokens: usize,
    /// The prompt's length as the engine counts it, when it says.
    pub prompt_tokens: Option<usize>,
    pub text: String,
    /// The server streamed reasoning apart from the reply (its text is not in `text`).
    pub reasoning_seen: bool,
}

impl Reply {
    /// Tokens after the first, per second after it; `None` with fewer than two tokens.
    pub fn tokens_per_second(&self) -> Option<f64> {
        let after_first = self.tokens.checked_sub(1).filter(|&n| n > 0)?;
        (self.decode.as_secs_f64() > 0.0).then(|| after_first as f64 / self.decode.as_secs_f64())
    }
}

/// How the figures of one request are folded from the events of its stream (also used by the tests).
#[derive(Debug, Default)]
pub struct Tally {
    pub first: Option<Instant>,
    pub last: Option<Instant>,
    pub events: usize,
    pub usage: Option<(usize, usize)>,
    pub text: String,
    pub reasoning_seen: bool,
}

impl Tally {
    pub fn push(&mut self, event: Event, at: Instant) {
        match event {
            Event::Text(t) => {
                self.token(at);
                self.text.push_str(&t);
            }
            Event::Reasoning(_) => {
                self.token(at);
                self.reasoning_seen = true;
            }
            Event::Usage { prompt_tokens, completion_tokens } => self.usage = Some((prompt_tokens, completion_tokens)),
            Event::Done | Event::Other => {}
        }
    }

    fn token(&mut self, at: Instant) {
        self.first.get_or_insert(at);
        self.last = Some(at);
        self.events += 1;
    }

    /// The reply, or why there is none: a request that produced no token is a failure, not a fast result.
    pub fn finish(self, started: Instant) -> Result<Reply, String> {
        let first = self.first.ok_or("the server streamed no token")?;
        let last = self.last.unwrap_or(first);
        // the server's own count when it gives one; otherwise one token per event
        let tokens = self.usage.map_or(self.events, |(_, c)| c);
        Ok(Reply {
            first_token: first.duration_since(started),
            decode: last.duration_since(first),
            tokens,
            prompt_tokens: self.usage.map(|(p, _)| p),
            text: self.text,
            reasoning_seen: self.reasoning_seen,
        })
    }
}

pub trait Driver {
    fn facts(&self) -> EngineFacts;
    /// One request with these messages; greedy, at most `max_new` tokens.
    fn chat(&mut self, messages: &[Msg], max_new: usize) -> Result<Reply, String>;
    /// The memory the engine holds now: the physical footprint of its process.
    fn memory_bytes(&mut self) -> Option<u64>;
}

fn model_file(path: &Path) -> Value {
    let size = std::fs::metadata(path).map(|m| m.len()).ok();
    json!({"path": path.display().to_string(), "size_bytes": size})
}

/// Our engine, in this process.
pub struct Ours {
    engine: Engine,
    tokenizer: SpmTokenizer,
    stops: Stops,
    facts: EngineFacts,
}

impl Ours {
    pub fn start(dir: &Path, context: usize, margin: usize) -> Result<Self, String> {
        let engine = Engine::start(dir, EngineOptions { context, margin, kv_budget: None, idle_unload: None, comfort: None }).map_err(|e| e.to_string())?;
        let tokenizer = SpmTokenizer::load(dir).map_err(|e| e.to_string())?;
        let stops = Stops::load(dir, &tokenizer).map_err(|e| e.to_string())?;
        let gguf = std::fs::read_dir(dir)
            .map_err(|e| format!("{}: {e}", dir.display()))?
            .filter_map(Result::ok)
            .map(|e| e.path())
            .find(|p| p.extension().is_some_and(|x| x == "gguf"))
            .ok_or_else(|| format!("{}: no .gguf file", dir.display()))?;
        let facts = EngineFacts {
            engine: "oxygen".into(),
            engine_version: format!("emberly-oxygen {}", env!("CARGO_PKG_VERSION")),
            settings: json!({"context": engine.info().context, "margin": margin, "sampling": "greedy", "thinking": false, "in_process": true}),
            model: gguf.file_stem().map_or(String::new(), |s| s.to_string_lossy().into_owned()),
            weights: "gguf".into(),
            model_file: model_file(&gguf),
        };
        Ok(Self { engine, tokenizer, stops, facts })
    }

    pub fn tokenizer(&self) -> &SpmTokenizer {
        &self.tokenizer
    }

    /// The prompt's length in tokens for these messages, as our template and tokenizer render it.
    pub fn count(&self, messages: &[Msg]) -> Result<usize, String> {
        count_tokens(&self.tokenizer, messages)
    }

    fn encode(&self, messages: &[Msg]) -> Result<Vec<u32>, String> {
        encode_messages(&self.tokenizer, messages)
    }
}

/// The prompt for these messages as our chat template renders it, as token IDs.
pub fn encode_messages(tokenizer: &SpmTokenizer, messages: &[Msg]) -> Result<Vec<u32>, String> {
    let mut history = History::new(None, false);
    for m in messages {
        if m.role == "user" {
            history.push_user(&m.text);
        } else {
            history.push_reply(&m.text, None);
        }
    }
    let prompt = history.prompt().map_err(|e| e.to_string())?;
    tokenizer.encode(&prompt).map_err(|e| e.to_string())
}

/// The prompt's length in tokens, which the workloads are sized with (all engines get the same messages; each counts
/// them with its own template, so its own figure is in its row).
pub fn count_tokens(tokenizer: &SpmTokenizer, messages: &[Msg]) -> Result<usize, String> {
    Ok(encode_messages(tokenizer, messages)?.len())
}

impl Driver for Ours {
    fn facts(&self) -> EngineFacts {
        self.facts.clone()
    }

    fn chat(&mut self, messages: &[Msg], max_new: usize) -> Result<Reply, String> {
        let prompt = self.encode(messages)?;
        let prompt_tokens = prompt.len();
        let request = Request { prompt, max_new_tokens: max_new, sampling: Sampling::default(), generator: None, stops: self.stops.stop_ids(), cancel: Default::default() };
        let mut stream = self.tokenizer.stream_decoder();
        let mut tally = Tally::default();
        let mut failure = None;
        let started = Instant::now();
        self.engine
            .run(request, &mut |token| {
                let at = Instant::now();
                match stream.push(token) {
                    Ok(piece) => {
                        // a token that completes no character still is a token
                        tally.token(at);
                        tally.text.push_str(&piece);
                        true
                    }
                    Err(e) => {
                        failure = Some(e.to_string());
                        false
                    }
                }
            })
            .map_err(|e| e.to_string())?;
        if let Some(e) = failure {
            return Err(e);
        }
        tally.text.push_str(&stream.finish());
        tally.usage = Some((prompt_tokens, tally.events));
        tally.finish(started)
    }

    fn memory_bytes(&mut self) -> Option<u64> {
        crate::meter::memory_footprint()
    }
}

/// A server process the harness started: stopped when this goes out of scope, so that no run leaves one behind.
pub struct Server {
    child: Child,
    pub addr: String,
    pub log: PathBuf,
}

impl Server {
    /// Starts `program args`, its output going to `log`, and waits until `ready_path` answers 200 on `addr`.
    pub fn start(program: &str, args: &[String], addr: &str, ready_path: &str, log: &Path, ready_within: Duration) -> Result<Self, String> {
        let out = File::create(log).map_err(|e| format!("{}: {e}", log.display()))?;
        let err = out.try_clone().map_err(|e| e.to_string())?;
        let child = Command::new(program)
            .args(args)
            .stdin(Stdio::null())
            .stdout(out)
            .stderr(err)
            .spawn()
            .map_err(|e| format!("starting {program}: {e}"))?;
        let mut server = Self { child, addr: addr.to_owned(), log: log.to_owned() };
        let deadline = Instant::now() + ready_within;
        loop {
            if let Some(status) = server.child.try_wait().map_err(|e| e.to_string())? {
                return Err(format!("{program} exited ({status}) before it was ready; its log: {}", server.tail()));
            }
            if matches!(http::get(addr, ready_path, Duration::from_secs(5)), Ok((200, _))) {
                return Ok(server);
            }
            if Instant::now() > deadline {
                return Err(format!("{program} was not ready after {} s; its log: {}", ready_within.as_secs(), server.tail()));
            }
            std::thread::sleep(Duration::from_millis(500));
        }
    }

    pub fn pid(&self) -> u32 {
        self.child.id()
    }

    fn tail(&self) -> String {
        let mut text = String::new();
        File::open(&self.log).and_then(|mut f| f.read_to_string(&mut text)).ok();
        let lines: Vec<&str> = text.lines().collect();
        lines[lines.len().saturating_sub(8)..].join(" | ")
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.child.kill().ok();
        self.child.wait().ok();
    }
}

/// The physical footprint of a process by the system's `footprint` tool, in bytes.
pub fn footprint_of(pid: u32) -> Option<u64> {
    let file = std::env::temp_dir().join(format!("oxygen-footprint-{}-{pid}.json", std::process::id()));
    let ok = Command::new("footprint").args(["-p", &pid.to_string(), "-f", "bytes", "--json"]).arg(&file).stdout(Stdio::null()).stderr(Stdio::null()).status().ok()?.success();
    let text = std::fs::read_to_string(&file).ok();
    std::fs::remove_file(&file).ok();
    if !ok {
        return None;
    }
    let v: Value = serde_json::from_str(&text?).ok()?;
    v.pointer("/processes/0/footprint")?.as_u64()
}

/// A baseline reached over HTTP.
pub struct Http {
    server: Server,
    facts: EngineFacts,
    model_field: Option<String>,
    extra: Value,
    timeout: Duration,
}

impl Http {
    fn chat_request(&self, messages: &[Msg], max_new: usize) -> String {
        request_body(self.model_field.as_deref(), messages, max_new, self.extra.clone())
    }
}

impl Driver for Http {
    fn facts(&self) -> EngineFacts {
        self.facts.clone()
    }

    fn chat(&mut self, messages: &[Msg], max_new: usize) -> Result<Reply, String> {
        let body = self.chat_request(messages, max_new);
        let mut tally = Tally::default();
        let mut bad = None;
        let started = Instant::now();
        http::post_events(&self.server.addr, "/v1/chat/completions", &body, self.timeout, &mut |data, at| match parse_event(data) {
            Ok(events) => {
                for e in events {
                    tally.push(e, at);
                }
                true
            }
            Err(e) => {
                bad = Some(e);
                false
            }
        })?;
        if let Some(e) = bad {
            return Err(e);
        }
        tally.finish(started)
    }

    fn memory_bytes(&mut self) -> Option<u64> {
        footprint_of(self.server.pid())
    }
}

fn free_port() -> Result<u16, String> {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").map_err(|e| e.to_string())?;
    Ok(listener.local_addr().map_err(|e| e.to_string())?.port())
}

fn first_line(text: &str) -> String {
    text.lines().next().unwrap_or("").trim().to_owned()
}

/// llama.cpp's `llama-server` on the same GGUF file as ours, with a cache of our default size, no prompt-cache
/// reuse between requests and no reasoning.
pub fn llama_cpp(gguf: &Path, context: usize, log: &Path) -> Result<Http, String> {
    let version = Command::new("llama-server").arg("--version").output().map_err(|e| format!("llama-server: {e}"))?;
    let version = String::from_utf8_lossy(&version.stderr).lines().chain(String::from_utf8_lossy(&version.stdout).lines()).find(|l| l.starts_with("version")).map_or_else(String::new, str::to_owned);
    let port = free_port()?;
    let addr = format!("127.0.0.1:{port}");
    let args: Vec<String> = [
        "-m", &gguf.display().to_string(), "--host", "127.0.0.1", "--port", &port.to_string(), "-c", &context.to_string(),
        "-np", "1", "--no-cache-prompt", "--no-webui", "--reasoning", "off",
    ]
    .iter()
    .map(|s| (*s).to_owned())
    .collect();
    let server = Server::start("llama-server", &args, &addr, "/health", log, Duration::from_secs(300))?;
    let facts = EngineFacts {
        engine: "llama.cpp".into(),
        engine_version: first_line(&version),
        settings: json!({"context": context, "slots": 1, "prompt_cache": false, "reasoning": "off", "sampling": "greedy", "flags": args[4..].join(" ").replace(&format!("--port {port} "), "")}),
        model: gguf.file_stem().map_or(String::new(), |s| s.to_string_lossy().into_owned()),
        weights: "gguf".into(),
        model_file: model_file(gguf),
    };
    Ok(Http { server, facts, model_field: None, extra: json!({"cache_prompt": false}), timeout: Duration::from_secs(900) })
}

/// MLX's `mlx_lm.server` on the 4-bit conversion in `dir`, without a cache of earlier prompts and without thinking.
pub fn mlx(dir: &Path, log: &Path) -> Result<Http, String> {
    let script = which("mlx_lm.server").ok_or("mlx_lm.server is not on the PATH (uv tool install mlx-lm)")?;
    let version = mlx_versions(&script);
    let port = free_port()?;
    let addr = format!("127.0.0.1:{port}");
    let args: Vec<String> = [
        "--model", &dir.display().to_string(), "--host", "127.0.0.1", "--port", &port.to_string(), "--prompt-cache-size", "1",
        "--chat-template-args", r#"{"enable_thinking": false}"#, "--temp", "0",
    ]
    .iter()
    .map(|s| (*s).to_owned())
    .collect();
    let server = Server::start(&script.display().to_string(), &args, &addr, "/health", log, Duration::from_secs(600))?;
    let config: Value = std::fs::read_to_string(dir.join("config.json")).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(Value::Null);
    let facts = EngineFacts {
        engine: "mlx".into(),
        engine_version: version,
        settings: json!({"slots": 1, "prompt_cache_entries": 1, "thinking": false, "sampling": "greedy", "quantization": quantization_summary(&config)}),
        model: dir.file_name().map_or(String::new(), |s| s.to_string_lossy().into_owned()),
        weights: "mlx affine 4-bit, group 64 (mixed with 8-bit layers)".into(),
        model_file: json!({"path": dir.display().to_string(), "size_bytes": dir_size(dir)}),
    };
    Ok(Http { server, facts, model_field: Some(dir.display().to_string()), extra: json!({}), timeout: Duration::from_secs(900) })
}

/// The quantization block of an MLX `config.json` in a few words: the default bits and group size, and how many
/// tensors are kept at another width (the file lists each of them).
pub fn quantization_summary(config: &Value) -> Value {
    let Some(q) = config.get("quantization").and_then(Value::as_object) else { return Value::Null };
    let overrides: Vec<&Value> = q.values().filter(|v| v.is_object()).collect();
    let width = |bits: u64| overrides.iter().filter(|v| v["bits"] == bits).count();
    json!({"bits": q.get("bits"), "group_size": q.get("group_size"), "mode": q.get("mode"), "tensors_at_other_widths": overrides.len(), "of_them_8_bit": width(8)})
}

fn dir_size(dir: &Path) -> u64 {
    std::fs::read_dir(dir).map(|rd| rd.filter_map(Result::ok).filter_map(|e| e.metadata().ok()).filter(|m| m.is_file()).map(|m| m.len()).sum()).unwrap_or(0)
}

fn which(name: &str) -> Option<PathBuf> {
    std::env::var_os("PATH").and_then(|paths| std::env::split_paths(&paths).map(|p| p.join(name)).find(|p| p.is_file()))
}

/// `mlx-lm` and `mlx` versions, asked of the Python the tool was installed with (the script's first line says which).
fn mlx_versions(script: &Path) -> String {
    let python = std::fs::read_to_string(script).ok().and_then(|t| t.lines().next().and_then(|l| l.strip_prefix("#!")).map(|s| s.trim().to_owned()));
    let Some(python) = python else { return "unknown".into() };
    let code = "import importlib.metadata as m; print('mlx-lm', m.version('mlx-lm'), 'mlx', m.version('mlx'))";
    Command::new(python).args(["-I", "-c", code]).output().ok().filter(|o| o.status.success()).map_or_else(|| "unknown".into(), |o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
}
