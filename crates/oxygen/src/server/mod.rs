//! The local HTTP API (Spec §8.2; Requirements FR-103 to FR-105, FR-104, FR-98, HC-5, A-2): an OpenAI-shaped
//! `GET /v1/models` and `POST /v1/chat/completions`, whole or streamed as server-sent events, on the loopback address
//! only. A connection is a thread that parses the request, checks it (`api`), renders the conversation with the chat
//! template and queues it on the engine thread, which serves requests one at a time in arrival order (A-2) and reuses
//! the cache of the last one (FR-104: the server's one session is the engine's cache). A client that goes away while
//! its request is queued or running is noticed at once, within 50 ms of waiting or at the next token, and its request
//! is dropped (FR-103). Written on `std::net`: the spike of plan §5, Phase 17 found that `tiny_http` cannot see it.

mod api;
mod http;

use std::io::{self, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::RecvTimeoutError;
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

use crate::chat::{prefix_before_next_user, render_ids, ChatControls, Message, Role, GenerationDefaults, Piece, RenderOptions, Splitter, Stops};
use crate::engine::{Engine, Event, Finish, Request, StopReason};
use crate::{Generator, SpmTokenizer};

pub use api::{parse_chat, ApiError, ChatParams};

/// The largest request body accepted (initial; plan §6).
pub const MAX_BODY: usize = 1 << 20;
/// Connections handled at once; more are answered 503.
const MAX_CONNECTIONS: usize = 64;

#[derive(Debug, Clone)]
pub struct ServerOptions {
    /// The model's name, as `GET /v1/models` lists it and replies carry it.
    pub model_name: String,
    /// Add the run statistics to each reply as `x_oxygen` (FR-99); the generated text is the same either way (S-8).
    pub statistics: bool,
    /// The default of the request's `thinking` extension (FR-96).
    pub thinking: bool,
    /// The port on the loopback address; 0 takes a free one.
    pub port: u16,
    /// Sampling controls a request that gives none uses, over the model's published defaults (the configuration
    /// file's `[sampling]`).
    pub default_controls: ChatControls,
    /// After a reply, read the conversation including it into the cache while the client is idle (plan 23.2).
    pub prefill_reply: bool,
}

struct Shared {
    engine: Arc<Engine>,
    tokenizer: Arc<SpmTokenizer>,
    stops: Arc<Stops>,
    defaults: GenerationDefaults,
    options: ServerOptions,
    active: AtomicUsize,
    counter: AtomicU64,
    /// Requests dropped because their client went away (queued or running).
    dropped: Arc<AtomicUsize>,
}

pub struct Server {
    addr: SocketAddr,
    dropped: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Server {
    /// Binds `127.0.0.1:<port>`, and only that address (HC-5: there is no setting for another), and serves it on a
    /// thread of its own. Nothing polls while no client is connected: the thread waits in `accept`.
    pub fn start(engine: Arc<Engine>, tokenizer: Arc<SpmTokenizer>, stops: Arc<Stops>, defaults: GenerationDefaults, options: ServerOptions) -> io::Result<Server> {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, options.port))?;
        let addr = listener.local_addr()?;
        let stop = Arc::new(AtomicBool::new(false));
        let dropped = Arc::new(AtomicUsize::new(0));
        let shared = Arc::new(Shared { engine, tokenizer, stops, defaults, options, active: AtomicUsize::new(0), counter: AtomicU64::new(0), dropped: dropped.clone() });
        let flag = stop.clone();
        let thread = std::thread::Builder::new().name("oxygen-server".into()).spawn(move || accept_loop(listener, shared, flag))?;
        tracing::info!(target: "oxygen::server", %addr, "listening");
        Ok(Server { addr, dropped, stop, thread: Some(thread) })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    /// How many requests were dropped because their client went away, while queued or while generating (FR-103).
    pub fn dropped_requests(&self) -> usize {
        self.dropped.load(Ordering::SeqCst)
    }

    /// Blocks until the server is stopped (it is, by being dropped on another thread; the command line just ends the
    /// process).
    pub fn wait(mut self) {
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(self.addr); // wakes `accept`
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn accept_loop(listener: TcpListener, shared: Arc<Shared>, stop: Arc<AtomicBool>) {
    for stream in listener.incoming() {
        if stop.load(Ordering::SeqCst) {
            break;
        }
        let Ok(mut stream) = stream else { continue };
        if shared.active.fetch_add(1, Ordering::SeqCst) >= MAX_CONNECTIONS {
            shared.active.fetch_sub(1, Ordering::SeqCst);
            let _ = http::write_json(&mut stream, 503, &ApiError::new(503, "too many connections").body(), &[]);
            continue;
        }
        let shared = shared.clone();
        let spawned = std::thread::Builder::new().name("oxygen-connection".into()).spawn({
            let shared = shared.clone();
            move || {
                handle(stream, &shared);
                shared.active.fetch_sub(1, Ordering::SeqCst);
            }
        });
        if spawned.is_err() {
            shared.active.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

fn handle(mut stream: TcpStream, shared: &Shared) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let request = match http::read_request(&mut stream, MAX_BODY) {
        Ok(Some(r)) => r,
        Ok(None) => return,
        Err(e) => return reply_error(&mut stream, &e, "-", "-"),
    };
    let _ = stream.set_read_timeout(None);
    match (request.method.as_str(), request.path.as_str()) {
        ("GET", "/v1/models") => {
            let _ = http::write_json(&mut stream, 200, &api::models_json(&shared.options.model_name, now()), &[]);
            tracing::info!(target: "oxygen::server", "GET /v1/models 200");
        }
        ("POST", "/v1/chat/completions") => chat(stream, shared, &request.body),
        (_, "/v1/models") => reply_error(&mut stream, &ApiError::new(405, "use GET for /v1/models"), &request.method, &request.path),
        (_, "/v1/chat/completions") => reply_error(&mut stream, &ApiError::new(405, "use POST for /v1/chat/completions"), &request.method, &request.path),
        (_, path) => reply_error(&mut stream, &ApiError::new(404, format!("no such path `{path}`: this server has /v1/models and /v1/chat/completions")), &request.method, &request.path),
    }
}

fn reply_error(stream: &mut TcpStream, e: &ApiError, method: &str, path: &str) {
    let _ = http::write_json(stream, e.status, &e.body(), &[]);
    if e.status == 413 {
        // the body that was refused is still coming: read it off, or closing would reset the connection and the
        // client would never see the answer
        let _ = stream.shutdown(std::net::Shutdown::Write);
        let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
        let (mut sink, mut left) = ([0u8; 16 * 1024], 8usize << 20);
        while left > 0 {
            match io::Read::read(stream, &mut sink) {
                Ok(0) | Err(_) => break,
                Ok(n) => left = left.saturating_sub(n),
            }
        }
    }
    tracing::info!(target: "oxygen::server", "{method} {path} {}: {}", e.status, e.message);
}

/// Whether the client has closed its end: a read that returns 0 bytes. A client that only shuts down its sending side
/// while it waits for the answer is taken as gone too (curl, browsers and the OpenAI libraries do not do that).
fn client_gone(stream: &TcpStream) -> bool {
    if stream.set_nonblocking(true).is_err() {
        return true;
    }
    let mut byte = [0u8; 1];
    let gone = match stream.peek(&mut byte) {
        Ok(0) => true,
        Ok(_) => false,
        Err(e) => e.kind() != io::ErrorKind::WouldBlock,
    };
    let _ = stream.set_nonblocking(false);
    gone
}

fn chat(mut stream: TcpStream, shared: &Shared, body: &[u8]) {
    let params = match api::parse_chat(body) {
        Ok(p) => p,
        Err(e) => return reply_error(&mut stream, &e, "POST", "/v1/chat/completions"),
    };
    let thinking = params.thinking.unwrap_or(shared.options.thinking);
    let (mine, base) = (params.controls, shared.options.default_controls);
    let controls = ChatControls {
        temperature: mine.temperature.or(base.temperature),
        top_k: mine.top_k.or(base.top_k),
        top_p: mine.top_p.or(base.top_p),
        repetition_penalty: mine.repetition_penalty.or(base.repetition_penalty),
        seed: mine.seed.or(base.seed),
    };
    let sampling = shared.defaults.chat_sampling(&controls);
    if let Err(e) = sampling.validate() {
        return reply_error(&mut stream, &ApiError::new(400, e.to_string()), "POST", "/v1/chat/completions");
    }
    let prompt = match render_ids(&shared.tokenizer, &params.messages, RenderOptions { thinking, generation_prompt: true }) {
        Ok(p) => p,
        Err(e) => return reply_error(&mut stream, &ApiError::new(400, e.to_string()).param("messages"), "POST", "/v1/chat/completions"),
    };
    let context = shared.engine.info().context;
    let max_new = params.max_tokens.unwrap_or_else(|| context.saturating_sub(prompt.len()));
    if prompt.len() + max_new > context || max_new == 0 {
        let message = format!("a conversation of {} tokens plus {max_new} new tokens does not fit the context of {context}", prompt.len());
        let param = if params.max_tokens.is_some() && prompt.len() < context { "max_tokens" } else { "messages" };
        return reply_error(&mut stream, &ApiError::new(400, message).param(param).code("context_length_exceeded"), "POST", "/v1/chat/completions");
    }
    // a sampled request takes a seed from the clock when it has none, and says which (FR-28)
    let seed = (sampling.temperature > 0.0).then(|| sampling.seed.unwrap_or_else(|| SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64)));
    let cancel = Arc::new(AtomicBool::new(false));
    let request = Request { prompt: prompt.clone(), max_new_tokens: max_new, sampling, generator: seed.map(Generator::new), stops: shared.stops.stop_ids(), cancel: cancel.clone() };
    let events = match shared.engine.submit(request) {
        Ok(rx) => rx,
        Err(e) => return reply_error(&mut stream, &ApiError::new(500, e.to_string()), "POST", "/v1/chat/completions"),
    };
    let id = format!("chatcmpl-{}-{}", now(), shared.counter.fetch_add(1, Ordering::SeqCst));
    let created = now();
    let model = shared.options.model_name.as_str();
    let mut decoder = shared.tokenizer.stream_decoder();
    let mut splitter = thinking.then(Splitter::new);
    let (mut content, mut reasoning) = (String::new(), String::new());
    let mut head_sent = false;
    let seed_header: Vec<(&str, String)> = seed.map(|s| vec![("X-Oxygen-Seed", s.to_string())]).unwrap_or_default();
    let gone = |cancel: &AtomicBool| cancel.store(true, Ordering::SeqCst);
    let deliver = |stream: &mut TcpStream, pieces: Vec<Piece>, head_sent: &mut bool, content: &mut String, reasoning: &mut String| -> io::Result<()> {
        for piece in pieces {
            let (field, text) = match &piece {
                Piece::Reply(t) => ("content", t),
                Piece::Reasoning(t) => ("reasoning_content", t),
            };
            match piece {
                Piece::Reply(_) => content.push_str(text),
                Piece::Reasoning(_) => reasoning.push_str(text),
            }
            if params.stream {
                if !*head_sent {
                    http::write_head(stream, 200, "text/event-stream", None, &[("Cache-Control", "no-cache".into())])?;
                    sse(stream, &api::chunk_json(&id, created, model, json!({"role": "assistant", "content": ""}), None, None))?;
                    *head_sent = true;
                }
                sse(stream, &api::chunk_json(&id, created, model, json!({ field: text }), None, None))?;
            }
        }
        Ok(())
    };
    let finish: Finish = loop {
        match events.recv_timeout(Duration::from_millis(50)) {
            Ok(Event::Token(token)) => {
                let text = match decoder.push(token) {
                    Ok(t) => t,
                    Err(e) => {
                        gone(&cancel);
                        return reply_error(&mut stream, &ApiError::new(500, e.to_string()), "POST", "/v1/chat/completions");
                    }
                };
                let pieces = match splitter.as_mut() {
                    Some(s) => s.push(&text),
                    None if text.is_empty() => Vec::new(),
                    None => vec![Piece::Reply(text)],
                };
                if deliver(&mut stream, pieces, &mut head_sent, &mut content, &mut reasoning).is_err() || client_gone(&stream) {
                    gone(&cancel);
                    shared.dropped.fetch_add(1, Ordering::SeqCst);
                    tracing::info!(target: "oxygen::server", "the client went away: request dropped");
                    return;
                }
            }
            Ok(Event::Finished(f)) => break f,
            Ok(Event::Failed(message)) => {
                if head_sent {
                    let _ = sse(&mut stream, &json!({"error": {"message": message, "type": "server_error"}}).to_string());
                } else {
                    reply_error(&mut stream, &ApiError::new(500, message), "POST", "/v1/chat/completions");
                }
                return;
            }
            Err(RecvTimeoutError::Timeout) => {
                if client_gone(&stream) {
                    gone(&cancel);
                    shared.dropped.fetch_add(1, Ordering::SeqCst);
                    tracing::info!(target: "oxygen::server", "the client went away while waiting: request dropped");
                    return;
                }
            }
            Err(RecvTimeoutError::Disconnected) => return reply_error(&mut stream, &ApiError::new(500, "the engine thread has stopped"), "POST", "/v1/chat/completions"),
        }
    };
    // the end of the text: what the decoders and the splitter held back
    let tail = decoder.finish();
    let mut pieces = match splitter.as_mut() {
        Some(s) => s.push(&tail),
        None if tail.is_empty() => Vec::new(),
        None => vec![Piece::Reply(tail)],
    };
    if let Some(s) = splitter.take() {
        pieces.extend(s.finish());
    }
    if deliver(&mut stream, pieces, &mut head_sent, &mut content, &mut reasoning).is_err() {
        return;
    }
    let reason = match finish.reason {
        StopReason::Length => "length",
        _ => "stop",
    };
    if shared.options.prefill_reply {
        // the conversation as the client will most likely send it back, read ahead while it is idle
        let mut all = params.messages.clone();
        all.push(Message { role: Role::Assistant, content: content.clone(), reasoning: (thinking && !reasoning.is_empty()).then(|| reasoning.trim().to_owned()) });
        if let Ok(text) = prefix_before_next_user(&all, thinking) {
            if let Ok(ids) = shared.tokenizer.encode(&text) {
                let _ = shared.engine.warm(ids, Default::default());
            }
        }
    }
    let usage = api::Usage { prompt_tokens: finish.prompt_tokens, completion_tokens: finish.generated_tokens };
    let extra = shared.options.statistics.then(|| statistics(&finish, seed));
    tracing::info!(target: "oxygen::server", "POST /v1/chat/completions 200: prompt {} (reused {}), generated {}, seed {:?}", finish.prompt_tokens, finish.reused_tokens, finish.generated_tokens, seed);
    if params.stream {
        if !head_sent {
            let _ = http::write_head(&mut stream, 200, "text/event-stream", None, &[("Cache-Control", "no-cache".into())]);
            let _ = sse(&mut stream, &api::chunk_json(&id, created, model, json!({"role": "assistant", "content": ""}), None, None));
        }
        let last = api::chunk_json(&id, created, model, json!({}), Some(reason), Some((usage, extra)));
        let _ = sse(&mut stream, &last).and_then(|_| stream.write_all(b"data: [DONE]\n\n")).and_then(|_| stream.flush());
    } else {
        let reasoning = thinking.then_some(reasoning.as_str());
        let body = api::completion_json(&id, created, model, &content, reasoning, reason, usage, extra);
        let _ = http::write_json(&mut stream, 200, &body, &seed_header);
    }
}

fn sse(stream: &mut TcpStream, data: &str) -> io::Result<()> {
    stream.write_all(format!("data: {data}\n\n").as_bytes())?;
    stream.flush()
}

/// What `x_oxygen` carries when the statistics setting is on (FR-99, FR-104).
fn statistics(f: &Finish, seed: Option<u64>) -> Value {
    let stats = f.run_stats();
    let mut v = json!({
        "prompt_tokens_computed": f.prompt_tokens - f.reused_tokens,
        "prompt_tokens_reused": f.reused_tokens,
        "idle_prefill_s": f.idle_prefill.as_secs_f64(),
        "idle_prefill_tokens": f.idle_prefill_tokens,
        "time_to_first_token_s": f.time_to_first_token.as_secs_f64(),
        "tokens_per_second": stats.tokens_per_second(),
        "thermal_state_start": format!("{:?}", f.thermal_start).to_lowercase(),
        "thermal_state_end": format!("{:?}", f.thermal_end).to_lowercase(),
        "memory_bytes": f.memory_bytes,
        "seed": seed,
        "preset": f.governor.preset,
        "binding_limit": f.governor.binding.limit.map(|l| l.to_string()),
        "delay_s": f.governor.binding.delay.as_secs_f64(),
        "tokens_per_second_lost": f.governor.binding.speed_lost,
    });
    if let Some(t) = f.load_time {
        v["load_time_s"] = json!(t.as_secs_f64());
    }
    if let Ok(e) = &f.energy {
        v["gpu_joules_per_generated_token"] = json!(e.gpu.filter(|_| f.generated_tokens > 0).map(|j| j / f.generated_tokens as f64));
    }
    v
}
