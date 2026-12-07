//! The engine thread (Spec §2, §14; A-2, FR-98): one thread owns the GPU, the weights, the key/value cache and the
//! queue of requests. Requests and tokens pass over channels; the thread blocks while it has nothing to do, so an
//! idle engine uses no CPU. The cache keeps the tokens of the last request, and the next one computes only the
//! positions after the longest prefix it shares with them (FR-93, Spec §7), when the rollback is within the sliding
//! ring's margin; else it starts again from position 0 (plan §5, Phase 14: recomputing a stretch is not exact).
//!
//! A request ends at a stop ID (not delivered), at its token limit, when the consumer cancels or goes away (checked
//! at every token), or on an error, which is reported and leaves the engine ready for the next request.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::gpu::kernels::Kernels;
use crate::gpu::Gpu;
use crate::meter::{memory_footprint, thermal_state, Energy, Meter};
use crate::model::{Decoder, DecoderOptions, Logits, Weights};
use crate::stats::RunStats;
use crate::{Generator, Sampling};

/// The files a model directory must hold, named in the error when one is missing (FR-12, Spec §8.1).
pub const EXPECTED_FILES: &str = "a .gguf weights file, config.json, tokenizer.json, tokenizer_config.json and generation_config.json";

/// The most positions the default context holds, so that the cache of a long-context model stays modest (FR-92):
/// the owner's decision for M2 (plan §7), 1.091 GB of cache with the default margin on the 2B model.
pub const DEFAULT_CONTEXT_CAP: usize = 32_768;

#[derive(Debug, Clone, Copy)]
pub struct EngineOptions {
    /// Positions the cache holds: the prompt plus the new tokens of one request (FR-92). 0 asks for the default: the
    /// model's own context length, at most [`DEFAULT_CONTEXT_CAP`].
    pub context: usize,
    /// Extra slots of the sliding layers' ring beyond the window (Spec §3.2).
    pub margin: usize,
    /// Refuse a context whose cache needs more bytes than this, naming both figures (FR-91).
    pub kv_budget: Option<u64>,
    /// After this long with no request the engine drops the weights and the cache, and the next request loads them
    /// again (FR-98); `None` keeps the model loaded.
    pub idle_unload: Option<Duration>,
    /// Reuse the cache of the request before for a prompt that begins the same way (FR-93). Off, every request is read
    /// from the first token, which is how a benchmark measures a prompt against engines that keep nothing.
    pub reuse: bool,
    /// The comfort settings (Spec §9); `None` is the `balanced` preset.
    pub comfort: Option<crate::governor::Comfort>,
}

#[derive(Debug, Clone)]
pub struct EngineInfo {
    pub context: usize,
    pub vocab: usize,
    /// Time to load the weights and set up the cache.
    pub load_time: Duration,
}

#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error("model directory {dir}: {reason} (expected {EXPECTED_FILES})")]
    Files { dir: String, reason: String },
    #[error("invalid context {value}: {reason}")]
    Context { value: usize, reason: String },
    #[error("{0}")]
    Load(String),
    #[error("{0}")]
    Request(String),
    #[error("the engine thread has stopped")]
    Stopped,
}

pub struct Request {
    pub prompt: Vec<u32>,
    pub max_new_tokens: usize,
    pub sampling: Sampling,
    /// The draws' generator; needed when `sampling.temperature` is above 0 (FR-28), handed back in the [`Finish`].
    pub generator: Option<Generator>,
    /// IDs that end the reply and are not part of it.
    pub stops: Vec<u32>,
    /// Set to stop at the next token boundary.
    pub cancel: Arc<AtomicBool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    Stop,
    Length,
    Cancelled,
}

#[derive(Debug)]
pub struct Finish {
    pub reason: StopReason,
    pub prompt_tokens: usize,
    /// Positions of the prompt found in the cache from the turn before and not computed again (FR-93).
    pub reused_tokens: usize,
    /// When the request found the model unloaded after an idle period: the time it took to load it again (FR-98).
    pub load_time: Option<Duration>,
    pub generated_tokens: usize,
    pub time_to_first_token: Duration,
    pub decode_time: Duration,
    pub generator: Option<Generator>,
    pub energy: Result<Energy, String>,
    pub thermal_start: crate::meter::ThermalState,
    pub thermal_end: crate::meter::ThermalState,
    pub memory_bytes: Option<u64>,
    /// Idle time spent reading the previous reply into the cache since the request before, and the positions (23.2).
    pub idle_prefill: Duration,
    pub idle_prefill_tokens: usize,
    /// The preset, the limits and what they cost this request.
    pub governor: crate::governor::Report,
}

impl Finish {
    pub fn run_stats(&self) -> RunStats {
        RunStats {
            prompt_tokens: self.prompt_tokens,
            reused_tokens: self.reused_tokens,
            load_time: self.load_time,
            generated_tokens: self.generated_tokens,
            time_to_first_token: self.time_to_first_token,
            decode_time: self.decode_time,
            energy: self.energy.clone(),
            thermal_start: self.thermal_start,
            thermal_end: self.thermal_end,
            memory_bytes: self.memory_bytes,
            idle_prefill: self.idle_prefill,
            idle_prefill_tokens: self.idle_prefill_tokens,
            governor: Some(self.governor.clone()),
        }
    }
}

/// What a warm-up did (plan task 23.2): the cache is read ahead to `tokens`, between requests.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WarmReport {
    /// Positions computed.
    pub computed: usize,
    /// Positions of the tokens already in the cache.
    pub reused: usize,
    /// Why nothing was computed: the rollback is longer than the margin (the next request starts from 0 as it
    /// would have without the warm-up), the tokens do not fit, or there was nothing to add.
    pub skipped: Option<&'static str>,
    /// Stopped before the end because a request arrived or the caller cancelled; the cache holds what was computed.
    pub cancelled: bool,
}

pub enum Event {
    Token(u32),
    Finished(Finish),
    Failed(String),
}

enum Message {
    Generate(Request, Sender<Event>),
    Warm(Vec<u32>, Arc<AtomicBool>, Sender<WarmReport>),
    Shutdown,
}

pub struct Engine {
    tx: Sender<Message>,
    thread: Option<JoinHandle<()>>,
    info: EngineInfo,
    computed: Arc<AtomicUsize>,
    loaded: Arc<AtomicBool>,
}

impl Engine {
    /// Loads the model on the engine thread and returns when it is ready, or with the reason it could not be.
    pub fn start(dir: &Path, options: EngineOptions) -> Result<Engine, EngineError> {
        check_files(dir)?;
        let (tx, rx) = channel();
        let (ready_tx, ready_rx) = channel();
        let computed = Arc::new(AtomicUsize::new(0));
        let loaded = Arc::new(AtomicBool::new(false));
        let (dir, count, flag) = (dir.to_path_buf(), computed.clone(), loaded.clone());
        let thread = std::thread::Builder::new()
            .name("oxygen-engine".into())
            .spawn(move || serve(dir, options, rx, ready_tx, count, flag))
            .map_err(|e| EngineError::Load(e.to_string()))?;
        let info = ready_rx.recv().map_err(|_| EngineError::Stopped)??;
        Ok(Engine { tx, thread: Some(thread), info, computed, loaded })
    }

    /// Whether the weights and the cache are in memory: false after an idle unload until the next request.
    pub fn is_loaded(&self) -> bool {
        self.loaded.load(Ordering::SeqCst)
    }

    pub fn info(&self) -> &EngineInfo {
        &self.info
    }

    /// Requests that began computing (a refused request does not count).
    pub fn computed_requests(&self) -> usize {
        self.computed.load(Ordering::SeqCst)
    }

    /// Queues a request; the events arrive on the receiver, ending with `Finished` or `Failed`. Dropping the receiver
    /// cancels the request at its next token.
    pub fn submit(&self, request: Request) -> Result<Receiver<Event>, EngineError> {
        let (tx, rx) = channel();
        self.tx.send(Message::Generate(request, tx)).map_err(|_| EngineError::Stopped)?;
        Ok(rx)
    }

    /// Reads `tokens` into the cache ahead of the next request, on the engine thread between requests: the longest
    /// prefix the cache shares with them is kept, and the rest is computed a chunk at a time, stopping at once when a
    /// request arrives or `cancel` is set. Skipped (nothing computed) when more than the margin would be given up or the
    /// tokens fill the context. The report arrives on the receiver; dropping it is fine.
    pub fn warm(&self, tokens: Vec<u32>, cancel: Arc<AtomicBool>) -> Result<Receiver<WarmReport>, EngineError> {
        let (tx, rx) = channel();
        self.tx.send(Message::Warm(tokens, cancel, tx)).map_err(|_| EngineError::Stopped)?;
        Ok(rx)
    }

    /// Runs a request and calls `on_token` for each token as it arrives; returning false cancels the request.
    pub fn run(&self, request: Request, on_token: &mut dyn FnMut(u32) -> bool) -> Result<Finish, EngineError> {
        let cancel = request.cancel.clone();
        let rx = self.submit(request)?;
        let mut cancelled = false;
        loop {
            match rx.recv().map_err(|_| EngineError::Stopped)? {
                Event::Token(t) => {
                    // after a cancel the engine may already have sent one more token: it is not delivered
                    if !cancelled && !on_token(t) {
                        cancelled = true;
                        cancel.store(true, Ordering::SeqCst);
                    }
                }
                Event::Finished(f) => return Ok(f),
                Event::Failed(m) => return Err(EngineError::Request(m)),
            }
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.tx.send(Message::Shutdown);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn check_files(dir: &Path) -> Result<(), EngineError> {
    let missing = |reason: String| EngineError::Files { dir: dir.display().to_string(), reason };
    if !dir.is_dir() {
        return Err(missing("is not a directory".into()));
    }
    for name in ["config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json"] {
        if !dir.join(name).is_file() {
            return Err(missing(format!("{name} is missing")));
        }
    }
    let has_gguf = std::fs::read_dir(dir).map(|d| d.flatten().any(|e| e.path().extension().is_some_and(|x| x == "gguf"))).unwrap_or(false);
    if !has_gguf {
        return Err(missing("no .gguf weights file".into()));
    }
    Ok(())
}

/// How a loaded period ended.
enum Next {
    Shutdown,
    /// The idle period passed: the weights and the cache were dropped.
    Unloaded,
}

fn serve(dir: PathBuf, mut options: EngineOptions, rx: Receiver<Message>, ready: Sender<Result<EngineInfo, EngineError>>, computed: Arc<AtomicUsize>, loaded: Arc<AtomicBool>) {
    let mut next = loaded_period(&dir, &mut options, &rx, Some(ready), None, &computed, &loaded);
    // after an unload the thread blocks until a request comes: no timer, no polling (FR-98)
    while let Next::Unloaded = next {
        match rx.recv() {
            Ok(Message::Generate(request, events)) => next = loaded_period(&dir, &mut options, &rx, None, Some((request, events)), &computed, &loaded),
            // a warm-up does not wake an unloaded engine
            Ok(Message::Warm(_, _, report)) => {
                let _ = report.send(WarmReport { skipped: Some("the model is unloaded"), ..WarmReport::default() });
            }
            Ok(Message::Shutdown) | Err(_) => break,
        }
    }
}

/// Loads the model and serves requests until shutdown or until the idle period passes. `ready` is the first load's
/// report; `first` is the request that found the model unloaded, served at once with the time the load took.
fn loaded_period(
    dir: &Path,
    options: &mut EngineOptions,
    rx: &Receiver<Message>,
    ready: Option<Sender<Result<EngineInfo, EngineError>>>,
    first: Option<(Request, Sender<Event>)>,
    computed: &Arc<AtomicUsize>,
    loaded: &Arc<AtomicBool>,
) -> Next {
    let started = Instant::now();
    let fail = |ready: Option<Sender<Result<EngineInfo, EngineError>>>, first: Option<(Request, Sender<Event>)>, e: EngineError| {
        if let Some(r) = ready {
            let _ = r.send(Err(e));
        } else if let Some((_, events)) = first {
            let _ = events.send(Event::Failed(format!("loading the model again after the idle period failed: {e}")));
        }
        Next::Unloaded
    };
    let load = || -> Result<(Gpu, Kernels, Weights), EngineError> {
        let gpu = Gpu::new().map_err(|e| EngineError::Load(e.to_string()))?;
        let kernels = Kernels::new(&gpu).map_err(|e| EngineError::Load(e.to_string()))?;
        let weights = Weights::load(dir, &gpu).map_err(|e| EngineError::Load(e.to_string()))?;
        Ok((gpu, kernels, weights))
    };
    let (gpu, kernels, weights) = match load() {
        Ok(x) => x,
        Err(e) => return fail(ready, first, e),
    };
    let model_context = weights.config.context_length as usize;
    options.context = if options.context == 0 { model_context.min(DEFAULT_CONTEXT_CAP) } else { options.context };
    if options.context > model_context {
        let reason = format!("must be from 1 to the model's {model_context}");
        return fail(ready, first, EngineError::Context { value: options.context, reason });
    }
    let margin = options.margin.max(1);
    let mut decoder = match Decoder::new(&gpu, &kernels, &weights, DecoderOptions { context: options.context, margin, budget: options.kv_budget }) {
        Ok(d) => d,
        Err(e) => return fail(ready, first, EngineError::Load(e.to_string())),
    };
    let load_time = started.elapsed();
    tracing::info!(target: "oxygen::engine", load_ms = load_time.as_millis() as u64, context = options.context, vocab = weights.config.vocab as usize, "model loaded");
    let mut report_load = ready.is_none(); // a request that found the model unloaded reports the time to load it
    if let Some(r) = ready {
        let _ = r.send(Ok(EngineInfo { context: options.context, vocab: weights.config.vocab as usize, load_time }));
    }
    loaded.store(true, Ordering::SeqCst);
    let mut meter = Meter::system();
    let comfort = options.comfort.unwrap_or_default();
    let chunk = 512.min(margin + 1);
    // the tokens whose keys and values the decoder holds, in order: always as many as `decoder.len()`
    let mut cached: Vec<u32> = Vec::new();
    let mut first = first;
    // a message that arrived while a warm-up was running, handled next
    let mut pending: Option<Message> = None;
    let (mut idle_time, mut idle_tokens) = (Duration::ZERO, 0usize);
    loop {
        let message = match first.take().map(|(request, events)| Message::Generate(request, events)).or_else(|| pending.take()) {
            Some(m) => m,
            // blocks here while idle: no polling; with an idle period the wait ends after it
            None => match options.idle_unload {
                Some(period) => match rx.recv_timeout(period) {
                    Ok(m) => m,
                    Err(RecvTimeoutError::Timeout) => {
                        tracing::info!(target: "oxygen::engine", idle_s = period.as_secs_f64(), "idle: weights and cache dropped");
                        // the decoder, the weights and the GPU objects go out of scope here
                        drop(decoder);
                        drop((weights, kernels, gpu));
                        loaded.store(false, Ordering::SeqCst);
                        return Next::Unloaded;
                    }
                    Err(RecvTimeoutError::Disconnected) => return Next::Shutdown,
                },
                None => match rx.recv() {
                    Ok(m) => m,
                    Err(_) => return Next::Shutdown,
                },
            },
        };
        match message {
            Message::Shutdown => return Next::Shutdown,
            Message::Warm(_, _, report) if !options.reuse => {
                let _ = report.send(WarmReport { skipped: Some("cache reuse is off"), ..WarmReport::default() });
            }
            Message::Warm(tokens, cancel, report) => {
                let started = Instant::now();
                let r = warm(&mut decoder, &mut cached, margin, chunk, options.context, &tokens, &cancel, rx, &mut pending);
                if r.computed > 0 {
                    idle_time += started.elapsed();
                    idle_tokens += r.computed;
                }
                tracing::info!(target: "oxygen::engine", computed = r.computed, reused = r.reused, cancelled = r.cancelled, skipped = r.skipped.unwrap_or(""), "cache read ahead");
                let _ = report.send(r);
            }
            Message::Generate(request, events) => {
                let report_here = std::mem::take(&mut report_load);
                let before = computed.load(Ordering::SeqCst);
                let outcome = generate(&mut decoder, &mut cached, margin, &mut meter, &comfort, options.reuse, chunk, options.context, request, &events, computed);
                if outcome.is_err() && computed.load(Ordering::SeqCst) != before {
                    // a pass that began and failed may leave the cache half written: it is not reused (a request
                    // refused before computing leaves the cache as it was)
                    decoder.reset();
                    cached.clear();
                }
                match outcome {
                    Ok(mut finish) => {
                        if report_here {
                            finish.load_time = Some(load_time);
                        }
                        finish.idle_prefill = std::mem::take(&mut idle_time);
                        finish.idle_prefill_tokens = std::mem::take(&mut idle_tokens);
                        tracing::info!(target: "oxygen::engine", prompt = finish.prompt_tokens, generated = finish.generated_tokens, first_token_ms = finish.time_to_first_token.as_millis() as u64, "request finished");
                        let _ = events.send(Event::Finished(finish));
                    }
                    Err(message) => {
                        tracing::warn!(target: "oxygen::engine", "request failed: {message}");
                        let _ = events.send(Event::Failed(message));
                    }
                }
            }
        }
    }
}

fn generate(
    decoder: &mut Decoder<'_>,
    cached: &mut Vec<u32>,
    margin: usize,
    meter: &mut Meter,
    comfort: &crate::governor::Comfort,
    reuse: bool,
    chunk: usize,
    context: usize,
    mut request: Request,
    events: &Sender<Event>,
    computed: &AtomicUsize,
) -> Result<Finish, String> {
    // a request whose client is gone before its turn is not computed, and the cache stays as it was (FR-103)
    if request.cancel.load(Ordering::SeqCst) {
        return Ok(Finish {
            reason: StopReason::Cancelled,
            prompt_tokens: request.prompt.len(),
            reused_tokens: 0,
            load_time: None,
            generated_tokens: 0,
            time_to_first_token: Duration::ZERO,
            decode_time: Duration::ZERO,
            generator: request.generator.take(),
            energy: Err("not computed".into()),
            thermal_start: thermal_state(),
            thermal_end: thermal_state(),
            memory_bytes: None,
            idle_prefill: Duration::ZERO,
            idle_prefill_tokens: 0,
            governor: crate::governor::Report { preset: comfort.preset.to_owned(), limits: comfort.limits, binding: Default::default() },
        });
    }
    // everything that can be refused is refused before anything is computed (FR-18)
    if request.prompt.is_empty() {
        return Err("the prompt is empty".into());
    }
    if request.prompt.len() + request.max_new_tokens > context {
        return Err(format!("a prompt of {} tokens plus {} new tokens does not fit the context of {context}", request.prompt.len(), request.max_new_tokens));
    }
    request.sampling.validate().map_err(|e| e.to_string())?;
    let sampled = request.sampling.temperature > 0.0;
    if sampled && request.generator.is_none() {
        return Err("a sampled request needs a seed (a generator)".into());
    }
    if let Some(&bad) = request.prompt.iter().find(|&&t| t as usize >= decoder_vocab(decoder)) {
        return Err(format!("token {bad} is outside the vocabulary of {}", decoder_vocab(decoder)));
    }
    computed.fetch_add(1, Ordering::SeqCst);
    let started = Instant::now();
    let thermal_start = thermal_state();
    meter.start();
    // the longest common prefix with the cache, leaving the last prompt position to compute (its logits start the
    // reply); used when no more than `margin` cached positions are given up, else from 0
    let common = cached.iter().zip(&request.prompt).take_while(|(a, b)| a == b).count().min(request.prompt.len() - 1);
    let reused = if reuse && cached.len() - common <= margin && decoder.rewind(common).is_ok() { common } else { 0 };
    if reused == 0 {
        decoder.reset();
    }
    cached.clear(); // from here the cache is rewritten: a failure leaves it unused
    let step_failed = |e: crate::model::StepError| e.to_string();
    let mut logits = decoder.prefill(&request.prompt[reused..], chunk, Logits::Last).map_err(step_failed)?.pop().ok_or("the prompt pass returned no logits")?;
    let mut generator = request.generator.take();
    let mut history = request.prompt.clone();
    let (mut generated, mut first_at) = (0usize, None);
    let mut reason = StopReason::Length;
    let mut gov = crate::governor::Governor::new(comfort.limits, crate::governor::Params::default());
    // the power over each interval comes from a meter of its own, so the reply's own interval is not cut
    let mut power_meter = comfort.limits.power_watts.map(|_| Meter::system());
    if let Some(m) = power_meter.as_mut() {
        m.start();
    }
    let gov_clock = Instant::now();
    while generated < request.max_new_tokens {
        let token = match generator.as_mut() {
            Some(g) => g.choose(&logits, &history, &request.sampling).map_err(|e| e.to_string())?,
            None => crate::greedy(&logits),
        };
        first_at.get_or_insert_with(Instant::now);
        if request.stops.contains(&token) {
            reason = StopReason::Stop;
            break;
        }
        tracing::debug!(target: "oxygen::engine", step = generated, token, "token chosen");
        if events.send(Event::Token(token)).is_err() {
            reason = StopReason::Cancelled; // the consumer went away
            generated += 1;
            break;
        }
        generated += 1;
        history.push(token);
        if request.cancel.load(Ordering::SeqCst) {
            reason = StopReason::Cancelled;
            break;
        }
        if generated < request.max_new_tokens {
            let now = gov_clock.elapsed();
            if gov.due(now) {
                let watts = power_meter.as_mut().and_then(|m| {
                    let e = m.stop().ok();
                    m.start();
                    e.and_then(|e| e.package_watts().or(e.gpu_watts()))
                });
                gov.sample(crate::governor::Sample { at: now, thermal: thermal_state(), watts });
            }
            let since_first = first_at.map_or(Duration::ZERO, |t| t.elapsed());
            let delay = gov.next_delay(generated, since_first);
            if !delay.is_zero() {
                crate::governor::wait(delay, &|| request.cancel.load(Ordering::SeqCst));
                if request.cancel.load(Ordering::SeqCst) {
                    reason = StopReason::Cancelled;
                    break;
                }
            }
            logits = decoder.step(token).map_err(step_failed)?;
        }
    }
    // the keys and values of the prompt and of every token that was fed (the last one chosen was not)
    history.truncate(decoder.len());
    *cached = history;
    let end = Instant::now();
    let energy = meter.stop().map_err(|e| e.to_string());
    let first = first_at.unwrap_or(end);
    Ok(Finish {
        reason,
        prompt_tokens: request.prompt.len(),
        reused_tokens: reused,
        load_time: None,
        generated_tokens: generated,
        time_to_first_token: first.duration_since(started),
        decode_time: end.duration_since(first),
        generator,
        energy,
        thermal_start,
        thermal_end: thermal_state(),
        memory_bytes: memory_footprint(),
        idle_prefill: Duration::ZERO,
        idle_prefill_tokens: 0,
        governor: crate::governor::Report { preset: comfort.preset.to_owned(), limits: comfort.limits, binding: gov.binding(generated, end.duration_since(first)) },
    })
}

/// Reads `tokens` into the cache between requests (task 23.2). The cache is left holding exactly the positions that
/// were computed, so a cancel, a failure or a request arriving at any chunk boundary leaves it consistent; a failed
/// pass drops it (the next request starts from 0).
#[allow(clippy::too_many_arguments)]
fn warm(decoder: &mut Decoder<'_>, cached: &mut Vec<u32>, margin: usize, chunk: usize, context: usize, tokens: &[u32], cancel: &AtomicBool, rx: &Receiver<Message>, pending: &mut Option<Message>) -> WarmReport {
    let skip = |reason| WarmReport { skipped: Some(reason), ..WarmReport::default() };
    if tokens.is_empty() || tokens.len() >= context {
        return skip("the tokens do not fit the context");
    }
    if tokens.iter().any(|&t| t as usize >= decoder_vocab(decoder)) {
        return skip("a token is outside the vocabulary");
    }
    let common = cached.iter().zip(tokens).take_while(|(a, b)| a == b).count();
    if common == tokens.len() {
        return WarmReport { reused: common, skipped: Some("the cache already holds them"), ..WarmReport::default() };
    }
    // the same rule as a request: no more than `margin` cached positions given up
    if cached.len() - common > margin || decoder.rewind(common).is_err() {
        return skip("the rollback is longer than the margin");
    }
    cached.truncate(common);
    let mut report = WarmReport { reused: common, ..WarmReport::default() };
    let mut at = common;
    while at < tokens.len() {
        if cancel.load(Ordering::SeqCst) {
            report.cancelled = true;
            break;
        }
        match rx.try_recv() {
            Ok(m) => {
                *pending = Some(m);
                report.cancelled = true;
                break;
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                report.cancelled = true;
                break;
            }
        }
        let end = (at + chunk).min(tokens.len());
        if decoder.prefill(&tokens[at..end], chunk, Logits::Last).is_err() {
            decoder.reset();
            cached.clear();
            report.cancelled = true;
            return report;
        }
        cached.extend_from_slice(&tokens[at..end]);
        report.computed += end - at;
        at = end;
    }
    report
}

fn decoder_vocab(decoder: &Decoder<'_>) -> usize {
    decoder.vocab()
}
