//! The `generate` and `chat` commands on a Gemma 4 model directory (Spec §8.1, §9; FR-17 to FR-24, FR-28, FR-30,
//! FR-36, FR-38). Standard output carries the text and nothing else; logs, statistics and the seed go to standard
//! error, so that no option changes what the model says (S-8).

use std::io::{self, BufRead, Write};
use std::path::PathBuf;

use clap::{ArgAction, Args, Parser, Subcommand};
use emberly_oxygen::chat::{ChatControls, GenerationDefaults, Session, SessionOptions, Stops};
use emberly_oxygen::engine::{Engine, EngineError, EngineOptions, Request};
use emberly_oxygen::{Generator, Sampling, SpmTokenizer};

use crate::cli::{clock_seed, init_logging, read_stdin};
use crate::download::{self, Pin};
use crate::settings::{self, Origin};

/// Extra slots of the sliding layers' ring (Spec §3.2): the most positions a next turn may give up and still reuse the
/// cache (FR-93); the owner's decision for M2 (plan §7).
const MARGIN: usize = 1024;

#[derive(Parser)]
#[command(name = "emberly-oxygen", version)]
pub struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Generate a continuation of a prompt and stream it to standard output: greedy by default, sampled with
    /// --temperature above 0.
    Generate(GenerateArgs),
    /// Chat in the terminal: one message per line, each reply streamed to standard output. Ends at end of input or a
    /// line that is exactly /exit.
    Chat(ChatArgs),
    /// Judge the engine against the stored references and print the quality report (offline, no verdict: the
    /// thresholds are the owner's).
    Quality(QualityArgs),
    /// Download the pinned model files into the model directory and check them against their sizes and SHA-256
    /// hashes (the only command that connects to the network), or with --check only compare the files already there.
    Download(DownloadArgs),
    /// Serve the local HTTP API on 127.0.0.1 (OpenAI chat completions, whole or streamed): requests queue in arrival
    /// order, the cache of the last conversation is reused, and after the idle period the model is unloaded until the
    /// next request. Runs until it is stopped (Ctrl-C).
    Serve(ServeArgs),
    /// Hold a stored quality report against the alpha.4 marks (Requirements §11; --marks alpha1 for the older table) without running anything: prints the
    /// scorecard and exits 1 when a mark is not met.
    Score(ScoreArgs),
    /// Set the output of `powermetrics` beside the engine's own power figures for the same runs, as written by
    /// `sudo scripts/powermetrics-check.sh` (offline; needs no rights).
    PowerCheck(PowerCheckArgs),
    /// Run the benchmark workloads on our engine and on the llama.cpp and MLX baselines and print the rows; nothing is
    /// recorded unless --record is given. Needs a release build and the repository as the working directory.
    Bench(BenchArgs),
    /// Where a token's time goes on the real model: a bandwidth probe, then per position the prompt pass, plain decode
    /// steps and decode steps timed kernel by kernel (a development measurement: it records nothing).
    #[command(hide = true)]
    Profile(ProfileArgs),
    /// Write what Google's drafter needs of the target for a set of prompts (greedy chats): the final hidden vectors and
    /// the keys and values of the last sliding and global layers, to a directory outside the repository (a development
    /// command of plan task 29.4; it records nothing in the repository).
    #[command(hide = true)]
    DumpDrafterInputs(DumpDrafterArgs),
    /// The time of one decode step against a chunk of 2 to 8 real tokens through the prompt path, at some positions of a
    /// text read from standard input (a development measurement of plan task 29.3).
    #[command(hide = true)]
    VerifyCost(VerifyCostArgs),
}

#[derive(Args)]
struct DumpDrafterArgs {
    /// Model directory.
    #[arg(long, value_name = "DIR")]
    model_dir: PathBuf,
    /// A JSON file: a list of {"id", "language", "text"}.
    #[arg(long, value_name = "FILE")]
    prompts: PathBuf,
    /// The directory the dump is written to.
    #[arg(long, value_name = "DIR")]
    out: PathBuf,
    #[arg(long, default_value_t = 128)]
    max_new_tokens: usize,
}

#[derive(Args)]
struct VerifyCostArgs {
    /// Model directory.
    #[arg(long, value_name = "DIR")]
    model_dir: PathBuf,
    /// Positions to measure at, comma separated.
    #[arg(long, value_delimiter = ',', default_values_t = [200usize, 1000])]
    positions: Vec<usize>,
}

#[derive(Args)]
struct ProfileArgs {
    /// Model directory.
    #[arg(long, value_name = "DIR")]
    model_dir: PathBuf,
    /// Positions to profile decode at, comma separated.
    #[arg(long, value_delimiter = ',', default_values_t = [32usize, 512, 4096])]
    positions: Vec<usize>,
}

#[derive(Args)]
struct BenchArgs {
    /// Model directory: the pinned GGUF with its tokenizer files. Ours loads it, llama.cpp is given the same GGUF, and
    /// the tokenizer sizes the workloads.
    #[arg(long, value_name = "DIR")]
    model_dir: PathBuf,
    /// The MLX 4-bit conversion's directory; needed for the mlx engine.
    #[arg(long, value_name = "DIR")]
    mlx_dir: Option<PathBuf>,
    /// The engines to run, one after the other: oxygen, llama.cpp, mlx. Default: all three.
    #[arg(long = "engine", value_name = "NAME", value_parser = ["oxygen", "llama.cpp", "mlx"])]
    engines: Vec<String>,
    /// short-chat, long-prompt, all (these two) or sustained (the long chat, run on its own, once before 1.0.0).
    #[arg(long, value_name = "NAME", default_value = "all", value_parser = ["short-chat", "long-prompt", "all", "sustained"])]
    workload: String,
    /// Minutes of the sustained chat, for each engine.
    #[arg(long, value_name = "MIN", default_value_t = 30.0)]
    sustained_minutes: f64,
    /// Minutes at the start and at the end of the sustained chat that are compared (the speed as the heat builds up).
    #[arg(long, value_name = "MIN", default_value_t = 5.0)]
    window_minutes: f64,
    /// Before each engine's sustained chat, wait at most this many minutes for the thermal state to be nominal.
    #[arg(long, value_name = "MIN", default_value_t = 15.0)]
    cooldown_minutes: f64,
    /// Recorded passes through a workload; the median is over these (S-7).
    #[arg(long, value_name = "N", default_value_t = 3)]
    runs: usize,
    /// Passes thrown away before the recorded ones.
    #[arg(long, value_name = "N", default_value_t = 1)]
    warmup: usize,
    /// Seconds the machine is watched idle before each workload's recorded runs.
    #[arg(long, value_name = "S", default_value_t = 5)]
    idle_seconds: u64,
    /// Positions every engine's cache holds.
    #[arg(long, value_name = "N", default_value_t = 8192)]
    context: usize,
    /// The long prompt's length in tokens. Default: the context less the reply and a margin.
    #[arg(long, value_name = "N")]
    long_tokens: Option<usize>,
    /// Print the rows and append nothing (the default).
    #[arg(long, conflicts_with = "record")]
    dry_run: bool,
    /// Append the rows to results/benchmarks.jsonl.
    #[arg(long)]
    record: bool,
    /// Where the servers' logs go.
    #[arg(long, value_name = "DIR")]
    log_dir: Option<PathBuf>,
}

#[derive(Args)]
struct PowerCheckArgs {
    /// The output of `powermetrics --samplers cpu_power,gpu_power -i 1000`.
    #[arg(long, value_name = "FILE")]
    powermetrics: PathBuf,
    /// The engine's file: a `window:` line (start and end, seconds since the epoch) and the `stats:` lines of each run.
    #[arg(long, value_name = "FILE")]
    engine_stats: PathBuf,
}

#[derive(Args)]
struct ScoreArgs {
    /// A report printed by `quality`.
    report: PathBuf,
    /// The notes `scripts/sweep.sh` left (S-6 per prompt, FR-28); without them those two are listed as not run.
    #[arg(long, value_name = "FILE")]
    sweep_notes: Option<PathBuf>,
    /// The marks to hold it against (default alpha4, this release's).
    #[arg(long, value_name = "NAME", value_parser = ["alpha1", "alpha4"], default_value = "alpha4")]
    marks: String,
}

#[derive(Args)]
struct QualityArgs {
    /// Hold the figures against these marks and end the report with the scorecard; exits 1 when one is not met.
    /// alpha1 is the owner's table of 2026-12-07, made for the real model; alpha4 loosens the English and Thai shares.
    #[arg(long, value_name = "NAME", value_parser = ["alpha1", "alpha4"])]
    marks: Option<String>,
    /// Model directory the engine loads.
    #[arg(long, value_name = "DIR")]
    model_dir: PathBuf,
    /// The same-weights reference: a directory with reference.json and reference.safetensors.
    #[arg(long, value_name = "DIR")]
    reference: PathBuf,
    /// The unquantized reference, for S-19; without it that section says it was not run.
    #[arg(long, value_name = "DIR")]
    unquantized: Option<PathBuf>,
    /// The manifest recorded when the references were finished; the files are compared with it.
    #[arg(long, value_name = "FILE")]
    manifest: Option<PathBuf>,
    /// Write the manifest of the same-weights reference's files to FILE (a size and hash per file) and go on.
    #[arg(long, value_name = "FILE")]
    record_manifest: Option<PathBuf>,
    /// The stored conversations (S-11), as made by oracle/chat_template_reference.py.
    #[arg(long, value_name = "FILE")]
    conversations: Option<PathBuf>,
    /// The directory of the tokenizer those conversations were made with; without it only their text is judged.
    #[arg(long, value_name = "DIR", requires = "conversations")]
    conversation_tokenizer: Option<PathBuf>,
    /// Also report the first stored position whose largest logit error is more than this (FR-6); the harness sets no bound.
    #[arg(long, value_name = "E", requires = "layer_bound")]
    position_bound: Option<f64>,
    /// Also report the first layer whose error, relative to its largest value, is more than this.
    #[arg(long, value_name = "E", requires = "position_bound")]
    layer_bound: Option<f64>,
    /// The task check (S-20, FR-102): every task of FILE (oracle/tasks.json) on the engine with the chat template and
    /// greedy decoding, scored against its known answers; reported after the harness, with no threshold.
    #[arg(long, value_name = "FILE")]
    tasks: Option<PathBuf>,
    /// Positions the cache holds. Default: the longest stored prompt followed by its continuation.
    #[arg(long, value_name = "N")]
    context: Option<usize>,
    /// The sliding layers' ring margin; the prompt pass takes chunks of one more positions.
    #[arg(long, value_name = "N", default_value_t = MARGIN)]
    margin: usize,
}

#[derive(Args)]
struct DownloadArgs {
    /// The configuration file (C-1); default ~/.config/emberly-oxygen/config.toml.
    #[arg(long, value_name = "PATH")]
    config: Option<PathBuf>,
    /// Where the files go. Default: `model_dir` of the configuration file, else ~/.cache/emberly-oxygen/models/<name>.
    #[arg(long, value_name = "DIR")]
    dir: Option<PathBuf>,
    /// Compare the files already in the directory with the pin and connect to nothing.
    #[arg(long)]
    check: bool,
    /// Also fetch (or with --check, require) the optional drafter of speculative decoding, about 840 MB, into a
    /// directory of its own beside the model's.
    #[arg(long)]
    drafter: bool,
    /// The host the files are fetched from, as <host>/<repository>/resolve/<revision>/<file>.
    #[arg(long, value_name = "URL", default_value = download::DEFAULT_HOST)]
    host: String,
    /// A pin file in the format of model-pin.toml, instead of the one built into the binary.
    #[arg(long, value_name = "FILE")]
    pin: Option<PathBuf>,
}

#[derive(Args)]
struct ServeArgs {
    /// Model directory. Default: `model_dir` of the configuration file, else ~/.cache/emberly-oxygen/models/<name>.
    #[arg(long, value_name = "DIR")]
    model_dir: Option<PathBuf>,
    /// The configuration file (C-1); default ~/.config/emberly-oxygen/config.toml.
    #[arg(long, value_name = "PATH")]
    config: Option<PathBuf>,
    /// The port on 127.0.0.1 (the server has no other address, HC-5); 0 takes a free one. Default 8484.
    #[arg(long, value_name = "PORT")]
    port: Option<u16>,
    /// Minutes of idleness after which the model is unloaded until the next request; 0 never unloads. Default 15.
    #[arg(long, value_name = "MINUTES")]
    idle_unload: Option<u64>,
    /// Positions the cache holds. Default: the model's, at most 32,768.
    #[arg(long, value_name = "N")]
    context: Option<usize>,
    #[command(flatten)]
    comfort_args: ComfortArgs,
    /// Add the run statistics to each reply as `x_oxygen` (FR-99).
    #[arg(long)]
    stats: bool,
    /// Think before answering unless a request says otherwise (FR-96).
    #[arg(long)]
    thinking: bool,
    /// Read every request from its first token and keep nothing between requests: how the benchmark measures the
    /// prompt pass against servers that keep no cache. Not for use.
    #[arg(long, hide = true)]
    no_reuse: bool,
    /// Log more, to standard error: -v run summary, -vv each step, -vvv each layer.
    #[arg(short, long, action = ArgAction::Count)]
    verbose: u8,
    /// Write the log to this file instead of standard error.
    #[arg(long, value_name = "PATH")]
    log_file: Option<PathBuf>,
}

/// The comfort settings (Spec §9). A preset sets the three limits; the other options replace one value of it.
#[derive(Args, Default, Clone)]
struct ComfortArgs {
    /// How hard to run the machine: balanced (default), cool, battery or max.
    #[arg(long, value_name = "NAME")]
    preset: Option<String>,
    /// Slow down at this thermal state or above: nominal, fair, serious or critical.
    #[arg(long, value_name = "STATE")]
    thermal_limit: Option<String>,
    /// Hold the power, averaged over a few seconds, to this many watts (the meter's package figure).
    #[arg(long, value_name = "WATTS", allow_negative_numbers = true)]
    power_limit: Option<f64>,
    /// Hold a reply's average speed to this many tokens per second.
    #[arg(long, value_name = "TOKENS_PER_SECOND", allow_negative_numbers = true)]
    speed_cap: Option<f64>,
}

/// The comfort settings in effect: the command line over the file over the default, the preset first and then each
/// value on top of it. Logged with their sources.
fn resolve_comfort(args: &ComfortArgs, file: &settings::FileSettings, log: &mut SettingsLog) -> Result<emberly_oxygen::governor::Comfort, String> {
    use emberly_oxygen::governor::Comfort;
    let (name, origin) = Origin::pick(args.preset.clone(), file.preset.clone());
    let name = name.unwrap_or_else(|| "balanced".to_owned());
    log.push(("preset", name.clone(), origin));
    let mut comfort = Comfort::preset(&name).map_err(|e| format!("--preset: {e}"))?;
    let (thermal, origin) = Origin::pick(args.thermal_limit.clone(), file.thermal_limit.clone());
    if let Some(t) = thermal {
        comfort.limits.thermal = Comfort::thermal_from_name(&t).map_err(|e| format!("--thermal-limit: {e}"))?;
        log.push(("thermal_limit", t, origin));
    }
    let (power, origin) = Origin::pick(args.power_limit, file.power_limit_watts);
    if let Some(w) = power {
        if !(w.is_finite() && w > 0.0) {
            return Err(format!("--power-limit {w}: must be a finite number of watts greater than 0"));
        }
        comfort.limits.power_watts = Some(w);
        log.push(("power_limit_watts", w.to_string(), origin));
    }
    let (cap, origin) = Origin::pick(args.speed_cap, file.speed_cap_tokens_per_second);
    if let Some(c) = cap {
        if !(c.is_finite() && c > 0.0) {
            return Err(format!("--speed-cap {c}: must be a finite number of tokens per second greater than 0"));
        }
        comfort.limits.speed_cap = Some(c);
        log.push(("speed_cap_tokens_per_second", c.to_string(), origin));
    }
    log.push(("limits", format!("{:?}", comfort.limits), Origin::Default));
    Ok(comfort)
}

#[derive(Args)]
struct Common {
    /// Model directory: a .gguf weights file with config.json, tokenizer.json, tokenizer_config.json and
    /// generation_config.json. Default: `model_dir` of the configuration file, else
    /// ~/.cache/emberly-oxygen/models/gemma-4-26b-a4b-it (made by `emberly-oxygen download`).
    #[arg(long, value_name = "DIR")]
    model_dir: Option<PathBuf>,
    /// The configuration file (C-1): TOML, by default ~/.config/emberly-oxygen/config.toml. The command line
    /// overrides it and it overrides the built-in defaults; the settings in effect are logged with -v.
    #[arg(long, value_name = "PATH")]
    config: Option<PathBuf>,
    /// Temperature; 0 is greedy. Above 0 the run is sampled, and a seed it took from the clock is printed. Default:
    /// greedy for `generate`, the model's published value for `chat`.
    #[arg(long, value_name = "T", allow_negative_numbers = true)]
    temperature: Option<f32>,
    /// Sample only among the K highest-scoring tokens; 0 is off. Default: off for `generate`, published for `chat`.
    #[arg(long, value_name = "K")]
    top_k: Option<usize>,
    /// Sample only among the smallest set of tokens whose probabilities add up to at least P; 0 < P <= 1. Default: 1
    /// for `generate`, published for `chat`.
    #[arg(long, value_name = "P", allow_negative_numbers = true)]
    top_p: Option<f32>,
    /// Penalise the tokens already in the context; R > 0, 1 is off (the default).
    #[arg(long, value_name = "R", allow_negative_numbers = true)]
    repetition_penalty: Option<f32>,
    /// Seed of the random number generator; the same seed and settings replay the text.
    #[arg(long, value_name = "N")]
    seed: Option<u64>,
    /// Positions the cache holds: the prompt plus the new tokens. Default: the model's, at most 32,768.
    #[arg(long, value_name = "N")]
    context: Option<usize>,
    #[command(flatten)]
    comfort_args: ComfortArgs,
    #[arg(skip)]
    comfort: Option<emberly_oxygen::governor::Comfort>,
    /// Print run statistics to standard error after each reply.
    #[arg(long)]
    stats: bool,
    /// Log more, to standard error: -v run summary, -vv each step, -vvv each layer.
    #[arg(short, long, action = ArgAction::Count)]
    verbose: u8,
    /// Write the log to this file instead of standard error.
    #[arg(long, value_name = "PATH")]
    log_file: Option<PathBuf>,
}

#[derive(Args)]
struct GenerateArgs {
    #[command(flatten)]
    common: Common,
    /// The most tokens to generate; generation also stops at an end-of-turn token, which is not printed.
    #[arg(long, value_name = "N")]
    max_new_tokens: usize,
    /// The prompt, tokenized after <bos>. When omitted, all of standard input is read as given.
    prompt: Option<String>,
}

#[derive(Args)]
struct ChatArgs {
    #[command(flatten)]
    common: Common,
    /// The most tokens of one reply.
    #[arg(long, value_name = "N", default_value_t = 512)]
    max_new_tokens: usize,
    /// A system message that opens the conversation.
    #[arg(long, value_name = "TEXT")]
    system: Option<String>,
    /// Let the model reason before it answers (FR-96): the reasoning goes to standard error, the reply to standard
    /// output. Costs many more tokens per reply, so it is off by default.
    #[arg(long)]
    thinking: bool,
}

pub fn run(cli: Cli) -> Result<(), String> {
    match cli.command {
        Command::Generate(a) => generate(a),
        Command::Chat(a) => chat(a),
        Command::Quality(a) => quality(a),
        Command::Download(a) => download_command(a),
        Command::Serve(a) => serve_command(a),
        Command::Score(a) => score(a),
        Command::PowerCheck(a) => power_check(a),
        Command::Bench(a) => bench(a),
        Command::DumpDrafterInputs(a) => {
            let prompts = emberly_oxygen::drafter_dev::read_prompts(&a.prompts)?;
            emberly_oxygen::drafter_dev::dump(&emberly_oxygen::drafter_dev::DumpOptions { model_dir: a.model_dir, out: a.out, prompts, max_new_tokens: a.max_new_tokens }, &mut |l| println!("{l}"))
        }
        Command::VerifyCost(a) => {
            let mut text = String::new();
            std::io::Read::read_to_string(&mut std::io::stdin(), &mut text).map_err(|e| e.to_string())?;
            let tokenizer = SpmTokenizer::load(&a.model_dir).map_err(|e| e.to_string())?;
            let ids = tokenizer.encode(&text).map_err(|e| e.to_string())?;
            emberly_oxygen::drafter_dev::verify_cost(&a.model_dir, &ids, &a.positions, &mut |l| println!("{l}"))
        }
        Command::Profile(a) => emberly_oxygen::profile::run(&emberly_oxygen::profile::Options { model_dir: a.model_dir, positions: a.positions, steps: 32, profiled_steps: 16 }, &mut |l| println!("{l}")),
    }
}

/// The user's controls, as the library's chat defaults take them.
fn controls(c: &Common) -> ChatControls {
    ChatControls { temperature: c.temperature, top_k: c.top_k, top_p: c.top_p, repetition_penalty: c.repetition_penalty, seed: c.seed }
}

/// `generate`'s settings: greedy unless the user asks otherwise (FR-16).
fn sampling(c: &Common) -> Result<Sampling, String> {
    let neutral = Sampling::default();
    let s = Sampling {
        temperature: c.temperature.unwrap_or(neutral.temperature),
        top_k: c.top_k.unwrap_or(neutral.top_k),
        top_p: c.top_p.unwrap_or(neutral.top_p),
        repetition_penalty: c.repetition_penalty.unwrap_or(neutral.repetition_penalty),
        seed: c.seed,
    };
    s.validate().map_err(|e| e.to_string())?;
    Ok(s)
}

fn context(c: &Common) -> Result<usize, String> {
    match c.context {
        Some(0) => Err("invalid --context 0: must be at least 1".into()),
        Some(n) => Ok(n),
        None => Ok(0),
    }
}

type SettingsLog = Vec<(&'static str, String, Origin)>;

/// One setting: the command line's value, else the file's, else none (the default, described by `none`).
fn merge<T: std::fmt::Display + Copy>(cli: &mut Option<T>, file: Option<T>, key: &'static str, log: &mut SettingsLog, none: &str) {
    let (value, origin) = Origin::pick(cli.take(), file);
    log.push((key, value.map_or(none.to_owned(), |v| v.to_string()), origin));
    *cli = value;
}

/// A switch the command line can only turn on: on from the command line, else the file's, else off.
fn flag(cli: bool, file: Option<bool>) -> (bool, Origin) {
    match (cli, file) {
        (true, _) => (true, Origin::CommandLine),
        (false, Some(v)) => (v, Origin::File),
        (false, None) => (false, Origin::Default),
    }
}

/// Puts the configuration file under the command line (C-1) and logs the settings in effect, each with its source.
/// `thinking` is chat's flag; the file may switch it on.
fn apply_settings(c: &mut Common, thinking: Option<&mut bool>) -> Result<bool, String> {
    let (file, path) = settings::load(c.config.as_deref())?;
    let mut log: Vec<(&str, String, Origin)> = Vec::new();
    c.comfort = Some(resolve_comfort(&c.comfort_args, &file, &mut log)?);
    let show = |v: &dyn std::fmt::Display| v.to_string();
    let sampling = file.sampling.unwrap_or_default();
    let (dir, origin) = Origin::pick(c.model_dir.take(), file.model_dir);
    let dir = match dir {
        Some(d) => d,
        None => {
            let name = Pin::embedded().model.directory;
            settings::default_model_dir(&name).ok_or("no model directory: give --model-dir or set model_dir in the configuration file (the home directory is unknown)")?
        }
    };
    log.push(("model_dir", show(&dir.display()), origin));
    c.model_dir = Some(dir);
    merge(&mut c.context, file.context, "context", &mut log, "model's, at most 32768");
    merge(&mut c.temperature, sampling.temperature, "sampling.temperature", &mut log, "greedy for generate, published for chat");
    merge(&mut c.top_k, sampling.top_k, "sampling.top_k", &mut log, "off for generate, published for chat");
    merge(&mut c.top_p, sampling.top_p, "sampling.top_p", &mut log, "1 for generate, published for chat");
    merge(&mut c.repetition_penalty, sampling.repetition_penalty, "sampling.repetition_penalty", &mut log, "1");
    merge(&mut c.seed, sampling.seed, "sampling.seed", &mut log, "none");
    let (stats, origin) = flag(c.stats, file.statistics);
    log.push(("statistics", stats.to_string(), origin));
    c.stats = stats;
    if let Some(t) = thinking {
        let (on, origin) = flag(*t, file.thinking);
        log.push(("thinking", on.to_string(), origin));
        *t = on;
    }
    // the server's settings (Phase 17) are read and checked now, so that a wrong value is found at once
    log.push(("idle_unload_minutes", file.idle_unload_minutes.map_or(settings::DEFAULT_IDLE_UNLOAD_MINUTES.to_string(), |v| v.to_string()), if file.idle_unload_minutes.is_some() { Origin::File } else { Origin::Default }));
    log.push(("port", file.port.unwrap_or(settings::DEFAULT_PORT).to_string(), if file.port.is_some() { Origin::File } else { Origin::Default }));
    let prefill = file.prefill_reply.unwrap_or(true);
    log.push(("prefill_reply", prefill.to_string(), if file.prefill_reply.is_some() { Origin::File } else { Origin::Default }));
    tracing::info!(target: "oxygen::settings", "settings in effect: {}", settings::in_effect(&log, path.as_deref()));
    Ok(prefill)
}

fn model_dir(c: &Common) -> &std::path::Path {
    c.model_dir.as_deref().expect("apply_settings fills the model directory")
}

fn start(c: &Common) -> Result<(Engine, SpmTokenizer, Stops), String> {
    start_with(c, None, true)
}

fn start_with(c: &Common, idle_unload: Option<std::time::Duration>, reuse: bool) -> Result<(Engine, SpmTokenizer, Stops), String> {
    let context = context(c)?;
    let dir = model_dir(c);
    let engine = Engine::start(dir, EngineOptions { context, margin: MARGIN, kv_budget: None, idle_unload, reuse, comfort: c.comfort }).map_err(|e| match e {
        EngineError::Context { value, reason } => format!("invalid --context {value}: {reason}"),
        // FR-106: a missing model is an error that names the command that fetches it
        e @ EngineError::Files { .. } => format!("{e}; fetch the pinned model with `emberly-oxygen download`"),
        other => other.to_string(),
    })?;
    let tokenizer = SpmTokenizer::load(dir).map_err(|e| e.to_string())?;
    let stops = Stops::load(dir, &tokenizer).map_err(|e| e.to_string())?;
    Ok((engine, tokenizer, stops))
}

fn generate(mut a: GenerateArgs) -> Result<(), String> {
    init_logging(a.common.verbose, a.common.log_file.as_deref())?;
    apply_settings(&mut a.common, None)?;
    let sampling = sampling(&a.common)?;
    let prompt = match a.prompt {
        Some(p) => p,
        None => read_stdin()?,
    };
    let (engine, tokenizer, stops) = start(&a.common)?;
    let mut ids = vec![stops.bos];
    ids.extend(tokenizer.encode(&prompt).map_err(|e| e.to_string())?);
    let generator = (sampling.temperature > 0.0).then(|| {
        let seed = sampling.seed.unwrap_or_else(|| {
            let seed = clock_seed();
            eprintln!("seed: {seed}");
            seed
        });
        Generator::new(seed)
    });
    let request = Request { prompt: ids, max_new_tokens: a.max_new_tokens, sampling, generator, stops: stops.stop_ids(), cancel: Default::default() };
    let mut stream = tokenizer.stream_decoder();
    let mut out = io::stdout().lock();
    let mut failure = None;
    let finish = engine.run(request, &mut |token| match stream.push(token) {
        Ok(piece) => write_flush(&mut out, &piece),
        Err(e) => {
            failure = Some(e.to_string());
            false
        }
    });
    let finish = finish.map_err(|e| e.to_string())?;
    if let Some(e) = failure {
        return Err(e);
    }
    let tail = stream.finish();
    if !tail.is_empty() {
        write_flush(&mut out, &tail);
    }
    if a.common.stats {
        eprint!("{}", finish.run_stats().report());
    }
    Ok(())
}

/// Writes text to standard output at once, so that a reply streams; false when the reader has gone.
fn write_flush(out: &mut impl Write, text: &str) -> bool {
    text.is_empty() || (out.write_all(text.as_bytes()).is_ok() && out.flush().is_ok())
}

fn chat(mut a: ChatArgs) -> Result<(), String> {
    init_logging(a.common.verbose, a.common.log_file.as_deref())?;
    let prefill = apply_settings(&mut a.common, Some(&mut a.thinking))?;
    sampling(&a.common)?; // a value out of range is an error before the model is touched
    let (engine, tokenizer, stops) = start(&a.common)?;
    // FR-37: each control the user gave, else the model's published default
    let sampling = GenerationDefaults::load(model_dir(&a.common)).map_err(|e| e.to_string())?.chat_sampling(&controls(&a.common));
    sampling.validate().map_err(|e| e.to_string())?;
    let context = engine.info().context;
    let options = SessionOptions { context, max_new_tokens: a.max_new_tokens, sampling, thinking: a.thinking };
    let mut session = Session::new(a.system.as_deref(), options).map_err(|e| e.to_string())?;
    if a.common.seed.is_none() {
        if let Some(seed) = session.seed() {
            eprintln!("seed: {seed}");
        }
    }
    let mut out = io::stdout().lock();
    for line in io::stdin().lock().lines() {
        let line = line.map_err(|e| format!("reading standard input: {e}"))?;
        if line == "/exit" {
            break;
        }
        if line.is_empty() {
            continue;
        }
        match session.turn_with_reasoning(&engine, &tokenizer, &stops, &line, &mut |piece| {
            write_flush(&mut out, piece);
        }, &mut |piece| {
            write_flush(&mut io::stderr(), piece); // not a held lock: the engine's log lines go to standard error too
        }) {
            Ok(result) => {
                write_flush(&mut out, "\n");
                if prefill {
                    let _ = session.warm_next(&engine, &tokenizer); // returns at once; the engine reads the reply while the user types
                }
                if a.common.stats {
                    eprint!("{}", result.stats.report());
                }
            }
            Err(e) => eprintln!("error: {e}"),
        }
    }
    Ok(())
}

/// The task check on the engine: each task in a fresh conversation, thinking off, greedy, at most its own limit.
fn task_check(set: &emberly_oxygen::quality::tasks::TaskSet, model_dir: &std::path::Path, margin: usize) -> Result<emberly_oxygen::quality::tasks::TaskReport, String> {
    use emberly_oxygen::quality::tasks::{run, Answer};
    let engine = Engine::start(model_dir, EngineOptions { context: 0, margin, kv_budget: None, idle_unload: None, reuse: true, comfort: None }).map_err(|e| e.to_string())?;
    let tokenizer = SpmTokenizer::load(model_dir).map_err(|e| e.to_string())?;
    let stops = Stops::load(model_dir, &tokenizer).map_err(|e| e.to_string())?;
    let context = engine.info().context;
    Ok(run(set, &mut |task| {
        let options = SessionOptions { context, max_new_tokens: task.max_new_tokens, sampling: Sampling::default(), thinking: false };
        let mut session = Session::new(task.system.as_deref(), options).map_err(|e| e.to_string())?;
        let turn = session.turn(&engine, &tokenizer, &stops, &task.user, &mut |_| {}).map_err(|e| e.to_string())?;
        Ok(Answer { text: turn.text, cut: turn.reason == emberly_oxygen::engine::StopReason::Length })
    }))
}

fn quality(a: QualityArgs) -> Result<(), String> {
    use emberly_oxygen::quality::{evaluate, Hooks, Inputs, Manifest, Options, ReferenceSet};
    // a task file that cannot be read is found before the long run
    let task_set = a.tasks.as_deref().map(emberly_oxygen::quality::tasks::TaskSet::load).transpose().map_err(|e| e.to_string())?;
    let same = ReferenceSet::open(&a.reference).map_err(|e| e.to_string())?;
    let unquantized = a.unquantized.as_deref().map(ReferenceSet::open).transpose().map_err(|e| e.to_string())?;
    let manifest = a.manifest.as_deref().map(Manifest::read).transpose().map_err(|e| e.to_string())?;
    if let Some(path) = &a.record_manifest {
        same.verify(None).map_err(|e| e.to_string())?.manifest().write(path).map_err(|e| e.to_string())?;
    }
    let longest = same.entries().iter().map(|e| e.prompt.len() + e.continuation.len()).max().unwrap_or(1);
    let options = Options { context: a.context.unwrap_or(longest), margin: a.margin, bounds: a.position_bound.zip(a.layer_bound).map(|(position, layer)| emberly_oxygen::quality::DivergenceBounds { position, layer }) };
    let inputs = Inputs { model_dir: &a.model_dir, same: &same, unquantized: unquantized.as_ref(), manifest: manifest.as_ref(), conversations: a.conversations.as_deref().map(|f| (f, a.conversation_tokenizer.as_deref())) };
    let mut report = evaluate(&inputs, &options, &Hooks::default()).map_err(|e| e.to_string())?;
    let marks = a.marks.as_deref().and_then(emberly_oxygen::quality::Marks::named);
    if let Some(marks) = &marks {
        report.apply_marks(marks);
    }
    print!("{}", report.render());
    if let Some(set) = &task_set {
        let tasks = task_check(set, &a.model_dir, a.margin)?;
        print!("{}", tasks.render());
        // S-20's mark holds the release as the others do, when the marks are asked for
        if a.marks.is_some() && !tasks.passed() {
            return Err("S-20 is not met: fewer than 95% of the tasks were answered correctly (see the task check above)".into());
        }
    }
    match &report.scorecard {
        Some(card) if !card.passed() => Err(format!("the {} marks are not met (see the scorecard above)", card.marks_label())),
        _ => Ok(()),
    }
}

fn power_check(a: PowerCheckArgs) -> Result<(), String> {
    use emberly_oxygen::meter::powercheck::{compare, parse_engine_stats, parse_powermetrics, render};
    let read = |p: &PathBuf| std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()));
    let samples = parse_powermetrics(&read(&a.powermetrics)?).map_err(|e| format!("{}: {e}", a.powermetrics.display()))?;
    let runs = parse_engine_stats(&read(&a.engine_stats)?).map_err(|e| format!("{}: {e}", a.engine_stats.display()))?;
    print!("{}", render(&compare(&samples, &runs)));
    Ok(())
}

fn score(a: ScoreArgs) -> Result<(), String> {
    use emberly_oxygen::quality::{Marks, Observed};
    let read = |p: &PathBuf| std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()));
    let report = read(&a.report)?;
    let notes = a.sweep_notes.as_ref().map(read).transpose()?;
    let card = Observed::from_text(&report, notes.as_deref()).map_err(|e| format!("{}: {e}", a.report.display()))?.score(&Marks::named(&a.marks).ok_or("unknown marks")?);
    print!("{}", card.render());
    if card.passed() { Ok(()) } else { Err(format!("the {} marks are not met (see the scorecard above)", card.marks_label())) }
}

fn bench(a: BenchArgs) -> Result<(), String> {
    use emberly_oxygen::bench::{drivers, row, run, workload};
    row::refuse_debug_build(cfg!(debug_assertions))?;
    if a.runs == 0 {
        return Err("invalid --runs 0: at least one recorded run".into());
    }
    let engines: Vec<String> = if a.engines.is_empty() { vec!["oxygen".into(), "llama.cpp".into(), "mlx".into()] } else { a.engines.clone() };
    if engines.iter().any(|e| e == "mlx") && a.mlx_dir.is_none() {
        return Err("the mlx engine needs --mlx-dir".into());
    }
    let root = std::env::current_dir().map_err(|e| e.to_string())?;
    let log_dir = a.log_dir.clone().unwrap_or_else(std::env::temp_dir);
    // the workloads, sized once with our tokenizer and template and sent unchanged to every engine
    let tokenizer = SpmTokenizer::load(&a.model_dir).map_err(|e| e.to_string())?;
    let count = |m: &[emberly_oxygen::bench::openai::Msg]| drivers::count_tokens(&tokenizer, m).unwrap_or(0);
    let sustained = a.workload == "sustained";
    let mut workloads = vec![];
    if sustained {
        workloads.push(workload::build("sustained", &workload::SUSTAINED_TARGETS, workload::SUSTAINED_MAX_NEW, &count)?);
    }
    if a.workload == "short-chat" || a.workload == "all" {
        workloads.push(workload::build("short-chat", &workload::SHORT_TARGETS, workload::SHORT_MAX_NEW, &count)?);
    }
    if a.workload == "long-prompt" || a.workload == "all" {
        let target = a.long_tokens.unwrap_or_else(|| a.context.saturating_sub(workload::LONG_MAX_NEW + 128));
        if target + workload::LONG_MAX_NEW > a.context {
            return Err(format!("the long prompt of {target} tokens plus {} new tokens does not fit the context of {}", workload::LONG_MAX_NEW, a.context));
        }
        workloads.push(workload::build("long-prompt", &[target], workload::LONG_MAX_NEW, &count)?);
    }
    let plan = run::Plan { warmup: a.warmup, runs: a.runs, idle: std::time::Duration::from_secs(a.idle_seconds) };
    let conditions = row::conditions(&root, a.warmup, a.runs);
    let mut meter = emberly_oxygen::meter::Meter::system();
    let mut rows = vec![];
    for name in &engines {
        eprintln!("bench: starting {name}");
        if sustained {
            // each engine starts from the same state: the machine cooled as far as it will go in the time allowed
            let until = std::time::Instant::now() + std::time::Duration::from_secs_f64(a.cooldown_minutes * 60.0);
            while emberly_oxygen::meter::thermal_state().to_string() != "nominal" && std::time::Instant::now() < until {
                std::thread::sleep(std::time::Duration::from_secs(10));
            }
        }
        let log = log_dir.join(format!("oxygen-bench-{}.log", name.replace('.', "_")));
        // one engine at a time: the previous one is gone (its memory returned, its process stopped) before the next starts
        let mut driver: Box<dyn drivers::Driver> = match name.as_str() {
            "oxygen" => Box::new(drivers::oxygen_serve(&std::env::current_exe().map_err(|e| e.to_string())?, &a.model_dir, a.context, &log)?),
            "llama.cpp" => {
                let gguf = std::fs::read_dir(&a.model_dir)
                    .map_err(|e| format!("{}: {e}", a.model_dir.display()))?
                    .filter_map(Result::ok)
                    .map(|e| e.path())
                    .find(|p| p.extension().is_some_and(|x| x == "gguf"))
                    .ok_or_else(|| format!("{}: no .gguf file", a.model_dir.display()))?;
                Box::new(drivers::llama_cpp(&gguf, a.context, &log)?)
            }
            _ => Box::new(drivers::mlx(a.mlx_dir.as_deref().ok_or("the mlx engine needs --mlx-dir")?, &log)?),
        };
        for w in &workloads {
            if sustained {
                eprintln!("bench: {name}: sustained chat for {} minutes", a.sustained_minutes);
                let d = std::time::Duration::from_secs_f64(a.sustained_minutes * 60.0);
                let window = std::time::Duration::from_secs_f64(a.window_minutes * 60.0);
                let row = run::run_sustained(driver.as_mut(), &mut meter, w, d, window, &conditions)?;
                eprintln!("bench: {name}: sustained chat done: {}", row["stopped_because"]);
                rows.push(row);
                continue;
            }
            eprintln!("bench: {name}: {} ({} warm-up, {} recorded)", w.id, plan.warmup, plan.runs);
            rows.extend(run::run_workload(driver.as_mut(), &mut meter, w, plan, &conditions)?);
        }
    }
    let path = root.join("results/benchmarks.jsonl");
    print!("{}", run::write_rows(&rows, &path, !a.record)?);
    Ok(())
}

fn download_command(a: DownloadArgs) -> Result<(), String> {
    let pin = match &a.pin {
        Some(p) => Pin::read(p)?,
        None => Pin::embedded(),
    };
    let dir = match a.dir {
        Some(d) => d,
        None => {
            let (file, _) = settings::load(a.config.as_deref())?;
            file.model_dir.or_else(|| settings::default_model_dir(&pin.model.directory)).ok_or("no model directory: give --dir or set model_dir in the configuration file")?
        }
    };
    if a.check {
        let (lines, all_as_pinned) = download::check(&pin, &dir, a.drafter)?;
        for l in lines {
            println!("{l}");
        }
        return if all_as_pinned { Ok(()) } else { Err(format!("the files in {} are not all as pinned; `emberly-oxygen download` fetches the missing or different ones", dir.display())) };
    }
    download::download(&pin, &dir, &a.host, a.drafter, &mut |m| eprintln!("{m}"))
}

fn serve_command(mut a: ServeArgs) -> Result<(), String> {
    use emberly_oxygen::server::{Server, ServerOptions};
    use std::sync::Arc;
    use std::time::Duration;
    init_logging(a.verbose, a.log_file.as_deref())?;
    let (file, path) = settings::load(a.config.as_deref())?;
    let mut log: SettingsLog = Vec::new();
    let pin = Pin::embedded();
    let (dir, origin) = Origin::pick(a.model_dir.take(), file.model_dir.clone());
    let dir = match dir {
        Some(d) => d,
        None => settings::default_model_dir(&pin.model.directory).ok_or("no model directory: give --model-dir or set model_dir in the configuration file (the home directory is unknown)")?,
    };
    log.push(("model_dir", dir.display().to_string(), origin));
    merge(&mut a.context, file.context, "context", &mut log, "model's, at most 32768");
    let (mut port, mut idle) = (a.port, a.idle_unload);
    merge(&mut port, file.port, "port", &mut log, &settings::DEFAULT_PORT.to_string());
    merge(&mut idle, file.idle_unload_minutes, "idle_unload_minutes", &mut log, &settings::DEFAULT_IDLE_UNLOAD_MINUTES.to_string());
    let (statistics, origin) = flag(a.stats, file.statistics);
    log.push(("statistics", statistics.to_string(), origin));
    let (thinking, origin) = flag(a.thinking, file.thinking);
    log.push(("thinking", thinking.to_string(), origin));
    let prefill_reply = file.prefill_reply.unwrap_or(true);
    log.push(("prefill_reply", prefill_reply.to_string(), if file.prefill_reply.is_some() { Origin::File } else { Origin::Default }));
    let comfort = resolve_comfort(&a.comfort_args, &file, &mut log)?;
    // the file's sampling values are the defaults of requests that give none
    let s = file.sampling.unwrap_or_default();
    let controls = ChatControls { temperature: s.temperature, top_k: s.top_k, top_p: s.top_p, repetition_penalty: s.repetition_penalty, seed: s.seed };
    log.push(("sampling (default for requests)", format!("{controls:?}"), if s == Default::default() { Origin::Default } else { Origin::File }));
    tracing::info!(target: "oxygen::settings", "settings in effect: {}", settings::in_effect(&log, path.as_deref()));
    let port = port.unwrap_or(settings::DEFAULT_PORT);
    let idle = idle.unwrap_or(settings::DEFAULT_IDLE_UNLOAD_MINUTES);
    let common = Common { model_dir: Some(dir.clone()), config: None, temperature: None, top_k: None, top_p: None, repetition_penalty: None, seed: None, context: a.context, stats: statistics, verbose: 0, log_file: None, comfort_args: ComfortArgs::default(), comfort: Some(comfort) };
    let (engine, tokenizer, stops) = start_with(&common, (idle > 0).then(|| Duration::from_secs(idle * 60)), !a.no_reuse)?;
    let defaults = GenerationDefaults::load(&dir).map_err(|e| e.to_string())?;
    let name = match dir.file_name().and_then(|n| n.to_str()) {
        Some(n) if n != pin.model.directory => n.to_owned(),
        _ => pin.model.name.clone(),
    };
    let server = Server::start(Arc::new(engine), Arc::new(tokenizer), Arc::new(stops), defaults, ServerOptions { model_name: name.clone(), statistics, thinking, port, default_controls: controls, prefill_reply }).map_err(|e| format!("cannot listen on 127.0.0.1:{port}: {e}"))?;
    eprintln!("listening on http://{} (model {name}); stop with Ctrl-C", server.local_addr());
    server.wait();
    Ok(())
}
