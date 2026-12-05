//! The `generate` and `chat` commands on a Gemma 4 model directory (Spec §8.1, §9; FR-17 to FR-24, FR-28, FR-30,
//! FR-36, FR-38). Standard output carries the text and nothing else; logs, statistics and the seed go to standard
//! error, so that no option changes what the model says (S-8).

use std::io::{self, BufRead, Write};
use std::path::PathBuf;

use clap::{ArgAction, Args, Parser, Subcommand};
use emberly_oxygen::chat::{Session, SessionOptions, Stops};
use emberly_oxygen::engine::{Engine, EngineError, EngineOptions, Request};
use emberly_oxygen::{Generator, Sampling, SpmTokenizer};

use crate::cli::{clock_seed, init_logging, read_stdin};

/// The sliding layers' ring margin, which is also the longest chunk of the prompt pass minus one (Spec §3.2).
const MARGIN: usize = 511;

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
}

#[derive(Args)]
struct Common {
    /// Model directory: a .gguf weights file with config.json, tokenizer.json, tokenizer_config.json and
    /// generation_config.json.
    #[arg(long, value_name = "DIR")]
    model_dir: PathBuf,
    /// Temperature; 0 is greedy. Above 0 the run is sampled, and a seed it took from the clock is printed.
    #[arg(long, value_name = "T", default_value_t = 0.0, allow_negative_numbers = true)]
    temperature: f32,
    /// Sample only among the K highest-scoring tokens; 0 is off.
    #[arg(long, value_name = "K", default_value_t = 0)]
    top_k: usize,
    /// Sample only among the smallest set of tokens whose probabilities add up to at least P; 0 < P <= 1.
    #[arg(long, value_name = "P", default_value_t = 1.0, allow_negative_numbers = true)]
    top_p: f32,
    /// Penalise the tokens already in the context; R > 0, 1 is off.
    #[arg(long, value_name = "R", default_value_t = 1.0, allow_negative_numbers = true)]
    repetition_penalty: f32,
    /// Seed of the random number generator; the same seed and settings replay the text.
    #[arg(long, value_name = "N")]
    seed: Option<u64>,
    /// Positions the cache holds: the prompt plus the new tokens. Default: the model's, at most 8192.
    #[arg(long, value_name = "N")]
    context: Option<usize>,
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
}

pub fn run(cli: Cli) -> Result<(), String> {
    match cli.command {
        Command::Generate(a) => generate(a),
        Command::Chat(a) => chat(a),
    }
}

fn sampling(c: &Common) -> Result<Sampling, String> {
    let s = Sampling { temperature: c.temperature, top_k: c.top_k, top_p: c.top_p, repetition_penalty: c.repetition_penalty, seed: c.seed };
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

fn start(c: &Common) -> Result<(Engine, SpmTokenizer, Stops), String> {
    let context = context(c)?;
    let engine = Engine::start(&c.model_dir, EngineOptions { context, margin: MARGIN, kv_budget: None }).map_err(|e| match e {
        EngineError::Context { value, reason } => format!("invalid --context {value}: {reason}"),
        other => other.to_string(),
    })?;
    let tokenizer = SpmTokenizer::load(&c.model_dir).map_err(|e| e.to_string())?;
    let stops = Stops::load(&c.model_dir, &tokenizer).map_err(|e| e.to_string())?;
    Ok((engine, tokenizer, stops))
}

fn generate(a: GenerateArgs) -> Result<(), String> {
    init_logging(a.common.verbose, a.common.log_file.as_deref())?;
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

fn chat(a: ChatArgs) -> Result<(), String> {
    init_logging(a.common.verbose, a.common.log_file.as_deref())?;
    let sampling = sampling(&a.common)?;
    let (engine, tokenizer, stops) = start(&a.common)?;
    let context = engine.info().context;
    let options = SessionOptions { context, max_new_tokens: a.max_new_tokens, sampling, thinking: false };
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
        match session.turn(&engine, &tokenizer, &stops, &line, &mut |piece| {
            write_flush(&mut out, piece);
        }) {
            Ok(result) => {
                write_flush(&mut out, "\n");
                if a.common.stats {
                    eprint!("{}", result.stats.report());
                }
            }
            Err(e) => eprintln!("error: {e}"),
        }
    }
    Ok(())
}
