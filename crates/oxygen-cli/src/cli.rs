//! Arguments and the generate command (Spec §9). The engine work is the
//! library's; this reads the prompt, routes text and log events, and reports.

use std::fs::File;
use std::io::{self, BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use clap::{ArgAction, Args, Parser, Subcommand};
use emberly_oxygen::{
    check_pair, generate_speculative, generate_with, Chat, Error, Family, Model, Sampling, SpeculationStats, Stats, Tokenizer,
    WeightFormat, MAX_DRAFT_LENGTH,
};
use tracing_subscriber::filter::LevelFilter;
use tracing_subscriber::fmt::writer::BoxMakeWriter;

/// The draft length when `--draft-model` is given without `--draft-length` (FR-77; initial, tuned from
/// the release's measurements).
const DEFAULT_DRAFT_LENGTH: usize = 4;

/// A decoder-only LLM inference engine, built from scratch.
#[derive(Parser)]
#[command(name = "emberly-oxygen", version)]
pub struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Generate a continuation of a prompt and stream it to standard output: greedy by
    /// default, sampled with --temperature above 0.
    Generate(GenerateArgs),
    /// Chat with an instruct model in the terminal: one message per line, each reply
    /// streamed to standard output. Ends at end of input or a line that is exactly /exit.
    Chat(ChatArgs),
}

#[derive(Args)]
struct GenerateArgs {
    /// Model directory holding config.json, model.safetensors and tokenizer.json.
    #[arg(long, value_name = "DIR")]
    model: PathBuf,

    /// The most tokens to generate. Generation also stops at the end-of-sequence
    /// token, which is not printed. Zero checks the prompt and generates nothing.
    #[arg(long, value_name = "N")]
    max_new_tokens: usize,

    /// Temperature: logits are divided by it. 0 (the default) is greedy selection, and
    /// then the other sampling options are ignored with a warning. Above 0 the run is
    /// sampled, and its seed is printed to standard error.
    #[arg(long, value_name = "T", default_value_t = 0.0)]
    temperature: f32,

    /// Sample only among the K highest-scoring tokens (ties with the K-th stay). 0 is off.
    #[arg(long, value_name = "K", default_value_t = 0)]
    top_k: usize,

    /// Sample only among the smallest set of most likely tokens whose probabilities add
    /// up to at least P, 0 < P <= 1. 1 is off.
    #[arg(long, value_name = "P", default_value_t = 1.0)]
    top_p: f32,

    /// Divide the positive scores and multiply the negative ones of every token already
    /// in the prompt or the output by R, as the reference library does; R > 0. 1 is off.
    #[arg(long, value_name = "R", default_value_t = 1.0)]
    repetition_penalty: f32,

    /// Seed of the random number generator. The same seed, prompt, settings and build
    /// give the same text; reproduction across releases is not promised. When sampling
    /// without one, a seed is taken from the clock and printed.
    #[arg(long, value_name = "N")]
    seed: Option<u64>,

    /// Threads for the matrix products and the attention, the calling thread included;
    /// 1 runs everything on it. The default is 12, or the cores the machine makes
    /// available when fewer. Keep it at or below the machine's performance cores:
    /// efficiency cores slow every divided product to their pace. 0 is rejected.
    /// The output does not depend on the count.
    #[arg(long, value_name = "N")]
    threads: Option<usize>,

    /// How the model's matrices are held in memory: `f32` (the default, as published) or
    /// `int8` (quantized at load in blocks of 32 values, about a quarter of the memory;
    /// the output differs slightly from `f32`'s, and does not depend on the thread count).
    #[arg(long, value_name = "FORMAT", default_value = "f32")]
    weights: String,

    /// A smaller model that drafts for --model: it proposes tokens that the model checks
    /// in one pass, so one pass can commit several. Its tokenizer, vocabulary size and
    /// end-of-sequence token must equal the model's, or the command exits with code 1
    /// before loading any weights. The text is the model's own: greedy output is identical
    /// to running without it, and a seeded sampled run replays. --weights and --threads
    /// apply to both models.
    #[arg(long, value_name = "DIR")]
    draft_model: Option<PathBuf>,

    /// Tokens the draft model proposes per round, 1 to 16; the default is 4. Needs --draft-model.
    #[arg(long, value_name = "K", requires = "draft_model")]
    draft_length: Option<usize>,

    /// Print run statistics to standard error: model load time (both models with
    /// --draft-model), prompt and generated token counts, time to first token (from
    /// receiving the prompt to choosing the first token, so the first token counts as
    /// prompt work) and generation throughput (the tokens after the first, per second
    /// after it). With --draft-model one more line gives the rounds, the proposals made
    /// and accepted, the acceptance rate and the tokens committed per target pass.
    #[arg(long)]
    stats: bool,

    /// Log more, to standard error: -v run summary and timings, -vv each decode
    /// step, -vvv each layer within each step. By default only warnings and errors.
    #[arg(short, long, action = ArgAction::Count)]
    verbose: u8,

    /// Write the log to this file instead of standard error.
    #[arg(long, value_name = "PATH")]
    log_file: Option<PathBuf>,

    /// The prompt. When omitted, all of standard input is read exactly as given,
    /// so a trailing newline (as `echo` adds) is part of the prompt.
    prompt: Option<String>,
}

/// The options of the chat command (Spec §9). The sampling defaults are the
/// instruct model's published example (FR-37).
#[derive(Args)]
struct ChatArgs {
    /// Model directory holding config.json, model.safetensors and tokenizer.json of an
    /// instruct model.
    #[arg(long, value_name = "DIR")]
    model: PathBuf,

    /// A system message to start the conversation with, instead of the model's default one.
    #[arg(long, value_name = "TEXT")]
    system: Option<String>,

    /// The most tokens in one reply. A reply also ends at the model's end-of-turn token,
    /// which is not printed. A turn whose conversation plus this many tokens would not
    /// fit the model's context is rejected and the chat continues.
    #[arg(long, value_name = "N", default_value_t = 256)]
    max_new_tokens: usize,

    /// Temperature: logits are divided by it. The default is the loaded model's published
    /// one (SmolLM2 0.2, Qwen2.5 0.7). 0 is greedy replies; the other sampling options are
    /// then ignored.
    #[arg(long, value_name = "T")]
    temperature: Option<f32>,

    /// Sample only among the K highest-scoring tokens (ties with the K-th stay). 0 is off.
    /// The default is the loaded model's published one (SmolLM2 off, Qwen2.5 20).
    #[arg(long, value_name = "K")]
    top_k: Option<usize>,

    /// Sample only among the smallest set of most likely tokens whose probabilities add
    /// up to at least P, 0 < P <= 1. The default is the loaded model's published one
    /// (SmolLM2 0.9, Qwen2.5 0.8), or 1 (off) when --temperature is 0 and this is not given.
    #[arg(long, value_name = "P")]
    top_p: Option<f32>,

    /// Divide the positive scores and multiply the negative ones of every token already
    /// in the conversation or the reply by R, as the reference library does; R > 0. 1 is off.
    /// The default is the loaded model's published one (SmolLM2 off, Qwen2.5 1.1).
    #[arg(long, value_name = "R")]
    repetition_penalty: Option<f32>,

    /// Seed of the random number generator for the whole conversation. When sampling
    /// without one, a seed is taken from the clock and printed once, before the first prompt.
    #[arg(long, value_name = "N")]
    seed: Option<u64>,

    /// Threads for the matrix products and the attention, the calling thread included;
    /// 1 runs everything on it. The default is 12, or the cores the machine makes
    /// available when fewer. Keep it at or below the machine's performance cores:
    /// efficiency cores slow every divided product to their pace. 0 is rejected.
    /// The output does not depend on the count.
    #[arg(long, value_name = "N")]
    threads: Option<usize>,

    /// How the model's matrices are held in memory: `f32` (the default, as published) or
    /// `int8` (quantized at load in blocks of 32 values, about a quarter of the memory;
    /// the output differs slightly from `f32`'s, and does not depend on the thread count).
    #[arg(long, value_name = "FORMAT", default_value = "f32")]
    weights: String,

    /// A smaller model that drafts for --model: it proposes tokens that the model checks in
    /// one pass, so one pass can commit several. Its tokenizer, vocabulary size and
    /// end-of-sequence token must equal the model's, or the command exits with code 1 before
    /// loading any weights. Greedy replies are identical to a chat without it, turn for turn,
    /// and a seeded chat replays. Every turn still processes the whole conversation from empty
    /// caches. --weights and --threads apply to both models.
    #[arg(long, value_name = "DIR")]
    draft_model: Option<PathBuf>,

    /// Tokens the draft model proposes per round, 1 to 16; the default is 4. Needs --draft-model.
    #[arg(long, value_name = "K", requires = "draft_model")]
    draft_length: Option<usize>,

    /// Print statistics to standard error: the model load time once before the first prompt
    /// (both models with --draft-model) and, after each reply, that turn's prompt and
    /// generated token counts, time to first token and generation throughput; with
    /// --draft-model one more line gives the turn's rounds, proposals made and accepted,
    /// acceptance rate and tokens committed per target pass.
    #[arg(long)]
    stats: bool,

    /// Log more, to standard error: -v run summary and timings, -vv each decode
    /// step, -vvv each layer within each step. By default only warnings and errors.
    #[arg(short, long, action = ArgAction::Count)]
    verbose: u8,

    /// Write the log to this file instead of standard error.
    #[arg(long, value_name = "PATH")]
    log_file: Option<PathBuf>,
}

pub fn run(cli: Cli) -> Result<(), String> {
    match cli.command {
        Command::Generate(args) => run_generate(args),
        Command::Chat(args) => run_chat(args),
    }
}

fn run_generate(args: GenerateArgs) -> Result<(), String> {
    init_logging(args.verbose, args.log_file.as_deref())?;
    let prompt = match args.prompt {
        Some(prompt) => prompt,
        None => read_stdin()?,
    };

    // Everything that can be refused from the arguments and the files is refused before any weights are
    // read (FR-71, FR-77, FR-80): the draft length, then the pair.
    let speculation = match &args.draft_model {
        None => None,
        Some(drafter) => Some((drafter.as_path(), checked_draft_length(&args.model, drafter, args.draft_length, &args.weights)?)),
    };

    let start = Instant::now();
    let model = load_model(&args.model, args.threads, &args.weights)?;
    let drafter = match speculation {
        Some((dir, _)) => Some(load_model(dir, args.threads, &args.weights)?),
        None => None,
    };
    let tokenizer = Tokenizer::load(&args.model).map_err(|e| e.to_string())?;
    let load_time = start.elapsed();

    let mut stdout = io::stdout().lock();
    let mut write = |text: &str| {
        if let Err(e) = stdout.write_all(text.as_bytes()).and_then(|()| stdout.flush()) {
            // Usually a closed pipe: nobody is reading, so stop at once.
            crate::fail(&format!("writing to standard output: {e}"));
        }
    };
    let mut sampling = Sampling {
        temperature: args.temperature,
        top_k: args.top_k,
        top_p: args.top_p,
        repetition_penalty: args.repetition_penalty,
        seed: args.seed,
    };
    // Sampling always reports its seed, before any text, so the run can be replayed (FR-28).
    // An invalid setting is rejected by the library, which names it, before anything runs.
    if sampling.temperature > 0.0 && sampling.validate().is_ok() {
        let seed = sampling.seed.unwrap_or_else(clock_seed);
        sampling.seed = Some(seed);
        eprintln!("seed: {seed}");
    }
    let (stats, speculated) = match (&drafter, speculation) {
        (Some(drafter), Some((dir, k))) => {
            let g = generate_speculative(&model, drafter, &tokenizer, &prompt, args.max_new_tokens, &sampling, k, &mut write)
                .map_err(|e| e.to_string())?;
            (g.stats, Some((dir, k, g.speculation)))
        }
        _ => {
            let g = generate_with(&model, &tokenizer, &prompt, args.max_new_tokens, &sampling, &mut write)
                .map_err(|e| e.to_string())?;
            (g.stats, None)
        }
    };

    if args.stats {
        print_stats(load_time, model.weight_format(), &stats, speculated);
    }
    Ok(())
}

fn run_chat(args: ChatArgs) -> Result<(), String> {
    init_logging(args.verbose, args.log_file.as_deref())?;
    // The draft length and the pair are refused before any weights are read (FR-71, FR-77, FR-84).
    let speculation = match &args.draft_model {
        None => None,
        Some(drafter) => Some((drafter.as_path(), checked_draft_length(&args.model, drafter, args.draft_length, &args.weights)?)),
    };
    let start = Instant::now();
    let model = load_model(&args.model, args.threads, &args.weights)?;
    let drafter = match speculation {
        Some((dir, _)) => Some(load_model(dir, args.threads, &args.weights)?),
        None => None,
    };
    let tokenizer = Tokenizer::load(&args.model).map_err(|e| e.to_string())?;
    if args.stats {
        print_chat_load(start.elapsed(), model.weight_format());
    }

    let mut sampling = chat_sampling(
        model.config().family,
        &ChatControls {
            temperature: args.temperature,
            top_k: args.top_k,
            top_p: args.top_p,
            repetition_penalty: args.repetition_penalty,
            seed: args.seed,
        },
    );
    // The seed is reported once, before the first prompt marker, so the whole conversation can be replayed (FR-28).
    if sampling.temperature > 0.0 && sampling.validate().is_ok() {
        let seed = sampling.seed.unwrap_or_else(clock_seed);
        sampling.seed = Some(seed);
        eprintln!("seed: {seed}");
    }
    let mut chat = match (&drafter, speculation) {
        (Some(drafter), Some((_, k))) => {
            Chat::with_drafter(&model, drafter, &tokenizer, args.system, &sampling, args.max_new_tokens, k)
        }
        _ => Chat::new(&model, &tokenizer, args.system, &sampling, args.max_new_tokens),
    }
    .map_err(|e| e.to_string())?;

    let mut stdout = io::stdout().lock();
    let mut stdin = io::stdin().lock();
    let mut line = String::new();
    loop {
        // The marker invites the next message; it is not a reply, so it goes to standard error (FR-38, FR-20).
        let mut stderr = io::stderr();
        let _ = stderr.write_all(b"> ");
        let _ = stderr.flush();
        line.clear();
        let read = stdin.read_line(&mut line).map_err(|e| format!("reading standard input: {e}"))?;
        if read == 0 {
            let _ = stderr.write_all(b"\n");
            return Ok(());
        }
        let message = line.trim_end_matches(['\n', '\r']);
        if message == "/exit" {
            return Ok(());
        }
        if message.trim().is_empty() {
            continue;
        }
        let mut write = |text: &str| {
            if let Err(e) = stdout.write_all(text.as_bytes()).and_then(|()| stdout.flush()) {
                // Usually a closed pipe: nobody is reading, so stop at once.
                crate::fail(&format!("writing to standard output: {e}"));
            }
        };
        match chat.turn(message, &mut write) {
            Ok(generation) => {
                write("\n");
                if args.stats {
                    let speculated = speculation.zip(chat.speculation()).map(|((dir, k), s)| (dir, k, *s));
                    print_turn_stats(model.weight_format(), &generation.stats, speculated);
                }
            }
            // A turn that cannot fit is the user's to shorten: say so and go on (FR-36).
            Err(e @ Error::Rejected(_)) => eprintln!("error: {e}"),
            Err(e) => return Err(e.to_string()),
        }
    }
}

/// The sampling controls a user gave the chat command; `None` is not given.
#[derive(Debug, Clone, Copy, Default)]
struct ChatControls {
    temperature: Option<f32>,
    top_k: Option<usize>,
    top_p: Option<f32>,
    repetition_penalty: Option<f32>,
    seed: Option<u64>,
}

/// The settings a chat samples with (Spec §9, FR-37, FR-64): each control the user gave, else the
/// loaded model's family default. When the temperature is 0 the controls the user did not set are
/// neutral, so greedy chat asked for with `--temperature 0` alone is not answered with a warning
/// about a control never set; one the user did set is still reported ignored by the library.
fn chat_sampling(family: Family, user: &ChatControls) -> Sampling {
    let default = family.chat_sampling();
    let temperature = user.temperature.unwrap_or(default.temperature);
    let greedy = temperature == 0.0;
    Sampling {
        temperature,
        top_k: user.top_k.unwrap_or(if greedy { 0 } else { default.top_k }),
        top_p: user.top_p.unwrap_or(if greedy { 1.0 } else { default.top_p }),
        repetition_penalty: user.repetition_penalty.unwrap_or(if greedy { 1.0 } else { default.repetition_penalty }),
        seed: user.seed,
    }
}

/// The weight format a `--weights` value names (Spec §9); any other value is an error naming the
/// option and the value, before the model is touched.
fn parse_weights(value: &str) -> Result<WeightFormat, String> {
    match value {
        "f32" => Ok(WeightFormat::F32),
        "int8" => Ok(WeightFormat::Int8),
        other => Err(format!("unsupported value {other:?} for --weights: expected f32 or int8")),
    }
}

/// Loads the model with the thread count and weight format asked for, or the defaults.
fn load_model(dir: &Path, threads: Option<usize>, weights: &str) -> Result<Model, String> {
    let format = parse_weights(weights)?;
    match threads {
        Some(n) => Model::load_with_format(dir, n, format),
        None => Model::load_with_default_threads(dir, format),
    }
    .map_err(|e| e.to_string())
}

/// A seed from the system clock, for a sampled run that was not given one.
pub(crate) fn clock_seed() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64)
}

/// Installs the subscriber that formats the library's events, with their span
/// path, to standard error or to `log_file` (FR-23, FR-24). The file is created
/// here, before any work.
pub(crate) fn init_logging(verbose: u8, log_file: Option<&Path>) -> Result<(), String> {
    let level = match verbose {
        0 => LevelFilter::WARN,
        1 => LevelFilter::INFO,
        2 => LevelFilter::DEBUG,
        _ => LevelFilter::TRACE,
    };
    let writer = match log_file {
        Some(path) => {
            let file = File::create(path).map_err(|e| format!("cannot create log file {}: {e}", path.display()))?;
            BoxMakeWriter::new(Mutex::new(file))
        }
        None => BoxMakeWriter::new(io::stderr),
    };
    tracing_subscriber::fmt()
        .with_max_level(level)
        .with_writer(writer)
        .try_init()
        .map_err(|e| format!("cannot start logging: {e}"))
}

/// All of standard input as the prompt, byte for byte. Text that is not UTF-8
/// is an error rather than being repaired.
pub(crate) fn read_stdin() -> Result<String, String> {
    let mut bytes = Vec::new();
    io::stdin()
        .lock()
        .read_to_end(&mut bytes)
        .map_err(|e| format!("reading standard input: {e}"))?;
    String::from_utf8(bytes).map_err(|e| {
        format!("standard input is not valid UTF-8 (at byte {})", e.utf8_error().valid_up_to())
    })
}

/// What a speculating command refuses before any weights are read (FR-71, FR-77, FR-80, FR-84): the draft
/// length, the weight format, then the pair. Returns the draft length to use.
fn checked_draft_length(model: &Path, drafter: &Path, draft_length: Option<usize>, weights: &str) -> Result<usize, String> {
    let k = draft_length.unwrap_or(DEFAULT_DRAFT_LENGTH);
    if k == 0 || k > MAX_DRAFT_LENGTH {
        return Err(format!("invalid value {k} for --draft-length: it must be from 1 to {MAX_DRAFT_LENGTH}"));
    }
    parse_weights(weights)?;
    check_pair(model, drafter)
        .map_err(|e| format!("--draft-model {} cannot draft for --model {}: {e}", drafter.display(), model.display()))?;
    Ok(k)
}

/// The chat's `--stats` load report, once before the first prompt (FR-81), on standard error.
fn print_chat_load(load_time: Duration, format: WeightFormat) {
    let _ = io::stderr().write_all(
        format!("---------- stats ----------\nmodel load:          {:.3} s\nweights:             {}\n", load_time.as_secs_f64(), format.name())
            .as_bytes(),
    );
}

/// The chat's `--stats` report of one turn, on standard error after its reply: the generate command's
/// lines for the turn, and with a drafter its speculation line (FR-21, FR-81).
fn print_turn_stats(format: WeightFormat, stats: &Stats, speculation: Option<(&Path, usize, SpeculationStats)>) {
    let seconds = |d: Duration| format!("{:.3} s", d.as_secs_f64());
    let first = stats.time_to_first_token.map_or("-".into(), seconds);
    let rate = stats
        .generation_tokens_per_second()
        .map_or("- (fewer than two tokens)".into(), |r| format!("{r:.2} tokens/s"));
    let mut report = format!(
        "---------- turn stats ----------\nweights:             {}\nprompt tokens:       {}\ngenerated tokens:    {}\ntime to first token: {first}\ngeneration:          {rate}\n",
        format.name(),
        stats.prompt_tokens,
        stats.generated_tokens,
    );
    if let Some((drafter, k, s)) = speculation {
        let fixed = |r: Option<f64>| r.map_or("-".to_owned(), |r| format!("{r:.3}"));
        report.push_str(&format!(
            "speculation:         drafter {}, k {k}, rounds {}, proposed {}, accepted {}, acceptance {}, tokens per pass {}\n",
            drafter.display(),
            s.rounds,
            s.proposed,
            s.accepted,
            fixed(s.acceptance_rate()),
            fixed(s.tokens_per_pass()),
        ));
    }
    let _ = io::stderr().write_all(report.as_bytes());
}

/// The `--stats` report (FR-21, FR-81), on standard error; with speculation one line more.
fn print_stats(load_time: Duration, format: WeightFormat, stats: &Stats, speculation: Option<(&Path, usize, SpeculationStats)>) {
    let seconds = |d: Duration| format!("{:.3} s", d.as_secs_f64());
    let first = stats.time_to_first_token.map_or("-".into(), seconds);
    let rate = stats
        .generation_tokens_per_second()
        .map_or("- (fewer than two tokens)".into(), |r| format!("{r:.2} tokens/s"));
    let report = format!(
        "\n\n---------- stats ----------\n\
         model load:          {}\n\
         weights:             {}\n\
         prompt tokens:       {}\n\
         generated tokens:    {}\n\
         time to first token: {first}\n\
         generation:          {rate}\n",
        seconds(load_time),
        format.name(),
        stats.prompt_tokens,
        stats.generated_tokens,
    );
    let report = match speculation {
        None => report,
        Some((drafter, k, s)) => {
            let fixed = |r: Option<f64>| r.map_or("-".to_owned(), |r| format!("{r:.3}"));
            format!(
                "{report}speculation:         drafter {}, k {k}, rounds {}, proposed {}, accepted {}, acceptance {}, tokens per pass {}\n",
                drafter.display(),
                s.rounds,
                s.proposed,
                s.accepted,
                fixed(s.acceptance_rate()),
                fixed(s.tokens_per_pass()),
            )
        }
    };
    let _ = io::stderr().write_all(report.as_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    const NONE: ChatControls = ChatControls { temperature: None, top_k: None, top_p: None, repetition_penalty: None, seed: None };

    fn sampling(temperature: f32, top_k: usize, top_p: f32, penalty: f32, seed: Option<u64>) -> Sampling {
        Sampling { temperature, top_k, top_p, repetition_penalty: penalty, seed }
    }

    // FR-37, FR-64: with nothing given, each family chats with its own published defaults.
    #[test]
    fn each_family_chats_with_its_own_defaults() {
        assert_eq!(chat_sampling(Family::Llama, &NONE), sampling(0.2, 0, 0.9, 1.0, None));
        assert_eq!(chat_sampling(Family::Qwen2, &NONE), sampling(0.7, 20, 0.8, 1.1, None));
    }

    // FR-30, FR-64: an option the user gives replaces that control's default and no other.
    #[test]
    fn a_users_option_replaces_only_its_own_default() {
        let user = ChatControls { top_p: Some(0.5), seed: Some(9), ..NONE };
        assert_eq!(chat_sampling(Family::Qwen2, &user), sampling(0.7, 20, 0.5, 1.1, Some(9)));
        let user = ChatControls { temperature: Some(1.0), repetition_penalty: Some(1.3), ..NONE };
        assert_eq!(chat_sampling(Family::Qwen2, &user), sampling(1.0, 20, 0.8, 1.3, None));
        assert_eq!(chat_sampling(Family::Llama, &user), sampling(1.0, 0, 0.9, 1.3, None));
        let user = ChatControls { top_k: Some(0), ..NONE };
        assert_eq!(chat_sampling(Family::Qwen2, &user), sampling(0.7, 0, 0.8, 1.1, None), "an explicit 0 turns top-k off");
    }

    // Spec §9: `--temperature 0` makes the controls the user did not set neutral, for each family,
    // so asking for greedy chat is not answered with a warning about a control never set.
    #[test]
    fn temperature_zero_makes_the_unset_controls_neutral() {
        let user = ChatControls { temperature: Some(0.0), ..NONE };
        for family in [Family::Llama, Family::Qwen2] {
            assert_eq!(chat_sampling(family, &user), sampling(0.0, 0, 1.0, 1.0, None), "{family:?}");
        }
        // A control the user set is kept (and reported ignored by the library).
        let user = ChatControls { temperature: Some(0.0), top_k: Some(40), repetition_penalty: Some(1.3), ..NONE };
        assert_eq!(chat_sampling(Family::Qwen2, &user), sampling(0.0, 40, 1.0, 1.3, None));
    }
}
