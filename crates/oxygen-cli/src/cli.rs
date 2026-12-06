//! What the commands share (Spec §9): the seed of a sampled run, the log subscriber (FR-23, FR-24) and reading the
//! prompt from standard input. The commands themselves are in `gemma.rs`.

use std::fs::File;
use std::io::{self, Read};
use std::path::Path;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use tracing_subscriber::filter::LevelFilter;
use tracing_subscriber::fmt::writer::BoxMakeWriter;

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
