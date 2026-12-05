//! One line of the cumulative record (FR-9, Spec §12), in the conventions of the 0.x rows (`results/benchmarks.jsonl`):
//! the release, commit and dirty flag, timestamp, machine, build, number of warm-up and recorded runs, and each metric
//! as `{median, min, max}`. A field the system does not report is `null`, never guessed. Pure, so it is tested without
//! hardware.

use std::path::Path;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Map, Value};

/// Median, minimum and maximum over repeated runs (S-7).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Spread {
    pub median: f64,
    pub min: f64,
    pub max: f64,
}

/// The spread of `values`, in any order; `None` for no values or a value that is not a number.
pub fn spread(values: &[f64]) -> Option<Spread> {
    if values.is_empty() || values.iter().any(|v| v.is_nan()) {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    let median = if n % 2 == 1 { sorted[n / 2] } else { (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0 };
    Some(Spread { median, min: sorted[0], max: sorted[n - 1] })
}

/// The machine a row was measured on.
#[derive(Debug, Clone, PartialEq)]
pub struct Machine {
    pub cpu: Option<String>,
    pub cores: Option<u64>,
    pub performance_cores: Option<u64>,
    pub efficiency_cores: Option<u64>,
    pub memory_bytes: Option<u64>,
    pub os: String,
    pub os_version: Option<String>,
    pub arch: String,
}

/// What every row of one run shares.
#[derive(Debug, Clone, PartialEq)]
pub struct Conditions {
    pub version: String,
    /// `None` when `git` is not available.
    pub commit: Option<String>,
    pub dirty: Option<bool>,
    pub timestamp: String,
    pub machine: Machine,
    /// `ac` or `battery`; `None` when the system did not say.
    pub power_source: Option<String>,
    /// Battery charge in percent; `None` on a machine without a battery.
    pub battery_percent: Option<u64>,
    pub thermal_start: String,
    pub profile: String,
    pub debug_assertions: bool,
    pub warmup_runs: usize,
    pub recorded_runs: usize,
}

/// What one engine contributes to a row.
#[derive(Debug, Clone, PartialEq)]
pub struct EngineFacts {
    /// `oxygen`, `llama.cpp` or `mlx`.
    pub engine: String,
    pub engine_version: String,
    /// The engine's own settings, as it was run (context, flags, sampling).
    pub settings: Value,
    /// The model file or directory, its size, and the format of its weights.
    pub model: String,
    pub weights: String,
    pub model_file: Value,
}

/// A debug build is refused (FR-10): its numbers would not say anything about the engine.
pub fn refuse_debug_build(debug_assertions: bool) -> Result<(), String> {
    if debug_assertions {
        return Err("this build has debug assertions on, so its timings would not describe the engine; build with `cargo build --release` and run target/release/emberly-oxygen (FR-10)".into());
    }
    Ok(())
}

/// A row: the shared conditions, the engine's facts, the row's own `fields` (its workload and turn), and each
/// metric's spread over the recorded runs.
pub fn row(c: &Conditions, engine: &EngineFacts, fields: Value, results: &[(&str, Spread)]) -> Value {
    let m = &c.machine;
    let mut row = json!({
        "version": c.version,
        "commit": c.commit,
        "dirty": c.dirty,
        "timestamp": c.timestamp,
        "machine": {
            "cpu": m.cpu,
            "cores": m.cores,
            "performance_cores": m.performance_cores,
            "efficiency_cores": m.efficiency_cores,
            "memory_bytes": m.memory_bytes,
            "os": m.os,
            "os_version": m.os_version,
            "arch": m.arch,
        },
        "power_source": c.power_source,
        "battery_percent": c.battery_percent,
        "thermal_start": c.thermal_start,
        "build": {"profile": c.profile, "debug_assertions": c.debug_assertions},
        "warmup_runs": c.warmup_runs,
        "recorded_runs": c.recorded_runs,
        "group": "engines",
        "engine": engine.engine,
        "engine_version": engine.engine_version,
        "settings": engine.settings,
        "model": engine.model,
        "weights": engine.weights,
        "model_file": engine.model_file,
    });
    let object = row.as_object_mut().expect("a row is an object");
    if let Value::Object(own) = fields {
        object.extend(own);
    }
    let mut measured = Map::new();
    for (metric, s) in results {
        measured.insert((*metric).to_owned(), json!({"median": s.median, "min": s.min, "max": s.max}));
    }
    object.insert("results".into(), Value::Object(measured));
    row
}

/// Seconds since the Unix epoch as an RFC 3339 UTC timestamp, such as `2026-11-06T09:30:00Z` (Howard Hinnant's
/// civil-date algorithm, valid after 1970).
pub fn rfc3339(unix_seconds: u64) -> String {
    let days = (unix_seconds / 86_400) as i64;
    let secs = unix_seconds % 86_400;
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z", secs / 3_600, secs % 3_600 / 60, secs % 60)
}

/// `pmset -g batt` output as the power source and the charge: `Now drawing from 'AC Power'` and `... 100%; charged`.
pub fn parse_pmset(text: &str) -> (Option<String>, Option<u64>) {
    let source = text.lines().find_map(|l| {
        let rest = l.strip_prefix("Now drawing from '")?;
        let name = rest.split('\'').next()?;
        Some(if name.starts_with("AC") { "ac" } else if name.starts_with("Battery") { "battery" } else { return None }.to_owned())
    });
    let percent = text.lines().find_map(|l| {
        let at = l.find('%')?;
        let digits: String = l[..at].chars().rev().take_while(char::is_ascii_digit).collect::<Vec<_>>().into_iter().rev().collect();
        digits.parse().ok()
    });
    (source, percent)
}

fn command(program: &str, args: &[&str], dir: Option<&Path>) -> Option<String> {
    let mut c = Command::new(program);
    c.args(args);
    if let Some(d) = dir {
        c.current_dir(d);
    }
    let out = c.output().ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_owned())
}

fn sysctl(name: &str) -> Option<String> {
    command("sysctl", &["-n", name], None)
}

/// The machine from `sysctl` on macOS; elsewhere only what the standard library knows.
pub fn machine() -> Machine {
    let number = |name: &str| sysctl(name).and_then(|s| s.parse::<u64>().ok());
    Machine {
        cpu: sysctl("machdep.cpu.brand_string"),
        cores: number("hw.ncpu").or_else(|| std::thread::available_parallelism().ok().map(|n| n.get() as u64)),
        performance_cores: number("hw.perflevel0.physicalcpu"),
        efficiency_cores: number("hw.perflevel1.physicalcpu"),
        memory_bytes: number("hw.memsize"),
        os: std::env::consts::OS.to_owned(),
        os_version: sysctl("kern.osproductversion"),
        arch: std::env::consts::ARCH.to_owned(),
    }
}

/// The conditions of a run, read now. `root` is the repository, for the commit and the dirty flag.
pub fn conditions(root: &Path, warmup_runs: usize, recorded_runs: usize) -> Conditions {
    let now = SystemTime::now().duration_since(UNIX_EPOCH).expect("the clock is after 1970");
    let (power_source, battery_percent) = command("pmset", &["-g", "batt"], None).map_or((None, None), |t| parse_pmset(&t));
    Conditions {
        version: env!("CARGO_PKG_VERSION").to_owned(),
        commit: command("git", &["rev-parse", "HEAD"], Some(root)),
        dirty: command("git", &["status", "--porcelain"], Some(root)).map(|s| !s.is_empty()),
        timestamp: rfc3339(now.as_secs()),
        machine: machine(),
        power_source,
        battery_percent,
        thermal_start: crate::meter::thermal_state().to_string(),
        profile: "release".to_owned(),
        debug_assertions: cfg!(debug_assertions),
        warmup_runs,
        recorded_runs,
    }
}
