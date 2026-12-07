//! The settings in one place (Requirements C-1, FR-105, FR-30; Spec §13): a TOML file, by default at
//! `~/.config/emberly-oxygen/config.toml` or at the path of `--config`, whose values the command line overrides and
//! which overrides the built-in defaults. An unknown key, a value of the wrong type and a value out of range are
//! errors that name the key and the file. The settings in effect are logged at the run-summary level, each with
//! where it came from. This is the command-line crate's; the library takes its settings as arguments.

use std::path::{Path, PathBuf};

use serde::Deserialize;

/// The file's keys (Spec §13). The preset keys come with the presets (milestone M3).
#[derive(Debug, Default, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct FileSettings {
    /// The model directory.
    pub model_dir: Option<PathBuf>,
    /// Positions the cache holds (FR-92).
    pub context: Option<usize>,
    /// Minutes of idleness after which the server unloads the model; 0 turns unloading off (FR-98).
    pub idle_unload_minutes: Option<u64>,
    /// The port the server listens on, on the local machine (FR-105).
    pub port: Option<u16>,
    /// Print run statistics after each reply (FR-21).
    pub statistics: Option<bool>,
    /// Thinking mode (FR-96).
    pub thinking: Option<bool>,
    /// Read the last reply into the cache while the user reads and types, so the next turn computes only its new
    /// message (default on; plan 23.2).
    pub prefill_reply: Option<bool>,
    /// The comfort preset: balanced (default), cool, battery or max (Spec §9; FR-94).
    pub preset: Option<String>,
    /// Slow down at this thermal state or above: nominal, fair, serious or critical.
    pub thermal_limit: Option<String>,
    /// Hold the power, averaged over a few seconds, to this many watts.
    pub power_limit_watts: Option<f64>,
    /// Hold a reply's average speed to this many tokens per second.
    pub speed_cap_tokens_per_second: Option<f64>,
    pub sampling: Option<SamplingSettings>,
}

#[derive(Debug, Default, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SamplingSettings {
    pub temperature: Option<f32>,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub seed: Option<u64>,
}

/// The server's defaults (Spec §13, owner's decisions of plan §7).
pub const DEFAULT_PORT: u16 = 8484;
pub const DEFAULT_IDLE_UNLOAD_MINUTES: u64 = 15;

/// `~/.config/emberly-oxygen/config.toml`, when the home directory is known.
pub fn default_path() -> Option<PathBuf> {
    std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config/emberly-oxygen/config.toml"))
}

/// The directory models are downloaded to and read from by default: `~/.cache/emberly-oxygen/models/<name>`.
pub fn default_model_dir(name: &str) -> Option<PathBuf> {
    std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/emberly-oxygen/models").join(name))
}

/// Reads the file: `explicit` (from `--config`) must exist; the default file need not. Returns the settings and the
/// file they came from, if any.
pub fn load(explicit: Option<&Path>) -> Result<(FileSettings, Option<PathBuf>), String> {
    let (path, required) = match explicit {
        Some(p) => (p.to_path_buf(), true),
        None => match default_path() {
            Some(p) => (p, false),
            None => return Ok((FileSettings::default(), None)),
        },
    };
    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) if !required && e.kind() == std::io::ErrorKind::NotFound => return Ok((FileSettings::default(), None)),
        Err(e) => return Err(format!("config file {}: cannot read it: {e}", path.display())),
    };
    let settings = parse(&text, &path)?;
    Ok((settings, Some(path)))
}

/// Parses and checks the file's text; `path` is only for the messages.
pub fn parse(text: &str, path: &Path) -> Result<FileSettings, String> {
    let file = path.display();
    let settings: FileSettings = toml::from_str(text).map_err(|e| {
        // one line: where it is, the line itself (which names the key), and what is wrong
        let line_no = e.span().map_or(0, |s| text[..s.start.min(text.len())].matches('\n').count() + 1);
        let source = text.lines().nth(line_no.saturating_sub(1)).unwrap_or("").trim();
        format!("config file {file}: line {line_no} (`{source}`): {}", e.message())
    })?;
    let bad = |key: &str, value: String, rule: &str| Err(format!("config file {file}: invalid value {value} for `{key}`: {rule}"));
    if settings.context == Some(0) {
        return bad("context", "0".into(), "must be at least 1");
    }
    if settings.port == Some(0) {
        return bad("port", "0".into(), "must be from 1 to 65535");
    }
    if let Some(name) = &settings.preset {
        if let Err(e) = emberly_oxygen::governor::Comfort::preset(name) {
            return bad("preset", format!("\"{name}\""), &e);
        }
    }
    if let Some(name) = &settings.thermal_limit {
        if let Err(e) = emberly_oxygen::governor::Comfort::thermal_from_name(name) {
            return bad("thermal_limit", format!("\"{name}\""), &e);
        }
    }
    for (key, v) in [("power_limit_watts", settings.power_limit_watts), ("speed_cap_tokens_per_second", settings.speed_cap_tokens_per_second)] {
        if let Some(v) = v.filter(|v| !(v.is_finite() && *v > 0.0)) {
            return bad(key, v.to_string(), "must be a finite number greater than 0");
        }
    }
    if settings.model_dir.as_ref().is_some_and(|d| d.as_os_str().is_empty()) {
        return bad("model_dir", "\"\"".into(), "must name a directory");
    }
    if let Some(s) = &settings.sampling {
        if let Some(t) = s.temperature.filter(|t| !(t.is_finite() && *t >= 0.0)) {
            return bad("sampling.temperature", t.to_string(), "must be a finite number, at least 0");
        }
        if let Some(p) = s.top_p.filter(|p| !(*p > 0.0 && *p <= 1.0)) {
            return bad("sampling.top_p", p.to_string(), "must be greater than 0 and at most 1");
        }
        if let Some(r) = s.repetition_penalty.filter(|r| !(r.is_finite() && *r > 0.0)) {
            return bad("sampling.repetition_penalty", r.to_string(), "must be a finite number greater than 0");
        }
    }
    Ok(settings)
}

/// Where a setting in effect came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Origin {
    CommandLine,
    File,
    Default,
}

impl Origin {
    pub fn pick<T>(command_line: Option<T>, file: Option<T>) -> (Option<T>, Origin) {
        match (command_line, file) {
            (Some(v), _) => (Some(v), Origin::CommandLine),
            (None, Some(v)) => (Some(v), Origin::File),
            (None, None) => (None, Origin::Default),
        }
    }

    pub fn word(self) -> &'static str {
        match self {
            Origin::CommandLine => "command line",
            Origin::File => "config file",
            Origin::Default => "default",
        }
    }
}

/// The settings in effect, one `key = value (origin)` entry each, for the run-summary log (C-1).
pub fn in_effect(entries: &[(&str, String, Origin)], file: Option<&Path>) -> String {
    let mut out = match file {
        Some(p) => format!("config file {}", p.display()),
        None => "no config file".to_owned(),
    };
    for (key, value, origin) in entries {
        out.push_str(&format!("; {key} = {value} ({})", origin.word()));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_str(text: &str) -> Result<FileSettings, String> {
        parse(text, Path::new("/etc/oxygen.toml"))
    }

    #[test]
    fn every_key_is_read() {
        let s = parse_str("model_dir = \"/m\"\ncontext = 4096\nidle_unload_minutes = 0\nport = 9000\nstatistics = true\nthinking = true\n[sampling]\ntemperature = 0.5\ntop_k = 40\ntop_p = 0.9\nrepetition_penalty = 1.1\nseed = 7\n").unwrap();
        assert_eq!(s.model_dir, Some(PathBuf::from("/m")));
        assert_eq!((s.context, s.idle_unload_minutes, s.port, s.statistics, s.thinking), (Some(4096), Some(0), Some(9000), Some(true), Some(true)));
        let q = s.sampling.unwrap();
        assert_eq!((q.temperature, q.top_k, q.top_p, q.repetition_penalty, q.seed), (Some(0.5), Some(40), Some(0.9), Some(1.1), Some(7)));
        assert_eq!(parse_str("").unwrap(), FileSettings::default());
    }

    #[test]
    fn an_unknown_key_a_wrong_type_and_a_value_out_of_range_name_the_key_and_the_file() {
        for (text, key) in [
            ("contxt = 5\n", "contxt"),
            ("[sampling]\ntemprature = 1\n", "temprature"),
            ("context = \"big\"\n", "context"),
            ("port = 70000\n", "port"),
            ("context = 0\n", "`context`"),
            ("port = 0\n", "`port`"),
            ("[sampling]\ntop_p = 1.5\n", "sampling.top_p"),
            ("[sampling]\ntemperature = -1\n", "sampling.temperature"),
            ("[sampling]\nrepetition_penalty = 0\n", "sampling.repetition_penalty"),
            ("statistics = 3\n", "statistics"),
        ] {
            let e = parse_str(text).unwrap_err();
            assert!(e.starts_with("config file /etc/oxygen.toml: ") && e.contains(key), "{text:?}: {e}");
        }
    }

    #[test]
    fn a_config_named_with_the_option_must_exist_and_the_default_one_need_not() {
        let e = load(Some(Path::new("/no/such/dir/config.toml"))).unwrap_err();
        assert!(e.contains("/no/such/dir/config.toml") && e.contains("cannot read"), "{e}");
    }

    #[test]
    fn the_command_line_wins_over_the_file_which_wins_over_the_default() {
        assert_eq!(Origin::pick(Some(1), Some(2)), (Some(1), Origin::CommandLine));
        assert_eq!(Origin::pick(None, Some(2)), (Some(2), Origin::File));
        assert_eq!(Origin::pick::<u8>(None, None), (None, Origin::Default));
    }
}
