//! The configuration file through the built binary (plan tasks 16.2, 16.3; C-1, FR-105, FR-30, FR-12, FR-96): the file
//! at the default place or at `--config`, the command line over the file over the defaults, the settings in effect in
//! the run-summary log, and the errors that name the key and the file. The parsing itself is unit-tested in
//! `src/settings.rs`.

mod common;

use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};

use common::{root, run, run_env, Run};

fn model() -> String {
    root().join("crates/oxygen/tests/data/tiny/tiny-q40").to_str().unwrap().to_owned()
}

fn one_at_a_time() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|p| p.into_inner())
}

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("oxygen-config-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A chat of one line with the file `text` as `--config` and `extra` arguments; `-v` so that the settings are logged.
fn chat_with_file(dir: &PathBuf, text: &str, extra: &[&str]) -> Run {
    let file = dir.join("config.toml");
    std::fs::write(&file, text).unwrap();
    let mut args = vec!["chat", "--config", file.to_str().unwrap(), "--max-new-tokens", "6", "-v"];
    args.extend_from_slice(extra);
    run_env(&args, Some(b"hello world\n"), &[("HOME", dir.to_str().unwrap())])
}

fn settings_line(r: &Run) -> String {
    r.stderr.lines().find(|l| l.contains("settings in effect")).unwrap_or_else(|| panic!("no settings line in {}", r.stderr)).to_owned()
}

#[test]
fn c1_the_file_gives_the_model_directory_and_the_settings_and_the_log_says_where_each_came_from() {
    let _g = one_at_a_time();
    let dir = scratch("file");
    let text = format!("model_dir = \"{}\"\ncontext = 100\nport = 9100\nidle_unload_minutes = 5\nstatistics = true\nthinking = true\n[sampling]\ntemperature = 0\n", model());
    let r = chat_with_file(&dir, &text, &[]);
    assert_eq!(r.code, 0, "{}", r.stderr);
    let line = settings_line(&r);
    for needle in [
        format!("config file {}", dir.join("config.toml").display()).as_str(),
        format!("model_dir = {} (config file)", model()).as_str(),
        "context = 100 (config file)",
        "port = 9100 (config file)",
        "idle_unload_minutes = 5 (config file)",
        "statistics = true (config file)",
        "thinking = true (config file)",
        "sampling.temperature = 0 (config file)",
        "sampling.top_k = off for generate, published for chat (default)",
    ] {
        assert!(line.contains(needle), "{needle:?} not in {line}");
    }
    assert!(r.stderr.contains("stats: "), "statistics from the file switched the statistics on: {}", r.stderr);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn c1_the_command_line_overrides_the_file_and_the_file_overrides_the_defaults() {
    let _g = one_at_a_time();
    let dir = scratch("precedence");
    let text = format!("model_dir = \"{}\"\ncontext = 100\n[sampling]\ntemperature = 0\ntop_k = 5\n", model());
    let over = chat_with_file(&dir, &text, &["--context", "160", "--top-k", "7", "--model-dir", &model()]);
    assert_eq!(over.code, 0, "{}", over.stderr);
    let line = settings_line(&over);
    assert!(line.contains("context = 160 (command line)") && line.contains("sampling.top_k = 7 (command line)"), "{line}");
    assert!(line.contains("model_dir = ") && line.contains("(command line)"), "{line}");
    assert!(line.contains("sampling.temperature = 0 (config file)"), "the file still fills what the command line left: {line}");
    let kept = chat_with_file(&dir, &text, &[]);
    assert!(settings_line(&kept).contains("context = 100 (config file)") && settings_line(&kept).contains("sampling.top_k = 5 (config file)"));
    // a greedy conversation: the file's temperature 0 gives the same reply as the option, and no seed is printed
    let flag = run(&["chat", "--model-dir", &model(), "--max-new-tokens", "6", "--temperature", "0", "--context", "100"], Some(b"hello world\n"));
    assert_eq!(kept.stdout, flag.stdout);
    assert!(!kept.stderr.contains("seed:"), "{}", kept.stderr);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn c1_with_no_file_every_setting_is_its_default_and_the_default_file_is_read_when_it_exists() {
    let _g = one_at_a_time();
    let home = scratch("default");
    let args = ["chat", "--model-dir", &model(), "--max-new-tokens", "4", "-v", "--temperature", "0"];
    let r = run_env(&args, Some(b"hi\n"), &[("HOME", home.to_str().unwrap())]);
    assert_eq!(r.code, 0, "{}", r.stderr);
    let line = settings_line(&r);
    for needle in ["no config file", "port = 8484 (default)", "idle_unload_minutes = 15 (default)", "context = model's, at most 32768 (default)", "statistics = false (default)", "thinking = false (default)"] {
        assert!(line.contains(needle), "{needle:?} not in {line}");
    }
    // the file at ~/.config/emberly-oxygen/config.toml
    std::fs::create_dir_all(home.join(".config/emberly-oxygen")).unwrap();
    std::fs::write(home.join(".config/emberly-oxygen/config.toml"), "port = 8585\n").unwrap();
    let r = run_env(&args, Some(b"hi\n"), &[("HOME", home.to_str().unwrap())]);
    let line = settings_line(&r);
    assert!(line.contains("port = 8585 (config file)") && line.contains(".config/emberly-oxygen/config.toml"), "{line}");
    std::fs::remove_dir_all(&home).unwrap();
}

#[test]
fn c1_an_unknown_key_a_wrong_type_and_a_value_out_of_range_are_errors_naming_the_key_and_the_file_before_the_model_loads() {
    let _g = one_at_a_time();
    let dir = scratch("errors");
    for (text, key) in [("contxt = 5\n", "contxt"), ("context = \"big\"\n", "context"), ("port = 0\n", "`port`"), ("[sampling]\ntop_p = 2\n", "sampling.top_p"), ("model_dir = \"\"\n", "model_dir")] {
        let r = chat_with_file(&dir, text, &["--model-dir", &model()]);
        assert_eq!(r.code, 1, "{text:?}: {}", r.stderr);
        assert!(r.stdout.is_empty());
        let last = r.stderr.lines().last().unwrap();
        assert!(last.starts_with("error: config file ") && last.contains("config.toml") && last.contains(key), "{text:?}: {last}");
        assert!(!r.stderr.contains("model loaded"), "the file is read before the model is touched");
    }
    // a file named with --config must exist
    let r = run(&["chat", "--model-dir", &model(), "--config", dir.join("none.toml").to_str().unwrap()], Some(b"x\n"));
    assert_eq!(r.code, 1);
    assert!(r.stderr.contains("none.toml") && r.stderr.contains("cannot read"), "{}", r.stderr);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn fr94_the_file_gives_the_preset_and_the_limits_the_command_line_wins_and_the_log_says_where_each_came_from() {
    let _g = one_at_a_time();
    let dir = scratch("comfort");
    let text = format!("model_dir = \"{}\"\npreset = \"cool\"\nthermal_limit = \"nominal\"\nspeed_cap_tokens_per_second = 500\n", model());
    let r = chat_with_file(&dir, &text, &[]);
    assert_eq!(r.code, 0, "{}", r.stderr);
    let line = settings_line(&r);
    for needle in ["preset = cool (config file)", "thermal_limit = nominal (config file)", "speed_cap_tokens_per_second = 500 (config file)"] {
        assert!(line.contains(needle), "{needle:?} not in {line}");
    }
    let r = chat_with_file(&dir, &text, &["--preset", "max", "--thermal-limit", "fair"]);
    let line = settings_line(&r);
    for needle in ["preset = max (command line)", "thermal_limit = fair (command line)", "speed_cap_tokens_per_second = 500 (config file)"] {
        assert!(line.contains(needle), "{needle:?} not in {line}");
    }
    let r = chat_with_file(&dir, &format!("model_dir = \"{}\"\n", model()), &[]);
    assert!(settings_line(&r).contains("preset = balanced (default)"), "{}", r.stderr);
    for (bad, key) in [("preset = \"turbo\"", "preset"), ("thermal_limit = \"hot\"", "thermal_limit"), ("power_limit_watts = 0", "power_limit_watts"), ("speed_cap_tokens_per_second = -1", "speed_cap_tokens_per_second")] {
        let r = chat_with_file(&dir, &format!("model_dir = \"{}\"\n{bad}\n", model()), &[]);
        assert_eq!(r.code, 1, "{bad}");
        assert!(r.stderr.contains(key) && r.stderr.contains("config.toml"), "{bad}: {}", r.stderr);
    }
    let _ = std::fs::remove_dir_all(&dir);
}
