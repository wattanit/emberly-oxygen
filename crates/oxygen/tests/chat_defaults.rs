//! A chat samples with the model's published generation defaults (FR-37, Spec §9; closes the gap Phase 10's coverage
//! list found, `docs/phase-10-coverage.md`): the library reads `temperature`, `top_k` and `top_p` from
//! `generation_config.json`, and a control the user gave replaces only its own default. `--temperature 0` asks for
//! greedy, and then the controls the user did not set are neutral, so no warning about a control never set.

use std::path::{Path, PathBuf};

use emberly_oxygen::chat::{ChatControls, GenerationDefaults};
use emberly_oxygen::{Error, Sampling};

fn tiny() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/tiny/tiny-q40")
}

fn sampling(temperature: f32, top_k: usize, top_p: f32, penalty: f32, seed: Option<u64>) -> Sampling {
    Sampling { temperature, top_k, top_p, repetition_penalty: penalty, seed }
}

fn published() -> GenerationDefaults {
    GenerationDefaults::load(&tiny()).unwrap()
}

fn with_config(name: &str, text: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("oxygen-gen-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("generation_config.json"), text).unwrap();
    dir
}

#[test]
fn fr37_the_defaults_are_read_from_the_published_generation_config() {
    let d = published();
    assert_eq!((d.temperature, d.top_k, d.top_p), (1.0, 64, 0.95), "the pinned model's file says 1.0, 64 and 0.95");
    let dir = with_config("other", r#"{"temperature": 0.3, "top_k": 7, "top_p": 0.5, "eos_token_id": 1}"#);
    let d = GenerationDefaults::load(&dir).unwrap();
    assert_eq!((d.temperature, d.top_k, d.top_p), (0.3, 7, 0.5), "nothing is built in: another file gives other defaults");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn fr37_a_file_without_a_default_is_an_error_naming_the_key_and_the_file() {
    for (key, text) in [
        ("temperature", r#"{"top_k": 64, "top_p": 0.95}"#),
        ("top_k", r#"{"temperature": 1.0, "top_p": 0.95}"#),
        ("top_p", r#"{"temperature": 1.0, "top_k": 64}"#),
    ] {
        let dir = with_config(key, text);
        match GenerationDefaults::load(&dir) {
            Err(Error::Malformed { path, reason }) => assert!(reason.contains(key) && path.ends_with("generation_config.json"), "{key}: {path:?} {reason}"),
            other => panic!("{key}: {other:?}"),
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
    assert!(matches!(GenerationDefaults::load(Path::new("/no/such/model")), Err(Error::Io { .. })));
}

#[test]
fn fr37_with_nothing_given_a_chat_samples_with_the_published_defaults_and_no_seed_yet() {
    assert_eq!(published().chat_sampling(&ChatControls::default()), sampling(1.0, 64, 0.95, 1.0, None));
}

#[test]
fn fr30_fr37_an_option_the_user_gives_replaces_only_its_own_default() {
    let d = published();
    let user = ChatControls { top_p: Some(0.5), seed: Some(9), ..ChatControls::default() };
    assert_eq!(d.chat_sampling(&user), sampling(1.0, 64, 0.5, 1.0, Some(9)));
    let user = ChatControls { temperature: Some(0.7), repetition_penalty: Some(1.3), ..ChatControls::default() };
    assert_eq!(d.chat_sampling(&user), sampling(0.7, 64, 0.95, 1.3, None));
    let user = ChatControls { top_k: Some(0), ..ChatControls::default() };
    assert_eq!(d.chat_sampling(&user), sampling(1.0, 0, 0.95, 1.0, None), "an explicit 0 turns top-k off");
}

#[test]
fn fr37_temperature_zero_makes_the_controls_the_user_did_not_set_neutral() {
    let d = published();
    let user = ChatControls { temperature: Some(0.0), ..ChatControls::default() };
    assert_eq!(d.chat_sampling(&user), sampling(0.0, 0, 1.0, 1.0, None), "greedy, with nothing left to warn about");
    let user = ChatControls { temperature: Some(0.0), top_k: Some(5), ..ChatControls::default() };
    assert_eq!(d.chat_sampling(&user), sampling(0.0, 5, 1.0, 1.0, None), "one the user did set stays, for the library to report as ignored");
}
