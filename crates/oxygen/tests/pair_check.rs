//! The pair check (FR-71, FR-12, Spec §8): a drafter and a target are accepted as a pair only if a token
//! ID means the same to both, judged from the files alone.

mod common;

use common::fixtures::{require_model_dir, workspace_root};
use emberly_oxygen::{check_pair, Error};
use std::path::{Path, PathBuf};

fn model(id: &str) -> PathBuf {
    let dir = workspace_root().join("models").join(id);
    require_model_dir(&dir).unwrap_or_else(|e| panic!("{e}"));
    dir
}

/// A directory with copies of the two files the check reads.
fn copy_of(source: &Path, name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("oxygen-pair-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for file in ["config.json", "tokenizer.json"] {
        std::fs::copy(source.join(file), dir.join(file)).unwrap();
    }
    dir
}

#[test]
fn the_two_larger_smollm2_models_pair_with_the_drafter() {
    let drafter = model("smollm2-135m-instruct");
    for target in ["smollm2-360m-instruct", "smollm2-1.7b-instruct"] {
        check_pair(&model(target), &drafter).unwrap_or_else(|e| panic!("{target}: {e}"));
    }
    check_pair(&drafter, &drafter).unwrap();
}

#[test]
fn a_model_of_another_family_is_not_a_pair() {
    let err = check_pair(&model("smollm2-360m-instruct"), &model("qwen2.5-0.5b-instruct")).unwrap_err();
    assert!(matches!(err, Error::Unsupported { .. }), "{err}");
}

#[test]
fn a_different_vocabulary_size_or_end_of_sequence_id_is_named() {
    let source = model("smollm2-135m-instruct");
    let target = model("smollm2-360m-instruct");
    let config = std::fs::read_to_string(source.join("config.json")).unwrap();
    for (field, value) in [("vocab_size", "49153"), ("eos_token_id", "3")] {
        let dir = copy_of(&source, field);
        let mut json: serde_json::Value = serde_json::from_str(&config).unwrap();
        json[field] = serde_json::Value::from(value.parse::<u64>().unwrap());
        std::fs::write(dir.join("config.json"), json.to_string()).unwrap();
        let err = check_pair(&target, &dir).unwrap_err();
        assert!(matches!(&err, Error::Unsupported { component, .. } if component == field), "{field}: {err}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[test]
fn a_tokenizer_that_differs_as_json_is_not_a_pair_but_formatting_is_not_a_difference() {
    let source = model("smollm2-135m-instruct");
    let target = model("smollm2-360m-instruct");
    let dir = copy_of(&source, "tokenizer");
    let text = std::fs::read_to_string(source.join("tokenizer.json")).unwrap();
    let mut json: serde_json::Value = serde_json::from_str(&text).unwrap();
    // The same document written compactly: equal as parsed JSON.
    std::fs::write(dir.join("tokenizer.json"), json.to_string()).unwrap();
    check_pair(&target, &dir).unwrap();
    // One merge dropped: different.
    json["model"]["merges"].as_array_mut().unwrap().pop();
    std::fs::write(dir.join("tokenizer.json"), json.to_string()).unwrap();
    let err = check_pair(&target, &dir).unwrap_err();
    assert!(matches!(&err, Error::Unsupported { component, .. } if component == "tokenizer"), "{err}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_missing_file_is_an_io_error_naming_it() {
    let source = model("smollm2-135m-instruct");
    let dir = copy_of(&source, "missing");
    std::fs::remove_file(dir.join("tokenizer.json")).unwrap();
    let err = check_pair(&model("smollm2-360m-instruct"), &dir).unwrap_err();
    assert!(matches!(err, Error::Io { .. }) && err.to_string().contains("tokenizer.json"), "{err}");
    std::fs::remove_dir_all(&dir).unwrap();
}
