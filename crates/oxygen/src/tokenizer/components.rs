//! The tokenizer components the engine implements (Spec §6). Only what the
//! `tokenizer.json` files of the two supported families actually use is supported
//! (SmolLM2's, and Qwen2.5's: an NFC normalizer and its own pre-tokenizer); any
//! other type, or an option outside what is implemented, is rejected naming it (FR-12).

use serde_json::Value;

use super::pretokenize::QWEN_PATTERN;
use crate::Error;

/// The text normalizer a file declares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Normalizer {
    None,
    Nfc,
}

/// The pre-tokenizer a file declares: one of the two hand-written splitters, selected by the
/// exact pattern text (a pattern that resembles one is not run as it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Splitter {
    /// A `Digits` stage then the byte-level pattern.
    SmolLm2,
    /// Qwen2.5's `Split` on its pattern, then the byte-level mapping without a regex.
    Qwen2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Components {
    pub(super) normalizer: Normalizer,
    pub(super) splitter: Splitter,
}

/// Checks a parsed `tokenizer.json` against the supported set and says which components it selects.
pub(super) fn check(json: &Value) -> Result<Components, Error> {
    let field = |name: &str| json.get(name).unwrap_or(&Value::Null);

    // Nothing is implemented for these, so only "absent" is supported.
    for name in ["truncation", "padding"] {
        if let Some(found) = component_label(field(name)) {
            return Err(unsupported(name, found));
        }
    }

    check_model(field("model"))?;
    let splitter = check_pre_tokenizer(field("pre_tokenizer"))?;

    // The normalizer and the post-processor go with the splitter. Qwen2.5's byte-level
    // post-processor adds and removes nothing once it has no prefix space.
    let normalizer = match (type_of(field("normalizer")).as_deref(), splitter) {
        (None, Splitter::SmolLm2) if field("normalizer").is_null() => Normalizer::None,
        (Some("NFC"), Splitter::Qwen2) => Normalizer::Nfc,
        (other, _) => {
            let found = other.map(str::to_owned).or_else(|| component_label(field("normalizer")));
            return Err(unsupported(
                "normalizer",
                found.unwrap_or_else(|| "absent (Qwen2.5's pre-tokenizer goes with NFC)".into()),
            ));
        }
    };
    match (splitter, field("post_processor")) {
        (Splitter::SmolLm2, post) if post.is_null() => {}
        (Splitter::Qwen2, post)
            if type_of(post).as_deref() == Some("ByteLevel") && post.get("add_prefix_space").and_then(Value::as_bool) == Some(false) => {}
        (_, post) => {
            let found = type_of(post).map(|t| {
                match post.get("add_prefix_space") {
                    Some(v) if t == "ByteLevel" => format!("ByteLevel add_prefix_space {v}"),
                    _ => t,
                }
            });
            return Err(unsupported("post_processor", found.unwrap_or_else(|| "absent".into())));
        }
    }

    // The decoder only reverses the byte-level alphabet (Spec §6); the
    // library's ByteLevel decoder ignores its other options, so do we.
    match type_of(field("decoder")).as_deref() {
        Some("ByteLevel") => {}
        other => return Err(unsupported("decoder", other.unwrap_or("absent").into())),
    }

    check_added_tokens(field("added_tokens"))?;
    Ok(Components { normalizer, splitter })
}

fn check_model(model: &Value) -> Result<(), Error> {
    if type_of(model).as_deref() != Some("BPE") {
        return Err(unsupported("model", type_of(model).unwrap_or_else(|| "absent".into())));
    }
    // (option, the one supported value): every option that would change
    // how pieces are formed is fixed at its plain-BPE setting.
    for (option, supported) in [
        ("dropout", Value::Null),
        ("unk_token", Value::Null),
        ("continuing_subword_prefix", Value::Null),
        ("end_of_word_suffix", Value::Null),
        ("fuse_unk", Value::Bool(false)),
        ("byte_fallback", Value::Bool(false)),
        ("ignore_merges", Value::Bool(false)),
    ] {
        let found = model.get(option).unwrap_or(&Value::Null);
        // fuse_unk, byte_fallback and ignore_merges may be absent, meaning false.
        let absent_is_false = supported == Value::Bool(false) && found.is_null();
        // Qwen2.5's file spells "no prefix" and "no suffix" as empty strings; both mean none.
        let empty_is_none = supported.is_null() && found == "" && matches!(option, "continuing_subword_prefix" | "end_of_word_suffix");
        if *found != supported && !absent_is_false && !empty_is_none {
            return Err(unsupported(&format!("model {option}"), found.to_string()));
        }
    }
    Ok(())
}

/// Which splitter the pre-tokenizer selects: SmolLM2's digits then byte-level pattern, or Qwen2.5's
/// `Split` on its exact pattern then the byte-level mapping.
fn check_pre_tokenizer(pre: &Value) -> Result<Splitter, Error> {
    if type_of(pre).as_deref() != Some("Sequence") {
        return Err(unsupported("pre_tokenizer", type_of(pre).unwrap_or_else(|| "absent".into())));
    }
    let stages = pre
        .get("pretokenizers")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or_default();
    if stages.first().and_then(type_of).as_deref() == Some("Split") {
        return check_qwen_stages(stages).map(|()| Splitter::Qwen2);
    }
    let expected = ["Digits", "ByteLevel"];
    for (i, stage) in stages.iter().enumerate() {
        let kind = type_of(stage).unwrap_or_else(|| "absent".into());
        if expected.get(i) != Some(&kind.as_str()) {
            return Err(unsupported("pre_tokenizer stage", kind));
        }
        // (option, supported value)
        let options: &[(&str, bool)] = if kind == "Digits" {
            &[("individual_digits", true)]
        } else {
            &[("add_prefix_space", false), ("use_regex", true)]
        };
        for &(option, supported) in options {
            let found = stage.get(option).and_then(Value::as_bool);
            if found != Some(supported) {
                return Err(unsupported(
                    &format!("{kind} {option}"),
                    stage.get(option).map_or("absent".into(), Value::to_string),
                ));
            }
        }
    }
    if stages.len() != expected.len() {
        return Err(unsupported(
            "pre_tokenizer stages",
            format!("{} (expected Digits then ByteLevel)", stages.len()),
        ));
    }
    Ok(Splitter::SmolLm2)
}

/// `Split` on Qwen2.5's pattern (compared as text), isolated and not inverted, then `ByteLevel`
/// with no prefix space and without its own regex.
fn check_qwen_stages(stages: &[Value]) -> Result<(), Error> {
    let split = &stages[0];
    let pattern = split.get("pattern").unwrap_or(&Value::Null);
    match pattern.get("Regex").and_then(Value::as_str) {
        Some(QWEN_PATTERN) => {}
        _ => return Err(unsupported("pre_tokenizer pattern", pattern.to_string())),
    }
    if split.get("behavior").and_then(Value::as_str) != Some("Isolated") {
        return Err(unsupported("Split behavior", split.get("behavior").map_or("absent".into(), Value::to_string)));
    }
    if split.get("invert").and_then(Value::as_bool) != Some(false) {
        return Err(unsupported("Split invert", split.get("invert").map_or("absent".into(), Value::to_string)));
    }
    let byte_level = stages.get(1).unwrap_or(&Value::Null);
    let kind = type_of(byte_level).unwrap_or_else(|| "absent".into());
    if kind != "ByteLevel" || stages.len() != 2 {
        return Err(unsupported("pre_tokenizer stage", format!("{kind} (expected one Split then ByteLevel)")));
    }
    for (option, supported) in [("add_prefix_space", false), ("use_regex", false)] {
        if byte_level.get(option).and_then(Value::as_bool) != Some(supported) {
            return Err(unsupported(
                &format!("ByteLevel {option}"),
                byte_level.get(option).map_or("absent".into(), Value::to_string),
            ));
        }
    }
    Ok(())
}

/// Added tokens are matched literally before splitting, so options that
/// change matching (surrounding whitespace, whole word, normalization) are not supported.
fn check_added_tokens(added: &Value) -> Result<(), Error> {
    for token in added.as_array().map(Vec::as_slice).unwrap_or_default() {
        let content = token.get("content").and_then(Value::as_str).unwrap_or("?");
        for option in ["single_word", "lstrip", "rstrip", "normalized"] {
            if token.get(option).and_then(Value::as_bool) != Some(false) {
                return Err(unsupported(&format!("added token {content} {option}"), "true".into()));
            }
        }
    }
    Ok(())
}

fn type_of(component: &Value) -> Option<String> {
    component.get("type").and_then(Value::as_str).map(str::to_owned)
}

/// `None` for an absent component; otherwise its type, or a rendering of the value.
fn component_label(component: &Value) -> Option<String> {
    if component.is_null() {
        None
    } else {
        Some(type_of(component).unwrap_or_else(|| component.to_string()))
    }
}

fn unsupported(component: &str, value: String) -> Error {
    Error::Unsupported {
        component: format!("tokenizer {component}"),
        value,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const REAL: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/smollm2-135m/tokenizer.json");

    fn real() -> Value {
        let text = std::fs::read_to_string(REAL).unwrap_or_else(|e| {
            panic!("{REAL}: {e}; run `cd oracle && uv run python download.py`")
        });
        serde_json::from_str(&text).unwrap()
    }

    // Spec §6, §19: the facts recorded for task 3.6, pinned so a model
    // revision cannot silently invalidate them.
    #[test]
    fn smollm2_uses_exactly_the_recorded_components() {
        let t = real();
        assert!(t["normalizer"].is_null());
        assert!(t["post_processor"].is_null());
        assert!(t["truncation"].is_null() && t["padding"].is_null());
        assert_eq!(t["model"]["type"], "BPE");
        assert_eq!(t["model"]["vocab"].as_object().unwrap().len(), 49152);
        assert_eq!(t["model"]["merges"].as_array().unwrap().len(), 48900);
        assert!(t["model"]["merges"][0].is_string(), "merges are \"a b\" strings");
        assert_eq!(
            t["pre_tokenizer"],
            json!({"type": "Sequence", "pretokenizers": [
                {"type": "Digits", "individual_digits": true},
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
            ]})
        );
        assert_eq!(t["decoder"]["type"], "ByteLevel");

        // 17 added tokens at IDs 0 to 16, all special, and also present in the vocabulary.
        let added = t["added_tokens"].as_array().unwrap();
        assert_eq!(added.len(), 17);
        for (i, token) in added.iter().enumerate() {
            assert_eq!(token["id"], i);
            assert_eq!(token["special"], true);
            assert_eq!(t["model"]["vocab"][token["content"].as_str().unwrap()], i);
        }
        assert_eq!(added[0]["content"], "<|endoftext|>");
    }

    // FR-12, Spec §6: SmolLM2's own tokenizer.json passes the supported-set check.
    #[test]
    fn the_real_file_is_supported() {
        check(&real()).unwrap();
    }

    fn rejected(path: &[&str], value: Value) -> String {
        let mut t = real();
        let mut at = &mut t;
        for key in &path[..path.len() - 1] {
            at = match key.parse::<usize>() {
                Ok(i) => &mut at[i],
                Err(_) => &mut at[*key],
            };
        }
        at[path[path.len() - 1]] = value;
        check(&t).err().expect("expected rejection").to_string()
    }

    // FR-12, Spec §6: any other component type is rejected naming it.
    #[test]
    fn other_components_are_rejected_by_name() {
        let cases = [
            (vec!["normalizer"], json!({"type": "NFC"}), "normalizer", "NFC"),
            (vec!["post_processor"], json!({"type": "TemplateProcessing"}), "post_processor", "TemplateProcessing"),
            (vec!["decoder"], json!({"type": "Metaspace"}), "decoder", "Metaspace"),
            (vec!["decoder"], Value::Null, "decoder", "absent"),
            (vec!["pre_tokenizer"], json!({"type": "Whitespace"}), "pre_tokenizer", "Whitespace"),
            (vec!["model", "type"], json!("Unigram"), "model", "Unigram"),
            (vec!["truncation"], json!({"max_length": 8}), "truncation", "max_length"),
        ];
        for (path, value, component, shown) in cases {
            let msg = rejected(&path, value);
            assert!(msg.contains(component) && msg.contains(shown), "{path:?}: {msg}");
        }
    }

    // FR-12, Spec §6: options outside what is implemented are rejected naming option and value.
    #[test]
    fn unsupported_options_are_rejected_by_name() {
        let cases = [
            (vec!["pre_tokenizer", "pretokenizers", "1", "add_prefix_space"], json!(true), "ByteLevel add_prefix_space", "true"),
            (vec!["pre_tokenizer", "pretokenizers", "1", "use_regex"], json!(false), "ByteLevel use_regex", "false"),
            (vec!["pre_tokenizer", "pretokenizers", "0", "individual_digits"], json!(false), "Digits individual_digits", "false"),
            (vec!["pre_tokenizer", "pretokenizers", "0", "type"], json!("Punctuation"), "pre_tokenizer stage", "Punctuation"),
            (vec!["pre_tokenizer", "pretokenizers"], json!([]), "pre_tokenizer stages", "0"),
            (vec!["model", "byte_fallback"], json!(true), "model byte_fallback", "true"),
            (vec!["model", "unk_token"], json!("<unk>"), "model unk_token", "<unk>"),
            (vec!["model", "dropout"], json!(0.1), "model dropout", "0.1"),
            (vec!["added_tokens", "3", "lstrip"], json!(true), "added token <repo_name> lstrip", "true"),
        ];
        for (path, value, component, shown) in cases {
            let msg = rejected(&path, value);
            assert!(msg.contains(component) && msg.contains(shown), "{path:?}: {msg}");
        }
    }

    const REAL_QWEN: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/qwen2.5-0.5b-instruct/tokenizer.json");

    fn qwen() -> Value {
        let text = std::fs::read_to_string(REAL_QWEN).unwrap_or_else(|e| {
            panic!("{REAL_QWEN}: {e}; run `cd oracle && uv run python download.py qwen2.5-0.5b-instruct`")
        });
        serde_json::from_str(&text).unwrap()
    }

    // FR-13, FR-62, Spec §6: the facts read from Qwen2.5's file on 2026-12-02, pinned so a model
    // revision cannot silently invalidate them.
    #[test]
    fn qwen_uses_exactly_the_recorded_components() {
        let t = qwen();
        assert_eq!(t["normalizer"], json!({"type": "NFC"}));
        assert!(t["truncation"].is_null() && t["padding"].is_null());
        assert_eq!(t["model"]["type"], "BPE");
        assert_eq!(t["model"]["vocab"].as_object().unwrap().len(), 151_643);
        assert_eq!(t["model"]["merges"].as_array().unwrap().len(), 151_387);
        assert!(t["model"]["dropout"].is_null() && t["model"]["unk_token"].is_null());
        assert_eq!(t["model"]["byte_fallback"], false);
        assert_eq!(t["model"]["fuse_unk"], false);
        assert_eq!(
            t["pre_tokenizer"],
            json!({"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": super::super::pretokenize::QWEN_PATTERN}, "behavior": "Isolated", "invert": false},
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
            ]})
        );
        for part in ["post_processor", "decoder"] {
            assert_eq!(t[part], json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}), "{part}");
        }
        // 22 added tokens at IDs 151,643 to 151,664, not in the vocabulary; the first 14 are special and the other eight are not.
        let added = t["added_tokens"].as_array().unwrap();
        assert_eq!(added.len(), 22);
        for (i, token) in added.iter().enumerate() {
            assert_eq!(token["id"], 151_643 + i);
            assert_eq!(token["special"], i < 14, "{token}");
            assert_eq!(token["normalized"], false);
            assert!(t["model"]["vocab"].get(token["content"].as_str().unwrap()).is_none());
        }
        assert_eq!(added[0]["content"], "<|endoftext|>");
        assert_eq!(added[1]["content"], "<|im_start|>");
        assert_eq!(added[2]["content"], "<|im_end|>");
        assert_eq!(added[5]["content"], "<|box_start|>");
        assert_eq!(added[14]["content"], "<tool_call>");
        assert_eq!(added[21]["content"], "<|file_sep|>");
    }

    // FR-12, FR-62: each real file selects its splitter and normalizer, and nothing else is accepted.
    #[test]
    fn each_real_file_selects_its_components() {
        let smol = check(&real()).unwrap();
        assert_eq!((smol.normalizer, smol.splitter), (Normalizer::None, Splitter::SmolLm2));
        let q = check(&qwen()).unwrap();
        assert_eq!((q.normalizer, q.splitter), (Normalizer::Nfc, Splitter::Qwen2));
    }

    fn qwen_rejected(path: &[&str], value: Value) -> String {
        let mut t = qwen();
        let mut at = &mut t;
        for key in &path[..path.len() - 1] {
            at = match key.parse::<usize>() {
                Ok(i) => &mut at[i],
                Err(_) => &mut at[*key],
            };
        }
        at[path[path.len() - 1]] = value;
        check(&t).err().expect("expected rejection").to_string()
    }

    // FR-12, FR-62, Spec §6: a pattern that merely resembles Qwen's is rejected naming it, because it
    // would be run as the wrong one; so are other normalizers, behaviors and post-processors.
    #[test]
    fn qwen_variations_are_rejected_by_name() {
        let pattern = json!({"Regex": super::super::pretokenize::QWEN_PATTERN.replace("\\p{N}|", "\\p{N}+|")});
        let cases: Vec<(Vec<&str>, Value, &str, &str)> = vec![
            (vec!["pre_tokenizer", "pretokenizers", "0", "pattern"], pattern, "pre_tokenizer pattern", "p{N}+"),
            (vec!["pre_tokenizer", "pretokenizers", "0", "pattern"], json!({"String": " "}), "pre_tokenizer pattern", "String"),
            (vec!["pre_tokenizer", "pretokenizers", "0", "behavior"], json!("Removed"), "Split behavior", "Removed"),
            (vec!["pre_tokenizer", "pretokenizers", "0", "invert"], json!(true), "Split invert", "true"),
            (vec!["pre_tokenizer", "pretokenizers", "1", "use_regex"], json!(true), "ByteLevel use_regex", "true"),
            (vec!["pre_tokenizer", "pretokenizers", "1", "add_prefix_space"], json!(true), "ByteLevel add_prefix_space", "true"),
            (vec!["pre_tokenizer", "pretokenizers"], json!([{"type": "ByteLevel", "add_prefix_space": false, "use_regex": false}]), "pre_tokenizer stage", "ByteLevel"),
            (vec!["normalizer"], json!({"type": "NFD"}), "normalizer", "NFD"),
            (vec!["normalizer"], json!({"type": "NFKC"}), "normalizer", "NFKC"),
            (vec!["normalizer"], Value::Null, "normalizer", "absent"),
            (vec!["post_processor"], json!({"type": "TemplateProcessing"}), "post_processor", "TemplateProcessing"),
            (vec!["post_processor"], json!({"type": "ByteLevel", "add_prefix_space": true}), "post_processor", "add_prefix_space"),
            (vec!["post_processor"], Value::Null, "post_processor", "absent"),
            (vec!["decoder"], json!({"type": "Metaspace"}), "decoder", "Metaspace"),
            (vec!["model", "byte_fallback"], json!(true), "model byte_fallback", "true"),
            (vec!["model", "continuing_subword_prefix"], json!("##"), "model continuing_subword_prefix", "##"),
            (vec!["added_tokens", "20", "lstrip"], json!(true), "added token <|repo_name|> lstrip", "true"),
        ];
        for (path, value, component, shown) in cases {
            let msg = qwen_rejected(&path, value);
            assert!(msg.contains(component) && msg.contains(shown), "{path:?}: {msg}");
        }
    }

    // FR-62: the two families' components are not interchangeable: SmolLM2's digits-then-regex
    // pre-tokenizer does not go with NFC, and Qwen's splitter does not go without it.
    #[test]
    fn the_normalizer_goes_with_its_splitter() {
        let msg = rejected(&["normalizer"], json!({"type": "NFC"}));
        assert!(msg.contains("normalizer") && msg.contains("NFC"), "{msg}");
        let mut t = qwen();
        t["pre_tokenizer"] = real()["pre_tokenizer"].clone();
        let msg = check(&t).err().expect("rejected").to_string();
        assert!(msg.contains("normalizer") && msg.contains("NFC"), "{msg}");
    }
}
