use std::path::Path;

use serde_json::Value;

use crate::Error;

/// The model family (FR-60, Spec §3): a closed set, matched where the code differs and never a
/// trait. It selects whether the query, key and value projections carry a bias, which tokenizer
/// components the file may declare, the chat template's default system message and the chat
/// sampling defaults, and nothing else.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    /// SmolLM2 (`model_type` `llama`).
    Llama,
    /// Qwen2.5 (`model_type` `qwen2`).
    Qwen2,
}

impl Family {
    /// The `model_type` the configuration names it by.
    pub fn model_type(self) -> &'static str {
        match self {
            Family::Llama => "llama",
            Family::Qwen2 => "qwen2",
        }
    }

    /// The `architectures` entry that goes with it.
    fn architecture(self) -> &'static str {
        match self {
            Family::Llama => "LlamaForCausalLM",
            Family::Qwen2 => "Qwen2ForCausalLM",
        }
    }

    /// Whether the query, key and value projections carry a bias (FR-61).
    /// The text the chat template writes as the system message when a conversation has none,
    /// transcribed from the published template (FR-63, Spec §8); S-11 judges it against the reference.
    pub(crate) fn default_system_text(self) -> &'static str {
        match self {
            Family::Llama => "You are a helpful AI assistant named SmolLM, trained by Hugging Face",
            Family::Qwen2 => "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
        }
    }

    /// The sampling a chat uses when the user sets nothing (FR-37, FR-64): constants transcribed from
    /// what each model publishes, at the pinned revision (Spec §8). SmolLM2: temperature 0.2 and top-p
    /// 0.9 from the model card; Qwen2.5: temperature 0.7, top-p 0.8, top-k 20 and repetition penalty 1.1
    /// from `generation_config.json`. The other controls are neutral, and there is no seed.
    pub fn chat_sampling(self) -> crate::Sampling {
        match self {
            Family::Llama => crate::Sampling { temperature: 0.2, top_k: 0, top_p: 0.9, repetition_penalty: 1.0, seed: None },
            Family::Qwen2 => crate::Sampling { temperature: 0.7, top_k: 20, top_p: 0.8, repetition_penalty: 1.1, seed: None },
        }
    }

    pub fn has_qkv_bias(self) -> bool {
        self == Family::Qwen2
    }
}

/// The model's shape, read from `config.json` (Spec §3). Sizes and constants
/// come from the file; the supported set is checked at load (FR-12).
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    /// Which family's differences apply (FR-60).
    pub family: Family,
    pub hidden_size: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub context_length: usize,
    pub rope_theta: f64,
    pub rms_norm_eps: f64,
    /// The token that ends generation (Spec §8).
    pub eos_token_id: u32,
}

impl Config {
    /// Reads `config.json` from a model directory.
    pub fn load(model_dir: &Path) -> Result<Config, Error> {
        let path = model_dir.join("config.json");
        let text = std::fs::read_to_string(&path).map_err(|source| Error::Io {
            path: path.clone(),
            source,
        })?;
        Config::parse(&text, &path)
    }

    pub(crate) fn parse(text: &str, path: &Path) -> Result<Config, Error> {
        let malformed = |reason: String| Error::Malformed {
            path: path.to_owned(),
            reason,
        };
        let json: Value = serde_json::from_str(text).map_err(|e| malformed(e.to_string()))?;
        let obj = json
            .as_object()
            .ok_or_else(|| malformed("expected a JSON object".into()))?;

        let family = check_supported(obj)?;

        let size = |field: &str| -> Result<usize, Error> {
            let n = obj
                .get(field)
                .and_then(Value::as_u64)
                .ok_or_else(|| malformed(format!("field `{field}` missing or not a whole number")))?;
            if n == 0 {
                return Err(malformed(format!("field `{field}` is zero")));
            }
            Ok(n as usize)
        };
        let float = |field: &str| -> Result<f64, Error> {
            obj.get(field)
                .and_then(Value::as_f64)
                .filter(|x| x.is_finite() && *x > 0.0)
                .ok_or_else(|| malformed(format!("field `{field}` missing or not a positive number")))
        };

        let hidden_size = size("hidden_size")?;
        let heads = size("num_attention_heads")?;
        let kv_heads = size("num_key_value_heads")?;
        if heads % kv_heads != 0 {
            return Err(malformed(format!(
                "num_attention_heads ({heads}) is not a multiple of num_key_value_heads ({kv_heads})"
            )));
        }
        let head_dim = match obj.get("head_dim").filter(|v| !v.is_null()) {
            Some(_) => size("head_dim")?,
            None if hidden_size % heads == 0 => hidden_size / heads,
            None => {
                return Err(malformed(format!(
                    "hidden_size ({hidden_size}) is not divisible by num_attention_heads ({heads}) and no head_dim is given"
                )));
            }
        };

        let vocab_size = size("vocab_size")?;
        let eos_token_id = eos_token_id(obj)?;
        if eos_token_id as usize >= vocab_size {
            return Err(malformed(format!(
                "eos_token_id ({eos_token_id}) is outside the vocabulary of {vocab_size} tokens"
            )));
        }

        Ok(Config {
            family,
            hidden_size,
            layers: size("num_hidden_layers")?,
            heads,
            kv_heads,
            head_dim,
            intermediate_size: size("intermediate_size")?,
            vocab_size,
            context_length: size("max_position_embeddings")?,
            rope_theta: float("rope_theta")?,
            rms_norm_eps: float("rms_norm_eps")?,
            eos_token_id,
        })
    }
}

/// The end-of-sequence token: one whole number. Some models list several, or
/// none; generation here stops on exactly one, so any other form is outside
/// the supported set (Spec §3).
fn eos_token_id(obj: &serde_json::Map<String, Value>) -> Result<u32, Error> {
    let found = obj.get("eos_token_id");
    found
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
        .ok_or_else(|| Error::Unsupported {
            component: "eos_token_id".into(),
            value: found.map_or("absent".into(), Value::to_string),
        })
}

/// Rejects anything outside the Spec §3 supported set, naming field and value, and says which
/// family the file is.
fn check_supported(obj: &serde_json::Map<String, Value>) -> Result<Family, Error> {
    let unsupported = |field: &str, found: Option<&Value>| Error::Unsupported {
        component: field.into(),
        value: found.map_or("absent".into(), Value::to_string),
    };
    let family = match obj.get("model_type").and_then(Value::as_str) {
        Some("llama") => Family::Llama,
        Some("qwen2") => Family::Qwen2,
        _ => return Err(unsupported("model_type", obj.get("model_type"))),
    };
    // The family is the one the architecture names; a file that disagrees is not run as either.
    if let Some(found) = obj.get("architectures") {
        if found != &serde_json::json!([family.architecture()]) {
            return Err(unsupported("architectures", Some(found)));
        }
    }
    // (field, the one supported value, whether the field may be absent). The switch for the
    // window is only a field of `qwen2` files, which must say it is off: the window is not read.
    let table = [
        ("hidden_act", Value::from("silu"), false),
        ("attention_bias", Value::Bool(false), family == Family::Qwen2),
        ("mlp_bias", Value::Bool(false), true),
        ("rope_scaling", Value::Null, true),
        ("rope_interleaved", Value::Bool(false), true),
        ("tie_word_embeddings", Value::Bool(true), false),
        ("pretraining_tp", Value::from(1), true),
        ("use_sliding_window", Value::Bool(false), family == Family::Llama),
    ];
    for (field, supported, optional) in table {
        match obj.get(field) {
            Some(found) if *found == supported => {}
            None if optional => {}
            found => return Err(unsupported(field, found)),
        }
    }
    Ok(family)
}

#[cfg(test)]
mod tests {
    use super::*;

    const REAL: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/smollm2-135m/config.json");

    fn real_json() -> Value {
        let text = std::fs::read_to_string(REAL).unwrap_or_else(|e| {
            panic!("{REAL}: {e}; run `cd oracle && uv run python download.py`")
        });
        serde_json::from_str(&text).unwrap()
    }

    fn parse(v: &Value) -> Result<Config, Error> {
        Config::parse(&v.to_string(), Path::new("config.json"))
    }

    fn altered(field: &str, value: Option<Value>) -> Value {
        let mut v = real_json();
        let obj = v.as_object_mut().unwrap();
        match value {
            Some(x) => obj.insert(field.into(), x),
            None => obj.remove(field),
        };
        v
    }

    fn message(r: Result<Config, Error>) -> String {
        r.expect_err("expected rejection").to_string()
    }

    // FR-12, Spec §3: sizes and constants come from the file.
    #[test]
    fn real_config_parses() {
        let c = parse(&real_json()).unwrap();
        assert_eq!(c.hidden_size, 576);
        assert_eq!(c.layers, 30);
        assert_eq!((c.heads, c.kv_heads, c.head_dim), (9, 3, 64));
        assert_eq!(c.intermediate_size, 1536);
        assert_eq!(c.vocab_size, 49152);
        assert_eq!(c.context_length, 8192);
        assert_eq!(c.rope_theta, 100000.0);
        assert_eq!(c.rms_norm_eps, 1e-5);
        assert_eq!(c.eos_token_id, 0);
    }

    // FR-11, FR-12: the configuration is read from the published file in the model directory.
    #[test]
    fn load_reads_a_model_directory() {
        let dir = Path::new(REAL).parent().unwrap();
        assert_eq!(Config::load(dir).unwrap(), parse(&real_json()).unwrap());
        let err = Config::load(Path::new("/nonexistent-model-dir")).unwrap_err();
        assert!(matches!(err, Error::Io { .. }) && err.to_string().contains("config.json"));
    }

    // FR-12, Spec §3: each supported-set row rejects naming field and value.
    #[test]
    fn unsupported_values_name_field_and_value() {
        let cases = [
            ("model_type", Value::from("gpt2"), "gpt2"),
            ("hidden_act", Value::from("gelu"), "gelu"),
            ("attention_bias", Value::from(true), "true"),
            ("mlp_bias", Value::from(true), "true"),
            ("rope_scaling", serde_json::json!({"type": "linear", "factor": 2.0}), "linear"),
            ("rope_interleaved", Value::from(true), "true"),
            ("tie_word_embeddings", Value::from(false), "false"),
            ("pretraining_tp", Value::from(2), "2"),
        ];
        for (field, value, shown) in cases {
            let msg = message(parse(&altered(field, Some(value))));
            assert!(msg.contains(field) && msg.contains(shown), "{field}: {msg}");
        }
    }

    // FR-12, Spec §3: absent-field cases follow the table.
    #[test]
    fn absent_fields_follow_the_table() {
        for field in ["mlp_bias", "rope_interleaved", "pretraining_tp", "rope_scaling"] {
            parse(&altered(field, None)).unwrap_or_else(|e| panic!("{field} absent: {e}"));
        }
        for field in ["model_type", "hidden_act", "attention_bias", "tie_word_embeddings"] {
            let msg = message(parse(&altered(field, None)));
            assert!(msg.contains(field) && msg.contains("absent"), "{field}: {msg}");
        }
    }

    // FR-12: head dimension from the file when present, else derived; bad sizes name the field.
    #[test]
    fn head_dim_and_size_checks() {
        assert_eq!(parse(&altered("head_dim", Some(Value::from(32)))).unwrap().head_dim, 32);
        assert_eq!(parse(&altered("head_dim", Some(Value::Null))).unwrap().head_dim, 64);

        let msg = message(parse(&altered("hidden_size", Some(Value::from(577)))));
        assert!(msg.contains("hidden_size") && msg.contains("num_attention_heads"), "{msg}");

        let msg = message(parse(&altered("num_key_value_heads", Some(Value::from(2)))));
        assert!(msg.contains("num_key_value_heads"), "{msg}");

        let msg = message(parse(&altered("num_hidden_layers", Some(Value::from(0)))));
        assert!(msg.contains("num_hidden_layers"), "{msg}");

        let msg = message(parse(&altered("vocab_size", None)));
        assert!(msg.contains("vocab_size"), "{msg}");

        let msg = message(parse(&altered("rms_norm_eps", Some(Value::from("x")))));
        assert!(msg.contains("rms_norm_eps"), "{msg}");
    }

    // FR-12, Spec §3, Spec §8: the end-of-sequence token is one whole number inside the vocabulary.
    #[test]
    fn eos_token_id_is_one_token_in_the_vocabulary() {
        assert_eq!(parse(&altered("eos_token_id", Some(Value::from(2)))).unwrap().eos_token_id, 2);
        for (value, shown) in [
            (Some(serde_json::json!([0, 2])), "[0,2]"),
            (None, "absent"),
            (Some(Value::Null), "null"),
            (Some(Value::from(-1)), "-1"),
            (Some(Value::from(1.5)), "1.5"),
            (Some(Value::from("0")), "\"0\""),
            (Some(Value::from(1u64 << 32)), "4294967296"),
        ] {
            let err = parse(&altered("eos_token_id", value)).unwrap_err();
            let msg = err.to_string();
            assert!(matches!(err, Error::Unsupported { .. }), "{msg}");
            assert!(msg.contains("eos_token_id") && msg.contains(shown), "{msg}");
        }
        let msg = message(parse(&altered("eos_token_id", Some(Value::from(49152)))));
        assert!(msg.contains("eos_token_id") && msg.contains("49152"), "{msg}");
    }

    // FR-12, Spec §14: a broken configuration file is an error, never a panic.
    #[test]
    fn non_json_is_malformed_not_a_panic() {
        for text in ["", "[]", "{", "null"] {
            let err = Config::parse(text, Path::new("config.json")).unwrap_err();
            assert!(matches!(err, Error::Malformed { .. }), "{text}: {err}");
        }
    }

    const REAL_QWEN: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/qwen2.5-0.5b-instruct/config.json");

    fn qwen_json() -> Value {
        let text = std::fs::read_to_string(REAL_QWEN).unwrap_or_else(|e| {
            panic!("{REAL_QWEN}: {e}; run `cd oracle && uv run python download.py qwen2.5-0.5b-instruct`")
        });
        serde_json::from_str(&text).unwrap()
    }

    fn qwen_altered(field: &str, value: Option<Value>) -> Value {
        let mut v = qwen_json();
        let obj = v.as_object_mut().unwrap();
        match value {
            Some(x) => obj.insert(field.into(), x),
            None => obj.remove(field),
        };
        v
    }

    // FR-60, Spec §3: Qwen2.5-0.5B-Instruct's real configuration parses to the recorded values.
    #[test]
    fn qwen_real_config_parses() {
        let c = parse(&qwen_json()).unwrap();
        assert_eq!(c.family, Family::Qwen2);
        assert_eq!(c.hidden_size, 896);
        assert_eq!(c.layers, 24);
        assert_eq!((c.heads, c.kv_heads, c.head_dim), (14, 2, 64));
        assert_eq!(c.intermediate_size, 4864);
        assert_eq!(c.vocab_size, 151_936);
        assert_eq!(c.context_length, 32_768);
        assert_eq!(c.rope_theta, 1_000_000.0);
        assert_eq!(c.rms_norm_eps, 1e-6);
        assert_eq!(c.eos_token_id, 151_645);
    }

    // FR-60, FR-66: SmolLM2's configuration is the Llama family, parsed exactly as before.
    #[test]
    fn smollm2_is_the_llama_family() {
        assert_eq!(parse(&real_json()).unwrap().family, Family::Llama);
    }

    // FR-60, FR-12, Spec §3: what the Qwen family does not support is rejected naming field and value.
    #[test]
    fn qwen_unsupported_values_name_field_and_value() {
        let cases = [
            ("use_sliding_window", Value::from(true), "true"),
            ("tie_word_embeddings", Value::from(false), "false"),
            ("hidden_act", Value::from("gelu"), "gelu"),
            ("rope_scaling", serde_json::json!({"type": "yarn", "factor": 4.0}), "yarn"),
            ("attention_bias", Value::from(true), "true"),
            ("mlp_bias", Value::from(true), "true"),
            ("eos_token_id", serde_json::json!([151645, 151643]), "[151645,151643]"),
            ("model_type", Value::from("qwen3"), "qwen3"),
        ];
        for (field, value, shown) in cases {
            let msg = message(parse(&qwen_altered(field, Some(value))));
            assert!(msg.contains(field) && msg.contains(shown), "{field}: {msg}");
        }
    }

    // FR-60, Spec §3: the window is not read when it is off, and a missing switch is not assumed off.
    #[test]
    fn qwen_sliding_window_fields_are_ignored_only_when_the_switch_is_off() {
        parse(&qwen_altered("sliding_window", Some(Value::from(7)))).unwrap();
        parse(&qwen_altered("max_window_layers", None)).unwrap();
        let msg = message(parse(&qwen_altered("use_sliding_window", None)));
        assert!(msg.contains("use_sliding_window") && msg.contains("absent"), "{msg}");
    }

    // FR-60, Spec §3: the family comes from `model_type` and must agree with `architectures`.
    #[test]
    fn the_family_must_agree_with_architectures() {
        for (json, shown) in [
            (qwen_altered("architectures", Some(serde_json::json!(["LlamaForCausalLM"]))), "LlamaForCausalLM"),
            (altered("architectures", Some(serde_json::json!(["Qwen2ForCausalLM"]))), "Qwen2ForCausalLM"),
            (altered("model_type", Some(Value::from("qwen2"))), "LlamaForCausalLM"),
        ] {
            let msg = message(parse(&json));
            assert!(msg.contains("architectures") && msg.contains(shown), "{msg}");
        }
        parse(&qwen_altered("architectures", None)).unwrap();
    }

    // FR-60: a llama configuration may not carry the Qwen family's switch as true either.
    #[test]
    fn a_llama_configuration_with_a_sliding_window_is_rejected_too() {
        let msg = message(parse(&altered("use_sliding_window", Some(Value::from(true)))));
        assert!(msg.contains("use_sliding_window") && msg.contains("true"), "{msg}");
    }

    // FR-37, FR-64: each family's chat defaults are the published constants, and no seed.
    #[test]
    fn chat_sampling_is_the_published_constants_of_each_family() {
        let llama = Family::Llama.chat_sampling();
        assert_eq!((llama.temperature, llama.top_k, llama.top_p, llama.repetition_penalty, llama.seed), (0.2, 0, 0.9, 1.0, None));
        let qwen = Family::Qwen2.chat_sampling();
        assert_eq!((qwen.temperature, qwen.top_k, qwen.top_p, qwen.repetition_penalty, qwen.seed), (0.7, 20, 0.8, 1.1, None));
        for family in [Family::Llama, Family::Qwen2] {
            assert!(family.chat_sampling().validate().is_ok());
        }
    }
}
