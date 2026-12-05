//! The typed text configuration of Gemma 4 26B A4B, read from `config.json` (FR-89, FR-11), and the check of
//! everything the file declares (FR-12): each field is implemented, shown to be switched off, known to be
//! inert for text, or the file is rejected naming the field and its value.

use std::collections::HashMap;

use serde_json::Value as Json;

use crate::gguf::{Array, Value};

/// Why a model is not accepted. Messages name the field, key or tensor and what was found (FR-12).
#[derive(Debug, thiserror::Error, PartialEq)]
pub enum ModelError {
    #[error("config.json is not valid: {0}")]
    Json(String),
    #[error("config.json: `{field}` is missing")]
    Missing { field: String },
    #[error("unsupported model: `{field}` is {value}, which this engine does not implement ({reason})")]
    Unsupported { field: String, value: String, reason: &'static str },
    #[error("unsupported model: config.json declares `{field}` = {value}, a field this engine neither implements nor can show to be off")]
    UnknownField { field: String, value: String },
    #[error("the GGUF disagrees with config.json: `{key}` is {gguf} in the GGUF and {config} in config.json")]
    Mismatch { key: String, gguf: String, config: String },
    #[error("tensor `{name}` is missing from the GGUF")]
    MissingTensor { name: String },
    #[error("unexpected tensor `{name}` in the GGUF ({reason})")]
    UnexpectedTensor { name: String, reason: &'static str },
    #[error("tensor `{name}` has shape {found:?} and the configuration implies {expected:?}")]
    TensorShape { name: String, found: Vec<u64>, expected: Vec<u64> },
    #[error("tensor `{name}` is stored as {found} and this engine accepts {expected} for it")]
    TensorType { name: String, found: &'static str, expected: &'static str },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    Sliding,
    Global,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TextConfig {
    pub hidden: u64,
    pub dense_intermediate: u64,
    pub expert_intermediate: u64,
    pub experts: u64,
    pub experts_used: u64,
    pub vocab: u64,
    pub heads: u64,
    pub sliding_kv_heads: u64,
    pub global_kv_heads: u64,
    pub sliding_head_dim: u64,
    pub global_head_dim: u64,
    pub sliding_window: u64,
    pub context_length: u64,
    pub rms_eps: f64,
    pub final_logit_softcap: f64,
    pub sliding_rope_theta: f64,
    pub global_rope_theta: f64,
    pub global_rotary_fraction: f64,
    pub layer_kinds: Vec<LayerKind>,
}

/// Text-model fields the engine reads.
const READ: &[&str] = &[
    "hidden_size", "intermediate_size", "moe_intermediate_size", "num_hidden_layers", "num_attention_heads",
    "num_key_value_heads", "num_global_key_value_heads", "head_dim", "global_head_dim", "layer_types", "sliding_window",
    "num_experts", "top_k_experts", "vocab_size", "rms_norm_eps", "final_logit_softcapping", "rope_parameters",
    "max_position_embeddings",
];
/// Text-model fields with no effect on a text-only run of this model: token IDs that the tokenizer files
/// and `generation_config.json` give authoritatively, a training constant, a storage dtype and a cache flag.
const INERT: &[&str] = &[
    "bos_token_id", "eos_token_id", "pad_token_id", "dtype", "initializer_range", "use_cache", "vocab_size_per_layer_input",
];
/// Top-level fields that are inert for the text model.
const TOP_INERT: &[&str] = &[
    "audio_token_id", "boa_token_id", "boi_token_id", "dtype", "eoa_token_id", "eoa_token_index", "eoi_token_id",
    "eos_token_id", "image_token_id", "initializer_range", "transformers_version", "video_token_id", "vision_config",
    "vision_soft_tokens_per_image",
];

fn shown(v: &Json) -> String {
    match v {
        Json::String(s) => s.clone(),
        other => other.to_string(),
    }
}

fn unsupported(field: &str, v: &Json, reason: &'static str) -> ModelError {
    ModelError::Unsupported { field: field.to_owned(), value: shown(v), reason }
}

fn get<'a>(o: &'a serde_json::Map<String, Json>, field: &str) -> Result<&'a Json, ModelError> {
    o.get(field).ok_or_else(|| ModelError::Missing { field: field.to_owned() })
}

fn uint(o: &serde_json::Map<String, Json>, field: &str) -> Result<u64, ModelError> {
    let v = get(o, field)?;
    v.as_u64().ok_or_else(|| unsupported(field, v, "expected a whole number"))
}

fn float(o: &serde_json::Map<String, Json>, field: &str) -> Result<f64, ModelError> {
    let v = get(o, field)?;
    v.as_f64().ok_or_else(|| unsupported(field, v, "expected a number"))
}

impl TextConfig {
    pub fn layers(&self) -> usize {
        self.layer_kinds.len()
    }

    /// Parse and check `config.json` (FR-12).
    pub fn from_json(text: &str) -> Result<Self, ModelError> {
        let root: Json = serde_json::from_str(text).map_err(|e| ModelError::Json(e.to_string()))?;
        let top = root.as_object().ok_or_else(|| ModelError::Json("expected an object".into()))?;

        // top level: what it declares must be known
        for (k, v) in top {
            let known = matches!(k.as_str(), "architectures" | "audio_config" | "model_type" | "text_config" | "tie_word_embeddings")
                || TOP_INERT.contains(&k.as_str());
            if !known {
                return Err(ModelError::UnknownField { field: k.clone(), value: shown(v) });
            }
        }
        match top.get("model_type") {
            Some(Json::String(s)) if s == "gemma4" => {}
            Some(v) => return Err(unsupported("model_type", v, "only gemma4 is implemented")),
            None => return Err(ModelError::Missing { field: "model_type".into() }),
        }
        match top.get("architectures").and_then(Json::as_array).map(|a| a.as_slice()) {
            Some([Json::String(s)]) if s == "Gemma4ForConditionalGeneration" => {}
            Some(_) | None => {
                return Err(unsupported("architectures", top.get("architectures").unwrap_or(&Json::Null), "only Gemma4ForConditionalGeneration is implemented"))
            }
        }
        if let Some(v) = top.get("audio_config") {
            if !v.is_null() {
                return Err(unsupported("audio_config", v, "audio input is not implemented"));
            }
        }
        if let Some(v) = top.get("tie_word_embeddings") {
            if v != &Json::Bool(true) {
                return Err(unsupported("tie_word_embeddings", v, "the output projection is the embedding table"));
            }
        }

        let t = get(top, "text_config")
            .map_err(|_| ModelError::Missing { field: "text_config".into() })?
            .as_object()
            .ok_or_else(|| ModelError::Json("text_config is not an object".into()))?;

        // every field of the text model: read, off, inert, or rejected by name
        const OFF: &[&str] = &[
            "attention_bias", "attention_dropout", "enable_moe_block", "hidden_size_per_layer_input", "num_kv_shared_layers",
            "use_double_wide_mlp", "use_bidirectional_attention", "attention_k_eq_v", "tie_word_embeddings",
            "hidden_activation", "model_type",
        ];
        for (k, v) in t {
            if !(READ.contains(&k.as_str()) || INERT.contains(&k.as_str()) || OFF.contains(&k.as_str())) {
                return Err(ModelError::UnknownField { field: k.clone(), value: shown(v) });
            }
        }
        let must_be = |field: &str, want: Json, reason: &'static str| -> Result<(), ModelError> {
            match t.get(field) {
                Some(v) if v == &want => Ok(()),
                Some(v) => Err(unsupported(field, v, reason)),
                None => Err(ModelError::Missing { field: field.to_owned() }),
            }
        };
        must_be("attention_k_eq_v", Json::Bool(true), "the global layers have no value projection")?;
        must_be("tie_word_embeddings", Json::Bool(true), "the output projection is the embedding table")?;
        must_be("enable_moe_block", Json::Bool(true), "every layer has the routed experts")?;
        must_be("attention_bias", Json::Bool(false), "attention has no bias")?;
        must_be("attention_dropout", serde_json::json!(0.0), "inference has no dropout")?;
        must_be("hidden_size_per_layer_input", serde_json::json!(0), "no per-layer input embeddings")?;
        must_be("num_kv_shared_layers", serde_json::json!(0), "no layer shares another's cache")?;
        must_be("use_double_wide_mlp", Json::Bool(false), "the dense path has one width")?;
        must_be("hidden_activation", Json::String("gelu_pytorch_tanh".into()), "only the tanh GELU is implemented")?;
        must_be("model_type", Json::String("gemma4_text".into()), "only the Gemma 4 text model")?;
        // bidirectional attention among image tokens only: no effect on a text-only run (FR-90)
        must_be("use_bidirectional_attention", Json::String("vision".into()), "bidirectional attention beyond image tokens")?;

        let layers = uint(t, "num_hidden_layers")? as usize;
        let types = get(t, "layer_types")?.as_array().ok_or_else(|| unsupported("layer_types", &Json::Null, "expected a list"))?;
        if types.len() != layers {
            return Err(ModelError::Unsupported {
                field: "layer_types".into(),
                value: format!("{} entries", types.len()),
                reason: "it must have one entry per layer (num_hidden_layers)",
            });
        }
        let layer_kinds = types
            .iter()
            .map(|v| match v.as_str() {
                Some("sliding_attention") => Ok(LayerKind::Sliding),
                Some("full_attention") => Ok(LayerKind::Global),
                _ => Err(unsupported("layer_types", v, "only sliding_attention and full_attention are implemented")),
            })
            .collect::<Result<Vec<_>, _>>()?;

        let rope = get(t, "rope_parameters")?.as_object().ok_or_else(|| ModelError::Json("rope_parameters is not an object".into()))?;
        let rope_kind = |name: &str, allowed: &[&str], rope_type: &str| -> Result<serde_json::Map<String, Json>, ModelError> {
            let o = get(rope, name)?.as_object().ok_or_else(|| ModelError::Json(format!("rope_parameters.{name} is not an object")))?;
            for (k, v) in o {
                if !allowed.contains(&k.as_str()) {
                    return Err(ModelError::UnknownField { field: k.clone(), value: shown(v) });
                }
            }
            match o.get("rope_type") {
                Some(Json::String(s)) if s == rope_type => Ok(o.clone()),
                Some(v) => Err(unsupported("rope_type", v, "only the layer kind's own RoPE is implemented")),
                None => Err(ModelError::Missing { field: format!("rope_parameters.{name}.rope_type") }),
            }
        };
        let full = rope_kind("full_attention", &["partial_rotary_factor", "rope_theta", "rope_type"], "proportional")?;
        let sliding = rope_kind("sliding_attention", &["rope_theta", "rope_type"], "default")?;
        for k in rope.keys() {
            if k != "full_attention" && k != "sliding_attention" {
                return Err(ModelError::UnknownField { field: k.clone(), value: shown(&rope[k]) });
            }
        }

        let c = Self {
            hidden: uint(t, "hidden_size")?,
            dense_intermediate: uint(t, "intermediate_size")?,
            expert_intermediate: uint(t, "moe_intermediate_size")?,
            experts: uint(t, "num_experts")?,
            experts_used: uint(t, "top_k_experts")?,
            vocab: uint(t, "vocab_size")?,
            heads: uint(t, "num_attention_heads")?,
            sliding_kv_heads: uint(t, "num_key_value_heads")?,
            global_kv_heads: uint(t, "num_global_key_value_heads")?,
            sliding_head_dim: uint(t, "head_dim")?,
            global_head_dim: uint(t, "global_head_dim")?,
            sliding_window: uint(t, "sliding_window")?,
            context_length: uint(t, "max_position_embeddings")?,
            rms_eps: float(t, "rms_norm_eps")?,
            final_logit_softcap: float(t, "final_logit_softcapping")?,
            sliding_rope_theta: float(&sliding, "rope_theta")?,
            global_rope_theta: float(&full, "rope_theta")?,
            global_rotary_fraction: float(&full, "partial_rotary_factor")?,
            layer_kinds,
        };
        if c.experts_used == 0 || c.experts_used > c.experts {
            return Err(ModelError::Unsupported {
                field: "top_k_experts".into(),
                value: format!("{} with num_experts {}", c.experts_used, c.experts),
                reason: "top-k must be between 1 and the number of experts",
            });
        }
        if c.sliding_window == 0 {
            return Err(ModelError::Unsupported { field: "sliding_window".into(), value: "0".into(), reason: "the window must be positive" });
        }
        for (name, v) in [("hidden_size", c.hidden), ("num_attention_heads", c.heads), ("head_dim", c.sliding_head_dim), ("global_head_dim", c.global_head_dim)] {
            if v == 0 {
                return Err(ModelError::Unsupported { field: name.into(), value: "0".into(), reason: "must be positive" });
            }
        }
        Ok(c)
    }

    pub fn kv_heads(&self, kind: LayerKind) -> u64 {
        match kind {
            LayerKind::Sliding => self.sliding_kv_heads,
            LayerKind::Global => self.global_kv_heads,
        }
    }

    pub fn head_dim(&self, kind: LayerKind) -> u64 {
        match kind {
            LayerKind::Sliding => self.sliding_head_dim,
            LayerKind::Global => self.global_head_dim,
        }
    }
}

fn int_of(meta: &HashMap<String, Value>, key: &str) -> Result<i64, ModelError> {
    meta.get(key).and_then(Value::as_i64).ok_or_else(|| ModelError::Missing { field: key.to_owned() })
}

fn float_of(meta: &HashMap<String, Value>, key: &str) -> Result<f64, ModelError> {
    meta.get(key).and_then(Value::as_f64).ok_or_else(|| ModelError::Missing { field: key.to_owned() })
}

/// Compare the GGUF's metadata with the configuration, field by field (Spec §4). Any difference, or a key that
/// is missing, is an error that names the key and both values.
pub fn validate_metadata(c: &TextConfig, meta: &HashMap<String, Value>) -> Result<(), ModelError> {
    let mismatch = |key: &str, gguf: String, config: String| ModelError::Mismatch { key: key.to_owned(), gguf, config };
    match meta.get("general.architecture") {
        Some(Value::String(s)) if s == "gemma4" => {}
        Some(Value::String(s)) => return Err(mismatch("general.architecture", s.clone(), "gemma4".into())),
        _ => return Err(ModelError::Missing { field: "general.architecture".into() }),
    }
    let ints: [(&str, u64); 15] = [
        ("gemma4.block_count", c.layers() as u64),
        ("gemma4.context_length", c.context_length),
        ("gemma4.embedding_length", c.hidden),
        ("gemma4.feed_forward_length", c.dense_intermediate),
        ("gemma4.attention.head_count", c.heads),
        ("gemma4.expert_count", c.experts),
        ("gemma4.expert_used_count", c.experts_used),
        ("gemma4.expert_feed_forward_length", c.expert_intermediate),
        ("gemma4.attention.key_length", c.global_head_dim),
        ("gemma4.attention.value_length", c.global_head_dim),
        ("gemma4.attention.key_length_swa", c.sliding_head_dim),
        ("gemma4.attention.value_length_swa", c.sliding_head_dim),
        ("gemma4.attention.sliding_window", c.sliding_window),
        ("gemma4.attention.shared_kv_layers", 0),
        ("gemma4.embedding_length_per_layer_input", 0),
    ];
    for (key, want) in ints {
        let got = int_of(meta, key)?;
        if got != want as i64 {
            return Err(mismatch(key, got.to_string(), want.to_string()));
        }
    }
    let floats = [
        ("gemma4.rope.freq_base", c.global_rope_theta),
        ("gemma4.rope.freq_base_swa", c.sliding_rope_theta),
        ("gemma4.final_logit_softcapping", c.final_logit_softcap),
        ("gemma4.attention.layer_norm_rms_epsilon", c.rms_eps),
    ];
    for (key, want) in floats {
        let got = float_of(meta, key)?;
        if (got - want).abs() > want.abs() * 1e-6 {
            return Err(mismatch(key, got.to_string(), want.to_string()));
        }
    }
    // per-layer arrays: KV heads and the sliding pattern follow the layer kinds
    let kv = meta
        .get("gemma4.attention.head_count_kv")
        .and_then(Value::as_i64_vec)
        .ok_or_else(|| ModelError::Missing { field: "gemma4.attention.head_count_kv".into() })?;
    let want_kv: Vec<i64> = c.layer_kinds.iter().map(|&k| c.kv_heads(k) as i64).collect();
    if kv != want_kv {
        return Err(mismatch("gemma4.attention.head_count_kv", format!("{kv:?}"), format!("{want_kv:?}")));
    }
    let pattern = match meta.get("gemma4.attention.sliding_window_pattern") {
        Some(Value::Array(Array::Bools(b))) => b.clone(),
        _ => return Err(ModelError::Missing { field: "gemma4.attention.sliding_window_pattern".into() }),
    };
    let want_pattern: Vec<bool> = c.layer_kinds.iter().map(|&k| k == LayerKind::Sliding).collect();
    if pattern != want_pattern {
        return Err(mismatch("gemma4.attention.sliding_window_pattern", format!("{pattern:?}"), format!("{want_pattern:?}")));
    }
    if let Some(Value::Array(Array::Strings(tokens))) = meta.get("tokenizer.ggml.tokens") {
        if tokens.len() as u64 != c.vocab {
            return Err(mismatch("tokenizer.ggml.tokens", format!("{} entries", tokens.len()), format!("vocab_size {}", c.vocab)));
        }
    }
    Ok(())
}
