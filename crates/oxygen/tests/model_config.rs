//! The Gemma 4 configuration and its checks (FR-12, FR-89, FR-90, Spec §4): every field the file declares is
//! implemented, shown to be off, or rejected naming the field and its value; the GGUF's metadata and tensor
//! directory are compared with it. Mutated copies of the pinned files' real directory give one fault per test.

use std::collections::HashMap;
use std::path::PathBuf;

use emberly_oxygen::gguf::{Gguf, GgmlType, MappedFile, TensorInfo, Value};
use emberly_oxygen::model::{validate_metadata, validate_tensors, LayerKind, ModelError, TextConfig, PENDING_OWNER_Q6K};
use serde_json::{json, Value as Json};

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/gemma-4-26b-a4b-it")
}

fn config_json() -> Json {
    serde_json::from_str(&std::fs::read_to_string(dir().join("config.json")).expect("pinned config.json")).unwrap()
}

fn config_with(edit: impl FnOnce(&mut Json)) -> Result<TextConfig, ModelError> {
    let mut j = config_json();
    edit(&mut j);
    TextConfig::from_json(&j.to_string())
}

fn text(j: &mut Json) -> &mut Json {
    &mut j["text_config"]
}

fn real_directory() -> (HashMap<String, Value>, Vec<TensorInfo>) {
    let file = MappedFile::open(&dir().join("gemma-4-26B_q4_0-it.gguf")).expect("pinned GGUF");
    let g = Gguf::parse(file.bytes()).unwrap();
    (g.metadata().clone(), g.tensors().to_vec())
}

fn rejected(e: ModelError, field: &str, value: &str) {
    let m = e.to_string();
    assert!(m.contains(field) && m.contains(value), "the error names `{field}` and `{value}`: {m}");
}

#[test]
fn fr89_the_pinned_configuration_reads_as_the_spec_describes_it() {
    let c = TextConfig::from_json(&std::fs::read_to_string(dir().join("config.json")).unwrap()).unwrap();
    assert_eq!((c.layers(), c.hidden, c.dense_intermediate, c.expert_intermediate), (30, 2816, 2112, 704));
    assert_eq!((c.experts, c.experts_used, c.vocab), (128, 8, 262144));
    assert_eq!((c.heads, c.sliding_kv_heads, c.global_kv_heads, c.sliding_head_dim, c.global_head_dim), (16, 8, 2, 256, 512));
    assert_eq!((c.sliding_window, c.final_logit_softcap), (1024, 30.0));
    assert_eq!((c.sliding_rope_theta, c.global_rope_theta, c.global_rotary_fraction), (10_000.0, 1_000_000.0, 0.25));
    let globals: Vec<usize> = (0..30).filter(|&i| c.layer_kinds[i] == LayerKind::Global).collect();
    assert_eq!(globals, [5, 11, 17, 23, 29]);
    assert_eq!(c.layer_kinds.iter().filter(|&&k| k == LayerKind::Sliding).count(), 25);
}

#[test]
fn fr12_a_field_the_engine_does_not_implement_and_cannot_show_off_is_rejected_naming_it() {
    // each unsupported value, one per test case: the error names the field and the value
    let cases: Vec<(&str, Json, &str)> = vec![
        ("attention_k_eq_v", json!(false), "false"),
        ("tie_word_embeddings", json!(false), "false"),
        ("hidden_size_per_layer_input", json!(256), "256"),
        ("num_kv_shared_layers", json!(4), "4"),
        ("use_double_wide_mlp", json!(true), "true"),
        ("attention_bias", json!(true), "true"),
        ("enable_moe_block", json!(false), "false"),
        ("hidden_activation", json!("silu"), "silu"),
        ("use_bidirectional_attention", json!("all"), "all"),
        ("attention_dropout", json!(0.1), "0.1"),
    ];
    for (field, value, shown) in cases {
        let e = config_with(|j| text(j)[field] = value).unwrap_err();
        rejected(e, field, shown);
    }
}

#[test]
fn fr12_rope_settings_are_checked_per_layer_kind() {
    let e = config_with(|j| text(j)["rope_parameters"]["full_attention"]["rope_type"] = json!("yarn")).unwrap_err();
    rejected(e, "rope_type", "yarn");
    let e = config_with(|j| text(j)["rope_parameters"]["sliding_attention"]["rope_type"] = json!("linear")).unwrap_err();
    rejected(e, "rope_type", "linear");
    let e = config_with(|j| text(j)["rope_parameters"]["full_attention"]["rope_scaling_factor"] = json!(2.0)).unwrap_err();
    rejected(e, "rope_scaling_factor", "2");
    // changing a value the engine reads is accepted and shows in the configuration
    let c = config_with(|j| text(j)["rope_parameters"]["full_attention"]["rope_theta"] = json!(500000.0)).unwrap();
    assert_eq!(c.global_rope_theta, 500_000.0);
}

#[test]
fn fr12_an_unknown_field_is_rejected_by_name_in_the_text_model_and_at_the_top_level() {
    let e = config_with(|j| text(j)["mystery_gate"] = json!(1)).unwrap_err();
    rejected(e, "mystery_gate", "1");
    let e = config_with(|j| j["mystery_top"] = json!("x")).unwrap_err();
    rejected(e, "mystery_top", "x");
}

#[test]
fn fr12_the_layer_pattern_the_window_and_the_counts_are_checked_for_consistency() {
    let e = config_with(|j| text(j)["layer_types"][3] = json!("linear_attention")).unwrap_err();
    rejected(e, "layer_types", "linear_attention");
    let e = config_with(|j| text(j)["layer_types"] = json!(["sliding_attention"])).unwrap_err();
    rejected(e, "layer_types", "1");
    let e = config_with(|j| text(j)["top_k_experts"] = json!(200)).unwrap_err();
    rejected(e, "top_k_experts", "200");
    let e = config_with(|j| text(j)["sliding_window"] = json!(0)).unwrap_err();
    rejected(e, "sliding_window", "0");
    let e = config_with(|j| j["audio_config"] = json!({"x": 1})).unwrap_err();
    rejected(e, "audio_config", "x");
    let e = TextConfig::from_json("{ not json").unwrap_err();
    assert!(e.to_string().contains("config.json"), "{e}");
    let e = config_with(|j| {
        j.as_object_mut().unwrap().remove("text_config");
    })
    .unwrap_err();
    rejected(e, "text_config", "missing");
}

#[test]
fn fr89_the_gguf_metadata_agrees_with_the_configuration_field_by_field() {
    let c = TextConfig::from_json(&std::fs::read_to_string(dir().join("config.json")).unwrap()).unwrap();
    let (meta, _) = real_directory();
    validate_metadata(&c, &meta).expect("the pinned files agree");

    // one mismatch per test case: the error names the key and both values
    let cases: Vec<(&str, Value)> = vec![
        ("gemma4.block_count", Value::U32(29)),
        ("gemma4.embedding_length", Value::U32(2048)),
        ("gemma4.feed_forward_length", Value::U32(1)),
        ("gemma4.attention.head_count", Value::U32(8)),
        ("gemma4.expert_count", Value::U32(64)),
        ("gemma4.expert_used_count", Value::U32(4)),
        ("gemma4.expert_feed_forward_length", Value::U32(512)),
        ("gemma4.attention.key_length", Value::U32(256)),
        ("gemma4.attention.key_length_swa", Value::U32(128)),
        ("gemma4.attention.sliding_window", Value::U32(512)),
        ("gemma4.final_logit_softcapping", Value::F32(20.0)),
        ("gemma4.rope.freq_base", Value::F32(10_000.0)),
        ("gemma4.rope.freq_base_swa", Value::F32(1_000_000.0)),
        ("gemma4.attention.shared_kv_layers", Value::U32(2)),
        ("general.architecture", Value::String("gemma3".into())),
    ];
    for (key, value) in cases {
        let mut m = meta.clone();
        m.insert(key.to_string(), value.clone());
        let e = validate_metadata(&c, &m).unwrap_err();
        let msg = e.to_string();
        assert!(msg.contains(key), "{key}: {msg}");
    }
    // the layer pattern: a global layer moved
    let mut m = meta.clone();
    let mut pattern = vec![true; 30];
    pattern[4] = false;
    m.insert("gemma4.attention.sliding_window_pattern".into(), Value::Array(emberly_oxygen::gguf::Array::Bools(pattern)));
    assert!(validate_metadata(&c, &m).unwrap_err().to_string().contains("sliding_window_pattern"));
    // a missing key is an error, not a pass
    let mut m = meta.clone();
    m.remove("gemma4.expert_count");
    assert!(validate_metadata(&c, &m).unwrap_err().to_string().contains("gemma4.expert_count"));
}

#[test]
fn fr12_the_tensor_directory_must_be_exactly_what_the_configuration_implies() {
    let c = TextConfig::from_json(&std::fs::read_to_string(dir().join("config.json")).unwrap()).unwrap();
    let (_, tensors) = real_directory();
    let summary = validate_tensors(&c, &tensors).expect("the pinned directory");
    assert_eq!(summary.vision, 0, "the official text GGUF carries no vision tensors");
    assert_eq!(summary.mapped, 658);

    // a missing tensor names it
    let mut t = tensors.clone();
    t.retain(|x| x.name != "blk.7.ffn_gate_up_exps.weight");
    rejected(validate_tensors(&c, &t).unwrap_err(), "blk.7.ffn_gate_up_exps.weight", "missing");
    // an extra tensor of a kind the engine does not know
    let mut t = tensors.clone();
    t.push(TensorInfo { name: "blk.0.mystery.weight".into(), dims: vec![32], kind: GgmlType::F32, offset: 0 });
    rejected(validate_tensors(&c, &t).unwrap_err(), "blk.0.mystery.weight", "unexpected");
    // a wrong shape
    let mut t = tensors.clone();
    t.iter_mut().find(|x| x.name == "blk.2.attn_q.weight").unwrap().dims = vec![2816, 2048];
    rejected(validate_tensors(&c, &t).unwrap_err(), "blk.2.attn_q.weight", "2048");
    // an attn_v on a global layer would mean attention_k_eq_v is off
    let mut t = tensors.clone();
    t.push(TensorInfo { name: "blk.5.attn_v.weight".into(), dims: vec![2816, 1024], kind: GgmlType::Q4_0, offset: 0 });
    rejected(validate_tensors(&c, &t).unwrap_err(), "blk.5.attn_v.weight", "unexpected");
    // a type other than the one that tensor is published in
    for (name, kind) in [
        ("blk.0.attn_q.weight", GgmlType::Q8_0),
        ("blk.0.attn_q.weight", GgmlType::F16),
        ("blk.0.attn_norm.weight", GgmlType::F16),
        ("blk.0.ffn_gate_inp.weight", GgmlType::Q4_0),
        ("output_norm.weight", GgmlType::Bf16),
    ] {
        let mut t = tensors.clone();
        t.iter_mut().find(|x| x.name == name).unwrap().kind = kind;
        rejected(validate_tensors(&c, &t).unwrap_err(), name, kind.name());
    }
}

#[test]
fn fr89_the_q6_k_table_is_accepted_for_the_tied_embedding_only_pending_the_owner() {
    assert_eq!(PENDING_OWNER_Q6K, "token_embd.weight");
    let c = TextConfig::from_json(&std::fs::read_to_string(dir().join("config.json")).unwrap()).unwrap();
    let (_, tensors) = real_directory();
    // the pinned file's table is Q6_K and passes
    let embd = tensors.iter().find(|x| x.name == PENDING_OWNER_Q6K).unwrap();
    assert_eq!(embd.kind, GgmlType::Q6K);
    assert!(validate_tensors(&c, &tensors).is_ok());
    // any other tensor in Q6_K is rejected, and so is the table in another type
    let mut t = tensors.clone();
    t.iter_mut().find(|x| x.name == "blk.1.ffn_down.weight").unwrap().kind = GgmlType::Q6K;
    rejected(validate_tensors(&c, &t).unwrap_err(), "blk.1.ffn_down.weight", "Q6_K");
    let mut t = tensors.clone();
    t.iter_mut().find(|x| x.name == PENDING_OWNER_Q6K).unwrap().kind = GgmlType::Q8_0;
    rejected(validate_tensors(&c, &t).unwrap_err(), PENDING_OWNER_Q6K, "Q8_0");
}

#[test]
fn fr90_vision_tensors_are_recognised_by_name_and_counted_unmapped() {
    let c = TextConfig::from_json(&std::fs::read_to_string(dir().join("config.json")).unwrap()).unwrap();
    let (_, mut tensors) = real_directory();
    for name in ["v.blk.0.attn_q.weight", "v.patch_embd.weight", "mm.input_projection.weight", "v.position_embd.weight"] {
        tensors.push(TensorInfo { name: name.into(), dims: vec![1152, 1152], kind: GgmlType::F16, offset: 0 });
    }
    let summary = validate_tensors(&c, &tensors).expect("vision tensors are not an error");
    assert_eq!((summary.vision, summary.mapped), (4, 658), "vision tensors are counted and never mapped");
    assert!(summary.is_vision("v.blk.0.attn_q.weight") && !summary.is_vision("blk.0.attn_q.weight"));
}
