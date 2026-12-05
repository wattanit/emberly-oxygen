//! The tensor directory the configuration implies (FR-12, FR-90, Spec §3.1): exactly these tensors, in exactly
//! these types and shapes, and nothing else; vision tensors are recognised by name and left unmapped.

use std::collections::HashSet;

use crate::gguf::{GgmlType, TensorInfo};

use super::config::{LayerKind, ModelError, TextConfig};

/// The one tensor stored in a type outside Q4_0 and F32 (6-bit `Q6_K`): the tied embedding and output table.
/// Accepted as published (FR-11) **pending the owner's decision** on kernels for it (plan §7, item 11); no
/// other tensor may take this type.
pub const PENDING_OWNER_Q6K: &str = "token_embd.weight";

/// What `validate_tensors` found.
#[derive(Debug)]
pub struct TensorSummary {
    /// Tensors the engine uses.
    pub mapped: usize,
    /// Vision tensors: recognised and never mapped (FR-90).
    pub vision: usize,
    vision_names: HashSet<String>,
}

impl TensorSummary {
    pub fn is_vision(&self, name: &str) -> bool {
        self.vision_names.contains(name)
    }
}

/// Vision-tower tensors in the published files (llama.cpp's naming for the projector file: the vision
/// encoder is `v.*` and the multimodal projection `mm.*`; audio would be `a.*`).
pub fn is_vision_name(name: &str) -> bool {
    name.starts_with("v.") || name.starts_with("mm.") || name.starts_with("a.") || name.starts_with("vision") || name.starts_with("visual")
}

struct Expect {
    name: String,
    dims: Vec<u64>,
    kind: GgmlType,
}

fn expected(c: &TextConfig) -> Vec<Expect> {
    let mut v = Vec::new();
    let mut add = |name: String, dims: Vec<u64>, kind: GgmlType| v.push(Expect { name, dims, kind });
    let (h, ff, moe, e) = (c.hidden, c.dense_intermediate, c.expert_intermediate, c.experts);
    add("token_embd.weight".into(), vec![h, c.vocab], GgmlType::Q6K);
    add("output_norm.weight".into(), vec![h], GgmlType::F32);
    add("rope_freqs.weight".into(), vec![c.global_head_dim / 2], GgmlType::F32);
    for (i, &kind) in c.layer_kinds.iter().enumerate() {
        let (hd, kv) = (c.head_dim(kind), c.kv_heads(kind));
        let b = |s: &str| format!("blk.{i}.{s}");
        for n in ["attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm", "post_ffw_norm_1", "post_ffw_norm_2", "pre_ffw_norm_2"] {
            add(b(&format!("{n}.weight")), vec![h], GgmlType::F32);
        }
        add(b("layer_output_scale.weight"), vec![1], GgmlType::F32);
        add(b("attn_q_norm.weight"), vec![hd], GgmlType::F32);
        add(b("attn_k_norm.weight"), vec![hd], GgmlType::F32);
        add(b("attn_q.weight"), vec![h, c.heads * hd], GgmlType::Q4_0);
        add(b("attn_k.weight"), vec![h, kv * hd], GgmlType::Q4_0);
        add(b("attn_output.weight"), vec![c.heads * hd, h], GgmlType::Q4_0);
        if kind == LayerKind::Sliding {
            // global layers have no value projection (attention_k_eq_v)
            add(b("attn_v.weight"), vec![h, kv * hd], GgmlType::Q4_0);
        }
        add(b("ffn_gate.weight"), vec![h, ff], GgmlType::Q4_0);
        add(b("ffn_up.weight"), vec![h, ff], GgmlType::Q4_0);
        add(b("ffn_down.weight"), vec![ff, h], GgmlType::Q4_0);
        add(b("ffn_gate_inp.weight"), vec![h, e], GgmlType::F32);
        add(b("ffn_gate_inp.scale"), vec![h], GgmlType::F32);
        add(b("ffn_gate_up_exps.weight"), vec![h, 2 * moe, e], GgmlType::Q4_0);
        add(b("ffn_down_exps.weight"), vec![moe, h, e], GgmlType::Q4_0);
        add(b("ffn_down_exps.scale"), vec![e], GgmlType::F32);
    }
    v
}

/// Check a tensor directory against the configuration (FR-12). Every expected tensor must be present with its
/// shape and type; a tensor that is not expected is an error, except vision tensors, which are counted and
/// left unmapped (FR-90). `token_embd.weight` is accepted as `Q6_K` (see [`PENDING_OWNER_Q6K`]) and as nothing else.
pub fn validate_tensors(c: &TextConfig, tensors: &[TensorInfo]) -> Result<TensorSummary, ModelError> {
    let want = expected(c);
    let mut seen: HashSet<&str> = HashSet::new();
    let by_name: std::collections::HashMap<&str, &TensorInfo> = tensors.iter().map(|t| (t.name.as_str(), t)).collect();
    for w in &want {
        let t = by_name.get(w.name.as_str()).ok_or_else(|| ModelError::MissingTensor { name: w.name.clone() })?;
        if t.dims != w.dims {
            return Err(ModelError::TensorShape { name: w.name.clone(), found: t.dims.clone(), expected: w.dims.clone() });
        }
        // the tied table may also be plain Q4_0 (Q4_0 is a type every other weight already has)
        let embedding_q40 = w.name == PENDING_OWNER_Q6K && t.kind == GgmlType::Q4_0;
        if t.kind != w.kind && !embedding_q40 {
            return Err(ModelError::TensorType { name: w.name.clone(), found: t.kind.name(), expected: w.kind.name() });
        }
        seen.insert(w.name.as_str());
    }
    let mut vision_names = HashSet::new();
    for t in tensors {
        if seen.contains(t.name.as_str()) {
            continue;
        }
        if is_vision_name(&t.name) {
            vision_names.insert(t.name.clone());
            continue;
        }
        let reason = if t.name.contains(".attn_v.") { "global layers have no value projection (attention_k_eq_v)" } else { "the configuration does not imply it" };
        return Err(ModelError::UnexpectedTensor { name: t.name.clone(), reason });
    }
    // a duplicate name would hide one of the two
    if by_name.len() != tensors.len() {
        let mut names = HashSet::new();
        let dup = tensors.iter().find(|t| !names.insert(t.name.as_str())).unwrap();
        return Err(ModelError::UnexpectedTensor { name: dup.name.clone(), reason: "listed twice" });
    }
    Ok(TensorSummary { mapped: want.len(), vision: vision_names.len(), vision_names })
}
