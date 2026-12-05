//! Small models and a byte-level tokenizer for the tests of speculation (Spec §17): models whose
//! logits are known (a bigram table) and models with real attention and caches (integer-formula
//! weights, in either weight format), built without files.

use std::path::Path;

use serde_json::Value;

use crate::legacy::config::Family;
use crate::legacy::model::ModelWeights;
use crate::tokenizer::byte_map::ByteMap;
use crate::legacy::weights::{LayerWeights, Weights};
use crate::{Config, Model, QTensor, Tensor, Tokenizer};

/// Token IDs 0 to 255 are the bytes of the same value; 256 is the end-of-sequence token.
pub(crate) const EOS: u32 = 256;
pub(crate) const BYTE_VOCAB: usize = 257;

pub(crate) fn byte_tokenizer() -> Tokenizer {
    let map = ByteMap::new();
    let mut vocab = serde_json::Map::new();
    for b in 0..=255u8 {
        vocab.insert(map.char_for(b).to_string(), Value::from(b));
    }
    vocab.insert("<|endoftext|>".into(), Value::from(EOS));
    let json = serde_json::json!({
        "model": {"vocab": vocab, "merges": []},
        "added_tokens": [{"id": EOS, "content": "<|endoftext|>"}],
    });
    Tokenizer::from_json(&json, Path::new("tokenizer.json")).unwrap()
}

fn zeros(rows: usize, cols: usize) -> Tensor {
    Tensor::new(vec![rows, cols], vec![0.0; rows * cols]).unwrap()
}

fn identity(n: usize) -> Tensor {
    let mut t = vec![0.0; n * n];
    (0..n).for_each(|i| t[i * n + i] = 1.0);
    Tensor::new(vec![n, n], t).unwrap()
}

fn ones(n: usize) -> Tensor {
    Tensor::new(vec![n], vec![1.0; n]).unwrap()
}

/// A model over the byte vocabulary whose next token depends only on the current one: `next(t)`
/// follows `t` (as in the tests of `generate`; embeddings one-hot, attention contributes nothing).
pub(crate) fn bigram_model(next: impl Fn(u32) -> u32, context_length: usize) -> Model {
    let mut down = vec![0.0; BYTE_VOCAB * BYTE_VOCAB];
    for from in 0..BYTE_VOCAB as u32 {
        down[next(from) as usize * BYTE_VOCAB + from as usize] = 1.0;
    }
    let layer = LayerWeights {
        qkv_bias: None,
        attn_norm: ones(BYTE_VOCAB),
        q_proj: zeros(2, BYTE_VOCAB),
        k_proj: zeros(2, BYTE_VOCAB),
        v_proj: zeros(2, BYTE_VOCAB),
        o_proj: zeros(BYTE_VOCAB, 2),
        mlp_norm: ones(BYTE_VOCAB),
        gate_proj: identity(BYTE_VOCAB),
        up_proj: identity(BYTE_VOCAB),
        down_proj: Tensor::new(vec![BYTE_VOCAB, BYTE_VOCAB], down).unwrap(),
    };
    let weights = Weights { embed_tokens: identity(BYTE_VOCAB), layers: vec![layer], final_norm: ones(BYTE_VOCAB) };
    let config = Config {
        hidden_size: BYTE_VOCAB,
        layers: 1,
        heads: 1,
        kv_heads: 1,
        head_dim: 2,
        intermediate_size: BYTE_VOCAB,
        vocab_size: BYTE_VOCAB,
        context_length,
        rope_theta: 10000.0,
        rms_norm_eps: 1e-5,
        family: Family::Llama,
        eos_token_id: EOS,
    };
    Model::from_parts(config, weights)
}

fn matrix(rows: usize, cols: usize, seed: usize) -> Tensor {
    let data = (0..rows * cols).map(|n| (((n / cols) * 5 + (n % cols) * 3 + seed) % 7) as f32 / 7.0 - 0.5).collect();
    Tensor::new(vec![rows, cols], data).unwrap()
}

fn norm(len: usize, seed: usize) -> Tensor {
    Tensor::new(vec![len], (0..len).map(|j| 1.0 + ((j + seed) % 3) as f32 * 0.25).collect()).unwrap()
}

/// A two-layer model with widths of 32 (so it quantizes), real attention and a cache, whose weights
/// come from an integer formula seeded by `seed`: two seeds make two different models over the same
/// vocabulary. `eos_token_id` is outside the vocabulary, so generation runs to the maximum.
pub(crate) fn formula_model(seed: usize, int8: bool, threads: usize, context_length: usize) -> Model {
    let mut seed = seed * 1000;
    let mut next = || {
        seed += 1;
        seed - 1
    };
    let (hidden, inter, vocab) = (32, 64, 40);
    let config = Config {
        hidden_size: hidden,
        layers: 2,
        heads: 2,
        kv_heads: 1,
        head_dim: 16,
        intermediate_size: inter,
        vocab_size: vocab,
        context_length,
        rope_theta: 10000.0,
        rms_norm_eps: 1e-5,
        family: Family::Llama,
        eos_token_id: u32::MAX,
    };
    let layers: Vec<LayerWeights> = (0..2)
        .map(|_| LayerWeights {
            qkv_bias: None,
            attn_norm: norm(hidden, next()),
            q_proj: matrix(32, hidden, next()),
            k_proj: matrix(16, hidden, next()),
            v_proj: matrix(16, hidden, next()),
            o_proj: matrix(hidden, 32, next()),
            mlp_norm: norm(hidden, next()),
            gate_proj: matrix(inter, hidden, next()),
            up_proj: matrix(inter, hidden, next()),
            down_proj: matrix(hidden, inter, next()),
        })
        .collect();
    let weights = Weights { embed_tokens: matrix(vocab, hidden, next()), layers, final_norm: norm(hidden, next()) };
    if !int8 {
        return Model::from_model_weights(config, ModelWeights::F32(weights), threads);
    }
    let q = |t: &Tensor| QTensor::quantize(t).unwrap();
    let layers = weights
        .layers
        .iter()
        .map(|l| LayerWeights {
            qkv_bias: None,
            attn_norm: l.attn_norm.clone(),
            q_proj: q(&l.q_proj),
            k_proj: q(&l.k_proj),
            v_proj: q(&l.v_proj),
            o_proj: q(&l.o_proj),
            mlp_norm: l.mlp_norm.clone(),
            gate_proj: q(&l.gate_proj),
            up_proj: q(&l.up_proj),
            down_proj: q(&l.down_proj),
        })
        .collect();
    let qweights = Weights { embed_tokens: q(&weights.embed_tokens), layers, final_norm: weights.final_norm.clone() };
    Model::from_model_weights(config, ModelWeights::Int8(qweights), threads)
}

/// A tokenizer over the 40 bytes a chat of lowercase text needs (the newline, `a` to `z`, space, `<`, `>`,
/// `|`, `_` and the digits 0 to 7), for `formula_model`'s vocabulary of 40: any other byte has no entry and
/// is dropped, as the reference does (FR-13). The chat template's markers are spelled with these bytes.
pub(crate) fn small_chat_tokenizer() -> Tokenizer {
    let map = ByteMap::new();
    let bytes: Vec<u8> = [b'\n']
        .into_iter()
        .chain(b'a'..=b'z')
        .chain([b' ', b'<', b'>', b'|', b'_'])
        .chain(b'0'..=b'7')
        .collect();
    assert_eq!(bytes.len(), 40);
    let mut vocab = serde_json::Map::new();
    for (id, b) in bytes.iter().enumerate() {
        vocab.insert(map.char_for(*b).to_string(), Value::from(id));
    }
    let json = serde_json::json!({"model": {"vocab": vocab, "merges": []}, "added_tokens": []});
    Tokenizer::from_json(&json, Path::new("tokenizer.json")).unwrap()
}
