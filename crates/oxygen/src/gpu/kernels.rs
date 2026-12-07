//! The embedded kernel library (Spec §5.1): the source is compiled once at start-up and every kernel is looked
//! up by name.

use std::collections::HashMap;

use super::{Arg, Gpu, GpuError, Kernel};

/// The MSL source, embedded in the binary (HC-1: no Xcode at build time).
pub const SOURCE: &str = include_str!("kernels.metal");

/// Every kernel of the source, by name.
pub const NAMES: &[&str] = &[
    "embed_q4_0",
    "rmsnorm_f16",
    "rope_f16",
    "add_f16",
    "add_scale_f16",
    "geglu_f16",
    "softcap_f32",
    "matvec_q4_0_f16",
    "matvec_q4_0_f32",
    "router_input_f16",
    "router_logits_f16",
    "router_select_f16",
    "experts_gate_up_f16",
    "experts_down_f16",
    "attention_decode_partial_f16",
    "attention_decode_merge_f16",
    "attention_prompt_mma_64_f16",
    "attention_prompt_mma_128_f16",
    "attention_prompt_mma_256_f16",
    "attention_prompt_mma_512_f16",
    "rope_span_f16",
    "mm_q4_0_f16",
    "expert_lists_f16",
    "experts_gate_up_mma_f16",
    "experts_down_mma_f16",
    "experts_combine_f16",
    "embed_q6_k",
    "matvec_q6_k_f32",
    "read_probe",
];

pub struct Kernels {
    by_name: HashMap<&'static str, Kernel>,
}

impl Kernels {
    pub fn new(gpu: &Gpu) -> Result<Self, GpuError> {
        let library = gpu.library(SOURCE)?;
        let mut by_name = HashMap::new();
        for &name in NAMES {
            by_name.insert(name, gpu.kernel(&library, name)?);
        }
        Ok(Self { by_name })
    }

    /// A kernel of [`NAMES`]; asking for another name is a programming error.
    pub fn get(&self, name: &str) -> &Kernel {
        self.by_name.get(name).unwrap_or_else(|| panic!("kernel `{name}` is not in the library"))
    }
}

/// Bytes of weights and cache a launch of `name` reads, counted from its arguments (the model's weight bytes, not
/// the activations: they are what the bandwidth is spent on). Kernels whose reads are small or not counted give 0.
/// A Q4_0 block is 18 bytes for 32 weights and a Q6_K block 210 bytes for 256.
pub fn bytes_read(name: &str, args: &[Arg]) -> u64 {
    let u = |i: usize| match args.get(i) {
        Some(Arg::U32(v)) => *v as u64,
        _ => 0,
    };
    match name {
        "matvec_q4_0_f16" | "matvec_q4_0_f32" => u(3) * (u(4) / 32) * 18,
        "matvec_q6_k_f32" => u(3) * (u(4) / 256) * 210,
        // hidden (4), moe (5), k (6): gate and up rows of each chosen expert
        "experts_gate_up_f16" => u(6) * 2 * u(5) * (u(4) / 32) * 18,
        // hidden (5), moe (6), k (7)
        "experts_down_f16" => u(7) * u(5) * (u(6) / 32) * 18,
        // heads (4), kv_heads (5), head_dim (6), position (7), window (8): the keys and values a query may see, once
        "attention_decode_partial_f16" => {
            let seen = if u(8) > 0 { (u(7) + 1).min(u(8)) } else { u(7) + 1 };
            seen * u(5) * u(6) * 2 * 2
        }
        _ => 0,
    }
}

/// The most stretches decode attention is cut into.
pub const ATTENTION_MAX_SPLITS: usize = 64;

/// How many stretches decode attention cuts `seen` keys into: one per 128 keys, at most 64, so that a long context
/// fills the GPU and a short one does not pay for empty stretches.
pub fn attention_splits(seen: usize) -> usize {
    seen.div_ceil(128).clamp(1, ATTENTION_MAX_SPLITS)
}
