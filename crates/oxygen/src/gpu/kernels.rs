//! The embedded kernel library (Spec §5.1): the source is compiled once at start-up and every kernel is looked
//! up by name.

use std::collections::HashMap;

use super::{Gpu, GpuError, Kernel};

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
    "router_f16",
    "experts_gate_up_f16",
    "experts_down_f16",
    "attention_decode_f16",
    "attention_prompt_f16",
    "rope_span_f16",
    "matmul_q4_0_f16",
    "embed_q6_k",
    "matvec_q6_k_f32",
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
