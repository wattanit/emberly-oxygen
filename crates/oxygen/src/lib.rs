//! Emberly Oxygen: a decoder-only LLM inference engine, built from scratch.
//!
//! The surface below is the minimum the correctness harness and the
//! command-line tool need: loading, tokenization, the forward pass one token
//! at a time, and greedy generation (Spec §1).

mod error;
mod legacy;
pub mod bench;
pub mod chat;
pub mod engine;
pub mod stats;
pub mod gguf;
pub mod gpu;
pub mod kv;
pub mod meter;
pub mod quality;
pub mod model;
mod rng;
mod sampling;
pub mod safetensors;
#[cfg(test)]
mod test_log;
mod tokenizer;

pub use legacy::chat::{render, Chat, Message, Role};
pub use legacy::config::{Config, Family};
pub use error::Error;
#[cfg(feature = "negative-controls")]
pub use legacy::fault::Fault;
pub use legacy::generate::{generate, generate_with, Generation, Stats};
pub use legacy::model::{Capture, Logits, Model, Session, WeightFormat};
pub use sampling::{distribution, greedy, Generator, Sampling};
pub use legacy::speculate::{check_pair, generate_speculative, SpeculationStats, SpeculativeGeneration, MAX_DRAFT_LENGTH};
#[doc(hidden)]
pub use legacy::speculate::{speculate_observed, speculative_step_counts, CacheView};
#[cfg(feature = "negative-controls")]
#[doc(hidden)]
pub use legacy::speculate::speculative_step_counts_with_fault;
#[cfg(feature = "negative-controls")]
pub use sampling::distribution_with_fault;
pub use legacy::quant::{QTensor, QUANT_BLOCK};
pub use legacy::tensor::Tensor;
pub use tokenizer::spm::{SpmStream, SpmTokenizer};
pub use tokenizer::{StreamDecoder, Tokenizer};

/// The engine's own kernels, reachable for the benchmark's kernel group, which
/// times them against a mature implementation (HC-2, Spec §12). Only exists
/// with the `bench-kernels` feature, which a normal build never enables.
#[cfg(feature = "bench-kernels")]
pub mod kernels {
    use crate::Tensor;

    /// The matrix-vector product every projection in the forward pass uses:
    /// `output[i]` is the dot product of weight row `i` with `input`.
    pub fn matvec(weight: &Tensor, input: &[f32], output: &mut [f32]) {
        crate::legacy::ops::matvec(weight, input, output);
    }

    /// The matrix-matrix product the batched prompt pass uses (FR-40, Spec §4):
    /// `count` input rows of `input` (row-major `[count, cols]`), each dotted
    /// with every weight row, written to `output` as `[count, rows]`.
    pub fn matmul(weight: &Tensor, input: &[f32], count: usize, output: &mut [f32]) {
        crate::legacy::ops::matmul(weight, input, count, output);
    }

    /// The register-blocked matrix-matrix product the batched prompt pass uses
    /// from release 0.4.2 (FR-46, Spec §4): the same shapes as [`matmul`], each
    /// element one index-order sum with fused multiply-adds.
    pub fn matmul_blocked(weight: &Tensor, input: &[f32], count: usize, output: &mut [f32]) {
        crate::legacy::ops::matmul_blocked(weight, input, count, output);
    }

    /// The partial-sum matrix-vector product with `N` independent sums (FR-25,
    /// Spec §4); the engine's own `matvec` is this at the width `ops::LANES` names. Public so the
    /// tests and the benchmark can try other widths.
    pub fn matvec_lanes<const N: usize>(weight: &Tensor, input: &[f32], output: &mut [f32]) {
        crate::legacy::ops::matvec_lanes::<N>(weight, input, output);
    }

    /// One full sampling step on a step's logits: the controls, the softmax and
    /// the draw, with a fresh generator seeded by `seed` and `context` as the
    /// repetition penalty's context. For the benchmark's sampling cost group
    /// (Spec §12) and its test.
    pub fn sample_token(logits: &[f32], context: &[u32], sampling: &crate::Sampling, seed: u64) -> u32 {
        let mut rng = crate::rng::Rng::new(seed);
        crate::sampling::Sampler::new(sampling, &mut rng, context).choose(logits).token
    }

    /// The matrix-vector product exactly as release 0.1.0 computed it: one
    /// running sum per output element, added in index order. Kept as a
    /// reference point for tests and the benchmark's kernel group (FR-25,
    /// Spec §12, §17); the engine never calls it, so changing the engine's
    /// own kernel cannot change it.
    pub fn matvec_index_order(weight: &Tensor, input: &[f32], output: &mut [f32]) {
        let &[rows, cols] = weight.shape() else {
            panic!("matvec needs a 2-D weight, got shape {:?}", weight.shape());
        };
        assert_eq!(input.len(), cols, "input length must equal the weight's columns");
        assert_eq!(output.len(), rows, "output length must equal the weight's rows");
        for (i, out) in output.iter_mut().enumerate() {
            let mut sum = 0f32;
            for (w, x) in weight.row(i).iter().zip(input) {
                sum += w * x;
            }
            *out = sum;
        }
    }
}
