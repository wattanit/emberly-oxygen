//! Gemma 4: configuration, the checks that make an unsupported model fail loudly (FR-12), and the weights
//! table (Spec §1.1, §4). Gemma-specific code stays here and in the kernels (plan, working rules).

mod config;
mod decoder;
mod layer;
mod tensors;
mod weights;

#[cfg(feature = "negative-controls")]
pub use layer::Fault;
pub use decoder::{Decoder, Logits, DecoderError, DecoderOptions, StepError};
pub use layer::{inv_freq, Dims, Layer, LayerError, Scratch, SpanScratch};
pub use config::{validate_metadata, LayerKind, ModelError, TextConfig};
pub use weights::{LoadError, LoadTimes, TensorRef, Weights, CONFIG_FILE};
pub use tensors::{validate_tensors, TensorSummary, PENDING_OWNER_Q6K};
