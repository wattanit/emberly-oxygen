//! Gemma 4: configuration, the checks that make an unsupported model fail loudly (FR-12), and the weights
//! table (Spec §1.1, §4). Gemma-specific code stays here and in the kernels (plan, working rules).

mod config;
mod tensors;
mod weights;

pub use config::{validate_metadata, LayerKind, ModelError, TextConfig};
pub use weights::{LoadError, LoadTimes, TensorRef, Weights, CONFIG_FILE, GGUF_FILE};
pub use tensors::{validate_tensors, TensorSummary, PENDING_OWNER_Q6K};
