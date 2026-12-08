//! Emberly Oxygen: a decoder-only LLM inference engine, built from scratch, for Gemma 4 on Apple Silicon.
//!
//! The model runs on the GPU through the engine's own Metal kernels (`model`, `gpu`, `kv`); `engine` owns the
//! model on one thread and serves requests, `chat` renders Gemma's chat template and keeps conversations, and
//! `quality` and `bench` judge and measure it (Spec §1, §8 to §12). The tokenizer, the sampler and the random
//! number generator, the error structure and the safetensors reader are the parts of the 0.x CPU engine that 1.0
//! keeps (Spec §1.2).

mod error;
mod rng;
mod sampling;
mod tensor;
mod tokenizer;

pub mod bench;
pub mod drafter_dev;
pub mod chat;
pub mod engine;
pub mod gguf;
pub mod governor;
pub mod gpu;
pub mod kv;
pub mod meter;
pub mod model;
pub mod profile;
pub mod quality;
pub mod safetensors;
pub mod server;
pub mod stats;

pub use error::Error;
pub use sampling::{distribution, greedy, Generator, Sampling};
pub use tensor::Tensor;
pub use tokenizer::spm::{SpmStream, SpmTokenizer};
pub use tokenizer::{StreamDecoder, Tokenizer};
