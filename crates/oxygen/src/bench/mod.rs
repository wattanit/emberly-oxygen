//! The benchmark harness (FR-8, FR-9, FR-10, FR-99, S-7, Spec §12): the same request sequence sent to each engine,
//! time to first token and generation speed measured at the client, energy and thermal state from the meter around
//! each request, three recorded runs after a warm-up, median and spread.
//!
//! Our engine is driven in-process through the library (the HTTP `serve` command arrives in M2); the baselines,
//! llama.cpp and MLX, are driven through their HTTP servers. Nothing here links a baseline (HC-2) and nothing needs
//! Python (HC-3).

pub mod drivers;
pub mod http;
pub mod openai;
pub mod row;
pub mod run;
pub mod workload;
