//! The pinned model on disk, checked and wrapped for the GPU (Spec §3.1, §4, FR-11, FR-89, FR-90, FR-91).
//!
//! The GGUF is memory-mapped and wrapped as one Metal buffer without a copy, so the weights cost their file
//! size once. Vision tensors, which the official text GGUF does not carry, would get no entry in the table.

use std::collections::HashMap;
use std::path::Path;
use std::time::{Duration, Instant};

use crate::gguf::{Gguf, GgufError, MappedFile, TensorInfo};
use crate::gpu::{page_size, Buffer, Gpu, GpuError};

use super::config::{validate_metadata, ModelError, TextConfig};
use super::tensors::{validate_tensors, TensorSummary};

/// The pinned file names inside the model directory (`model-pin.toml`).
pub const CONFIG_FILE: &str = "config.json";

#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    #[error("cannot read {path}: {source}")]
    Io { path: String, source: std::io::Error },
    #[error(transparent)]
    Model(#[from] ModelError),
    #[error("{path}: {source}")]
    Gguf { path: String, source: GgufError },
    #[error(transparent)]
    Gpu(#[from] GpuError),
    #[error("the weights file is {file} bytes and this device's largest Metal buffer is {limit}: wrapping the file in several spans is not implemented")]
    NeedsSpans { file: u64, limit: u64 },
}

/// Where a tensor is inside the wrapped buffer.
#[derive(Debug, Clone)]
pub struct TensorRef {
    pub info: TensorInfo,
    /// Byte offset from the start of the buffer.
    pub offset: usize,
}

/// How long loading took, by step.
#[derive(Debug, Clone, Copy)]
pub struct LoadTimes {
    pub map_and_parse: Duration,
    pub validate: Duration,
    pub wrap: Duration,
}

pub struct Weights {
    pub config: TextConfig,
    pub summary: TensorSummary,
    pub times: LoadTimes,
    table: HashMap<String, TensorRef>,
    buffer: Buffer,
    mapped_bytes: usize,
    // keeps the mapping alive for as long as the buffer wraps it
    _file: MappedFile,
}

/// The model directory's one `.gguf` file (the pinned file has its own name; the tiny test models call theirs
/// `model.gguf`). Zero or several is an error, so that the engine never guesses which file is the model.
fn find_gguf(dir: &Path) -> Result<std::path::PathBuf, std::io::Error> {
    let mut found: Vec<std::path::PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "gguf"))
        .collect();
    match found.len() {
        1 => Ok(found.remove(0)),
        0 => Err(std::io::Error::new(std::io::ErrorKind::NotFound, "no .gguf file in the model directory")),
        n => Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("{n} .gguf files in the model directory; expected one"))),
    }
}

impl Weights {
    /// Load the model directory: check the configuration and the GGUF against each other (FR-12), map the
    /// file and wrap it for the GPU. Reads the directory only: no tensor data is touched.
    pub fn load(dir: &Path, gpu: &Gpu) -> Result<Self, LoadError> {
        let io = |p: &Path| {
            let path = p.display().to_string();
            move |source| LoadError::Io { path, source }
        };
        let t0 = Instant::now();
        let config_path = dir.join(CONFIG_FILE);
        let config = TextConfig::from_json(&std::fs::read_to_string(&config_path).map_err(io(&config_path))?)?;
        let gguf_path = find_gguf(dir).map_err(io(dir))?;
        let file = MappedFile::open(&gguf_path).map_err(io(&gguf_path))?;
        let gguf = Gguf::parse(file.bytes()).map_err(|source| LoadError::Gguf { path: gguf_path.display().to_string(), source })?;
        let map_and_parse = t0.elapsed();

        let t1 = Instant::now();
        validate_metadata(&config, gguf.metadata())?;
        let summary = validate_tensors(&config, gguf.tensors())?;
        let validate = t1.elapsed();

        let t2 = Instant::now();
        if (file.bytes().len().div_ceil(page_size()) * page_size()) as u64 > gpu.max_buffer_length() {
            return Err(LoadError::NeedsSpans { file: file.bytes().len() as u64, limit: gpu.max_buffer_length() });
        }
        let buffer = file.wrap_for_gpu(gpu)?;
        let wrap = t2.elapsed();

        let table = gguf
            .tensors()
            .iter()
            .filter(|t| !summary.is_vision(&t.name))
            .map(|t| (t.name.clone(), TensorRef { info: t.clone(), offset: gguf.data_start() + t.offset as usize }))
            .collect();
        Ok(Self {
            config,
            summary,
            times: LoadTimes { map_and_parse, validate, wrap },
            table,
            mapped_bytes: file.bytes().len(),
            buffer,
            _file: file,
        })
    }

    /// The wrapped file.
    pub fn buffer(&self) -> &Buffer {
        &self.buffer
    }

    /// Bytes of the file that are mapped.
    pub fn mapped_bytes(&self) -> usize {
        self.mapped_bytes
    }

    /// A tensor the engine uses. Vision tensors have no entry (FR-90).
    pub fn tensor(&self, name: &str) -> Option<&TensorRef> {
        self.table.get(name)
    }

    pub fn tensor_count(&self) -> usize {
        self.table.len()
    }
}
