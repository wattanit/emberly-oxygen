//! The pinned model on disk, checked and wrapped for the GPU (Spec §3.1, §4, FR-11, FR-89, FR-90, FR-91).
//!
//! The GGUF is memory-mapped and wrapped as a Metal buffer without a copy, so the weights cost their file size once.
//! A file larger than the device's largest buffer is wrapped in two spans, the second starting on a page at a tensor's
//! start, so that every tensor lies whole inside one buffer. Vision tensors, which the official text GGUF does not carry, would get no entry in the table.

use std::collections::HashMap;
use std::path::Path;
use std::time::{Duration, Instant};

use crate::gguf::{Gguf, GgufError, MappedFile, TensorInfo};
use crate::gpu::{page_size, Arg, Buffer, Gpu, GpuError};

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
    #[error("the weights file is {file} bytes and this device's largest Metal buffer is {limit}: the file cannot be wrapped in two spans that each hold whole tensors")]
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
    /// The wrapped file: one buffer, or two when the file is larger than the device's largest buffer. Each is
    /// `(file offset of its first byte, buffer)`; a tensor belongs to the last span that starts at or before it.
    spans: Vec<(usize, Buffer)>,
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
        Self::load_with_limit(dir, gpu, None)
    }

    /// As `load`, with `limit` (when given) in place of the device's largest buffer: how the two-span wrapping is
    /// tested on a model that fits in one.
    pub fn load_with_limit(dir: &Path, gpu: &Gpu, limit: Option<u64>) -> Result<Self, LoadError> {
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
        let spans = wrap_spans(&file, gguf.tensors().iter().map(|t| (gguf.data_start() + t.offset as usize, t.byte_size() as usize)).collect(), limit.unwrap_or_else(|| gpu.max_buffer_length()), gpu)?;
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
            spans,
            _file: file,
        })
    }

    /// The first (and, for a file that fits, the only) buffer.
    pub fn buffer(&self) -> &Buffer {
        &self.spans[0].1
    }

    /// How many buffers the file is wrapped in.
    pub fn span_count(&self) -> usize {
        self.spans.len()
    }

    /// The buffer and the offset in it of the file offset `offset`, the start of a tensor.
    pub fn locate(&self, offset: usize) -> (&Buffer, usize) {
        let (start, buffer) = self.spans.iter().rev().find(|(start, _)| *start <= offset).expect("the first span starts at 0");
        (buffer, offset - start)
    }

    /// A kernel argument at the file offset `offset`, the start of a tensor.
    pub fn at(&self, offset: usize) -> Arg<'_> {
        let (buffer, offset) = self.locate(offset);
        Arg::At(buffer, offset)
    }

    /// `count` `f32`s from the file offset `offset`.
    pub fn read_f32(&self, offset: usize, count: usize) -> Vec<f32> {
        let (buffer, offset) = self.locate(offset);
        buffer.read_at::<f32>(offset, count)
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

/// Wraps the mapped file for the GPU: one buffer when it fits within `limit`; otherwise two, the second beginning at
/// the page of a tensor's start and running to the end of the file, the first covering every tensor that starts
/// before it. Each tensor is whole in the buffer it belongs to. `tensors` are (file offset, bytes).
fn wrap_spans(file: &MappedFile, mut tensors: Vec<(usize, usize)>, limit: u64, gpu: &Gpu) -> Result<Vec<(usize, Buffer)>, LoadError> {
    let page = page_size();
    let len = file.bytes().len();
    let rounded = len.div_ceil(page) * page;
    if rounded as u64 <= limit {
        return Ok(vec![(0, file.wrap_for_gpu(gpu)?)]);
    }
    let (split, first_end) = plan_split(&mut tensors, len, limit, page).ok_or(LoadError::NeedsSpans { file: len as u64, limit })?;
    Ok(vec![(0, file.wrap_range_for_gpu(gpu, 0, first_end)?), (split, file.wrap_range_for_gpu(gpu, split, rounded - split)?)])
}

/// The page-aligned start of the second span and the length of the first, or `None` when no split keeps both within
/// `limit`: the second span starts at the first tensor whose page lies at or after `len - limit`, and the first
/// reaches the end of the last tensor that starts before it.
pub fn plan_split(tensors: &mut [(usize, usize)], len: usize, limit: u64, page: usize) -> Option<(usize, usize)> {
    tensors.sort_unstable();
    let rounded = len.div_ceil(page) * page;
    let least = rounded.saturating_sub(limit as usize);
    let split = tensors.iter().map(|&(start, _)| start / page * page).filter(|&s| s >= least && s > 0).min()?;
    let first_end = tensors.iter().filter(|&&(start, _)| start < split).map(|&(start, size)| start + size).max().unwrap_or(0);
    // a tensor that starts inside the split's page but before the split is impossible (the split is a page start)
    let first_end = first_end.div_ceil(page) * page;
    (first_end as u64 <= limit && first_end > 0 && (rounded - split) as u64 <= limit).then_some((split, first_end))
}
