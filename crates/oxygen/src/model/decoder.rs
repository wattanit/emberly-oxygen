//! The whole-model decode step (plan tasks 5.2 to 5.4; Spec §2, §3.2, §5, §14).
//!
//! One token in, the 32-bit logits of the next one out. The embedding, every layer, the final norm, the tied
//! output projection and the soft-cap are encoded into a single command buffer (Spec §5: one command buffer per
//! decode step). Sliding layers keep their keys and values in a ring of `window + margin` slots, global layers
//! keep every position of the context. Gemma-specific code lives here, in `layer.rs` and in the kernels.

use crate::gguf::GgmlType;
use crate::gpu::kernels::Kernels;
use crate::gpu::{Arena, Arg, Gpu, GpuError, Grid, Region};
use crate::kv::{KvError, KvPlan};

use super::config::LayerKind;
use super::layer::{Layer, LayerError, Scratch, SpanScratch};
use super::weights::Weights;

/// Activation space for one step: the scratch of a layer, two hidden-size vectors and the logits.
const ARENA_BYTES: usize = 16 << 20;

#[derive(Debug, Clone, Copy)]
pub struct DecoderOptions {
    /// Positions the decoder can hold (prompt plus generated tokens).
    pub context: usize,
    /// Extra slots of the sliding ring beyond the window.
    pub margin: usize,
    /// Refuse a context whose cache needs more bytes than this, before allocating anything.
    pub budget: Option<u64>,
}

#[derive(Debug, thiserror::Error)]
pub enum DecoderError {
    #[error("the tied output projection `token_embd.weight` is {kind:?}; the kernels read Q4_0 and Q6_K")]
    UnsupportedProjection { kind: GgmlType },
    #[error("tensor `{0}` is not in the weights")]
    MissingTensor(String),
    #[error(transparent)]
    Kv(#[from] KvError),
    #[error(transparent)]
    Layer(#[from] LayerError),
    #[error(transparent)]
    Gpu(#[from] GpuError),
}

#[derive(Debug, thiserror::Error)]
pub enum StepError {
    #[error("step at position {position} is past the context of {context}")]
    PastContext { position: usize, context: usize },
    #[error("token {token} at position {position} is outside the vocabulary of {vocab}")]
    TokenOutOfRange { token: u32, position: usize, vocab: usize },
    #[error("a chunk of {chunk} positions is outside 1 to {limit} (the sliding ring's margin plus one)")]
    ChunkSize { chunk: usize, limit: usize },
    #[error("cannot go back to position {to} from {position}: the sliding ring keeps only {margin} positions beyond its window")]
    Rewind { to: usize, position: usize, margin: usize },
    #[error("step at position {position} failed: {source}")]
    Gpu { position: usize, source: GpuError },
}

/// Which positions of a prompt pass return logits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Logits {
    /// Only the last position's (what generation needs; about 1 MB).
    Last,
    /// Every position's (tests and the quality harness; vocabulary times positions of 32-bit values).
    All,
}

pub struct Decoder<'a> {
    gpu: &'a Gpu,
    kernels: &'a Kernels,
    weights: &'a Weights,
    layers: Vec<Layer<'a>>,
    arena: Arena,
    scratch: Scratch,
    hidden: [Region; 2],
    normed: Region,
    logits: Region,
    embed_offset: usize,
    /// The kernels for the tied table's type: the embedding lookup and the logits product.
    gather: &'static str,
    project: &'static str,
    norm_offset: usize,
    context: usize,
    margin: usize,
    position: usize,
}

impl<'a> Decoder<'a> {
    pub fn new(gpu: &'a Gpu, kernels: &'a Kernels, weights: &'a Weights, options: DecoderOptions) -> Result<Self, DecoderError> {
        let c = &weights.config;
        let embed = weights.tensor("token_embd.weight").ok_or_else(|| DecoderError::MissingTensor("token_embd.weight".into()))?;
        // the tied table is Q4_0 (the tiny-q40 model) or Q6_K (the pinned file and tiny-q6k): the gather and the logits
        // product each have a kernel per type
        let (gather, project) = match embed.info.kind {
            GgmlType::Q4_0 => ("embed_q4_0", "matvec_q4_0_f32"),
            GgmlType::Q6K => ("embed_q6_k", "matvec_q6_k_f32"),
            kind => return Err(DecoderError::UnsupportedProjection { kind }),
        };
        let norm = weights.tensor("output_norm.weight").ok_or_else(|| DecoderError::MissingTensor("output_norm.weight".into()))?;
        let plan = KvPlan::new(c, options.context, options.margin);
        if let Some(budget) = options.budget {
            plan.check(budget)?; // before any allocation
        }
        let ring = plan.ring();
        let layers = c
            .layer_kinds
            .iter()
            .enumerate()
            .map(|(i, kind)| {
                let capacity = match kind {
                    LayerKind::Sliding => ring.capacity(),
                    LayerKind::Global => options.context,
                };
                Layer::new(gpu, kernels, weights, i, capacity)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut arena = Arena::new(gpu, ARENA_BYTES)?;
        let scratch = Scratch::new(&mut arena, c)?;
        let h = c.hidden as usize;
        let hidden = [arena.f16(h)?, arena.f16(h)?];
        let normed = arena.f16(h)?;
        let logits = arena.f32(c.vocab as usize)?;
        Ok(Self { gpu, kernels, weights, layers, arena, scratch, hidden, normed, logits, embed_offset: embed.offset, gather, project, norm_offset: norm.offset, context: options.context, margin: options.margin, position: 0 })
    }

    /// Feed one token at the next position; the 32-bit, soft-capped logits for the token after it. A failed step
    /// leaves the position where it was.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>, StepError> {
        let position = self.position;
        let c = &self.weights.config;
        if position >= self.context {
            return Err(StepError::PastContext { position, context: self.context });
        }
        if token as u64 >= c.vocab {
            return Err(StepError::TokenOutOfRange { token, position, vocab: c.vocab as usize });
        }
        let (h, vocab) = (c.hidden as usize, c.vocab as usize);
        let (w, a, k) = (self.weights.buffer(), self.arena.buffer(), self.kernels);
        let fail = |source| StepError::Gpu { position, source };
        let mut cmds = self.gpu.commands().map_err(fail)?;
        cmds.dispatch(
            k.get(self.gather),
            &[Arg::At(w, self.embed_offset), Arg::U32(token), Arg::At(a, self.hidden[0].offset), Arg::U32(h as u32), Arg::F32((h as f32).sqrt())],
            Grid::elements(h),
        );
        let mut at = 0;
        for (index, layer) in self.layers.iter().enumerate() {
            tracing::trace!(target: "oxygen::model", layer = index, position, "layer encoded");
            layer.encode(&mut cmds, &self.arena, &self.scratch, self.hidden[at], self.hidden[1 - at], position);
            at = 1 - at;
        }
        cmds.dispatch(
            k.get("rmsnorm_f16"),
            &[Arg::At(a, self.hidden[at].offset), Arg::At(w, self.norm_offset), Arg::At(a, self.normed.offset), Arg::U32(h as u32), Arg::F32(c.rms_eps as f32), Arg::U32(1)],
            Grid::per_row(1),
        );
        cmds.dispatch(
            k.get(self.project),
            &[Arg::At(w, self.embed_offset), Arg::At(a, self.normed.offset), Arg::At(a, self.logits.offset), Arg::U32(vocab as u32), Arg::U32(h as u32)],
            if self.project == "matvec_q6_k_f32" { Grid::q6k_rows(vocab) } else { Grid::simd_rows(vocab) },
        );
        cmds.dispatch(
            k.get("softcap_f32"),
            &[Arg::At(a, self.logits.offset), Arg::U32(vocab as u32), Arg::F32(c.final_logit_softcap as f32)],
            Grid::elements(vocab),
        );
        cmds.finish().map_err(fail)?;
        self.position += 1;
        Ok(self.arena.read_f32(self.logits))
    }

    /// The prompt pass: feed `tokens` at the next positions in chunks of up to `chunk` positions, each chunk one
    /// command buffer with batched kernels (Spec §2, §5.1). The keys and values land in the same ring and global
    /// cache as the decode step's, so `step` continues from here. Returns the logits of the last position, or of
    /// every position. A chunk is at most the ring's margin plus one position (the chunk's own keys are written
    /// before attention reads, and must not overwrite what its first query still needs). A failure leaves the
    /// position after the last chunk that finished; a refusal before any work changes nothing.
    pub fn prefill(&mut self, tokens: &[u32], chunk: usize, logits: Logits) -> Result<Vec<Vec<f32>>, StepError> {
        let c = &self.weights.config;
        let limit = self.margin + 1;
        if chunk == 0 || chunk > limit {
            return Err(StepError::ChunkSize { chunk, limit });
        }
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        if self.position + tokens.len() > self.context {
            return Err(StepError::PastContext { position: self.position, context: self.context });
        }
        if let Some(&token) = tokens.iter().find(|&&t| t as u64 >= c.vocab) {
            return Err(StepError::TokenOutOfRange { token, position: self.position, vocab: c.vocab as usize });
        }
        let (h, vocab) = (c.hidden as usize, c.vocab as usize);
        let n_max = chunk.min(tokens.len());
        let position0 = self.position;
        let fail = |source| StepError::Gpu { position: position0, source };
        let logit_rows = if logits == Logits::All { n_max } else { 1 };
        let bytes = SpanScratch::bytes(c, n_max) + 3 * n_max * h * 2 + logit_rows * vocab * 4 + 256 * 16;
        let mut arena = Arena::new(self.gpu, bytes).map_err(fail)?;
        let scratch = SpanScratch::new(&mut arena, c, n_max).map_err(fail)?;
        let hidden = [arena.f16(n_max * h).map_err(fail)?, arena.f16(n_max * h).map_err(fail)?];
        let normed = arena.f16(n_max * h).map_err(fail)?;
        let out = arena.f32(logit_rows * vocab).map_err(fail)?;
        let mut result = Vec::new();
        let (w, a, k) = (self.weights.buffer(), arena.buffer(), self.kernels);
        let chunks: Vec<&[u32]> = tokens.chunks(chunk).collect();
        for (ci, part) in chunks.iter().enumerate() {
            let (n, start) = (part.len(), self.position);
            let fail = |source| StepError::Gpu { position: start, source };
            let mut cmds = self.gpu.commands().map_err(fail)?;
            for (i, &token) in part.iter().enumerate() {
                cmds.dispatch(
                    k.get(self.gather),
                    &[Arg::At(w, self.embed_offset), Arg::U32(token), Arg::At(a, hidden[0].offset + i * h * 2), Arg::U32(h as u32), Arg::F32((h as f32).sqrt())],
                    Grid::elements(h),
                );
            }
            let mut at = 0;
            for (index, layer) in self.layers.iter().enumerate() {
                tracing::trace!(target: "oxygen::model", layer = index, start, tokens = n, "layer encoded");
                layer.encode_span(&mut cmds, &arena, &scratch, hidden[at], hidden[1 - at], start, n);
                at = 1 - at;
            }
            let last_chunk = ci + 1 == chunks.len();
            // which rows get logits: all of them, or the last row of the last chunk
            let rows: Vec<usize> = match logits {
                Logits::All => (0..n).collect(),
                Logits::Last if last_chunk => vec![n - 1],
                Logits::Last => Vec::new(),
            };
            for (j, &i) in rows.iter().enumerate() {
                cmds.dispatch(
                    k.get("rmsnorm_f16"),
                    &[Arg::At(a, hidden[at].offset + i * h * 2), Arg::At(w, self.norm_offset), Arg::At(a, normed.offset + j * h * 2), Arg::U32(h as u32), Arg::F32(c.rms_eps as f32), Arg::U32(1)],
                    Grid::per_row(1),
                );
                cmds.dispatch(
                    k.get(self.project),
                    &[Arg::At(w, self.embed_offset), Arg::At(a, normed.offset + j * h * 2), Arg::At(a, out.offset + j * vocab * 4), Arg::U32(vocab as u32), Arg::U32(h as u32)],
                    if self.project == "matvec_q6_k_f32" { Grid::q6k_rows(vocab) } else { Grid::simd_rows(vocab) },
                );
            }
            if !rows.is_empty() {
                cmds.dispatch(
                    k.get("softcap_f32"),
                    &[Arg::At(a, out.offset), Arg::U32((rows.len() * vocab) as u32), Arg::F32(c.final_logit_softcap as f32)],
                    Grid::elements(rows.len() * vocab),
                );
            }
            cmds.finish().map_err(fail)?;
            self.position += n;
            if !rows.is_empty() {
                let all = arena.read_f32(Region { offset: out.offset, count: rows.len() * vocab });
                result.extend(all.chunks(vocab).map(|r| r.to_vec()));
            }
        }
        Ok(result)
    }

    /// The last step's final hidden vector before and after the output norm, as 16-bit floats (development: the
    /// drafter's inputs, plan task 29.4).
    pub fn last_hidden(&self) -> (Vec<u16>, Vec<u16>) {
        let h = self.weights.config.hidden as usize;
        let at = self.layers.len() % 2;
        (self.arena.buffer().read_at::<u16>(self.hidden[at].offset, h), self.arena.buffer().read_at::<u16>(self.normed.offset, h))
    }

    /// Kinds, key-value row widths and indexes of the layers, for the development dumps.
    pub fn layer_shapes(&self) -> Vec<(LayerKind, usize, usize)> {
        self.layers.iter().map(|l| (l.kind, l.dims.kv_heads, l.dims.head_dim)).collect()
    }

    /// Keys and values of one layer for positions `from..to` (development; see `Layer::read_cache`).
    pub fn read_cache(&self, layer: usize, from: usize, to: usize) -> (Vec<u16>, Vec<u16>) {
        self.layers[layer].read_cache(from, to)
    }

    /// The vocabulary size: the number of logits a step returns.
    pub fn vocab(&self) -> usize {
        self.weights.config.vocab as usize
    }

    /// Positions fed so far.
    pub fn len(&self) -> usize {
        self.position
    }

    pub fn is_empty(&self) -> bool {
        self.position == 0
    }

    /// Start a new sequence. Keys and values of the old one are never read again: attention only reads the
    /// slots of positions the new sequence has written.
    pub fn reset(&mut self) {
        self.position = 0;
    }

    /// Go back to position `to` and continue from there, keeping the keys and values of the positions before it
    /// (FR-93, Spec §7). Exact only while the sliding rings still hold the window before `to`, which they do when no
    /// more than `margin` positions are given up; a longer rollback is refused and changes nothing (the caller
    /// starts again from 0: plan §5, Phase 14).
    pub fn rewind(&mut self, to: usize) -> Result<(), StepError> {
        if to > self.position || self.position - to > self.margin {
            return Err(StepError::Rewind { to, position: self.position, margin: self.margin });
        }
        self.position = to;
        Ok(())
    }

    /// Go back to `to` whatever the rings hold: positions of the sliding layers inside the window may then be stale.
    /// Only the Phase 14 experiment uses it, to show what the shortcut of recomputing a stretch costs (plan §5).
    #[doc(hidden)]
    pub fn rewind_unchecked(&mut self, to: usize) {
        self.position = to.min(self.position);
    }

    /// Bytes allocated for keys and values, to compare with `KvPlan::bytes`.
    pub fn kv_bytes(&self) -> u64 {
        self.layers.iter().map(|l| l.cache_bytes() as u64).sum()
    }

    /// Put a deliberate fault in every layer (negative controls).
    #[cfg(feature = "negative-controls")]
    pub fn inject(&mut self, fault: super::layer::Fault) -> Result<(), GpuError> {
        for l in &mut self.layers {
            l.inject(self.gpu, fault)?;
        }
        Ok(())
    }
}
