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
use super::layer::{Layer, LayerError, Scratch};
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
    #[error("the tied output projection `token_embd.weight` is {kind:?}, not Q4_0; the Q6_K kernel it would need waits for the owner's decision (plan §7 item 11)")]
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
    #[error("step at position {position} failed: {source}")]
    Gpu { position: usize, source: GpuError },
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
    norm_offset: usize,
    context: usize,
    position: usize,
}

impl<'a> Decoder<'a> {
    pub fn new(gpu: &'a Gpu, kernels: &'a Kernels, weights: &'a Weights, options: DecoderOptions) -> Result<Self, DecoderError> {
        let c = &weights.config;
        let embed = weights.tensor("token_embd.weight").ok_or_else(|| DecoderError::MissingTensor("token_embd.weight".into()))?;
        if embed.info.kind != GgmlType::Q4_0 {
            return Err(DecoderError::UnsupportedProjection { kind: embed.info.kind });
        }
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
        Ok(Self { gpu, kernels, weights, layers, arena, scratch, hidden, normed, logits, embed_offset: embed.offset, norm_offset: norm.offset, context: options.context, position: 0 })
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
            k.get("embed_q4_0"),
            &[Arg::At(w, self.embed_offset), Arg::U32(token), Arg::At(a, self.hidden[0].offset), Arg::U32(h as u32), Arg::F32((h as f32).sqrt())],
            Grid::elements(h),
        );
        let mut at = 0;
        for layer in &self.layers {
            layer.encode(&mut cmds, &self.arena, &self.scratch, self.hidden[at], self.hidden[1 - at], position);
            at = 1 - at;
        }
        cmds.dispatch(
            k.get("rmsnorm_f16"),
            &[Arg::At(a, self.hidden[at].offset), Arg::At(w, self.norm_offset), Arg::At(a, self.normed.offset), Arg::U32(h as u32), Arg::F32(c.rms_eps as f32), Arg::U32(1)],
            Grid::per_simd(1),
        );
        cmds.dispatch(
            k.get("matvec_q4_0_f32"),
            &[Arg::At(w, self.embed_offset), Arg::At(a, self.normed.offset), Arg::At(a, self.logits.offset), Arg::U32(vocab as u32), Arg::U32(h as u32)],
            Grid::simd_rows(vocab),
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
