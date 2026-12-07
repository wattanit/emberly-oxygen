//! Running the engine on the stored prompts (task 11.2, 11.3): teacher-forced logits at the stored positions through
//! the prompt pass, the engine's own greedy continuation, and each layer's error from the reference's own input.

use std::path::Path;

use crate::gpu::kernels::Kernels;
use crate::gpu::{Arena, Gpu};
use crate::model::{Decoder, DecoderOptions, Layer, Logits, Scratch, Weights};

use super::measures::{tensor_error, TensorError};
use super::reference::{QualityError, ReferenceSet};

/// How the engine is set up for the run.
#[derive(Debug, Clone, Copy)]
pub struct Options {
    /// Positions the cache holds: at least the longest prompt followed by its continuation.
    pub context: usize,
    /// The sliding layers' ring margin; the prompt pass takes chunks of `margin + 1` positions (Spec §3.2).
    pub margin: usize,
    /// Bounds the caller gives the divergence tool (task 7.3); `None` leaves that part out of the report.
    pub bounds: Option<DivergenceBounds>,
}

/// What counts as "beyond" for the divergence tool. The harness has no bounds of its own (Requirements §11).
#[derive(Debug, Clone, Copy)]
pub struct DivergenceBounds {
    /// A position whose largest logit error is more than this.
    pub position: f64,
    /// A layer whose error, relative to its largest value, is more than this.
    pub layer: f64,
}

type DecoderHook<'a> = &'a dyn Fn(&mut Decoder);
type LayerHook<'a> = &'a dyn Fn(usize, &mut Layer, &Gpu);

/// Places where a caller changes the engine before it runs: the negative controls inject a fault here (Spec §17).
#[derive(Default, Clone, Copy)]
pub struct Hooks<'a> {
    /// Called on each decoder the run makes, before it computes.
    pub decoder: Option<DecoderHook<'a>>,
    /// Called on each layer of the per-layer pass, with its index, before it computes.
    pub layer: Option<LayerHook<'a>>,
}

pub struct EngineRun {
    /// Per prompt, the engine's logits at the stored positions (the rows of `ReferenceSet::rows`).
    pub logits: Vec<Vec<Vec<f32>>>,
    /// Per prompt, the engine's greedy tokens, as many as the stored continuation.
    pub continuations: Vec<Vec<u32>>,
    /// Per prompt with stored layer outputs, each layer's error when fed the reference's input.
    pub layers: Vec<Option<Vec<TensorError>>>,
}

fn engine(e: impl std::fmt::Display) -> QualityError {
    QualityError::Engine(e.to_string())
}

pub fn run_engine(model_dir: &Path, reference: &ReferenceSet, options: &Options, hooks: &Hooks) -> Result<EngineRun, QualityError> {
    let gpu = Gpu::new().map_err(engine)?;
    let kernels = Kernels::new(&gpu).map_err(engine)?;
    let weights = Weights::load(model_dir, &gpu).map_err(engine)?;
    let chunk = options.margin + 1;
    let new_decoder = || -> Result<Decoder, QualityError> {
        let mut d = Decoder::new(&gpu, &kernels, &weights, DecoderOptions { context: options.context, margin: options.margin, budget: None }).map_err(engine)?;
        if let Some(hook) = hooks.decoder {
            hook(&mut d);
        }
        Ok(d)
    };
    let mut run = EngineRun { logits: Vec::new(), continuations: Vec::new(), layers: Vec::new() };
    for (k, e) in reference.entries().iter().enumerate() {
        let need = e.prompt.len() + e.continuation.len();
        if need > options.context {
            return Err(QualityError::Engine(format!("prompt {} needs {need} positions and the context is {}", e.id, options.context)));
        }
        // the sequence the reference's rows predict from: the prompt and the continuation but its last token
        let mut sequence = e.prompt.clone();
        sequence.extend(&e.continuation[..e.continuation.len().saturating_sub(1)]);
        let wanted = reference.positions(k);
        let mut keep = vec![false; sequence.len()];
        for &p in &wanted {
            if p < keep.len() {
                keep[p] = true;
            }
        }
        let started = std::time::Instant::now();
        eprintln!("quality: prompt {} ({}, {} positions): start", e.id, e.category, need);
        let mut decoder = new_decoder()?;
        let mut rows = Vec::with_capacity(wanted.len());
        for (c, part) in sequence.chunks(chunk).enumerate() {
            let all = decoder.prefill(part, chunk, Logits::All).map_err(engine)?;
            rows.extend(all.into_iter().enumerate().filter(|(i, _)| keep[c * chunk + i]).map(|(_, r)| r));
        }
        run.logits.push(rows);

        // the engine's own greedy continuation: the prompt, then one token at a time
        let mut decoder = new_decoder()?;
        let mut logits = decoder.prefill(&e.prompt, chunk, Logits::Last).map_err(engine)?.pop().ok_or_else(|| engine("the prompt pass returned no logits"))?;
        let mut tokens = Vec::with_capacity(e.continuation.len());
        for t in 0..e.continuation.len() {
            let token = crate::greedy(&logits);
            tokens.push(token);
            if t + 1 < e.continuation.len() {
                logits = decoder.step(token).map_err(engine)?;
            }
        }
        run.continuations.push(tokens);

        run.layers.push(layer_errors(&gpu, &kernels, &weights, reference, k, hooks)?);
        eprintln!("quality: prompt {}: done in {:.1} s", e.id, started.elapsed().as_secs_f64());
    }
    Ok(run)
}

/// Each layer over prompt `k` token by token, fed the reference's output of the layer before it (the scaled embedding
/// for layer 0), so that an error is the layer's own and not an accumulation.
fn layer_errors(gpu: &Gpu, kernels: &Kernels, weights: &Weights, reference: &ReferenceSet, k: usize, hooks: &Hooks) -> Result<Option<Vec<TensorError>>, QualityError> {
    if reference.layer_rows(k, "layer0").is_none() {
        return Ok(None);
    }
    let h = weights.config.hidden as usize;
    let mut errors = Vec::new();
    for i in 0.. {
        let Some((n, want)) = reference.layer_rows(k, &format!("layer{i}")) else { break };
        let Some((_, inputs)) = reference.layer_rows(k, &if i == 0 { "embed".to_string() } else { format!("layer{}", i - 1) }) else {
            return Err(QualityError::Engine(format!("prompt {k}: the input of layer {i} is not stored")));
        };
        let mut arena = Arena::new(gpu, 8 << 20).map_err(engine)?;
        let scratch = Scratch::new(&mut arena, &weights.config).map_err(engine)?;
        let (input, output) = (arena.f16(h).map_err(engine)?, arena.f16(h).map_err(engine)?);
        let mut layer = Layer::new(gpu, kernels, weights, i, n).map_err(engine)?;
        if let Some(hook) = hooks.layer {
            hook(i, &mut layer, gpu);
        }
        let mut got = Vec::with_capacity(n * h);
        for p in 0..n {
            arena.write_f16(input, &inputs[p * h..(p + 1) * h]);
            let mut cmds = gpu.commands().map_err(engine)?;
            layer.encode(&mut cmds, &arena, &scratch, input, output, p);
            cmds.finish().map_err(engine)?;
            got.extend(arena.read_f16(output));
        }
        errors.push(tensor_error(&want, &got));
    }
    Ok(Some(errors))
}
