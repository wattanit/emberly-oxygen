//! Development measurements for the speculative-decoding gate (plan Phase 29, tasks 29.3 and 29.4). Nothing here is
//! part of a chat: `dump` writes what Google's drafter needs of the target for a set of prompts to a directory
//! outside the repository, and `verify_cost` times a chunk of a few tokens against one decode step.

use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::chat::{render_ids, Message, RenderOptions, Role, Stops};
use crate::gpu::kernels::Kernels;
use crate::gpu::Gpu;
use crate::model::{Decoder, LayerKind, DecoderOptions, Logits, Weights};
use crate::{greedy, SpmTokenizer};

const MARGIN: usize = 1024;

fn bytes_of(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// One prompt of the dump: an id, a language label and the user's message.
pub struct DumpPrompt {
    pub id: String,
    pub language: String,
    pub text: String,
}

pub struct DumpOptions {
    pub model_dir: PathBuf,
    pub out: PathBuf,
    pub prompts: Vec<DumpPrompt>,
    pub max_new_tokens: usize,
}

/// For each prompt: the chat template's token IDs, then greedy generation through the decode path (the last prompt
/// token is fed as a step so its hidden vector is there too). Writes `<id>.json` (tokens and shapes) and `<id>.bin`
/// (16-bit little-endian floats in this order: the final hidden vector before the output norm and after it, for
/// every position from the last prompt token on; then the last sliding layer's keys and values and the last global
/// layer's, for every position fed).
pub fn dump(options: &DumpOptions, say: &mut dyn FnMut(String)) -> Result<(), String> {
    let gpu = Gpu::new().map_err(|e| e.to_string())?;
    let kernels = Kernels::new(&gpu).map_err(|e| e.to_string())?;
    let weights = Weights::load(&options.model_dir, &gpu).map_err(|e| e.to_string())?;
    let tokenizer = SpmTokenizer::load(&options.model_dir).map_err(|e| e.to_string())?;
    let stops = Stops::load(&options.model_dir, &tokenizer).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(&options.out).map_err(|e| format!("{}: {e}", options.out.display()))?;
    let mut decoder = Decoder::new(&gpu, &kernels, &weights, DecoderOptions { context: 4096, margin: MARGIN, budget: None }).map_err(|e| e.to_string())?;
    let shapes = decoder.layer_shapes();
    let last_global = shapes.iter().rposition(|s| s.0 == LayerKind::Global).ok_or("no global layer")?;
    let last_sliding = shapes.iter().rposition(|s| s.0 == LayerKind::Sliding).ok_or("no sliding layer")?;
    for prompt in &options.prompts {
        let messages = [Message { role: Role::User, content: prompt.text.clone(), reasoning: None }];
        let ids = render_ids(&tokenizer, &messages, RenderOptions { thinking: false, generation_prompt: true }).map_err(|e| e.to_string())?;
        let started = Instant::now();
        decoder.reset();
        if ids.len() > 1 {
            decoder.prefill(&ids[..ids.len() - 1], MARGIN + 1, Logits::Last).map_err(|e| e.to_string())?;
        }
        let mut tokens = ids.clone();
        let (mut pre, mut post) = (Vec::new(), Vec::new());
        let mut next = *ids.last().ok_or("empty prompt")?;
        loop {
            let logits = decoder.step(next).map_err(|e| e.to_string())?;
            let (a, b) = decoder.last_hidden();
            pre.extend(a);
            post.extend(b);
            let chosen = greedy(&logits);
            tokens.push(chosen);
            if stops.is_stop(chosen) || tokens.len() - ids.len() >= options.max_new_tokens {
                break;
            }
            next = chosen;
        }
        let fed = decoder.len();
        let (sk, sv) = decoder.read_cache(last_sliding, 0, fed);
        let (gk, gv) = decoder.read_cache(last_global, 0, fed);
        let mut bin = Vec::new();
        for part in [&pre, &post, &sk, &sv, &gk, &gv] {
            bin.extend(bytes_of(part));
        }
        std::fs::write(options.out.join(format!("{}.bin", prompt.id)), bin).map_err(|e| e.to_string())?;
        let header = serde_json::json!({
            "id": prompt.id, "language": prompt.language, "prompt_len": ids.len(), "tokens": tokens, "fed": fed,
            "hidden": weights.config.hidden, "hidden_positions": pre.len() / weights.config.hidden as usize,
            "sliding": {"layer": last_sliding, "kv_heads": shapes[last_sliding].1, "head_dim": shapes[last_sliding].2},
            "global": {"layer": last_global, "kv_heads": shapes[last_global].1, "head_dim": shapes[last_global].2},
        });
        std::fs::write(options.out.join(format!("{}.json", prompt.id)), serde_json::to_string(&header).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        say(format!("{}: {} prompt tokens, {} generated, {:.1} s", prompt.id, ids.len(), tokens.len() - ids.len(), started.elapsed().as_secs_f64()));
    }
    Ok(())
}

/// The prompts of a JSON file: a list of {"id", "language", "text"}.
pub fn read_prompts(path: &Path) -> Result<Vec<DumpPrompt>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let list: Vec<serde_json::Value> = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    let field = |v: &serde_json::Value, k: &str| v[k].as_str().map(str::to_owned).ok_or_else(|| format!("a prompt has no `{k}`"));
    list.iter().map(|v| Ok(DumpPrompt { id: field(v, "id")?, language: field(v, "language")?, text: field(v, "text")? })).collect()
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// The cost of verifying: at each of `positions` into the text of `text_ids`, the time of one decode step and of a
/// chunk of 2 to 8 real tokens through the prompt path, each repeated and cut back to the same position.
pub fn verify_cost(model_dir: &Path, text_ids: &[u32], positions: &[usize], say: &mut dyn FnMut(String)) -> Result<(), String> {
    let gpu = Gpu::new().map_err(|e| e.to_string())?;
    let kernels = Kernels::new(&gpu).map_err(|e| e.to_string())?;
    let weights = Weights::load(model_dir, &gpu).map_err(|e| e.to_string())?;
    let longest = positions.iter().copied().max().unwrap_or(0) + 64;
    if text_ids.len() < longest {
        return Err(format!("the text has {} tokens, {} are needed", text_ids.len(), longest));
    }
    let mut decoder = Decoder::new(&gpu, &kernels, &weights, DecoderOptions { context: longest + 64, margin: MARGIN, budget: None }).map_err(|e| e.to_string())?;
    for &p in positions {
        decoder.reset();
        decoder.prefill(&text_ids[..p], MARGIN + 1, Logits::Last).map_err(|e| e.to_string())?;
        let mut rows = Vec::new();
        for n in std::iter::once(1usize).chain(2..=8) {
            let mut times = Vec::new();
            for round in 0..12 {
                decoder.rewind(p).map_err(|e| e.to_string())?;
                let started = Instant::now();
                if n == 1 {
                    decoder.step(text_ids[p]).map_err(|e| e.to_string())?;
                } else {
                    decoder.prefill(&text_ids[p..p + n], MARGIN + 1, Logits::Last).map_err(|e| e.to_string())?;
                }
                if round >= 2 {
                    times.push(started.elapsed().as_secs_f64() * 1e3);
                }
            }
            rows.push((n, median(&mut times)));
        }
        let step = rows[0].1;
        say(format!("position {p}: decode step {step:.2} ms"));
        for (n, ms) in rows.iter().skip(1) {
            say(format!("  chunk of {n}: {ms:.2} ms = {:.2} steps", ms / step));
        }
    }
    Ok(())
}
