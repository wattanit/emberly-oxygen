//! Chain speculative decoding (Spec §8, FR-70 to FR-78): a small drafter proposes `k` tokens and the
//! target checks them in one pass (`Session::verify`), so one target pass can commit several tokens.
//! The output is the target's own: greedy output is identical to the target alone (FR-73).

use std::path::Path;
use std::time::{Duration, Instant};

use crate::legacy::generate::{argmax, Stats};
use crate::rng::Rng;
use crate::sampling::{distribution, pick};
use crate::{Error, Logits, Model, Sampling, Session, Tokenizer};

/// What a speculative run did (FR-81): rounds, proposals made and accepted, and target passes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SpeculationStats {
    pub rounds: usize,
    pub proposed: usize,
    pub accepted: usize,
    /// Calls of the verify pass; the prompt's pass is not counted (the first token is the prompt pass's).
    pub target_passes: usize,
    /// Tokens committed after the first.
    pub committed_after_first: usize,
}

impl SpeculationStats {
    /// Accepted proposals over proposals; `None` when nothing was proposed.
    pub fn acceptance_rate(&self) -> Option<f64> {
        (self.proposed > 0).then(|| self.accepted as f64 / self.proposed as f64)
    }

    /// Tokens committed after the first over target passes; `None` when there was no pass.
    pub fn tokens_per_pass(&self) -> Option<f64> {
        (self.target_passes > 0).then(|| self.committed_after_first as f64 / self.target_passes as f64)
    }
}

/// What [`generate_speculative`] returns: the target's token IDs, the timings of [`Stats`] and the
/// speculation statistics.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeculativeGeneration {
    pub ids: Vec<u32>,
    pub stats: Stats,
    /// The seed the draws used; `None` for greedy generation (FR-76).
    pub seed: Option<u64>,
    pub speculation: SpeculationStats,
}

/// The largest draft length accepted (FR-77, Spec §8).
pub const MAX_DRAFT_LENGTH: usize = 16;

fn mismatch(component: &str, drafter: impl std::fmt::Display, target: impl std::fmt::Display) -> Error {
    Error::Unsupported {
        component: component.into(),
        value: format!("the drafter has {drafter} and the target {target}: a token ID must mean the same to both"),
    }
}

pub(crate) fn check_configs(target: &crate::Config, drafter: &crate::Config) -> Result<(), Error> {
    if target.vocab_size != drafter.vocab_size {
        return Err(mismatch("vocab_size", drafter.vocab_size, target.vocab_size));
    }
    if target.eos_token_id != drafter.eos_token_id {
        return Err(mismatch("eos_token_id", drafter.eos_token_id, target.eos_token_id));
    }
    Ok(())
}

/// Accepts a drafter and a target as a pair only if a token ID means the same to both (FR-71, FR-12):
/// the tokenizer files are equal as parsed JSON, and the vocabulary sizes and end-of-sequence IDs are
/// equal. Reads files only; no weights are loaded.
pub fn check_pair(target_dir: &Path, drafter_dir: &Path) -> Result<(), Error> {
    let target = crate::Config::load(target_dir)?;
    let drafter = crate::Config::load(drafter_dir)?;
    check_configs(&target, &drafter)?;
    let read = |dir: &Path| -> Result<serde_json::Value, Error> {
        let path = dir.join("tokenizer.json");
        let text = std::fs::read_to_string(&path).map_err(|source| Error::Io { path: path.clone(), source })?;
        serde_json::from_str(&text).map_err(|e| Error::Malformed { path, reason: e.to_string() })
    };
    if read(target_dir)? != read(drafter_dir)? {
        return Err(mismatch("tokenizer", "a different tokenizer.json", "its own"));
    }
    Ok(())
}

/// Greedy chain speculation (FR-70, FR-73): see the module note. The request is checked before any
/// computation (FR-18, FR-77): the pair, the draft length, and both models' contexts.
#[allow(clippy::too_many_arguments)]
pub fn generate_speculative(
    target: &Model,
    drafter: &Model,
    tokenizer: &Tokenizer,
    prompt: &str,
    max_new_tokens: usize,
    sampling: &Sampling,
    k: usize,
    on_text: &mut dyn FnMut(&str),
) -> Result<SpeculativeGeneration, Error> {
    let start = Instant::now();
    let _generate = tracing::info_span!("generate").entered();
    sampling.validate()?;
    let seed = if sampling.temperature != 0.0 {
        Some(sampling.seed.ok_or_else(|| {
            Error::Rejected("sampling needs a seed so that the run can be replayed: set one".into())
        })?)
    } else {
        if sampling.top_k != 0 || sampling.top_p != 1.0 || sampling.repetition_penalty != 1.0 {
            tracing::warn!("temperature 0 is greedy selection: top-k, top-p and the repetition penalty are ignored");
        }
        None
    };
    let mut rng = seed.map(Rng::new);
    check_configs(target.config(), drafter.config())?;
    if k == 0 || k > MAX_DRAFT_LENGTH {
        return Err(Error::Rejected(format!("the draft length is {k}: it must be from 1 to {MAX_DRAFT_LENGTH}")));
    }
    let prompt_ids = tokenizer.encode(prompt)?;
    if prompt_ids.is_empty() {
        return Err(Error::Rejected("the prompt is empty: it encodes to no tokens".into()));
    }
    let needed = prompt_ids.len().saturating_add(max_new_tokens);
    for (model, name) in [(target, ""), (drafter, "draft model's ")] {
        let context = model.config().context_length;
        if needed > context {
            return Err(Error::Rejected(format!(
                "{} prompt tokens plus {max_new_tokens} new tokens exceed the {name}context length of {context}",
                prompt_ids.len()
            )));
        }
    }
    tracing::info!(prompt_tokens = prompt_ids.len(), max_new_tokens, "prompt encoded");
    if max_new_tokens == 0 {
        let stats = Stats {
            prompt_tokens: prompt_ids.len(),
            generated_tokens: 0,
            time_to_first_token: None,
            generation_time: Duration::ZERO,
        };
        return Ok(SpeculativeGeneration { ids: Vec::new(), stats, seed: None, speculation: SpeculationStats::default() });
    }
    let eos = target.config().eos_token_id;
    let mut decoder = tokenizer.stream_decoder();
    let mut first_token = None;
    let (ids, speculation, _) = speculate_core(
        target,
        drafter,
        &prompt_ids,
        max_new_tokens,
        k,
        rng.as_mut().map(|rng| (sampling, rng)),
        Some(tokenizer),
        &mut |id| {
            if first_token.is_none() {
                first_token = Some(start.elapsed());
            }
            if id != eos {
                let text = decoder.push(id)?;
                if !text.is_empty() {
                    on_text(&text);
                }
            }
            Ok(())
        },
        None,
    )?;
    let rest = decoder.finish();
    if !rest.is_empty() {
        on_text(&rest);
    }
    let first_token = first_token.unwrap_or_default();
    let stats = Stats {
        prompt_tokens: prompt_ids.len(),
        generated_tokens: ids.len(),
        time_to_first_token: Some(first_token),
        generation_time: start.elapsed() - first_token,
    };
    let ms = |d: Duration| format!("{:.3}", d.as_secs_f64() * 1000.0);
    let fixed = |r: Option<f64>| r.map_or("-".to_owned(), |r| format!("{r:.3}"));
    tracing::info!(
        prompt_tokens = stats.prompt_tokens,
        generated_tokens = stats.generated_tokens,
        stopped_at_eos = ids.last() == Some(&eos),
        time_to_first_token_ms = %ms(first_token),
        generation_ms = %ms(stats.generation_time),
        generation_tokens_per_s = %fixed(stats.generation_tokens_per_second()),
        draft_length = k,
        seed,
        rounds = speculation.rounds,
        proposed = speculation.proposed,
        accepted = speculation.accepted,
        target_passes = speculation.target_passes,
        acceptance = %fixed(speculation.acceptance_rate()),
        tokens_per_pass = %fixed(speculation.tokens_per_pass()),
        "run summary"
    );
    Ok(SpeculativeGeneration { ids, stats, seed, speculation })
}

/// A read-only view of a session's cache, for the tests of the rollback on real models.
#[doc(hidden)]
pub struct CacheView<'a>(&'a Session<'a>);

impl<'a> CacheView<'a> {
    pub(crate) fn new(session: &'a Session<'a>) -> Self {
        CacheView(session)
    }

    pub fn len(&self) -> usize {
        self.0.cache_len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn keys(&self, layer: usize) -> &[f32] {
        self.0.cache.keys(layer)
    }

    pub fn values(&self, layer: usize) -> &[f32] {
        self.0.cache.values(layer)
    }
}

/// Greedy speculation over token IDs with a hook at every round boundary: `observe` gets the target's
/// and the drafter's caches and the committed tokens (prompt included). For the tests (S-14, FR-74).
#[doc(hidden)]
pub fn speculate_observed(
    target: &Model,
    drafter: &Model,
    prompt_ids: &[u32],
    max_new_tokens: usize,
    k: usize,
    observe: &mut dyn FnMut(CacheView, CacheView, &[u32]),
) -> Result<(Vec<u32>, SpeculationStats), Error> {
    let mut hook = |t: &Session, d: &Session, seq: &[u32]| observe(CacheView(t), CacheView(d), seq);
    let (ids, stats, _) = speculate_ids(target, drafter, prompt_ids, max_new_tokens, k, None, &mut |_| Ok(()), Some(&mut hook))?;
    Ok((ids, stats))
}

/// The rounds over token IDs: returns the committed IDs and the statistics. `on_token` is called
/// with each committed token in order; `observe` at each round boundary with both sessions and the
/// committed sequence (prompt and generated), for the tests of the rollback (FR-74).
///
/// Round invariant: at its start the target's cache holds `n - 1` positions (`n` committed tokens,
/// prompt included, the last pending) and the drafter's at most `n - 1`. The drafter catches up and
/// proposes `k_r = min(k, remaining - 1)` tokens; the target scores the pending token and the
/// proposals in one pass; the longest matching prefix of `a` proposals is accepted and the target's
/// own token after it is committed too. Both caches then roll back to what was committed (FR-74).
pub(crate) fn speculate_ids(
    target: &Model,
    drafter: &Model,
    prompt_ids: &[u32],
    max_new_tokens: usize,
    k: usize,
    sampled: Option<(&Sampling, &mut Rng)>,
    on_token: &mut dyn FnMut(u32) -> Result<(), Error>,
    observe: Option<&mut dyn FnMut(&Session, &Session, &[u32])>,
) -> Result<(Vec<u32>, SpeculationStats, Duration), Error> {
    speculate_core(target, drafter, prompt_ids, max_new_tokens, k, sampled, None, on_token, observe)
}

/// [`speculate_ids`] with the tokenizer that gives the round events' text (FR-81); it is read only at
/// debug level and feeds nothing back (S-8).
#[allow(clippy::too_many_arguments)]
pub(crate) fn speculate_core(
    target: &Model,
    drafter: &Model,
    prompt_ids: &[u32],
    max_new_tokens: usize,
    k: usize,
    mut sampled: Option<(&Sampling, &mut Rng)>,
    tokenizer: Option<&Tokenizer>,
    on_token: &mut dyn FnMut(u32) -> Result<(), Error>,
    mut observe: Option<&mut dyn FnMut(&Session, &Session, &[u32])>,
) -> Result<(Vec<u32>, SpeculationStats, Duration), Error> {
    let vocab = target.config().vocab_size;
    let eos = target.config().eos_token_id;
    let (accept_all, residual_from_target) = (target.accepts_all(), target.residual_from_target());
    let mut stats = SpeculationStats::default();
    let begin = Instant::now();
    let mut t = target.session(false);
    let mut d = drafter.session(false);
    let first_logits = t.prefill(prompt_ids, Logits::Last)?;
    // The first token is the target's own choice, with one draw when sampling (Spec §8, FR-40).
    let first = match sampled.as_mut() {
        None => argmax(&first_logits),
        Some((s, rng)) => pick(&distribution(&first_logits, prompt_ids, s)?, rng.next_f64()).0 as u32,
    };
    d.prefill(prompt_ids, Logits::Last)?;
    let first_at = begin.elapsed();
    let mut seq: Vec<u32> = prompt_ids.to_vec();
    seq.push(first);
    on_token(first)?;
    let mut generated = 1;
    let mut done = first == eos || generated == max_new_tokens;
    while !done {
        let n = seq.len();
        let round_start = Instant::now();
        let _round = tracing::debug_span!("round", n = stats.rounds + 1).entered();
        let k_r = k.min(max_new_tokens - generated - 1);
        // The drafter catches up with the committed tokens, then proposes (sampled: k_r draws, in order).
        let mut proposals = Vec::with_capacity(k_r);
        let mut drafter_distributions = Vec::new();
        if k_r > 0 {
            let mut logits = Vec::new();
            for i in d.cache_len()..n {
                let _step = tracing::debug_span!("step", pos = i).entered();
                logits = d.step(seq[i])?;
            }
            let mut context = seq.clone();
            for i in 0..k_r {
                let p = match sampled.as_mut() {
                    None => argmax(&logits),
                    Some((s, rng)) => {
                        let p = distribution(&logits, &context, s)?;
                        let x = pick(&p, rng.next_f64()).0 as u32;
                        drafter_distributions.push(p);
                        x
                    }
                };
                proposals.push(p);
                context.push(p);
                if i + 1 < k_r {
                    let _step = tracing::debug_span!("step", pos = n + i).entered();
                    logits = d.step(p)?;
                }
            }
        }
        let mut input = Vec::with_capacity(k_r + 1);
        input.push(seq[n - 1]);
        input.extend_from_slice(&proposals);
        let rows = {
            let _verify = tracing::debug_span!("verify", rows = input.len()).entered();
            t.verify(&input)?
        };
        let row = |r: usize| &rows[r * vocab..(r + 1) * vocab];
        let (accepted, own) = match sampled.as_mut() {
            None => {
                let accepted = proposals.iter().enumerate().take_while(|&(i, &p)| argmax(row(i)) == p).count();
                (accepted, argmax(row(accepted)))
            }
            Some((s, rng)) => {
                // Accept in order; the first rejection ends the examination and gives the round's token.
                let mut context = seq.clone();
                let mut accepted = 0;
                let mut own = None;
                for (j, &x) in proposals.iter().enumerate() {
                    let q = distribution(row(j), &context, s)?;
                    match accept_or_reject(&drafter_distributions[j], &q, x, rng, accept_all, residual_from_target) {
                        Verdict::Accepted => {
                            accepted += 1;
                            context.push(x);
                        }
                        Verdict::Rejected(token) => {
                            own = Some(token);
                            break;
                        }
                    }
                }
                let own = match own {
                    Some(token) => token,
                    None => {
                        let q = distribution(row(k_r), &context, s)?;
                        pick(&q, rng.next_f64()).0 as u32
                    }
                };
                (accepted, own)
            }
        };
        stats.rounds += 1;
        stats.target_passes += 1;
        stats.proposed += k_r;
        stats.accepted += accepted;
        if let (Some(tokenizer), true) = (tokenizer, tracing::enabled!(tracing::Level::DEBUG)) {
            let text = |ids: &[u32]| tokenizer.decode(ids).unwrap_or_else(|e| e.to_string());
            let list = proposals.iter().map(|p| p.to_string()).collect::<Vec<_>>().join(",");
            tracing::debug!(
                proposals = %format_args!("[{list}]"),
                accepted,
                own,
                kind = if accepted < k_r { "correction" } else { "after_all_proposals" },
                round_ms = %format_args!("{:.3}", round_start.elapsed().as_secs_f64() * 1000.0),
                proposals_text = ?proposals.iter().map(|&p| text(&[p])).collect::<Vec<_>>(),
                own_text = ?text(&[own]),
                "round"
            );
        }
        let mut committed = proposals[..accepted].to_vec();
        committed.push(own);
        for token in committed {
            seq.push(token);
            generated += 1;
            stats.committed_after_first += 1;
            on_token(token)?;
            if token == eos || generated == max_new_tokens {
                done = true;
                break;
            }
        }
        if done {
            break;
        }
        // Roll both caches back to what was committed (FR-74).
        if !target.skips_rollback() {
            t.truncate(n + accepted);
        }
        d.truncate(d.cache_len().min(n + accepted));
        if let Some(observe) = observe.as_deref_mut() {
            observe(&t, &d, &seq);
        }
    }
    Ok((seq[prompt_ids.len()..].to_vec(), stats, first_at))
}

/// The probability of accepting a proposal `x`: `min(1, q(x) / p(x))`, in f64 (FR-75).
pub(crate) fn acceptance_probability(p: f64, q: f64) -> f64 {
    (q / p).min(1.0)
}

/// The residual distribution `max(0, q - p)` normalized, or `None` when its mass is 0 (FR-75).
pub(crate) fn residual(p: &[f64], q: &[f64]) -> Option<Vec<f64>> {
    let w: Vec<f64> = q.iter().zip(p).map(|(&q, &p)| (q - p).max(0.0)).collect();
    let mass: f64 = w.iter().sum();
    (mass > 0.0).then(|| w.iter().map(|x| x / mass).collect())
}

/// What the sampled step decided about one proposal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Verdict {
    Accepted,
    /// Rejected; the round's own token, drawn from the residual.
    Rejected(u32),
}

/// The sampled step for one proposal `x` drawn from `p` (FR-75, Spec §8 step 4): one uniform for the
/// acceptance and, on a rejection, one draw for the round's token. `accept_all` and
/// `residual_from_target` are the negative controls' faults (Spec §17).
pub(crate) fn accept_or_reject(
    p: &[f64],
    q: &[f64],
    proposal: u32,
    rng: &mut Rng,
    accept_all: bool,
    residual_from_target: bool,
) -> Verdict {
    let u = rng.next_f64();
    let x = proposal as usize;
    if accept_all || u < acceptance_probability(p[x], q[x]) {
        return Verdict::Accepted;
    }
    // A rejection: the round's token from the residual, or from q when the residual has no mass (the
    // two distributions are equal up to rounding) or under the fault.
    let from = match residual(p, q) {
        Some(r) if !residual_from_target => r,
        _ => q.to_vec(),
    };
    Verdict::Rejected(pick(&from, rng.next_f64()).0 as u32)
}

/// For the tests of S-15 (the step alone): `draws` times a proposal is drawn from `p`, accepted or
/// rejected against `q` and, on a rejection, replaced from the residual; the frequencies of the
/// committed tokens.
#[doc(hidden)]
pub fn speculative_step_counts(p: &[f64], q: &[f64], seed: u64, draws: u64) -> Vec<u64> {
    step_counts(p, q, seed, draws, false, false)
}

/// [`speculative_step_counts`] with the sampled step's faults, for the negative controls.
#[doc(hidden)]
#[cfg(feature = "negative-controls")]
pub fn speculative_step_counts_with_fault(p: &[f64], q: &[f64], seed: u64, draws: u64, fault: crate::Fault) -> Vec<u64> {
    step_counts(p, q, seed, draws, fault.accepts_all(), fault.residual_from_target())
}

fn step_counts(p: &[f64], q: &[f64], seed: u64, draws: u64, accept_all: bool, residual_from_target: bool) -> Vec<u64> {
    let mut rng = Rng::new(seed);
    let mut counts = vec![0u64; q.len()];
    for _ in 0..draws {
        let x = pick(p, rng.next_f64()).0 as u32;
        let committed = match accept_or_reject(p, q, x, &mut rng, accept_all, residual_from_target) {
            Verdict::Accepted => x,
            Verdict::Rejected(token) => token,
        };
        counts[committed as usize] += 1;
    }
    counts
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::legacy::generate::generate;
    use crate::legacy::test_models::{bigram_model, byte_tokenizer, formula_model, EOS};
    use crate::{Logits, Session};

    const CONTEXT: usize = 128;

    fn target_next(t: u32) -> u32 {
        (t * 5 + 3) % 250
    }

    /// Drafters over the byte vocabulary: agreeing on every token, on none, and on every other.
    fn drafter_next(kind: &str) -> Box<dyn Fn(u32) -> u32> {
        match kind {
            "same" => Box::new(target_next),
            "none" => Box::new(|t| (t * 5 + 4) % 250),
            "alternate" => Box::new(|t| if t % 2 == 0 { target_next(t) } else { (t * 5 + 4) % 250 }),
            other => panic!("{other}"),
        }
    }

    fn speculative(target: &Model, drafter: &Model, prompt: &str, max_new: usize, k: usize) -> (SpeculativeGeneration, Vec<String>) {
        let mut chunks = Vec::new();
        let g = generate_speculative(target, drafter, &byte_tokenizer(), prompt, max_new, &Sampling::default(), k, &mut |s| {
            chunks.push(s.to_owned())
        })
        .unwrap();
        assert!(chunks.iter().all(|c| !c.is_empty()), "on_text was called with an empty string: {chunks:?}");
        (g, chunks)
    }

    fn plain(target: &Model, prompt: &str, max_new: usize) -> (Vec<u32>, String) {
        let mut text = String::new();
        let g = generate(target, &byte_tokenizer(), prompt, max_new, &mut |s| text.push_str(s)).unwrap();
        (g.ids, text)
    }

    // FR-73, FR-78, S-14: greedy speculation commits the target's own tokens and streams its own text,
    // for every k from 1 to 8, for a drafter that agrees on every proposal, on none and on every
    // other (so both the all-accepted path and the rollback run), at every length around a round.
    #[test]
    fn s14_greedy_speculation_equals_greedy_generation() {
        let target = bigram_model(target_next, CONTEXT);
        for kind in ["same", "none", "alternate"] {
            let drafter = bigram_model(drafter_next(kind), CONTEXT);
            for k in 1..=8 {
                for prompt in ["a", "hello world", "xyz"] {
                    for max_new in [1, 2, 3, 5, 9, 17, 40] {
                        let (g, chunks) = speculative(&target, &drafter, prompt, max_new, k);
                        let (ids, text) = plain(&target, prompt, max_new);
                        assert_eq!(g.ids, ids, "{kind} k={k} {prompt:?} max={max_new}");
                        assert_eq!(chunks.concat(), text, "{kind} k={k} {prompt:?} max={max_new}");
                    }
                }
            }
        }
    }

    // FR-81: the statistics say what happened: a drafter that always agrees is always accepted, one that
    // never agrees never is, and one that agrees on every other token is in between.
    #[test]
    fn fr81_the_statistics_count_proposals_and_acceptances() {
        let target = bigram_model(target_next, CONTEXT);
        let rate = |kind: &str| {
            let drafter = bigram_model(drafter_next(kind), CONTEXT);
            let (g, _) = speculative(&target, &drafter, "hello", 41, 4);
            let s = g.speculation;
            assert_eq!(s.committed_after_first, 40, "{kind}");
            assert!(s.target_passes >= 1 && s.rounds == s.target_passes, "{kind}: {s:?}");
            assert!(s.accepted <= s.proposed, "{kind}: {s:?}");
            (s.acceptance_rate().unwrap(), s.tokens_per_pass().unwrap())
        };
        let (same, same_per_pass) = rate("same");
        assert_eq!(same, 1.0);
        assert!(same_per_pass > 4.0, "all accepted: k + 1 tokens a pass, fewer only at the end ({same_per_pass})");
        let (none, none_per_pass) = rate("none");
        assert_eq!(none, 0.0);
        assert_eq!(none_per_pass, 1.0, "nothing accepted: one token a pass");
        let (alternate, _) = rate("alternate");
        assert!(alternate > 0.0 && alternate < 1.0, "{alternate}");
    }

    // FR-78, FR-34: the end-of-sequence token inside an accepted prefix stops generation there: it is
    // committed and returned, its text is not emitted, and nothing after it is.
    #[test]
    fn fr78_the_end_of_sequence_token_inside_an_accepted_prefix_stops_the_run() {
        // a -> E0 -> B8 -> 81 -> b -> EOS: the Thai character, then the stop.
        let chain = |t: u32| match t {
            0x61 => 0xE0,
            0xE0 => 0xB8,
            0xB8 => 0x81,
            0x81 => 0x62,
            0x62 => EOS,
            other => other,
        };
        let target = bigram_model(chain, 64);
        for kind in ["same", "none"] {
            let drafter = if kind == "same" { bigram_model(chain, 64) } else { bigram_model(|t| t, 64) };
            for k in 1..=8 {
                let (g, chunks) = speculative(&target, &drafter, "a", 20, k);
                let (ids, text) = plain(&target, "a", 20);
                assert_eq!(g.ids, ids, "{kind} k={k}");
                assert_eq!(*g.ids.last().unwrap(), EOS);
                assert_eq!(chunks.concat(), text);
            }
        }
    }

    // FR-78: no more than the maximum is committed, even when a round could take more; a maximum of 0
    // computes nothing; k larger than the room left is cut to it.
    #[test]
    fn fr78_the_maximum_is_never_exceeded() {
        let target = bigram_model(target_next, CONTEXT);
        let drafter = bigram_model(target_next, CONTEXT);
        let (g, _) = speculative(&target, &drafter, "a", 0, 4);
        assert!(g.ids.is_empty() && g.speculation == SpeculationStats::default());
        for max_new in 1..=12 {
            let (g, _) = speculative(&target, &drafter, "a", max_new, 8);
            assert_eq!(g.ids.len(), max_new);
        }
        let (g, _) = speculative(&target, &drafter, "a", 1, 8);
        assert_eq!(g.speculation.target_passes, 0, "one token is the prompt pass's: no round");
    }

    // FR-18, FR-78: the request is judged against both models' contexts, naming the one that is hit; k of 0
    // is rejected; a pair that disagrees on the vocabulary is rejected before any computation.
    #[test]
    fn fr78_fr77_fr71_requests_that_cannot_run_are_rejected() {
        let target = bigram_model(target_next, 64);
        let short_drafter = bigram_model(target_next, 16);
        let err = generate_speculative(&target, &short_drafter, &byte_tokenizer(), "hello", 20, &Sampling::default(), 4, &mut |_| {}).unwrap_err();
        assert!(matches!(err, Error::Rejected(_)) && err.to_string().contains("draft"), "{err}");
        let err = generate_speculative(&short_drafter, &target, &byte_tokenizer(), "hello", 20, &Sampling::default(), 4, &mut |_| {}).unwrap_err();
        assert!(err.to_string().contains("context"), "{err}");
        let drafter = bigram_model(target_next, 64);
        for bad_k in [0usize, 17] {
            let err = generate_speculative(&target, &drafter, &byte_tokenizer(), "hello", 5, &Sampling::default(), bad_k, &mut |_| {}).unwrap_err();
            assert!(err.to_string().contains("draft length"), "k={bad_k}: {err}");
        }
        let other_vocab = formula_model(1, false, 1, 64);
        let err = generate_speculative(&target, &other_vocab, &byte_tokenizer(), "hello", 5, &Sampling::default(), 4, &mut |_| {}).unwrap_err();
        assert!(matches!(err, Error::Unsupported { .. }) && err.to_string().contains("vocab_size"), "{err}");
    }

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|v| v.to_bits()).collect()
    }

    // FR-74, S-14: at every round boundary the target's cache holds exactly the keys and values of a
    // run of the target alone over the committed tokens (all but the last, which is still pending),
    // and the drafter's holds a prefix of its own run's, never a rejected proposal. On models with real
    // attention and caches, in both weight formats, at 1 and 3 threads.
    #[test]
    fn fr74_both_caches_equal_the_non_speculative_runs_at_every_round_boundary() {
        for int8 in [false, true] {
            for threads in [1, 3] {
                let target = formula_model(1, int8, threads, 128);
                for drafter_seed in [1usize, 2, 3] {
                    // Seed 1 is the target itself (everything accepted); the others differ.
                    let drafter = formula_model(drafter_seed, int8, threads, 128);
                    for k in [1usize, 3, 8] {
                        let prompt: Vec<u32> = (0..9u32).map(|i| (i * 7 + 3) % 40).collect();
                        let mut boundaries = 0;
                        let mut check = |t: &Session, d: &Session, seq: &[u32]| {
                            boundaries += 1;
                            let n = seq.len();
                            let mut ref_t = target.session(false);
                            ref_t.prefill(&seq[..prompt.len()], Logits::Last).unwrap();
                            for &tok in &seq[prompt.len()..n - 1] {
                                ref_t.step(tok).unwrap();
                            }
                            assert_eq!(t.cache_len(), n - 1, "target length, int8={int8} k={k}");
                            let mut ref_d = drafter.session(false);
                            ref_d.prefill(&seq[..prompt.len()], Logits::Last).unwrap();
                            for &tok in &seq[prompt.len()..n - 1] {
                                ref_d.step(tok).unwrap();
                            }
                            assert!(d.cache_len() <= n - 1, "the drafter holds no more than the committed tokens");
                            for layer in 0..2 {
                                assert_eq!(bits(t.cache.keys(layer)), bits(ref_t.cache.keys(layer)), "target keys, layer {layer}");
                                assert_eq!(bits(t.cache.values(layer)), bits(ref_t.cache.values(layer)), "target values, layer {layer}");
                                let width = 16;
                                let held = d.cache_len() * width;
                                assert_eq!(bits(d.cache.keys(layer)), bits(&ref_d.cache.keys(layer)[..held]), "drafter keys, layer {layer}");
                                assert_eq!(bits(d.cache.values(layer)), bits(&ref_d.cache.values(layer)[..held]), "drafter values, layer {layer}");
                            }
                        };
                        let mut tokens = Vec::new();
                        let (ids, stats, _) = speculate_ids(&target, &drafter, &prompt, 30, k, None, &mut |t| { tokens.push(t); Ok(()) }, Some(&mut check)).unwrap();
                        assert_eq!(ids, tokens);
                        assert!(boundaries >= 1);
                        // And the tokens are the target's own.
                        let mut alone = target.session(false);
                        let logits = alone.prefill(&prompt, Logits::Last).unwrap();
                        let mut expected = vec![crate::legacy::generate::argmax(&logits)];
                        while expected.len() < 30 {
                            let logits = alone.step(*expected.last().unwrap()).unwrap();
                            expected.push(crate::legacy::generate::argmax(&logits));
                        }
                        assert_eq!(ids, expected, "int8={int8} threads={threads} drafter={drafter_seed} k={k}");
                        if drafter_seed == 1 {
                            assert_eq!(stats.accepted, stats.proposed, "the target drafting for itself is always accepted");
                        }
                    }
                }
            }
        }
    }

    // S-14's negative control (Spec §17): a target whose cache keeps the positions of rejected
    // proposals gives other tokens than the target alone, so the identity test must fail on it.
    #[cfg(feature = "negative-controls")]
    #[test]
    fn s14_fails_on_a_target_that_does_not_roll_back() {
        let clean = formula_model(1, false, 1, 128);
        let mut faulty = formula_model(1, false, 1, 128);
        faulty.inject_fault(crate::Fault::NoRollback);
        let drafter = formula_model(2, false, 1, 128);
        let prompt: Vec<u32> = (0..9u32).map(|i| (i * 7 + 3) % 40).collect();
        let run = |model: &Model| speculate_ids(model, &drafter, &prompt, 30, 4, None, &mut |_| Ok(()), None).map(|r| r.0);
        let expected = run(&clean).unwrap();
        let got = run(&faulty);
        assert!(got.map_or(true, |ids| ids != expected), "NoRollback passed S-14");
    }

    // ---- Phase 48: the round events (FR-81, Spec §14, S-8) -----------------------------------

    // FR-81, Spec §14: at debug level each round is a `round{n}` span inside `generate` with one event
    // (proposals, accepted, the round's own token and its kind: a correction when a proposal was
    // rejected, the token after all proposals otherwise, and the round's time); at info the run summary
    // names `k`, the seed and the statistics and no round event appears; and none of it changes the
    // tokens (S-8).
    #[test]
    fn fr81_each_round_logs_its_proposals_and_what_was_accepted() {
        use crate::test_log::collect;
        use tracing::Level;
        let target = bigram_model(target_next, CONTEXT);
        for (kind, corrections) in [("same", false), ("none", true), ("alternate", true)] {
            let drafter = bigram_model(drafter_next(kind), CONTEXT);
            let quiet = speculative(&target, &drafter, "ab", 20, 3).0;
            let (loud, events) = collect(Some(Level::DEBUG), || speculative(&target, &drafter, "ab", 20, 3).0);
            assert_eq!(loud.ids, quiet.ids, "{kind}: logging changed the tokens");
            let rounds: Vec<_> = events.iter().filter(|e| e.message() == "round").collect();
            assert_eq!(rounds.len(), loud.speculation.rounds, "{kind}");
            let mut accepted = 0;
            for (i, e) in rounds.iter().enumerate() {
                assert_eq!(e.path, vec!["generate".to_owned(), format!("round{{n={}}}", i + 1)], "{kind}");
                for name in ["proposals", "accepted", "own", "kind", "round_ms", "proposals_text", "own_text"] {
                    assert!(e.get(name).is_some(), "{kind}: {name} missing in {e:?}");
                }
                accepted += e.get("accepted").unwrap().parse::<usize>().unwrap();
            }
            assert_eq!(accepted, loud.speculation.accepted, "{kind}");
            let kinds: Vec<&str> = rounds.iter().map(|e| e.get("kind").unwrap()).collect();
            assert_eq!(kinds.iter().any(|k| k.contains("correction")), corrections, "{kind}: {kinds:?}");
            // Info: the summary and no round event.
            let (_, info) = collect(Some(Level::INFO), || speculative(&target, &drafter, "ab", 20, 3));
            assert!(info.iter().all(|e| e.message() != "round"), "{kind}");
            let summary = info.iter().find(|e| e.message() == "run summary").unwrap();
            assert_eq!(summary.get("draft_length"), Some("3"));
            assert_eq!(summary.get("rounds").unwrap().parse::<usize>().unwrap(), loud.speculation.rounds);
            assert_eq!(summary.get("accepted").unwrap().parse::<usize>().unwrap(), loud.speculation.accepted);
            assert_eq!(summary.get("seed"), None, "greedy has no seed");
        }
    }

    // ---- Phase 47: sampled speculation (FR-75, FR-76, S-15) -----------------------------------

    fn rng_with(seed: u64) -> Rng {
        Rng::new(seed)
    }

    // FR-75: the acceptance probability is min(1, q / p) in f64.
    #[test]
    fn fr75_the_acceptance_probability_is_min_of_one_and_the_ratio() {
        assert_eq!(acceptance_probability(0.5, 0.25), 0.5);
        assert_eq!(acceptance_probability(0.25, 0.5), 1.0);
        assert_eq!(acceptance_probability(0.4, 0.4), 1.0);
        assert_eq!(acceptance_probability(0.3, 0.0), 0.0);
    }

    // FR-75: the residual against hand-computed distributions.
    #[test]
    fn fr75_the_residual_is_the_positive_part_of_q_minus_p_normalized() {
        // p = .1 .2 .7, q = .4 .4 .2: q - p = .3 .2 -.5, positive part .3 .2 0, mass .5.
        let r = residual(&[0.1, 0.2, 0.7], &[0.4, 0.4, 0.2]).unwrap();
        assert!((r[0] - 0.6).abs() < 1e-12 && (r[1] - 0.4).abs() < 1e-12 && r[2] == 0.0, "{r:?}");
        // q zero where p is not: the residual is q itself.
        assert_eq!(residual(&[1.0, 0.0], &[0.0, 1.0]).unwrap(), vec![0.0, 1.0]);
        // p = .5 .3 .2, q = .2 .3 .5: only the last token is above.
        assert_eq!(residual(&[0.5, 0.3, 0.2], &[0.2, 0.3, 0.5]).unwrap(), vec![0.0, 0.0, 1.0]);
        // Equal distributions: no mass.
        assert_eq!(residual(&[0.25, 0.75], &[0.25, 0.75]), None);
    }

    // FR-75: p equal to q accepts always; q zero where p is not rejects always and replaces from q; a
    // residual with no mass draws from q; the acceptance frequency is min(1, q/p).
    #[test]
    fn fr75_the_step_accepts_and_rejects_as_the_rule_says() {
        let mut rng = rng_with(5);
        let p = [0.5, 0.3, 0.2];
        for _ in 0..2000 {
            let x = pick(&p, rng.next_f64()).0 as u32;
            assert_eq!(accept_or_reject(&p, &p, x, &mut rng, false, false), Verdict::Accepted);
        }
        for _ in 0..200 {
            assert_eq!(accept_or_reject(&[1.0, 0.0], &[0.0, 1.0], 0, &mut rng, false, false), Verdict::Rejected(1));
        }
        // p = .5 .5, q = .25 .75: proposal 0 is accepted with probability .5, proposal 1 always; a
        // rejection of 0 is replaced by 1 (the residual is the point mass on 1).
        let (p, q) = ([0.5, 0.5], [0.25, 0.75]);
        let mut accepted = 0;
        for _ in 0..20000 {
            match accept_or_reject(&p, &q, 0, &mut rng, false, false) {
                Verdict::Accepted => accepted += 1,
                Verdict::Rejected(t) => assert_eq!(t, 1),
            }
        }
        assert!((9700..=10300).contains(&accepted), "{accepted} of 20000 at probability .5");
        assert_eq!(accept_or_reject(&p, &q, 1, &mut rng, false, false), Verdict::Accepted);
    }

    // FR-76: one uniform for the acceptance, and one more draw only on a rejection.
    #[test]
    fn fr76_the_step_draws_one_uniform_and_a_second_only_on_a_rejection() {
        let next_after = |draws: usize, seed: u64| {
            let mut r = rng_with(seed);
            (0..draws).for_each(|_| {
                r.next_f64();
            });
            r.next_u64()
        };
        let mut rng = rng_with(9);
        let v = accept_or_reject(&[0.5, 0.5], &[0.5, 0.5], 0, &mut rng, false, false);
        assert_eq!(v, Verdict::Accepted);
        assert_eq!(rng.next_u64(), next_after(1, 9), "an acceptance consumes one draw");
        let mut rng = rng_with(9);
        let v = accept_or_reject(&[1.0, 0.0], &[0.0, 1.0], 0, &mut rng, false, false);
        assert_eq!(v, Verdict::Rejected(1));
        assert_eq!(rng.next_u64(), next_after(2, 9), "a rejection consumes two");
    }

    fn top_k(k: usize, seed: u64) -> Sampling {
        Sampling { temperature: 1.0, top_k: k, top_p: 1.0, repetition_penalty: 1.0, seed: Some(seed) }
    }

    /// The reference of the draw order (Spec §8, FR-76), written independently of the engine: every
    /// distribution from a fresh `prefill` of the whole context, the draws taken in the stated order.
    /// Returns the tokens and the generator's next output.
    fn naive_sampled(target: &Model, drafter: &Model, prompt: &[u32], max_new: usize, k: usize, s: &Sampling) -> (Vec<u32>, u64) {
        let mut rng = Rng::new(s.seed.unwrap());
        let dist = |model: &Model, ctx: &[u32]| {
            let logits = model.session(false).prefill(ctx, Logits::Last).unwrap();
            distribution(&logits, ctx, s).unwrap()
        };
        let draw = |rng: &mut Rng, d: &[f64]| {
            let u = rng.next_f64();
            let mut sum = 0.0;
            for (i, &x) in d.iter().enumerate() {
                sum += x;
                if sum > u {
                    return i as u32;
                }
            }
            d.iter().rposition(|&x| x > 0.0).unwrap() as u32
        };
        let mut seq = prompt.to_vec();
        let first = draw(&mut rng, &dist(target, &seq));
        seq.push(first);
        let mut generated = 1;
        while generated < max_new {
            let k_r = k.min(max_new - generated - 1);
            let mut ctx = seq.clone();
            let (mut proposals, mut ps) = (Vec::new(), Vec::new());
            for _ in 0..k_r {
                let p = dist(drafter, &ctx);
                let x = draw(&mut rng, &p);
                ctx.push(x);
                proposals.push(x);
                ps.push(p);
            }
            let mut ctx = seq.clone();
            let mut committed = Vec::new();
            let mut own = None;
            for j in 0..k_r {
                let q = dist(target, &ctx);
                let x = proposals[j] as usize;
                let u = rng.next_f64();
                if u < (q[x] / ps[j][x]).min(1.0) {
                    committed.push(proposals[j]);
                    ctx.push(proposals[j]);
                } else {
                    let w: Vec<f64> = q.iter().zip(&ps[j]).map(|(a, b)| (a - b).max(0.0)).collect();
                    let mass: f64 = w.iter().sum();
                    let d: Vec<f64> = if mass > 0.0 { w.iter().map(|x| x / mass).collect() } else { q };
                    own = Some(draw(&mut rng, &d));
                    break;
                }
            }
            let own = own.unwrap_or_else(|| {
                let q = dist(target, &ctx);
                draw(&mut rng, &q)
            });
            committed.push(own);
            for t in committed {
                seq.push(t);
                generated += 1;
                if generated == max_new {
                    break;
                }
            }
        }
        (seq[prompt.len()..].to_vec(), rng.next_u64())
    }

    // FR-76, Spec §8: the draws are consumed in the stated order: the first token's, then per round the
    // proposals', one uniform for each proposal examined and the round's own token's. The tokens and
    // the generator's state at the end equal an independent hand-written reference's, for several
    // seeds, draft lengths and maxima, in both weight formats.
    #[test]
    fn fr76_the_draw_order_equals_the_hand_written_trace() {
        let prompt: Vec<u32> = (0..6u32).map(|i| (i * 7 + 3) % 40).collect();
        for int8 in [false, true] {
            let target = formula_model(1, int8, 1, 64);
            let drafter = formula_model(2, int8, 1, 64);
            for seed in 1..=6u64 {
                for k in [1usize, 2, 3, 5] {
                    for max_new in [1usize, 2, 7, 14] {
                        let s = top_k(6, seed);
                        let mut rng = Rng::new(seed);
                        let (ids, _, _) = speculate_ids(&target, &drafter, &prompt, max_new, k, Some((&s, &mut rng)), &mut |_| Ok(()), None).unwrap();
                        let (expected, next) = naive_sampled(&target, &drafter, &prompt, max_new, k, &s);
                        assert_eq!(ids, expected, "int8={int8} seed={seed} k={k} max={max_new}");
                        assert_eq!(rng.next_u64(), next, "draws consumed, int8={int8} seed={seed} k={k} max={max_new}");
                    }
                }
            }
        }
    }

    fn sampled_ids(target: &Model, drafter: &Model, k: usize, seed: u64) -> Vec<u32> {
        let prompt: Vec<u32> = (0..6u32).map(|i| (i * 7 + 3) % 40).collect();
        let s = top_k(8, seed);
        let mut rng = Rng::new(seed);
        speculate_ids(target, drafter, &prompt, 30, k, Some((&s, &mut rng)), &mut |_| Ok(()), None).unwrap().0
    }

    // FR-76: the same seed, drafter, target, prompt, settings and k give the same tokens at every thread
    // count, in both weight formats; another k is allowed to give other tokens (and does here).
    #[test]
    fn fr76_a_seeded_run_replays_at_every_thread_count_and_k_changes_the_draw_order() {
        for int8 in [false, true] {
            for k in [1usize, 4] {
                let expected = sampled_ids(&formula_model(1, int8, 1, 64), &formula_model(2, int8, 1, 64), k, 11);
                for threads in [2, 3, 16] {
                    let got = sampled_ids(&formula_model(1, int8, threads, 64), &formula_model(2, int8, threads, 64), k, 11);
                    assert_eq!(got, expected, "int8={int8} k={k} threads={threads}");
                }
            }
        }
        let (t, d) = (formula_model(1, false, 1, 64), formula_model(2, false, 1, 64));
        let runs: Vec<Vec<u32>> = [1usize, 2, 3, 4].iter().map(|&k| sampled_ids(&t, &d, k, 11)).collect();
        assert!(runs.iter().any(|r| r != &runs[0]), "k did not change the tokens at all: the draw order may not depend on k");
    }

    // FR-81: sampled runs count proposals and acceptances too; a drafter equal to the target is
    // accepted on every proposal.
    #[test]
    fn fr81_a_sampled_drafter_equal_to_the_target_is_always_accepted() {
        let target = formula_model(1, false, 1, 64);
        let prompt: Vec<u32> = (0..6u32).map(|i| (i * 7 + 3) % 40).collect();
        let s = top_k(8, 3);
        let mut rng = Rng::new(3);
        let (ids, stats, _) = speculate_ids(&target, &target, &prompt, 30, 4, Some((&s, &mut rng)), &mut |_| Ok(()), None).unwrap();
        assert_eq!(ids.len(), 30);
        assert!(stats.proposed > 0 && stats.accepted == stats.proposed, "{stats:?}");
    }

    // ---- S-15: the step alone on tiny distributions (a sanity check, 20,000 draws) -------------

    /// Three-token hand-made cases: (p, q). The first two have a full residual, the third a drafter that
    /// proposes a token the target never emits, the fourth two near-equal distributions.
    fn tiny_cases() -> Vec<(Vec<f64>, Vec<f64>)> {
        vec![
            (vec![0.7, 0.2, 0.1], vec![0.1, 0.3, 0.6]),
            (vec![0.25, 0.25, 0.25, 0.25], vec![0.5, 0.3, 0.15, 0.05]),
            (vec![0.5, 0.5, 0.0], vec![0.0, 0.2, 0.8]),
            (vec![0.34, 0.33, 0.33], vec![0.33, 0.34, 0.33]),
        ]
    }

    const STEP_DRAWS: u64 = 20_000;

    // S-15, the step alone: a proposal drawn from p, accepted or rejected against q and replaced from the
    // residual commits tokens with q's frequencies.
    #[test]
    fn s15_the_step_alone_follows_q_on_tiny_distributions() {
        for (p, q) in tiny_cases() {
            let counts = speculative_step_counts(&p, &q, 20241204, STEP_DRAWS);
            let (stat, df) = chi_square(&counts, &q);
            println!("S-15 step {p:?} {q:?}: chi-square {stat:.1} over {df} degrees of freedom, limit {:.1}", limit(df));
            assert!(stat <= limit(df), "chi-square {stat} over {df} degrees of freedom exceeds {} for q = {q:?}", limit(df));
        }
    }

    // S-15's negative controls on the step alone: with AcceptAll and with ResidualFromTarget at least one
    // case is over its limit, and a fault is never invisible to the whole set (the clean step passes above).
    #[cfg(feature = "negative-controls")]
    #[test]
    fn s15_the_step_alone_fails_on_accept_all_and_on_a_residual_from_the_target() {
        for fault in [crate::Fault::AcceptAll, crate::Fault::ResidualFromTarget] {
            let mut caught = 0;
            for (p, q) in tiny_cases() {
                let counts = speculative_step_counts_with_fault(&p, &q, 20241204, STEP_DRAWS, fault);
                let (stat, df) = chi_square(&counts, &q);
                println!("S-15 step under {fault:?} {p:?} {q:?}: chi-square {stat:.1} over {df} degrees of freedom, limit {:.1}", limit(df));
                caught += usize::from(!(stat <= limit(df)));
            }
            assert!(caught >= 2, "{fault:?} was caught in only {caught} of 4 cases");
        }
    }

    // ---- S-15: the whole generations --------------------------------------------------------

    /// Chi-square statistic and degrees of freedom, as S-10's (the tokens pooled in index order until each
    /// bin expects at least 5; the tail joins the last bin; zero probability must draw 0).
    fn chi_square(counts: &[u64], probs: &[f64]) -> (f64, usize) {
        let n: u64 = counts.iter().sum();
        let mut bins: Vec<(f64, f64)> = Vec::new();
        let (mut expected, mut observed) = (0.0, 0.0);
        for (c, p) in counts.iter().zip(probs) {
            if *p == 0.0 {
                if *c > 0 {
                    // A token of probability 0 was drawn: infinitely far from the distribution.
                    return (f64::INFINITY, 1);
                }
                continue;
            }
            expected += p * n as f64;
            observed += *c as f64;
            if expected >= 5.0 {
                bins.push((expected, observed));
                (expected, observed) = (0.0, 0.0);
            }
        }
        if expected > 0.0 {
            match bins.last_mut() {
                Some(last) => {
                    last.0 += expected;
                    last.1 += observed;
                }
                None => bins.push((expected, observed)),
            }
        }
        (bins.iter().map(|(e, o)| (o - e) * (o - e) / e).sum(), bins.len().saturating_sub(1))
    }

    fn limit(df: usize) -> f64 {
        df as f64 + 4.0 * (2.0 * df as f64).sqrt()
    }

    // Owner's directive 2026-12-04: S-15 is a sanity check, not a 200,000-draw exact test. The first token
    // is drawn from the prompt pass and a round of `k` 1 follows, so 3 tokens make one round.
    const GENERATIONS: u64 = 20_000;
    const LENGTH: usize = 3;

    /// The exact joint distribution of the target's own sampler over `LENGTH` tokens, from its logits,
    /// by enumeration: (sequences, probabilities).
    fn exact_joint(target: &Model, prompt: &[u32], s: &Sampling) -> (Vec<Vec<u32>>, Vec<f64>) {
        let mut sequences = vec![(Vec::<u32>::new(), 1.0f64)];
        for _ in 0..LENGTH {
            let mut next = Vec::new();
            for (seq, prob) in &sequences {
                let ctx: Vec<u32> = prompt.iter().chain(seq).copied().collect();
                let logits = target.session(false).prefill(&ctx, Logits::Last).unwrap();
                for (t, &p) in distribution(&logits, &ctx, s).unwrap().iter().enumerate() {
                    if p > 0.0 {
                        let mut extended = seq.clone();
                        extended.push(t as u32);
                        next.push((extended, prob * p));
                    }
                }
            }
            sequences = next;
        }
        sequences.sort_by(|a, b| a.0.cmp(&b.0));
        sequences.into_iter().unzip()
    }

    /// `GENERATIONS` generations of `LENGTH` tokens at `k` of 1 through the sampled round, judged against the
    /// target's exact joint distribution. Returns (statistic, degrees of freedom, generations outside the
    /// target's support: the statistic is taken over the others).
    fn whole_generations(target: &Model, drafter: &Model, fault_target: &Model) -> (f64, usize, u64) {
        let prompt: Vec<u32> = vec![3, 17, 29, 5];
        let s = top_k(8, 1);
        let (sequences, probs) = exact_joint(target, &prompt, &s);
        let mut counts = vec![0u64; sequences.len()];
        let mut rng = Rng::new(20241204);
        let mut outside = 0u64;
        for _ in 0..GENERATIONS {
            let (ids, _, _) =
                speculate_ids(fault_target, drafter, &prompt, LENGTH, 1, Some((&s, &mut rng)), &mut |_| Ok(()), None).unwrap();
            match sequences.binary_search(&ids) {
                Ok(at) => counts[at] += 1,
                Err(_) => outside += 1,
            }
        }
        let (stat, df) = chi_square(&counts, &probs);
        (stat, df, outside)
    }

    // S-15, whole generations (a sanity check): on tiny models whose distributions differ visibly, the
    // frequencies of the 3-token sequences (a round with a proposal, its acceptance or rejection and the
    // rollback in play) follow the target's exact joint distribution.
    #[test]
    fn s15_whole_generations_follow_the_targets_joint_distribution() {
        let target = formula_model(1, false, 1, 64);
        let drafter = formula_model(2, false, 1, 64);
        // The two differ visibly at the first position.
        let prompt: Vec<u32> = vec![3, 17, 29, 5];
        let s = top_k(8, 1);
        let at = |m: &Model| distribution(&m.session(false).prefill(&prompt, Logits::Last).unwrap(), &prompt, &s).unwrap();
        let (p, q) = (at(&drafter), at(&target));
        let tv: f64 = p.iter().zip(&q).map(|(a, b)| (a - b).abs()).sum::<f64>() / 2.0;
        assert!(tv > 0.2, "the tiny models must differ visibly: total variation {tv}");
        let (stat, df, outside) = whole_generations(&target, &drafter, &target);
        println!("S-15 whole generations: chi-square {stat:.1} over {df} degrees of freedom, limit {:.1}, {outside} outside the support", limit(df));
        assert_eq!(outside, 0, "generations outside the target's support");
        assert!(stat <= limit(df), "chi-square {stat} over {df} degrees of freedom exceeds {}", limit(df));
    }

    // S-15's negative controls: AcceptAll and ResidualFromTarget, injected into the target, make the
    // whole-generations test fail.
    #[cfg(feature = "negative-controls")]
    #[test]
    fn s15_whole_generations_fail_on_accept_all_and_on_a_residual_from_the_target() {
        let drafter = formula_model(2, false, 1, 64);
        for fault in [crate::Fault::AcceptAll, crate::Fault::ResidualFromTarget] {
            let clean = formula_model(1, false, 1, 64);
            let mut faulty = formula_model(1, false, 1, 64);
            faulty.inject_fault(fault);
            let (stat, df, outside) = whole_generations(&clean, &drafter, &faulty);
            println!("S-15 whole generations under {fault:?}: chi-square {stat:.1} over {df} degrees of freedom, limit {:.1}, {outside} outside the support", limit(df));
            assert!(outside > 0 || stat > limit(df), "{fault:?} passed: chi-square {stat} over {df} degrees of freedom, limit {}", limit(df));
        }
    }

    // FR-28, FR-76, FR-30: sampled speculation needs a seed, reports it, replays with it, streams the text
    // of the tokens it returns, and rejects invalid settings before any computation.
    #[test]
    fn fr76_generate_speculative_samples_with_a_reported_seed() {
        let target = formula_model(1, false, 1, 64);
        let drafter = formula_model(2, false, 1, 64);
        let tokenizer = byte_tokenizer();
        let run = |seed: Option<u64>, k: usize, t: f32| {
            let s = Sampling { temperature: t, top_k: 8, seed, ..Sampling::default() };
            let mut text = String::new();
            let g = generate_speculative(&target, &drafter, &tokenizer, "\u{3}\u{11}\u{1d}\u{5}", 20, &s, k, &mut |c| text.push_str(c));
            g.map(|g| (g, text))
        };
        let err = run(None, 4, 1.0).unwrap_err();
        assert!(matches!(err, Error::Rejected(_)) && err.to_string().contains("seed"), "{err}");
        let err = run(Some(1), 4, -1.0).unwrap_err();
        assert!(err.to_string().contains("temperature"), "{err}");
        let (a, text_a) = run(Some(7), 4, 1.0).unwrap();
        let (b, text_b) = run(Some(7), 4, 1.0).unwrap();
        assert_eq!(a.ids, b.ids);
        assert_eq!((a.seed, b.seed), (Some(7), Some(7)));
        assert_eq!(a.ids.len(), 20);
        assert_eq!(text_a, text_b);
        assert_eq!(text_a, tokenizer.decode(&a.ids).unwrap());
        assert!(a.speculation.proposed > 0 && a.speculation.target_passes > 0);
        // Temperature 0 is greedy whatever the seed: no seed is reported and the target's own tokens come.
        let (g, _) = run(Some(7), 4, 0.0).unwrap();
        assert_eq!(g.seed, None);
        assert_eq!(g.ids, plain(&target, "\u{3}\u{11}\u{1d}\u{5}", 20).0);
    }
}
