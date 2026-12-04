//! Chain speculative decoding (Spec §8, FR-70 to FR-78): a small drafter proposes `k` tokens and the
//! target checks them in one pass (`Session::verify`), so one target pass can commit several tokens.
//! The output is the target's own: greedy output is identical to the target alone (FR-73).

use std::path::Path;
use std::time::{Duration, Instant};

use crate::generate::{argmax, Stats};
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

fn check_configs(target: &crate::Config, drafter: &crate::Config) -> Result<(), Error> {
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
    sampling.validate()?;
    if sampling.temperature != 0.0 {
        return Err(Error::Rejected("sampled speculation is not available yet".into()));
    }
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
    let (ids, speculation, _) = speculate_ids(
        target,
        drafter,
        &prompt_ids,
        max_new_tokens,
        k,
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
    tracing::info!(
        rounds = speculation.rounds,
        proposed = speculation.proposed,
        accepted = speculation.accepted,
        target_passes = speculation.target_passes,
        "speculation summary"
    );
    Ok(SpeculativeGeneration { ids, stats, seed: None, speculation })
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
    let (ids, stats, _) = speculate_ids(target, drafter, prompt_ids, max_new_tokens, k, &mut |_| Ok(()), Some(&mut hook))?;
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
    on_token: &mut dyn FnMut(u32) -> Result<(), Error>,
    mut observe: Option<&mut dyn FnMut(&Session, &Session, &[u32])>,
) -> Result<(Vec<u32>, SpeculationStats, Duration), Error> {
    let vocab = target.config().vocab_size;
    let eos = target.config().eos_token_id;
    let mut stats = SpeculationStats::default();
    let begin = Instant::now();
    let mut t = target.session(false);
    let mut d = drafter.session(false);
    let first = argmax(&t.prefill(prompt_ids, Logits::Last)?);
    d.prefill(prompt_ids, Logits::Last)?;
    let first_at = begin.elapsed();
    let mut seq: Vec<u32> = prompt_ids.to_vec();
    seq.push(first);
    on_token(first)?;
    let mut generated = 1;
    let mut done = first == eos || generated == max_new_tokens;
    while !done {
        let n = seq.len();
        let k_r = k.min(max_new_tokens - generated - 1);
        // The drafter catches up with the committed tokens, then proposes.
        let mut proposals = Vec::with_capacity(k_r);
        if k_r > 0 {
            let mut logits = Vec::new();
            for i in d.cache_len()..n {
                logits = d.step(seq[i])?;
            }
            for i in 0..k_r {
                let p = argmax(&logits);
                proposals.push(p);
                if i + 1 < k_r {
                    logits = d.step(p)?;
                }
            }
        }
        let mut input = Vec::with_capacity(k_r + 1);
        input.push(seq[n - 1]);
        input.extend_from_slice(&proposals);
        let rows = t.verify(&input)?;
        let choice = |r: usize| argmax(&rows[r * vocab..(r + 1) * vocab]);
        let accepted = proposals.iter().enumerate().take_while(|&(i, &p)| choice(i) == p).count();
        stats.rounds += 1;
        stats.target_passes += 1;
        stats.proposed += k_r;
        stats.accepted += accepted;
        let mut committed = proposals[..accepted].to_vec();
        committed.push(choice(accepted));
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generate::generate;
    use crate::test_models::{bigram_model, byte_tokenizer, formula_model, EOS};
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
                        let (ids, stats, _) = speculate_ids(&target, &drafter, &prompt, 30, k, &mut |t| { tokens.push(t); Ok(()) }, Some(&mut check)).unwrap();
                        assert_eq!(ids, tokens);
                        assert!(boundaries >= 1);
                        // And the tokens are the target's own.
                        let mut alone = target.session(false);
                        let logits = alone.prefill(&prompt, Logits::Last).unwrap();
                        let mut expected = vec![crate::generate::argmax(&logits)];
                        while expected.len() < 30 {
                            let logits = alone.step(*expected.last().unwrap()).unwrap();
                            expected.push(crate::generate::argmax(&logits));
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
        let run = |model: &Model| speculate_ids(model, &drafter, &prompt, 30, 4, &mut |_| Ok(()), None).map(|r| r.0);
        let expected = run(&clean).unwrap();
        let got = run(&faulty);
        assert!(got.map_or(true, |ids| ids != expected), "NoRollback passed S-14");
    }
}
