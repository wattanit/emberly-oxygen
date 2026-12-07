//! Sampling settings and the sampler (Spec §8, FR-26 to FR-30).

use crate::rng::Rng;
use crate::Error;

/// How the next token is chosen (FR-26). The default is greedy (FR-29).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sampling {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub seed: Option<u64>,
}

impl Default for Sampling {
    fn default() -> Self {
        Sampling { temperature: 0.0, top_k: 0, top_p: 1.0, repetition_penalty: 1.0, seed: None }
    }
}

impl Sampling {
    /// Rejects an invalid value naming the option and the value (FR-30). A
    /// clamped value would run a different distribution from the one asked for.
    pub fn validate(&self) -> Result<(), Error> {
        let reject = |option: &str, value: f32, rule: &str| {
            Err(Error::Rejected(format!("invalid {option} {value}: {rule}")))
        };
        if !(self.temperature.is_finite() && self.temperature >= 0.0) {
            return reject("temperature", self.temperature, "must be a finite number, at least 0");
        }
        if !(self.top_p > 0.0 && self.top_p <= 1.0) {
            return reject("top-p", self.top_p, "must be greater than 0 and at most 1");
        }
        if !(self.repetition_penalty.is_finite() && self.repetition_penalty > 0.0) {
            return reject("repetition-penalty", self.repetition_penalty, "must be a finite number greater than 0");
        }
        Ok(())
    }
}

/// The token with the highest score, the lowest ID on an exact tie (FR-16).
pub fn greedy(logits: &[f32]) -> u32 {
    // the highest value, then the first place it stands at (the lowest id on a tie); the first pass vectorises
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    logits.iter().position(|&l| l == max).unwrap_or(0) as u32
}

/// A seeded generator of draws (FR-28). One generator can serve a whole conversation: it is passed to the engine with
/// each turn and handed back, and a turn that fails does not consume it because the caller keeps the old copy.
#[derive(Clone)]
pub struct Generator {
    rng: Rng,
    seed: u64,
}

impl std::fmt::Debug for Generator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Generator(seed {})", self.seed)
    }
}

impl Generator {
    pub fn new(seed: u64) -> Self {
        Generator { rng: Rng::new(seed), seed }
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// The next token: the highest-scoring when `sampling.temperature` is 0 (and then no draw is used), otherwise one
    /// draw from the adjusted distribution of the logits and the context (the prompt and the tokens chosen so far).
    pub fn choose(&mut self, logits: &[f32], context: &[u32], sampling: &Sampling) -> Result<u32, Error> {
        sampling.validate()?;
        if sampling.temperature == 0.0 {
            return Ok(greedy(logits));
        }
        let draw = self.rng.next_f64();
        if sampling.top_k > 0 && sampling.top_k < logits.len() {
            return Ok(choose_among_top_k(logits, context, sampling, draw));
        }
        let distribution = distribution(logits, context, sampling)?;
        let (token, _) = pick(&distribution, draw);
        Ok(token as u32)
    }
}

/// The token `draw` selects, looking only at the tokens that survive top-k (alpha.4 task 28.5: the full-vocabulary
/// path sorts 262,144 logits and costs 2.4 ms a token). Everything it computes is what `distribution` and `pick`
/// compute: the same f32 scores, the same survivors (ties with the k-th stay), the same stable order, the same f64
/// sums in token-ID order (the tokens left out add exact zeros), so it picks the same token for the same draw.
fn choose_among_top_k(logits: &[f32], context: &[u32], sampling: &Sampling, draw: f64) -> u32 {
    let penalised;
    let logits = if sampling.repetition_penalty != 1.0 {
        let mut copy = logits.to_vec();
        apply_repetition_penalty(&mut copy, context, sampling.repetition_penalty);
        penalised = copy;
        &penalised[..]
    } else {
        logits
    };
    let k = sampling.top_k;
    let score = |l: f32| if sampling.temperature != 1.0 { l / sampling.temperature } else { l };
    // A positive temperature keeps the order of the logits, so the k-th highest score is the score of the k-th
    // highest logit: found on the raw logits, a block of 64 at a time (a block whose largest is below the floor is
    // skipped without looking at its members; the floor rises as the buffer is cut back).
    let mut buffer: Vec<f32> = Vec::with_capacity(4 * k + 128);
    let mut floor = f32::NEG_INFINITY;
    for block in logits.chunks(64) {
        if block.iter().copied().fold(f32::NEG_INFINITY, f32::max) < floor {
            continue;
        }
        for &l in block {
            if l >= floor {
                buffer.push(l);
            }
        }
        if buffer.len() >= 4 * k {
            let (_, &mut kth, _) = buffer.select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a));
            floor = kth;
            buffer.retain(|&x| x >= floor);
        }
    }
    let (_, &mut raw_kth, _) = buffer.select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a));
    let kth = score(raw_kth);
    // the survivors: every token whose score reaches the k-th (a division can make neighbouring logits equal, so the
    // blocks are searched from a few steps below the raw k-th and each candidate's score is checked)
    let mut low = raw_kth;
    for _ in 0..4 {
        low = low.next_down();
    }
    let mut tokens: Vec<u32> = Vec::new();
    let mut scores: Vec<f32> = Vec::new();
    for (b, block) in logits.chunks(64).enumerate() {
        if block.iter().copied().fold(f32::NEG_INFINITY, f32::max) < low {
            continue;
        }
        for (j, &l) in block.iter().enumerate() {
            if l >= low {
                let v = score(l);
                if v >= kth {
                    tokens.push((b * 64 + j) as u32);
                    scores.push(v);
                }
            }
        }
    }
    if sampling.top_p < 1.0 {
        let probs = softmax_f64(&scores);
        let mut ascending: Vec<usize> = (0..scores.len()).collect();
        ascending.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]));
        let threshold = 1.0 - f64::from(sampling.top_p);
        let mut cumulative = 0.0f64;
        let last = ascending.len() - 1;
        for (rank, &i) in ascending.iter().enumerate() {
            cumulative += probs[i];
            if rank < last && cumulative <= threshold {
                scores[i] = f32::NEG_INFINITY;
            }
        }
    }
    let (at, _) = pick(&softmax_f64(&scores), draw);
    tokens[at]
}

/// The token a uniform `draw` in `[0, 1)` selects from `distribution`, and how many tokens have a
/// non-zero probability: the first token whose running sum, in token-ID order, exceeds the draw
/// (Spec §8). The sum can fall just short of 1 in f64, so a draw near 1 takes the last possible token.
pub(crate) fn pick(distribution: &[f64], draw: f64) -> (usize, usize) {
    let mut cumulative = 0.0;
    let mut chosen = None;
    let mut last_possible = 0;
    let mut kept = 0;
    for (token, &p) in distribution.iter().enumerate() {
        if p > 0.0 {
            kept += 1;
            last_possible = token;
        }
        cumulative += p;
        if chosen.is_none() && cumulative > draw {
            chosen = Some(token);
        }
    }
    (chosen.unwrap_or(last_possible), kept)
}

/// Repetition penalty (FR-27): for each distinct token already in the context,
/// a positive logit is divided by the penalty and a negative one multiplied by
/// it. Ids outside the vocabulary are ignored, as the reference ignores them.
pub(crate) fn apply_repetition_penalty(logits: &mut [f32], context: &[u32], penalty: f32) {
    let mut seen = vec![false; logits.len()];
    for &id in context {
        let id = id as usize;
        if id < logits.len() && !seen[id] {
            seen[id] = true;
            let l = &mut logits[id];
            *l = if *l < 0.0 { *l * penalty } else { *l / penalty };
        }
    }
}

/// Temperature (FR-26): every logit is divided by it.
pub(crate) fn apply_temperature(logits: &mut [f32], temperature: f32) {
    for l in logits.iter_mut() {
        *l /= temperature;
    }
}

/// Top-k (FR-26): tokens whose logit is below the k-th highest are removed, so
/// tokens tied with the k-th stay, as in the reference library. A k of 0, or at
/// least the vocabulary, removes nothing.
pub(crate) fn apply_top_k(logits: &mut [f32], k: usize) {
    if k == 0 || k >= logits.len() {
        return;
    }
    let mut copy = logits.to_vec();
    let (_, &mut kth, _) = copy.select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a));
    for l in logits.iter_mut() {
        if *l < kth {
            *l = f32::NEG_INFINITY;
        }
    }
}

/// Top-p (FR-26), computed as the reference library does: the probabilities are
/// sorted ascending and a token is removed when the running sum up to and
/// including it is at most 1 - p. That keeps the smallest set of highest
/// probability tokens whose sum is at least p, and the highest token always
/// stays. The sums are in f64.
pub(crate) fn apply_top_p(logits: &mut [f32], p: f32) {
    if p >= 1.0 {
        return;
    }
    let probs = softmax_f64(logits);
    let mut ascending: Vec<usize> = (0..logits.len()).collect();
    ascending.sort_by(|&a, &b| logits[a].total_cmp(&logits[b]));
    let threshold = 1.0 - f64::from(p);
    let mut cumulative = 0.0f64;
    let last = ascending.len() - 1;
    for (rank, &i) in ascending.iter().enumerate() {
        cumulative += probs[i];
        if rank < last && cumulative <= threshold {
            logits[i] = f32::NEG_INFINITY;
        }
    }
}

/// The distribution the next token is drawn from (FR-26, Spec §8): the
/// controls applied to a copy of the step's logits in the reference library's
/// order (penalty, temperature, top-k, top-p), then the softmax in f64. A
/// temperature of 0 is greedy selection: a point mass on the highest raw logit,
/// the lowest id on a tie, with the other controls ignored (FR-29). Public so
/// the harness can compare it with the oracle's stored distribution (FR-31,
/// S-9) without drawing.
pub fn distribution(logits: &[f32], context: &[u32], sampling: &Sampling) -> Result<Vec<f64>, Error> {
    sampling.validate()?;
    if sampling.temperature == 0.0 {
        let mut best = 0;
        for (i, &l) in logits.iter().enumerate() {
            if l > logits[best] {
                best = i;
            }
        }
        let mut point = vec![0.0; logits.len()];
        point[best] = 1.0;
        return Ok(point);
    }
    let mut scores = logits.to_vec();
    if sampling.repetition_penalty != 1.0 {
        apply_repetition_penalty(&mut scores, context, sampling.repetition_penalty);
    }
    if sampling.temperature != 1.0 {
        apply_temperature(&mut scores, sampling.temperature);
    }
    apply_top_k(&mut scores, sampling.top_k);
    apply_top_p(&mut scores, sampling.top_p);
    Ok(softmax_f64(&scores))
}

/// Softmax in f64 of f32 logits; a logit of negative infinity gets probability 0.
pub(crate) fn softmax_f64(logits: &[f32]) -> Vec<f64> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f64> = logits.iter().map(|&l| f64::from(l - max).exp()).collect();
    let total: f64 = probs.iter().sum();
    for p in &mut probs {
        *p /= total;
    }
    probs
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rejected(s: Sampling) -> String {
        match s.validate() {
            Err(Error::Rejected(message)) => message,
            other => panic!("expected a rejected request, got {other:?}"),
        }
    }

    // alpha.4 Phase 28 (task 28.5): the draw's fast path (only the tokens that survive top-k are looked at) picks the
    // same token as the full-vocabulary reference for the same draw, ties and all.
    #[test]
    fn s6_the_fast_draw_picks_the_token_the_full_distribution_picks() {
        let mut state = 0x9e3779b97f4a7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for round in 0..400 {
            let n = [50usize, 1000, 4097][round % 3];
            // coarse values, so that ties at the k-th place occur
            let coarse = round % 2 == 0;
            let logits: Vec<f32> = (0..n).map(|_| { let v = (next() % 2000) as f32 / 100.0 - 10.0; if coarse { (v * 2.0).round() / 2.0 } else { v } }).collect();
            let context: Vec<u32> = (0..5).map(|_| (next() % n as u64) as u32).collect();
            for sampling in [
                Sampling { temperature: 1.0, top_k: 64, top_p: 0.95, ..Sampling::default() },
                Sampling { temperature: 0.7, top_k: 5, top_p: 1.0, ..Sampling::default() },
                Sampling { temperature: 1.3, top_k: 1, top_p: 0.5, ..Sampling::default() },
                Sampling { temperature: 1.0, top_k: 40, top_p: 0.3, repetition_penalty: 1.2, ..Sampling::default() },
                Sampling { temperature: 1.0, top_k: 0, top_p: 0.9, ..Sampling::default() },
                Sampling { temperature: 100.0, top_k: 7, top_p: 0.95, ..Sampling::default() },
                Sampling { temperature: 0.01, top_k: 7, top_p: 0.95, ..Sampling::default() },
                Sampling { temperature: 0.9, top_k: n + 3, top_p: 0.8, ..Sampling::default() },
            ] {
                let seed = next();
                let mut generator = Generator::new(seed);
                let got = generator.choose(&logits, &context, &sampling).unwrap();
                let mut rng = Rng::new(seed);
                let want = pick(&distribution(&logits, &context, &sampling).unwrap(), rng.next_f64()).0 as u32;
                assert_eq!(got, want, "round {round} {sampling:?}");
            }
        }
    }

    // FR-30: an invalid value is rejected naming the option and the value.
    #[test]
    fn fr30_a_negative_or_non_finite_temperature_is_rejected_naming_it() {
        for bad in [-0.5f32, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let message = rejected(Sampling { temperature: bad, ..Sampling::default() });
            assert!(message.contains("temperature") && message.contains(&bad.to_string()), "{message}");
        }
    }

    #[test]
    fn fr30_a_top_p_outside_zero_exclusive_to_one_is_rejected_naming_it() {
        for bad in [0.0f32, -0.1, 1.0001, f32::NAN, f32::INFINITY] {
            let message = rejected(Sampling { top_p: bad, ..Sampling::default() });
            assert!(message.contains("top-p") && message.contains(&bad.to_string()), "{message}");
        }
    }

    #[test]
    fn fr30_a_penalty_of_zero_or_less_or_non_finite_is_rejected_naming_it() {
        for bad in [0.0f32, -1.0, f32::NAN, f32::INFINITY] {
            let message = rejected(Sampling { repetition_penalty: bad, ..Sampling::default() });
            assert!(message.contains("repetition-penalty") && message.contains(&bad.to_string()), "{message}");
        }
    }

    #[test]
    fn fr30_boundary_values_are_accepted() {
        let ok = |s: Sampling| s.validate().unwrap();
        ok(Sampling::default());
        ok(Sampling { temperature: 0.0, ..Sampling::default() });
        ok(Sampling { temperature: 1e-6, ..Sampling::default() });
        ok(Sampling { top_p: 1.0, ..Sampling::default() });
        ok(Sampling { top_p: f32::MIN_POSITIVE, ..Sampling::default() });
        ok(Sampling { repetition_penalty: f32::MIN_POSITIVE, ..Sampling::default() });
        ok(Sampling { top_k: 0, ..Sampling::default() });
        ok(Sampling { top_k: usize::MAX, seed: Some(u64::MAX), ..Sampling::default() });
    }

    #[test]
    fn fr29_the_default_is_greedy_with_every_other_control_neutral() {
        let d = Sampling::default();
        assert_eq!((d.temperature, d.top_k, d.top_p, d.repetition_penalty, d.seed), (0.0, 0, 1.0, 1.0, None));
    }

    // FR-27: positive logits are divided, negative multiplied, once per distinct token.
    #[test]
    fn fr27_the_penalty_divides_positive_and_multiplies_negative_logits() {
        let mut l = [2.0f32, -1.0, 0.5, 3.0, 0.0];
        apply_repetition_penalty(&mut l, &[0, 1, 1, 4, 99], 2.0);
        // token 1 appears twice and is penalized once; zero stays zero; the
        // out-of-range id 99 is ignored; tokens 2 and 3 are not in the context.
        assert_eq!(l, [1.0, -2.0, 0.5, 3.0, 0.0]);
    }

    #[test]
    fn fr27_a_penalty_below_one_raises_the_context_tokens() {
        let mut l = [2.0f32, -1.0];
        apply_repetition_penalty(&mut l, &[0, 1], 0.5);
        assert_eq!(l, [4.0, -0.5]);
    }

    // FR-26: temperature divides the logits.
    #[test]
    fn fr26_temperature_divides_every_logit() {
        let mut l = [2.0f32, 4.0, -2.0];
        apply_temperature(&mut l, 2.0);
        assert_eq!(l, [1.0, 2.0, -1.0]);
    }

    fn kept(l: &[f32]) -> Vec<usize> {
        l.iter().enumerate().filter(|(_, v)| v.is_finite()).map(|(i, _)| i).collect()
    }

    #[test]
    fn fr26_top_k_keeps_the_k_highest_and_removes_the_rest() {
        let mut l = [1.0f32, 5.0, 3.0, 4.0, 2.0];
        apply_top_k(&mut l, 2);
        assert_eq!(kept(&l), [1, 3]);
        assert_eq!((l[1], l[3]), (5.0, 4.0));
        assert!(l[0] == f32::NEG_INFINITY && l[2] == f32::NEG_INFINITY && l[4] == f32::NEG_INFINITY);
    }

    // The reference library keeps every token tied with the k-th (Spec §8).
    #[test]
    fn fr26_top_k_keeps_tokens_tied_with_the_kth() {
        let mut l = [3.0f32, 3.0, 3.0, 1.0];
        apply_top_k(&mut l, 2);
        assert_eq!(kept(&l), [0, 1, 2]);
    }

    #[test]
    fn fr26_top_k_zero_or_at_least_the_vocabulary_changes_nothing() {
        for k in [0, 4, 5, 1000] {
            let mut l = [1.0f32, 5.0, 3.0, 4.0];
            apply_top_k(&mut l, k);
            assert_eq!(l, [1.0, 5.0, 3.0, 4.0], "k = {k}");
        }
        let mut l = [1.0f32, 5.0, 3.0, 4.0];
        apply_top_k(&mut l, 1);
        assert_eq!(kept(&l), [1]);
    }

    // Probabilities 0.5, 0.3, 0.15, 0.05 as logits, in a shuffled order.
    fn logits_for_halves() -> [f32; 4] {
        [0.15f32.ln(), 0.5f32.ln(), 0.05f32.ln(), 0.3f32.ln()]
    }

    #[test]
    fn fr26_top_p_keeps_the_smallest_set_whose_probabilities_sum_to_at_least_p() {
        for (p, want) in [(0.4f32, vec![1]), (0.79, vec![1, 3]), (0.81, vec![0, 1, 3]), (0.96, vec![0, 1, 2, 3])] {
            let mut l = logits_for_halves();
            apply_top_p(&mut l, p);
            assert_eq!(kept(&l), want, "p = {p}");
        }
        // 0.5 + 0.3 + 0.15 = 0.95 < 0.99, so every token is needed.
        let mut l = logits_for_halves();
        apply_top_p(&mut l, 0.99);
        assert_eq!(kept(&l), [0, 1, 2, 3]);
    }

    #[test]
    fn fr26_top_p_always_keeps_at_least_one_token() {
        let mut l = logits_for_halves();
        apply_top_p(&mut l, 1e-9);
        assert_eq!(kept(&l), [1]);
    }

    #[test]
    fn fr26_top_p_of_one_changes_nothing() {
        let mut l = logits_for_halves();
        apply_top_p(&mut l, 1.0);
        assert_eq!(l, logits_for_halves());
    }

    #[test]
    fn fr26_top_p_counts_only_the_tokens_top_k_left() {
        // After top-k keeps {0.5, 0.3}, their probabilities renormalize to 0.625 and 0.375.
        let mut l = logits_for_halves();
        apply_top_k(&mut l, 2);
        apply_top_p(&mut l, 0.6);
        assert_eq!(kept(&l), [1]);
        let mut l = logits_for_halves();
        apply_top_k(&mut l, 2);
        apply_top_p(&mut l, 0.7);
        assert_eq!(kept(&l), [1, 3]);
    }

    fn sampling(temperature: f32, top_k: usize, top_p: f32, penalty: f32) -> Sampling {
        Sampling { temperature, top_k, top_p, repetition_penalty: penalty, seed: None }
    }

    #[test]
    fn fr26_with_neutral_controls_the_distribution_is_the_softmax() {
        // softmax of [0, ln 3] is [0.25, 0.75]
        let d = distribution(&[0.0, 3.0f32.ln()], &[], &sampling(1.0, 0, 1.0, 1.0)).unwrap();
        assert!((d[0] - 0.25).abs() < 1e-7 && (d[1] - 0.75).abs() < 1e-7, "{d:?}");
        assert!((d.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }

    // FR-26, FR-29: temperature 0 is greedy, ties go to the lowest id, and the
    // other controls are ignored.
    #[test]
    fn fr29_temperature_zero_is_a_point_mass_on_the_argmax_whatever_else_is_set() {
        let d = distribution(&[1.0, 5.0, 5.0, 2.0], &[], &sampling(0.0, 0, 1.0, 1.0)).unwrap();
        assert_eq!(d, [0.0, 1.0, 0.0, 0.0], "ties go to the lowest id (FR-16)");
        // A penalty that would change the raw argmax is ignored under temperature 0.
        let d = distribution(&[1.0, 5.0, 4.0], &[1], &sampling(0.0, 2, 0.5, 100.0)).unwrap();
        assert_eq!(d, [0.0, 1.0, 0.0]);
    }

    // FR-26: the order is penalty, temperature, top-k, top-p. Top-p must see the
    // temperature-scaled probabilities. At T = 0.5 on [2, 1, 0, -1] the
    // probabilities are about [.865, .117, .016, .002], so p = 0.9 keeps two
    // tokens; at T = 1 (top-p first) it would keep three.
    #[test]
    fn fr26_top_p_is_applied_after_temperature() {
        let d = distribution(&[2.0, 1.0, 0.0, -1.0], &[], &sampling(0.5, 0, 0.9, 1.0)).unwrap();
        let (a, b) = (4.0f64.exp(), 2.0f64.exp());
        assert_eq!(d[2], 0.0);
        assert_eq!(d[3], 0.0);
        assert!((d[0] - a / (a + b)).abs() < 1e-6 && (d[1] - b / (a + b)).abs() < 1e-6, "{d:?}");
    }

    // The penalty comes before top-k: [3.0, 2.9] with token 0 penalized by 2
    // becomes [1.5, 2.9], so top-k 1 keeps token 1; top-k first would keep token 0.
    #[test]
    fn fr26_the_penalty_is_applied_before_top_k() {
        let d = distribution(&[3.0, 2.9], &[0], &sampling(1.0, 1, 1.0, 2.0)).unwrap();
        assert_eq!(d, [0.0, 1.0]);
    }

    #[test]
    fn fr26_an_invalid_setting_is_rejected_before_anything_is_computed() {
        let error = distribution(&[1.0, 2.0], &[], &sampling(-1.0, 0, 1.0, 1.0)).unwrap_err();
        assert!(matches!(error, Error::Rejected(m) if m.contains("temperature")));
    }

    // --- S-10: draws follow the distribution (Spec §11) -------------------------

    /// Draws `n` tokens with a fixed seed from one fixed logit vector and counts them.
    fn counts(logits: &[f32], sampling: &Sampling, seed: u64, n: u64) -> Vec<u64> {
        let mut generator = Generator::new(seed);
        let mut counts = vec![0u64; logits.len()];
        for _ in 0..n {
            counts[generator.choose(logits, &[], sampling).unwrap() as usize] += 1;
        }
        counts
    }

    /// Chi-square statistic and degrees of freedom of `counts` against `probs`,
    /// with tokens pooled in id order until each bin expects at least 5 draws
    /// (the tail joins the last bin). Tokens of probability 0 must draw 0.
    fn chi_square(counts: &[u64], probs: &[f64]) -> (f64, usize) {
        let n: u64 = counts.iter().sum();
        let mut bins: Vec<(f64, f64)> = Vec::new(); // (expected, observed)
        let (mut expected, mut observed) = (0.0, 0.0);
        for (c, p) in counts.iter().zip(probs) {
            if *p == 0.0 {
                assert_eq!(*c, 0, "a token with probability 0 was drawn");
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
        let stat = bins.iter().map(|(e, o)| (o - e) * (o - e) / e).sum();
        (stat, bins.len() - 1)
    }

    /// The Specification's limit: df + 4·sqrt(2·df), a normal approximation whose
    /// upper tail is about 3e-5 (initial; tune with use).
    fn limit(df: usize) -> f64 {
        df as f64 + 4.0 * (2.0 * df as f64).sqrt()
    }

    /// 64 fixed logits, spread enough to give a varied distribution.
    fn fixed_logits(len: usize) -> Vec<f32> {
        let mut rng = Rng::new(2024);
        (0..len).map(|_| (rng.next_f64() * 8.0 - 4.0) as f32).collect()
    }

    const DRAWS: u64 = 200_000;

    #[test]
    fn s10_the_chi_square_of_exact_counts_is_zero_and_of_a_skew_is_large() {
        let probs = [0.5, 0.25, 0.25];
        assert_eq!(chi_square(&[500, 250, 250], &probs), (0.0, 2));
        // 600/200/200 against 500/250/250: 100²/500 + 50²/250 + 50²/250 = 20 + 10 + 10.
        let (stat, df) = chi_square(&[600, 200, 200], &probs);
        assert!((stat - 40.0).abs() < 1e-9 && df == 2, "{stat} {df}");
    }

    #[test]
    fn s10_draws_follow_the_distribution_with_every_token_possible() {
        let logits = fixed_logits(500);
        let s = Sampling { temperature: 1.0, seed: Some(1), ..Sampling::default() };
        let probs = distribution(&logits, &[], &s).unwrap();
        let (stat, df) = chi_square(&counts(&logits, &s, 1, DRAWS), &probs);
        println!("S-10: chi-square {stat:.1} over {df} degrees of freedom, limit {:.1}", limit(df));
        assert!(stat <= limit(df), "chi-square {stat} over {df} degrees of freedom exceeds {}", limit(df));
    }

    #[test]
    fn s10_draws_follow_the_distribution_after_temperature_top_k_and_top_p() {
        let logits = fixed_logits(64);
        let s = Sampling { temperature: 0.7, top_k: 40, top_p: 0.9, repetition_penalty: 1.0, seed: Some(7) };
        let probs = distribution(&logits, &[], &s).unwrap();
        let possible = probs.iter().filter(|p| **p > 0.0).count();
        assert!(possible > 5 && possible < 40, "the controls should cut the support: {possible}");
        let (stat, df) = chi_square(&counts(&logits, &s, 7, DRAWS), &probs);
        println!("S-10: chi-square {stat:.1} over {df} degrees of freedom, limit {:.1}", limit(df));
        assert!(stat <= limit(df), "chi-square {stat} over {df} degrees of freedom exceeds {}", limit(df));
    }

    // The test is shown able to fail: draws made at temperature 0.9 judged against
    // the distribution at 0.7 are far over the limit, and so are draws that
    // ignore top-p.
    #[test]
    fn s10_draws_from_a_different_distribution_fail_the_test() {
        let logits = fixed_logits(64);
        let expected = Sampling { temperature: 0.7, top_k: 40, top_p: 0.9, repetition_penalty: 1.0, seed: Some(7) };
        let probs = distribution(&logits, &[], &expected).unwrap();
        for other in [
            Sampling { temperature: 0.9, ..expected },
            Sampling { top_p: 1.0, ..expected },
            Sampling { top_k: 10, ..expected },
        ] {
            let (stat, df) = chi_square(&counts_allowing_unexpected(&logits, &other, 7, DRAWS, &probs), &probs);
            assert!(stat > limit(df), "{other:?}: chi-square {stat} over {df} should exceed {}", limit(df));
        }
    }

    /// Like `counts`, but a token the expected distribution rules out is counted
    /// in the nearest possible bin instead of aborting the comparison.
    fn counts_allowing_unexpected(logits: &[f32], sampling: &Sampling, seed: u64, n: u64, expected: &[f64]) -> Vec<u64> {
        let mut c = counts(logits, sampling, seed, n);
        let first_possible = expected.iter().position(|p| *p > 0.0).unwrap();
        for (i, p) in expected.iter().enumerate() {
            if *p == 0.0 && c[i] > 0 {
                let moved = std::mem::take(&mut c[i]);
                c[first_possible] += moved;
            }
        }
        c
    }

    #[test]
    fn s10_the_same_seed_gives_the_same_counts() {
        let logits = fixed_logits(64);
        let s = Sampling { temperature: 0.7, top_k: 40, top_p: 0.9, repetition_penalty: 1.0, seed: Some(7) };
        assert_eq!(counts(&logits, &s, 7, 10_000), counts(&logits, &s, 7, 10_000));
        assert_ne!(counts(&logits, &s, 7, 10_000), counts(&logits, &s, 8, 10_000));
    }
}
