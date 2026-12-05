//! The measures of the quality harness (S-17 to S-19, FR-6): pure functions on logits, with no threshold in them
//! (Requirements §11). KL divergence is `KL(reference || engine)` in nats between the softmax distributions.

/// Softmax in 64 bits, shifted by the maximum so that nothing overflows.
fn softmax(logits: &[f32]) -> Vec<f64> {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let exp: Vec<f64> = logits.iter().map(|&x| (x as f64 - max).exp()).collect();
    let sum: f64 = exp.iter().sum();
    exp.into_iter().map(|e| e / sum).collect()
}

/// The index of the largest value; the lowest index wins a tie.
fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
}

fn kl(reference: &[f32], other: &[f32]) -> f64 {
    let (p, q) = (softmax(reference), softmax(other));
    p.iter().zip(&q).filter(|(p, _)| **p > 0.0).map(|(p, q)| p * (p / q.max(f64::MIN_POSITIVE)).ln()).sum::<f64>().max(0.0)
}

/// What one stored position says about the engine.
#[derive(Debug, Clone, PartialEq)]
pub struct PositionMeasure {
    /// The position in the sequence (prompt followed by the continuation) that the row belongs to.
    pub position: usize,
    /// The largest absolute difference between the two logit vectors.
    pub largest_error: f64,
    pub kl: f64,
    pub top_matches: bool,
    /// The reference's highest logit minus its second highest: how near a tie its top token was.
    pub reference_gap: f64,
}

/// One measure per stored row; `positions[i]` says which position row `i` is.
pub fn position_measures(positions: &[usize], reference: &[Vec<f32>], other: &[Vec<f32>]) -> Vec<PositionMeasure> {
    assert_eq!(positions.len(), reference.len(), "one position per row");
    assert_eq!(reference.len(), other.len(), "the same number of rows");
    positions
        .iter()
        .zip(reference.iter().zip(other))
        .map(|(&position, (a, b))| {
            assert_eq!(a.len(), b.len(), "the same vocabulary");
            // an engine logit that is not finite is the worst error there is: a running maximum would skip a NaN and
            // make a broken engine look exact (found by the ring-wrap control of task 7.3)
            if b.iter().any(|x| !x.is_finite()) {
                let mut top = (f32::NEG_INFINITY, f32::NEG_INFINITY);
                for &x in a {
                    if x > top.0 {
                        top = (x, top.0);
                    } else if x > top.1 {
                        top.1 = x;
                    }
                }
                return PositionMeasure { position, largest_error: f64::INFINITY, kl: f64::INFINITY, top_matches: false, reference_gap: (top.0 - top.1) as f64 };
            }
            let largest_error = a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).abs()).fold(0.0, f64::max);
            let mut top = (f32::NEG_INFINITY, f32::NEG_INFINITY);
            for &x in a {
                if x > top.0 {
                    top = (x, top.0);
                } else if x > top.1 {
                    top.1 = x;
                }
            }
            PositionMeasure { position, largest_error, kl: kl(a, b), top_matches: argmax(a) == argmax(b), reference_gap: (top.0 - top.1) as f64 }
        })
        .collect()
}

/// S-17's figures over a set of positions (a category pools its prompts' positions; categories are never averaged).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Measures {
    pub positions: usize,
    pub top_token_share: f64,
    pub largest_logit_error: f64,
    pub median_logit_error: f64,
    pub mean_kl: f64,
    pub largest_kl: f64,
}

pub fn summarize(m: &[PositionMeasure]) -> Measures {
    if m.is_empty() {
        return Measures::default();
    }
    let n = m.len() as f64;
    let mut errors: Vec<f64> = m.iter().map(|x| x.largest_error).collect();
    errors.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    Measures {
        positions: m.len(),
        top_token_share: m.iter().filter(|x| x.top_matches).count() as f64 / n,
        largest_logit_error: errors.last().copied().unwrap_or(0.0),
        median_logit_error: median_sorted(&errors),
        mean_kl: m.iter().map(|x| x.kl).sum::<f64>() / n,
        largest_kl: m.iter().map(|x| x.kl).fold(0.0, f64::max),
    }
}

fn median_sorted(sorted: &[f64]) -> f64 {
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        (sorted[mid - 1] + sorted[mid]) / 2.0
    }
}

/// How far a router near-tie or a bug can push one position away from the typical, as a multiple of the prompt's
/// median error. A way to find single positions to look at, not a bound (Requirements §11).
pub const OUTLIER_FACTOR: f64 = 5.0;

/// The positions whose largest error is more than `factor` times the median of the given positions' errors.
pub fn outlier_positions(m: &[PositionMeasure], factor: f64) -> Vec<usize> {
    let mut errors: Vec<f64> = m.iter().map(|x| x.largest_error).collect();
    errors.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    if errors.is_empty() {
        return Vec::new();
    }
    let limit = factor * median_sorted(&errors);
    m.iter().filter(|x| x.largest_error > limit).map(|x| x.position).collect()
}

/// Perplexity of the stored text: `exp` of the mean negative log-probability that row `i` gives `targets[i]`.
pub fn perplexity(logits: &[Vec<f32>], targets: &[u32]) -> f64 {
    assert_eq!(logits.len(), targets.len(), "one target per row");
    if logits.is_empty() {
        return f64::NAN;
    }
    let total: f64 = logits
        .iter()
        .zip(targets)
        .map(|(row, &t)| {
            let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
            let log_sum = row.iter().map(|&x| (x as f64 - max).exp()).sum::<f64>().ln() + max;
            log_sum - row[t as usize] as f64
        })
        .sum();
    (total / logits.len() as f64).exp()
}

/// Where the engine's greedy token first differs from the stored one.
#[derive(Debug, Clone, PartialEq)]
pub struct Difference {
    /// Index in the continuation.
    pub index: usize,
    pub reference_token: u32,
    /// `u32::MAX` when the engine produced no token there.
    pub engine_token: u32,
    /// The reference's gap between its two highest logits at that position (`NaN` when its row is not stored).
    pub reference_gap: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Greedy {
    pub generated: usize,
    /// Tokens equal before the first difference.
    pub agreed: usize,
    pub first_difference: Option<Difference>,
}

/// S-18: the engine's greedy tokens against the stored continuation up to the first difference (later tokens follow
/// different contexts and are not compared). `gaps[i]` is the reference's gap where it chose token `i`.
pub fn greedy_agreement(reference: &[u32], engine: &[u32], gaps: &[f64]) -> Greedy {
    for (i, &r) in reference.iter().enumerate() {
        if engine.get(i) != Some(&r) {
            let difference = Difference { index: i, reference_token: r, engine_token: engine.get(i).copied().unwrap_or(u32::MAX), reference_gap: gaps.get(i).copied().unwrap_or(f64::NAN) };
            return Greedy { generated: reference.len(), agreed: i, first_difference: Some(difference) };
        }
    }
    Greedy { generated: reference.len(), agreed: reference.len(), first_difference: None }
}

/// A layer's error against the reference: for layer outputs (FR-6).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TensorError {
    pub largest: f64,
    pub median: f64,
    /// The largest error over the largest magnitude of the reference.
    pub relative_to_max: f64,
}

pub fn tensor_error(reference: &[f32], other: &[f32]) -> TensorError {
    assert_eq!(reference.len(), other.len());
    if other.iter().any(|x| !x.is_finite()) {
        return TensorError { largest: f64::INFINITY, median: f64::INFINITY, relative_to_max: f64::INFINITY };
    }
    let mut errs: Vec<f64> = reference.iter().zip(other).map(|(a, b)| (*a as f64 - *b as f64).abs()).collect();
    let largest = errs.iter().cloned().fold(0.0, f64::max);
    errs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let max_ref = reference.iter().map(|x| x.abs() as f64).fold(0.0, f64::max);
    TensorError { largest, median: errs.get(errs.len() / 2).copied().unwrap_or(0.0), relative_to_max: if max_ref > 0.0 { largest / max_ref } else { largest } }
}

/// How far above its neighbours a layer's relative error must be to be named, as a multiple of the typical layer's.
pub const LAYER_FACTOR: f64 = 10.0;

/// The first layer whose relative error is more than `factor` times the typical one (the median of the lower half
/// of the layers' errors, so that a few faulty layers do not hide themselves).
pub fn standout_layer(errors: &[TensorError], factor: f64) -> Option<usize> {
    if errors.is_empty() {
        return None;
    }
    let mut sorted: Vec<f64> = errors.iter().map(|e| e.relative_to_max).collect();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let typical = median_sorted(&sorted[..sorted.len().div_ceil(2)]);
    errors.iter().position(|e| e.relative_to_max > factor * typical)
}

/// The first stored position (in order) whose largest logit error is more than `bound` (FR-6, task 7.3). The bound is
/// the caller's: the harness sets none.
pub fn first_position_beyond(m: &[PositionMeasure], bound: f64) -> Option<usize> {
    m.iter().filter(|x| x.largest_error > bound).map(|x| x.position).min()
}

/// The first layer whose error relative to its largest value is more than `bound`.
pub fn first_layer_beyond(errors: &[TensorError], bound: f64) -> Option<usize> {
    errors.iter().position(|e| e.relative_to_max > bound)
}
