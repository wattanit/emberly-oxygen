//! Comparing two engines' next-token logits (plan task 4.1; Spec §11, S-17). Used by the layer tests of Phase 4
//! and, later, by the quality harness of Phase 11. The measures are reported, not thresholded here: the owner sets
//! the thresholds (Requirements §7).
#![allow(dead_code)]

/// Softmax of a logit vector in 64 bits, shifted by the maximum so that nothing overflows.
pub fn softmax(logits: &[f32]) -> Vec<f64> {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let exp: Vec<f64> = logits.iter().map(|&x| (x as f64 - max).exp()).collect();
    let sum: f64 = exp.iter().sum();
    exp.into_iter().map(|e| e / sum).collect()
}

/// Index of the largest value; the lowest index wins a tie.
pub fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
}

/// KL divergence `KL(p || q)` in nats between the softmax distributions of two logit vectors (`p` is the
/// reference). Zero for identical inputs; never negative.
pub fn kl_divergence(reference: &[f32], other: &[f32]) -> f64 {
    assert_eq!(reference.len(), other.len(), "the vectors must have the same length");
    let (p, q) = (softmax(reference), softmax(other));
    p.iter().zip(&q).filter(|(p, _)| **p > 0.0).map(|(p, q)| p * (p / q.max(f64::MIN_POSITIVE)).ln()).sum::<f64>().max(0.0)
}

/// What differs between two sets of logits, one vector per position.
#[derive(Debug, Clone, PartialEq)]
pub struct Comparison {
    /// Fraction of positions where both pick the same top token.
    pub top_token_share: f64,
    /// Largest absolute logit difference over all positions and tokens.
    pub largest_logit_error: f64,
    /// Median over positions of each position's largest absolute logit difference.
    pub median_logit_error: f64,
    /// Mean over positions of `KL(reference || other)`.
    pub mean_kl: f64,
    /// Largest over positions of the same.
    pub largest_kl: f64,
}

pub fn compare(reference: &[Vec<f32>], other: &[Vec<f32>]) -> Comparison {
    assert_eq!(reference.len(), other.len(), "the same number of positions");
    assert!(!reference.is_empty(), "nothing to compare");
    let n = reference.len() as f64;
    let same = reference.iter().zip(other).filter(|(a, b)| argmax(a) == argmax(b)).count() as f64;
    let mut per_position: Vec<f64> = reference
        .iter()
        .zip(other)
        .map(|(a, b)| a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).abs()).fold(0.0, f64::max))
        .collect();
    let largest = per_position.iter().cloned().fold(0.0, f64::max);
    per_position.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mid = per_position.len() / 2;
    let median = if per_position.len() % 2 == 1 { per_position[mid] } else { (per_position[mid - 1] + per_position[mid]) / 2.0 };
    let kls: Vec<f64> = reference.iter().zip(other).map(|(a, b)| kl_divergence(a, b)).collect();
    Comparison {
        top_token_share: same / n,
        largest_logit_error: largest,
        median_logit_error: median,
        mean_kl: kls.iter().sum::<f64>() / n,
        largest_kl: kls.iter().cloned().fold(0.0, f64::max),
    }
}

/// Error of a tensor against its reference, for layer outputs: largest absolute error, median absolute error,
/// and the largest error relative to the largest magnitude of the reference.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TensorError {
    pub largest: f64,
    pub median: f64,
    pub relative_to_max: f64,
}

pub fn tensor_error(reference: &[f32], other: &[f32]) -> TensorError {
    assert_eq!(reference.len(), other.len());
    let mut errs: Vec<f64> = reference.iter().zip(other).map(|(a, b)| (*a as f64 - *b as f64).abs()).collect();
    let largest = errs.iter().cloned().fold(0.0, f64::max);
    errs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let max_ref = reference.iter().map(|x| x.abs() as f64).fold(0.0, f64::max);
    TensorError { largest, median: errs[errs.len() / 2], relative_to_max: if max_ref > 0.0 { largest / max_ref } else { largest } }
}
