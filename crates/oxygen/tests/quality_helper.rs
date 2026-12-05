//! The comparison helper (plan task 4.1; S-17, Spec §11): identical inputs give zero, a known shift gives a known
//! KL, and each measure moves as it should.

#[path = "common/quality.rs"]
mod quality;

use quality::*;

fn logits(seed: u32, n: usize) -> Vec<f32> {
    (0..n).map(|i| (((i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed.wrapping_mul(40503))) >> 8) as f32 / 65536.0 - 128.0).collect()
}

#[test]
fn s17_identical_inputs_give_zero_error_zero_kl_and_full_agreement() {
    let a: Vec<Vec<f32>> = (0..5).map(|s| logits(s, 50)).collect();
    let c = compare(&a, &a.clone());
    assert_eq!(c, Comparison { top_token_share: 1.0, largest_logit_error: 0.0, median_logit_error: 0.0, mean_kl: 0.0, largest_kl: 0.0 });
}

#[test]
fn s17_a_known_shift_gives_a_known_kl() {
    // two tokens, logits (0, 0) against (0, ln 3): p = (1/2, 1/2), q = (1/4, 3/4)
    let kl = kl_divergence(&[0.0, 0.0], &[0.0, 3f32.ln()]);
    let want = 0.5 * (0.5f64 / 0.25).ln() + 0.5 * (0.5f64 / 0.75).ln();
    assert!((kl - want).abs() < 1e-7, "{kl} vs {want}");
    // adding the same constant to every logit changes nothing
    assert!(kl_divergence(&[1.0, 2.0, 3.0], &[101.0, 102.0, 103.0]).abs() < 1e-12);
    // not symmetric: the reference is the first argument
    assert!((kl_divergence(&[0.0, 0.0], &[0.0, 3f32.ln()]) - kl_divergence(&[0.0, 3f32.ln()], &[0.0, 0.0])).abs() > 1e-3);
}

#[test]
fn s17_the_measures_move_with_the_error() {
    let a: Vec<Vec<f32>> = vec![vec![1.0, 5.0, 2.0], vec![9.0, 1.0, 1.0], vec![0.0, 0.0, 4.0], vec![3.0, 1.0, 0.0]];
    let mut b = a.clone();
    b[0] = vec![1.0, 5.5, 2.0]; // same top token, error 0.5
    b[1] = vec![9.0, 1.0, 9.5]; // the top token changes, error 8.5
    b[3] = vec![3.0, 1.0, 0.25]; // error 0.25
    let c = compare(&a, &b);
    assert_eq!(c.top_token_share, 0.75);
    assert_eq!(c.largest_logit_error, 8.5);
    assert_eq!(c.median_logit_error, 0.375, "errors per position are 0.5, 8.5, 0, 0.25: sorted 0, 0.25, 0.5, 8.5");
    assert!(c.mean_kl > 0.0 && c.largest_kl >= c.mean_kl);
    assert!(c.largest_kl > 0.5, "the position whose top token changed has the largest KL: {}", c.largest_kl);
}

#[test]
fn s17_argmax_takes_the_lowest_index_on_a_tie_and_softmax_survives_large_logits() {
    assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]), 1);
    let p = softmax(&[1000.0, 1000.0, -1000.0]);
    assert!((p[0] - 0.5).abs() < 1e-12 && p[2] == 0.0);
}

#[test]
fn s17_tensor_error_reports_the_largest_median_and_relative_error() {
    let e = tensor_error(&[10.0, -4.0, 0.0, 2.0], &[10.0, -4.5, 0.0, 2.0]);
    assert_eq!((e.largest, e.median), (0.5, 0.0));
    assert!((e.relative_to_max - 0.05).abs() < 1e-12);
}
