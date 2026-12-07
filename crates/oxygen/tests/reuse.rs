//! Reuse of the cache across turns on the tiny model (plan tasks 14.1 to 14.3; FR-93, S-22, S-17, Spec §7): a decoder
//! that goes back to a position inside the ring's margin and continues gives the logits of a cold pass over the same
//! tokens, a longer rollback is refused, a stale cache is caught by the comparison (negative control), and the
//! experiment of plan §5 (Phase 14) that shows why a long rollback starts again from position 0.

use std::path::PathBuf;

use emberly_oxygen::gpu::kernels::Kernels;
use emberly_oxygen::gpu::Gpu;
use emberly_oxygen::model::{Decoder, DecoderOptions, Logits, StepError, Weights};

#[path = "common/quality.rs"]
mod quality;
mod hardware;
use hardware::{gpu, hardware};

const CONTEXT: usize = 160;
const MARGIN: usize = 8;
const WINDOW: usize = 16;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/tiny/tiny-q40")
}

struct Fixture {
    gpu: Gpu,
    kernels: Kernels,
    weights: Weights,
    stream: Vec<u32>,
}

fn fixture() -> Option<Fixture> {
    let gpu = gpu()?;
    let weights = Weights::load(&dir(), &gpu).unwrap();
    let kernels = Kernels::new(&gpu).unwrap();
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir().join("reference.json")).unwrap()).unwrap();
    let ids = |v: &serde_json::Value| v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect::<Vec<_>>();
    let longest = meta["prompts"].as_array().unwrap().iter().map(|p| [ids(&p["prompt"]), ids(&p["continuation"])].concat()).max_by_key(|s| s.len()).unwrap();
    Some(Fixture { gpu, kernels, weights, stream: longest })
}

impl Fixture {
    fn decoder(&self) -> Decoder<'_> {
        Decoder::new(&self.gpu, &self.kernels, &self.weights, DecoderOptions { context: CONTEXT, margin: MARGIN, budget: None }).unwrap()
    }
    /// Logits after each of `tokens`, fed one at a time on a fresh decoder.
    fn cold(&self, tokens: &[u32]) -> Vec<Vec<f32>> {
        let mut d = self.decoder();
        tokens.iter().map(|&t| d.step(t).unwrap()).collect()
    }
    /// A second sequence that shares the first `p` tokens of the stream and then differs.
    fn other(&self, p: usize, n: usize) -> Vec<u32> {
        let mut t = self.stream[..p].to_vec();
        t.extend((0..n).map(|i| ((i * 7 + 3) % 500) as u32 + 1));
        t
    }
}

fn bits(v: &[Vec<f32>]) -> Vec<Vec<u32>> {
    v.iter().map(|x| x.iter().map(|f| f.to_bits()).collect()).collect()
}

/// S-17's marks for the tiny model (tests/decode.rs): reuse must stay within them.
fn assert_within_marks(c: &quality::Comparison, what: &str) {
    println!("{what}: {c:?}");
    assert!(c.top_token_share >= 0.97 && c.largest_logit_error <= 3.5 && c.median_logit_error <= 0.65 && c.mean_kl <= 7e-4, "{what}: {c:?}");
}

#[test]
fn s22_a_rewind_inside_the_margin_gives_the_logits_of_a_cold_pass_bit_for_bit_step_by_step() {
    let _hw = hardware();
    let Some(f) = fixture() else { return };
    // the ring holds 24 positions; a rewind of every size up to the margin, after the ring has wrapped
    for give_up in [0usize, 1, 5, MARGIN] {
        let first = &f.stream[..120];
        let p = first.len() - give_up;
        let second = f.other(p, 12);
        let mut d = f.decoder();
        for &t in first {
            d.step(t).unwrap();
        }
        d.rewind(p).unwrap();
        assert_eq!(d.len(), p);
        let reused: Vec<Vec<f32>> = second[p..].iter().map(|&t| d.step(t).unwrap()).collect();
        let cold = f.cold(&second)[p..].to_vec();
        assert_eq!(bits(&reused), bits(&cold), "giving up {give_up} positions");
    }
}

#[test]
fn s22_a_prompt_pass_after_a_rewind_stays_within_the_marks_of_a_cold_prompt_pass() {
    let _hw = hardware();
    let Some(f) = fixture() else { return };
    let first = &f.stream[..100];
    let p = first.len() - MARGIN;
    let second = f.other(p, 20);
    let mut d = f.decoder();
    d.prefill(first, MARGIN + 1, Logits::Last).unwrap();
    d.rewind(p).unwrap();
    let reused = d.prefill(&second[p..], MARGIN + 1, Logits::All).unwrap();
    let mut c = f.decoder();
    let cold = c.prefill(&second, MARGIN + 1, Logits::All).unwrap()[p..].to_vec();
    assert_eq!(reused.len(), cold.len());
    assert_within_marks(&quality::compare(&cold, &reused), "reused prompt pass against cold prompt pass");
}

#[test]
fn s22_a_rewind_past_the_margin_or_forward_is_refused_and_changes_nothing() {
    let _hw = hardware();
    let Some(f) = fixture() else { return };
    let mut d = f.decoder();
    for &t in &f.stream[..60] {
        d.step(t).unwrap();
    }
    assert!(matches!(d.rewind(60 - MARGIN - 1), Err(StepError::Rewind { .. })));
    assert!(matches!(d.rewind(61), Err(StepError::Rewind { .. })));
    assert_eq!(d.len(), 60);
    d.rewind(60).unwrap();
    assert_eq!(d.len(), 60);
}

#[test]
fn s22_negative_control_a_cache_whose_early_token_differs_is_caught_by_the_comparison() {
    let _hw = hardware();
    let Some(f) = fixture() else { return };
    // the cache holds a sequence whose token 10 differs from the new one: reusing it as if it matched is wrong,
    // and the comparison must see it (the global layer still holds position 10)
    let mut stale = f.stream[..60].to_vec();
    stale[10] = (stale[10] + 1) % 500 + 1;
    let second = f.other(54, 12);
    let mut d = f.decoder();
    for &t in &stale {
        d.step(t).unwrap();
    }
    d.rewind(54).unwrap();
    let reused: Vec<Vec<f32>> = second[54..].iter().map(|&t| d.step(t).unwrap()).collect();
    let cold = f.cold(&second)[54..].to_vec();
    assert_ne!(bits(&reused), bits(&cold), "the control must change the logits");
    let c = quality::compare(&cold, &reused);
    println!("stale cache: {c:?}");
    assert!(c.largest_logit_error > 0.0);
}

/// Plan §5, Phase 14: the Spec's way of reusing after a rollback longer than the margin is to recompute the last
/// positions before the common prefix. A sliding layer reads `window` positions back, so after the rollback the
/// first recomputed positions read slots that now hold later positions, and the error spreads one window per
/// sliding layer. This prints the error of the shortcut for stretches of several sizes, against a cold pass, and
/// requires the stretch of the margin (the Spec's 1,024 at the real model's scale) to be wrong.
#[test]
fn experiment_recomputing_a_stretch_after_a_long_rollback_is_not_exact_for_sliding_layers() {
    let _hw = hardware();
    let Some(f) = fixture() else { return };
    let first = &f.stream[..130];
    let p = 100; // 30 positions given up: more than the margin of 8
    let second = f.other(p, 12);
    let cold = f.cold(&second);
    let sliding_layers = 5;
    let mut report = Vec::new();
    for stretch in [MARGIN, WINDOW, 2 * WINDOW, sliding_layers * WINDOW, p] {
        let mut d = f.decoder();
        for &t in first {
            d.step(t).unwrap();
        }
        let from = p - stretch;
        d.rewind_unchecked(from);
        for &t in &second[from..p] {
            d.step(t).unwrap();
        }
        let got: Vec<Vec<f32>> = second[p..].iter().map(|&t| d.step(t).unwrap()).collect();
        let c = quality::compare(&cold[p..].to_vec(), &got);
        println!("stretch {stretch:3} before p: largest error {:.4}, share {:.2}, mean KL {:.2e}", c.largest_logit_error, c.top_token_share, c.mean_kl);
        report.push((stretch, c.largest_logit_error, bits(&got) == bits(&cold[p..].to_vec())));
    }
    assert!(report[0].1 > 0.0 && !report[0].2, "the stretch of the margin is not exact");
    assert!(report.last().unwrap().2, "recomputing from position 0 is exact");
}

#[test]
fn s22_negative_controls_a_rollback_not_done_and_a_position_off_by_one_each_change_the_logits() {
    let _hw = hardware();
    let Some(f) = fixture() else { return };
    let first = &f.stream[..60];
    let p = 54;
    let second = f.other(p, 12);
    let cold = f.cold(&second)[p..].to_vec();
    // no rollback: the new tokens continue after the old ones
    let mut d = f.decoder();
    for &t in first {
        d.step(t).unwrap();
    }
    let not_done: Vec<Vec<f32>> = second[p..].iter().map(|&t| d.step(t).unwrap()).collect();
    assert_ne!(bits(&not_done), bits(&cold), "a rollback not done");
    // a position off by one: rolled back one too far, with the new tokens fed from p
    let mut d = f.decoder();
    for &t in first {
        d.step(t).unwrap();
    }
    d.rewind(p - 1).unwrap();
    let off: Vec<Vec<f32>> = second[p..].iter().map(|&t| d.step(t).unwrap()).collect();
    assert_ne!(bits(&off), bits(&cold), "a position off by one");
}
