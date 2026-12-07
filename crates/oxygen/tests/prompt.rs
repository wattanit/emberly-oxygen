//! The prompt pass on the whole tiny model (plan tasks 6.3 to 6.5; S-17, S-6, FR-91, Spec §2, §3.2, §5.1): a prompt
//! run in chunks gives the logits of the token-by-token path within the bounds of Phase 5, whatever the chunk size,
//! decoding continues correctly from the cache it leaves (global layers and the wrapped sliding ring), a span of one
//! is the decode step, and two runs are bit-identical.

use std::path::PathBuf;

use emberly_oxygen::gpu::kernels::Kernels;
use emberly_oxygen::gpu::Gpu;
use emberly_oxygen::model::{Decoder, DecoderOptions, Logits, Weights};
use emberly_oxygen::safetensors::SafeTensors;

#[path = "common/quality.rs"]
mod quality;
mod hardware;
use hardware::{gpu, hardware};

const CONTEXT: usize = 160;
/// The ring holds 16 + 8 = 24 positions, so a chunk may hold up to 9 queries.
const MARGIN: usize = 8;
/// The bounds of Phase 5 (tests/decode.rs): about twice the worst measured on this model.
const SHARE_MIN: f64 = 0.97;
const LARGEST_MAX: f64 = 3.5;
const MEDIAN_MAX: f64 = 0.65;
const KL_MAX: f64 = 7e-4;

struct Fixture {
    gpu: Gpu,
    kernels: Kernels,
    weights: Weights,
    reference: SafeTensors,
    prompts: Vec<(Vec<u32>, Vec<u32>)>,
}

fn fixture() -> Option<Fixture> {
    let gpu = gpu()?;
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/tiny/tiny-q40");
    let weights = Weights::load(&dir, &gpu).unwrap();
    let kernels = Kernels::new(&gpu).unwrap();
    let reference = SafeTensors::open(&dir.join("reference.safetensors")).unwrap();
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("reference.json")).unwrap()).unwrap();
    let ids = |v: &serde_json::Value| v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect::<Vec<_>>();
    let prompts = meta["prompts"].as_array().unwrap().iter().map(|p| (ids(&p["prompt"]), ids(&p["continuation"]))).collect();
    Some(Fixture { gpu, kernels, weights, reference, prompts })
}

impl Fixture {
    fn decoder(&self, margin: usize) -> Decoder<'_> {
        Decoder::new(&self.gpu, &self.kernels, &self.weights, DecoderOptions { context: CONTEXT, margin, budget: None }).unwrap()
    }
    fn logits(&self, name: &str) -> Vec<Vec<f32>> {
        let shape = self.reference.shape(name).unwrap().to_vec();
        let data = self.reference.tensor(name).unwrap().data().to_vec();
        data.chunks(shape[1]).map(|c| c.to_vec()).collect()
    }
    fn token_by_token(&self, tokens: &[u32]) -> Vec<Vec<f32>> {
        let mut d = self.decoder(MARGIN);
        tokens.iter().map(|&t| d.step(t).unwrap()).collect()
    }
}

fn within(c: &quality::Comparison) -> bool {
    c.top_token_share >= SHARE_MIN && c.largest_logit_error <= LARGEST_MAX && c.median_logit_error <= MEDIAN_MAX && c.mean_kl <= KL_MAX
}

/// Two paths over a long sequence agree when typical positions are within the Phase 5 bounds and the rare position
/// where a router near-tie picks another expert (a gap of 5e-4 of the probability in layer 5 of prompt 2, measured
/// in the oracle, is below 16-bit noise) is the exception: at most 3% of the positions are beyond the largest-error
/// bound, and even they keep a small mean KL. A bug in a chunk boundary or the ring touches far more positions.
fn agrees(a: &[Vec<f32>], b: &[Vec<f32>]) -> bool {
    agrees_within(a, b, 3, 5e-3)
}

/// The same, for a comparison that involves the decode path since Phase 21, whose attention sums the keys in blocks
/// and merges stretches (a different but equally valid order, plan §5). On this model, with 4 experts of which 2 are
/// chosen and random weights, one flip at one position changes the keys and values the next positions read, so up to
/// a fifth of a long sequence can sit beyond the bound after it (prompt 3: 15 of 103). The typical position still has
/// to be within the median bound, a bug in a chunk boundary or the ring still moves the median and the KL far more.
fn agrees_after_a_flip(a: &[Vec<f32>], b: &[Vec<f32>]) -> bool {
    agrees_within(a, b, 20, 5e-2)
}

fn agrees_within(a: &[Vec<f32>], b: &[Vec<f32>], outlier_percent: usize, kl_max: f64) -> bool {
    let c = quality::compare(a, b);
    let outliers = a.iter().zip(b).filter(|(x, y)| x.iter().zip(y.iter()).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max) as f64 > LARGEST_MAX).count();
    println!("  agreement: {outliers} of {} positions beyond {LARGEST_MAX}, {c:?}", a.len());
    c.top_token_share >= SHARE_MIN && c.median_logit_error <= MEDIAN_MAX && c.mean_kl <= kl_max && outliers * 100 <= outlier_percent * a.len()
}

fn bits(v: &[Vec<f32>]) -> Vec<Vec<u32>> {
    v.iter().map(|l| l.iter().map(|x| x.to_bits()).collect()).collect()
}

#[test]
fn s17_a_prompt_in_chunks_matches_the_32_bit_reference_and_the_token_by_token_path_at_every_chunk_size() {
    let _hw = hardware();
    let Some(f) = fixture() else { return };
    for (k, (prompt, _)) in f.prompts.iter().enumerate() {
        let want = f.logits(&format!("p{k}.logits"));
        let stepped = f.token_by_token(prompt);
        for chunk in [1usize, 3, 7, 9] {
            let mut d = f.decoder(MARGIN);
            let got = d.prefill(prompt, chunk, Logits::All).unwrap();
            assert_eq!(d.len(), prompt.len());
            let c = quality::compare(&want, &got);
            println!("prompt {k} chunk {chunk}: against the reference {c:?}");
            assert!(within(&c), "prompt {k} chunk {chunk}: {c:?}");
            let c = quality::compare(&stepped, &got);
            println!("prompt {k} chunk {chunk}: against the decode path {c:?}");
            assert!(c.top_token_share >= 0.95 && c.median_logit_error <= MEDIAN_MAX && c.mean_kl <= 5e-2, "prompt {k} chunk {chunk} against the decode path: {c:?}");
        }
    }
}

#[test]
fn s17_a_whole_prompt_as_one_chunk_needs_a_ring_with_room_for_it() {
    let _hw = hardware();
    let Some(f) = fixture() else { return };
    let (prompt, _) = &f.prompts[4]; // 70 tokens
    let mut d = f.decoder(MARGIN);
    let e = d.prefill(prompt, 512, Logits::All).unwrap_err().to_string();
    assert!(e.contains("512") && e.contains("1 to 9"), "{e}");
    assert_eq!(d.len(), 0, "a refused pass changes nothing");
    let e = d.prefill(prompt, 0, Logits::All).unwrap_err().to_string();
    assert!(e.contains("chunk of 0"), "{e}");
    // with a margin that holds the prompt, the chunk is the prompt (the limit 512 of the Spec is above the prompt)
    let mut d = f.decoder(80);
    let got = d.prefill(prompt, 512.min(81), Logits::All).unwrap();
    let c = quality::compare(&f.logits("p4.logits"), &got);
    assert!(within(&c), "{c:?}");
}

#[test]
fn s17_decoding_continues_from_the_cache_a_prompt_pass_leaves_through_the_rings_wraps() {
    let _hw = hardware();
    let Some(f) = fixture() else { return };
    for (k, (prompt, continuation)) in f.prompts.iter().enumerate() {
        let mut seq = prompt.clone();
        seq.extend(continuation);
        let want = f.logits(&format!("p{k}.seq_logits"));
        let stepped = f.token_by_token(&seq[..seq.len() - 1]);
        for chunk in [3usize, 9] {
            let mut d = f.decoder(MARGIN);
            let mut got = d.prefill(prompt, chunk, Logits::All).unwrap();
            for &t in &seq[prompt.len()..seq.len() - 1] {
                got.push(d.step(t).unwrap());
            }
            // against the token-by-token path, as the plan says. (Both paths are off by about 10 from the reference at
            // two positions of prompt 2: a router near-tie flips an expert; see `agrees` and plan §5.)
            println!("prompt {k} chunk {chunk} then decode, against the decode path:");
            assert!(agrees_after_a_flip(&stepped, &got), "prompt {k} chunk {chunk} against the decode path");
            println!("prompt {k} chunk {chunk} then decode, against the reference:");
            assert!(agrees_after_a_flip(&want, &got), "prompt {k} chunk {chunk} against the reference");
        }
        // greedy: the continuation the engine generates from the prompt pass equals the reference's
        let mut d = f.decoder(MARGIN);
        let mut logits = d.prefill(prompt, 7, Logits::Last).unwrap().pop().unwrap();
        for (t, &expect) in continuation.iter().enumerate() {
            let got = quality::argmax(&logits) as u32;
            if got != expect {
                let mut r = want[prompt.len() - 1 + t].clone();
                r.sort_by(|a, b| b.partial_cmp(a).unwrap());
                assert!((r[0] - r[1]) as f64 <= LARGEST_MAX, "prompt {k} token {t}: engine {got}, reference {expect}, reference gap {}", r[0] - r[1]);
                break;
            }
            if t + 1 < continuation.len() {
                logits = d.step(got).unwrap();
            }
        }
    }
}

#[test]
fn s17_a_prompt_in_two_passes_equals_one_and_a_span_of_one_is_the_decode_step() {
    let _hw = hardware();
    let Some(f) = fixture() else { return };
    let (prompt, _) = &f.prompts[3]; // 40 tokens
    let whole = f.decoder(MARGIN).prefill(prompt, 5, Logits::All).unwrap();
    let mut d = f.decoder(MARGIN);
    let mut halves = d.prefill(&prompt[..17], 5, Logits::All).unwrap();
    assert_eq!(d.len(), 17);
    halves.extend(d.prefill(&prompt[17..], 9, Logits::All).unwrap());
    assert!(within(&quality::compare(&whole, &halves)));
    // a span of one
    let mut a = f.decoder(MARGIN);
    let mut b = f.decoder(MARGIN);
    let pa = a.prefill(&prompt[..30], 9, Logits::Last).unwrap();
    let pb = b.prefill(&prompt[..30], 9, Logits::Last).unwrap();
    assert_eq!(bits(&pa), bits(&pb));
    let one = a.prefill(&prompt[30..31], 1, Logits::Last).unwrap();
    let step = vec![b.step(prompt[30]).unwrap()];
    let c = quality::compare(&step, &one);
    assert!(within(&c), "{c:?}");
}

#[test]
fn s6_two_prompt_passes_give_bit_identical_logits_and_a_pass_past_the_context_changes_nothing() {
    let _hw = hardware();
    let Some(f) = fixture() else { return };
    let (prompt, _) = &f.prompts[4];
    let a = f.decoder(MARGIN).prefill(prompt, 9, Logits::All).unwrap();
    let b = f.decoder(MARGIN).prefill(prompt, 9, Logits::All).unwrap();
    assert_eq!(bits(&a), bits(&b));
    let mut d = Decoder::new(&f.gpu, &f.kernels, &f.weights, DecoderOptions { context: 20, margin: MARGIN, budget: None }).unwrap();
    d.prefill(&prompt[..12], 6, Logits::Last).unwrap();
    let e = d.prefill(&prompt[12..30], 6, Logits::Last).unwrap_err().to_string();
    assert!(e.contains("position 12") && e.contains("context of 20"), "{e}");
    assert_eq!(d.len(), 12);
}

#[cfg(feature = "negative-controls")]
mod controls {
    //! A prompt pass with a cache fault must be told apart from a sound one by the same rule.
    use super::*;
    use emberly_oxygen::model::Fault;

    fn run(fault: Option<Fault>) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let _hw = hardware();
        let f = fixture().expect("negative controls need a Metal device");
        let (p, c) = &f.prompts[4];
        let mut seq = p.clone();
        seq.extend(c);
        let mut d = f.decoder(MARGIN);
        if let Some(fault) = fault {
            d.inject(fault).unwrap();
        }
        let mut got = d.prefill(p, 9, Logits::All).unwrap();
        for &t in &seq[p.len()..seq.len() - 1] {
            got.push(d.step(t).unwrap());
        }
        (f.token_by_token(&seq[..seq.len() - 1]), got)
    }

    #[test]
    fn the_rule_passes_a_sound_prompt_pass_and_fails_a_cache_slot_and_a_ring_wrap_off_by_one() {
        let (a, b) = run(None);
        assert!(agrees(&a, &b), "the sound pass must agree");
        for fault in [Fault::CachePosition, Fault::RingWrap] {
            let (a, b) = run(Some(fault));
            assert!(!agrees(&a, &b), "{fault:?} must be seen");
        }
    }
}
