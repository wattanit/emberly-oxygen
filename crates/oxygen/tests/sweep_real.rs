//! S-6 on the real model, over the whole stored prompt set (plan task 13.2; slow tier, `#[ignore]`d, run once in
//! Phase 13 with `scripts/sweep.sh`). Each prompt runs twice on fresh decoders, in two ways: the prompt and the stored
//! continuation through the prompt pass with every position's logits, and the prompt pass then one step per
//! continuation token. The bits of every logit are hashed, and the two runs must give the same hashes and every logit
//! must be finite. `OXYGEN_S6_MAX_TOKENS=N` leaves out prompts longer than N tokens (the long one takes most of the time).
//! The comparison itself has a fast test that tells one flipped bit apart.

use std::path::PathBuf;

use emberly_oxygen::gpu::kernels::Kernels;
use emberly_oxygen::model::{Decoder, DecoderOptions, Logits, Weights};
use emberly_oxygen::quality::ReferenceSet;

mod hardware;
use hardware::{gpu, hardware};

const BASIS: u64 = 0xcbf2_9ce4_8422_2325;

fn fnv(h: &mut u64, logits: &[f32]) {
    for x in logits {
        for b in x.to_bits().to_le_bytes() {
            *h = (*h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

#[test]
fn the_logit_hash_tells_one_flipped_bit_apart_and_is_order_sensitive() {
    let a = [0.5f32, -1.25, 3.0, 7.5];
    let hash = |v: &[f32]| {
        let mut h = BASIS;
        fnv(&mut h, v);
        h
    };
    assert_eq!(hash(&a), hash(&a));
    let mut b = a;
    b[2] = f32::from_bits(b[2].to_bits() ^ 1);
    assert_ne!(hash(&a), hash(&b));
    assert_ne!(hash(&a), hash(&[a[1], a[0], a[2], a[3]]));
}

/// The hashes of one pass over a prompt: (prompt pass with all logits, prompt pass then steps).
fn pass(gpu: &emberly_oxygen::gpu::Gpu, kernels: &Kernels, weights: &Weights, prompt: &[u32], continuation: &[u32], context: usize, margin: usize) -> (u64, u64) {
    let chunk = margin + 1;
    let new = || Decoder::new(gpu, kernels, weights, DecoderOptions { context, margin, budget: None }).unwrap();
    let mut sequence = prompt.to_vec();
    sequence.extend(&continuation[..continuation.len() - 1]);
    let (mut all, mut all_hash) = (new(), BASIS);
    for part in sequence.chunks(chunk) {
        for row in all.prefill(part, chunk, Logits::All).unwrap() {
            assert!(row.iter().all(|x| x.is_finite()), "a logit is not finite");
            fnv(&mut all_hash, &row);
        }
    }
    let (mut d, mut step_hash) = (new(), BASIS);
    let mut logits = d.prefill(prompt, chunk, Logits::Last).unwrap().pop().unwrap();
    fnv(&mut step_hash, &logits);
    for &token in &continuation[..continuation.len() - 1] {
        logits = d.step(token).unwrap();
        assert!(logits.iter().all(|x| x.is_finite()), "a logit is not finite");
        fnv(&mut step_hash, &logits);
    }
    (all_hash, step_hash)
}

#[test]
#[ignore = "slow tier: run once in Phase 13 with scripts/sweep.sh (about 40 minutes with the long prompt)"]
fn s6_every_stored_prompt_run_twice_gives_bit_identical_logits_on_the_real_model() {
    let _hw = hardware();
    let Some(gpu) = gpu() else { return };
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let references = std::env::var_os("OXYGEN_REFERENCES").map_or_else(|| root.join("references"), PathBuf::from);
    let same = ReferenceSet::open(&references.join("same-weights")).expect("the stored references");
    let limit: usize = std::env::var("OXYGEN_S6_MAX_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
    let weights = Weights::load(&root.join("models/gemma-4-26b-a4b-it"), &gpu).expect("the pinned model");
    let kernels = Kernels::new(&gpu).unwrap();
    let margin = 1024;
    let context = same.entries().iter().map(|e| e.prompt.len() + e.continuation.len()).max().unwrap();
    let (mut ran, mut failed) = (0, Vec::new());
    for e in same.entries() {
        if e.prompt.len() + e.continuation.len() > limit {
            println!("S-6 {}: left out ({} tokens, over OXYGEN_S6_MAX_TOKENS)", e.id, e.prompt.len() + e.continuation.len());
            continue;
        }
        let started = std::time::Instant::now();
        let first = pass(&gpu, &kernels, &weights, &e.prompt, &e.continuation, context, margin);
        let second = pass(&gpu, &kernels, &weights, &e.prompt, &e.continuation, context, margin);
        let same_bits = first == second;
        println!(
            "S-6 {}: bit-identical {} (all-position logits {:016x} / {:016x}; step logits {:016x} / {:016x}) in {:.1} s",
            e.id, if same_bits { "yes" } else { "NO" }, first.0, second.0, first.1, second.1, started.elapsed().as_secs_f64()
        );
        ran += 1;
        if !same_bits {
            failed.push(e.id.clone());
        }
    }
    println!("S-6: {ran} prompts run twice, {} not bit-identical", failed.len());
    assert!(ran > 0, "no prompt was run");
    assert!(failed.is_empty(), "not bit-identical on a second run: {failed:?}");
}
