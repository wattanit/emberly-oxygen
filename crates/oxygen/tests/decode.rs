//! The whole tiny model, one position at a time (plan tasks 5.2 to 5.6; S-17, S-18, S-6, FR-91, FR-92, FR-101,
//! Spec §2, §3.2, §14, §17): logits at every position against the 32-bit reference, greedy continuations, the
//! sliding ring wrapping repeatedly, the cache budget, run-to-run identity and the negative controls. The tied
//! output projection of `tiny-q6k` is Q6_K and is tested in tests/q6k_model.rs with the same measures; this file runs
//! `tiny-q40`.

use std::path::PathBuf;

use emberly_oxygen::gpu::kernels::Kernels;
use emberly_oxygen::gpu::Gpu;
use emberly_oxygen::kv::KvPlan;
use emberly_oxygen::meter::memory_footprint;
use emberly_oxygen::model::{Decoder, DecoderError, DecoderOptions, Weights};
use emberly_oxygen::safetensors::SafeTensors;

#[path = "common/quality.rs"]
mod quality;
mod hardware;
use hardware::{gpu, hardware};

const MODEL: &str = "tiny-q40";
/// Positions the tiny decoder can hold, and the margin of its ring: the ring holds 16 + 8 = 24 positions, so the
/// longest test (70 prompt tokens + 63 continuation tokens) wraps it five times.
const CONTEXT: usize = 160;
const MARGIN: usize = 8;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/tiny").join(MODEL)
}

struct Fixture {
    gpu: Gpu,
    kernels: Kernels,
    weights: Weights,
    reference: SafeTensors,
    prompts: Vec<(Vec<u32>, Vec<u32>)>,
}

fn fixture() -> Option<Fixture> {
    let gpu = gpu()?;
    let weights = Weights::load(&dir(), &gpu).unwrap();
    let kernels = Kernels::new(&gpu).unwrap();
    let reference = SafeTensors::open(&dir().join("reference.safetensors")).unwrap();
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir().join("reference.json")).unwrap()).unwrap();
    let ids = |v: &serde_json::Value| v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect::<Vec<_>>();
    let prompts = meta["prompts"].as_array().unwrap().iter().map(|p| (ids(&p["prompt"]), ids(&p["continuation"]))).collect();
    Some(Fixture { gpu, kernels, weights, reference, prompts })
}

impl Fixture {
    fn decoder(&self) -> Decoder<'_> {
        Decoder::new(&self.gpu, &self.kernels, &self.weights, DecoderOptions { context: CONTEXT, margin: MARGIN, budget: None }).unwrap()
    }
    /// The reference's logits for `name`, one vector per position.
    fn logits(&self, name: &str) -> Vec<Vec<f32>> {
        let shape = self.reference.shape(name).unwrap().to_vec();
        let data = self.reference.tensor(name).unwrap().data().to_vec();
        data.chunks(shape[1]).map(|c| c.to_vec()).collect()
    }
    /// Feed `tokens` one at a time to a fresh decoder; the engine's logits after each.
    fn teacher_forced(&self, tokens: &[u32]) -> Vec<Vec<f32>> {
        let mut d = self.decoder();
        tokens.iter().map(|&t| d.step(t).unwrap()).collect()
    }
}

/// Bounds on the whole-model comparison: about twice the worst value measured on this model (plan §5, Phase 5):
/// share 1.0, largest error 1.72, median 0.31, mean KL 3.1e-4 over the six prompts and the 133-position run.
const TOP_TOKEN_SHARE_MIN: f64 = 0.97;
const LARGEST_LOGIT_ERROR_MAX: f64 = 3.5;
const MEDIAN_LOGIT_ERROR_MAX: f64 = 0.65;
const MEAN_KL_MAX: f64 = 7e-4;

fn within_bounds(c: &quality::Comparison) -> bool {
    c.top_token_share >= TOP_TOKEN_SHARE_MIN && c.largest_logit_error <= LARGEST_LOGIT_ERROR_MAX && c.median_logit_error <= MEDIAN_LOGIT_ERROR_MAX && c.mean_kl <= MEAN_KL_MAX
}

fn assert_within_bounds(c: &quality::Comparison, what: &str) {
    println!("{what}: {c:?}");
    assert!(within_bounds(c), "{what}: {c:?}");
}

/// The six prompts pooled, as the real model's kernel guard pools its categories. This model has 4 experts with 2 chosen
/// and random weights, so the router's two lowest scores are often within f16 rounding of each other: any change of
/// summation order that moves a value by one rounding step (a different but equally valid kernel) flips a choice at
/// a few positions, and that flip carries into the positions after it through the cache. Measured in Phase 21 (plan
/// §5): the same kernels with a 4e-4 relative jitter, about one f16 rounding step, on the attention output put 1 to 3
/// prompts of 6 at a largest error of 11 to 18 in four runs of six, and none of the six at a median above 0.31.
/// So the whole-model test holds each prompt to the median bound and the pool to the share, median and KL bounds
/// below, which a wrong kernel breaks (the negative controls below still use the strict bounds on every prompt).
const POOL_TOP_TOKEN_SHARE_MIN: f64 = 0.93;
const POOL_MEAN_KL_MAX: f64 = 0.03;

#[test]
fn s17_the_logits_at_every_position_match_the_32_bit_reference_for_every_prompt() {
    let _hw = hardware();
    let Some(f) = fixture() else { return };
    let (mut all_want, mut all_got) = (Vec::new(), Vec::new());
    for (k, (prompt, _)) in f.prompts.iter().enumerate() {
        let got = f.teacher_forced(prompt);
        let want = f.logits(&format!("p{k}.logits"));
        assert_eq!(got.len(), want.len());
        let c = quality::compare(&want, &got);
        println!("prompt {k} ({} tokens): {c:?}", prompt.len());
        assert!(c.median_logit_error <= MEDIAN_LOGIT_ERROR_MAX, "prompt {k}: median error {}", c.median_logit_error);
        all_want.extend(want);
        all_got.extend(got);
    }
    let pool = quality::compare(&all_want, &all_got);
    println!("all prompts pooled: {pool:?}");
    assert!(pool.top_token_share >= POOL_TOP_TOKEN_SHARE_MIN, "pooled: {pool:?}");
    assert!(pool.median_logit_error <= MEDIAN_LOGIT_ERROR_MAX, "pooled: {pool:?}");
    assert!(pool.mean_kl <= POOL_MEAN_KL_MAX, "pooled: {pool:?}");
}

#[test]
fn fr91_the_ring_wraps_five_times_and_the_logits_still_match_across_prompt_and_continuation() {
    let _hw = hardware();
    let Some(f) = fixture() else { return };
    let (prompt, continuation) = &f.prompts[4];
    let mut seq = prompt.clone();
    seq.extend(continuation);
    let fed = &seq[..seq.len() - 1];
    assert!(fed.len() >= 5 * (16 + MARGIN), "the sequence is many times the ring: {} positions", fed.len());
    let got = f.teacher_forced(fed);
    let want = f.logits("p4.seq_logits");
    if std::env::var_os("OXYGEN_DIAG").is_some() {
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            let e = g.iter().zip(w).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            let m = w.iter().map(|x| x.abs()).fold(0f32, f32::max);
            println!("DIAG {i} err {e:.3} max|logit| {m:.2}");
        }
    }
    assert_within_bounds(&quality::compare(&want, &got), "prompt 4 + continuation, through the ring's wraps");
    // the part after the first wrap is as good as the part before it
    let wrapped = 16 + MARGIN;
    let after = quality::compare(&want[wrapped..], &got[wrapped..]);
    assert_within_bounds(&after, "positions after the first wrap");
}

#[test]
fn s18_greedy_continuations_equal_the_references_until_a_position_inside_the_margin_rule() {
    let _hw = hardware();
    let Some(f) = fixture() else { return };
    // the rule: where the engine's greedy token differs, the reference's top two logits there must be closer than
    // twice the largest logit error measured on this model
    let margin = LARGEST_LOGIT_ERROR_MAX; // twice the worst measured error
    for (k, (prompt, continuation)) in f.prompts.iter().enumerate() {
        let mut d = f.decoder();
        let mut logits = Vec::new();
        for &t in prompt {
            logits = d.step(t).unwrap();
        }
        let seq_logits = f.logits(&format!("p{k}.seq_logits"));
        let mut agreed = 0;
        for (t, &want) in continuation.iter().enumerate() {
            let got = quality::argmax(&logits) as u32;
            if got != want {
                let reference = &seq_logits[prompt.len() - 1 + t];
                let mut sorted = reference.clone();
                sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
                let gap = (sorted[0] - sorted[1]) as f64;
                assert!(gap < margin, "prompt {k}, continuation token {t}: engine {got}, reference {want}, reference gap {gap} is not inside the margin {margin}");
                break; // after a permitted divergence the two sequences are no longer comparable
            }
            agreed += 1;
            if t + 1 < continuation.len() {
                logits = d.step(got).unwrap();
            }
        }
        println!("prompt {k}: {agreed} of {} continuation tokens agree before any divergence", continuation.len());
    }
}

#[test]
fn fr91_the_cache_allocation_equals_the_plan_and_a_context_over_the_budget_is_refused_before_allocating() {
    let _hw = hardware();
    let Some(f) = fixture() else { return };
    let d = f.decoder();
    let plan = KvPlan::new(&f.weights.config, CONTEXT, MARGIN);
    assert_eq!(d.kv_bytes(), plan.bytes(), "the size formula against the allocation");
    drop(d);
    let before = memory_footprint().unwrap();
    let huge = 2_000_000_000usize; // positions: tens of gigabytes of global cache
    let need = KvPlan::new(&f.weights.config, huge, MARGIN).bytes();
    let budget = 1 << 20;
    let Err(e) = Decoder::new(&f.gpu, &f.kernels, &f.weights, DecoderOptions { context: huge, margin: MARGIN, budget: Some(budget) }) else {
        panic!("a context of {huge} positions must be refused")
    };
    let msg = e.to_string();
    assert!(matches!(e, DecoderError::Kv(_)), "{msg}");
    assert!(msg.contains(&need.to_string()) && msg.contains(&budget.to_string()) && msg.contains(&huge.to_string()), "{msg}");
    let grown = memory_footprint().unwrap().saturating_sub(before);
    assert!(grown < 64 << 20, "nothing was allocated: footprint grew {grown} bytes");
}

#[test]
fn fr92_a_step_past_the_context_is_an_error_and_the_decoder_stays_where_it_was() {
    let _hw = hardware();
    let Some(f) = fixture() else { return };
    let mut d = Decoder::new(&f.gpu, &f.kernels, &f.weights, DecoderOptions { context: 5, margin: MARGIN, budget: None }).unwrap();
    for t in [2u32, 7, 9, 11, 13] {
        d.step(t).unwrap();
    }
    assert_eq!(d.len(), 5);
    let e = d.step(15).unwrap_err().to_string();
    assert!(e.contains("position 5") && e.contains("context of 5"), "{e}");
    assert_eq!(d.len(), 5, "a refused step changes nothing");
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn run_hash(f: &Fixture) -> u64 {
    let (prompt, continuation) = &f.prompts[3];
    let mut seq = prompt.clone();
    seq.extend(continuation);
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for l in f.teacher_forced(&seq[..60]) {
        for b in bits(&l) {
            h = (h ^ b as u64).wrapping_mul(0x100_0000_01b3);
        }
    }
    h
}

#[test]
fn s6_the_same_input_twice_gives_bit_identical_logits_in_one_process() {
    let _hw = hardware();
    let Some(f) = fixture() else { return };
    let (prompt, _) = &f.prompts[4];
    let a = f.teacher_forced(prompt);
    let b = f.teacher_forced(prompt);
    assert_eq!(a.iter().map(|l| bits(l)).collect::<Vec<_>>(), b.iter().map(|l| bits(l)).collect::<Vec<_>>());
    // and after a reset of the same decoder
    let mut d = f.decoder();
    let first: Vec<_> = prompt.iter().map(|&t| d.step(t).unwrap()).collect();
    d.reset();
    let second: Vec<_> = prompt.iter().map(|&t| d.step(t).unwrap()).collect();
    assert_eq!(first.iter().map(|l| bits(l)).collect::<Vec<_>>(), second.iter().map(|l| bits(l)).collect::<Vec<_>>());
}

#[test]
fn s6_the_same_input_in_two_processes_gives_bit_identical_logits() {
    if std::env::var_os("OXYGEN_HASH_CHILD").is_some() {
        let _hw = hardware();
        if let Some(f) = fixture() {
            println!("LOGITS-HASH {:016x}", run_hash(&f));
        }
        return;
    }
    let own = {
        let _hw = hardware();
        let Some(f) = fixture() else { return };
        run_hash(&f)
    }; // the lock is released before the child starts, which takes it too
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "s6_the_same_input_in_two_processes_gives_bit_identical_logits", "--nocapture", "--test-threads=1"])
        .env("OXYGEN_HASH_CHILD", "1")
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    let child = text.lines().find_map(|l| l.split_once("LOGITS-HASH ").map(|(_, h)| h)).unwrap_or_else(|| panic!("the child printed no hash: {text}"));
    assert_eq!(child.trim(), format!("{own:016x}"));
}

#[cfg(feature = "negative-controls")]
mod controls {
    //! Each fault must be seen: the run that the real decoder passes fails its bounds with the fault in place.
    use super::*;
    use emberly_oxygen::model::Fault;

    /// The faulty decoder's logits over prompt + continuation of prompt `prompt`, with the reference's.
    fn faulty_run(fault: Fault, prompt: usize) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let _hw = hardware();
        let f = fixture().expect("negative controls need a Metal device");
        let (p, c) = &f.prompts[prompt];
        let mut seq = p.clone();
        seq.extend(c);
        let fed = &seq[..seq.len() - 1];
        let mut d = f.decoder();
        d.inject(fault).unwrap();
        let got: Vec<_> = fed.iter().map(|&t| d.step(t).unwrap()).collect();
        (f.logits(&format!("p{prompt}.seq_logits")), got)
    }

    #[test]
    fn a_cache_slot_off_by_one_fails_the_bounds() {
        let (want, got) = faulty_run(Fault::CachePosition, 3);
        let c = quality::compare(&want, &got);
        println!("{c:?}");
        assert!(!within_bounds(&c), "{c:?}");
    }

    #[test]
    fn a_ring_wrap_off_by_one_fails_the_bounds_and_only_after_the_first_wrap() {
        let (want, got) = faulty_run(Fault::RingWrap, 4);
        let all = quality::compare(&want, &got);
        println!("{all:?}");
        assert!(!within_bounds(&all), "{all:?}");
        // before the ring's first wrap the fault cannot show
        let capacity = 16 + MARGIN;
        let before = quality::compare(&want[..capacity], &got[..capacity]);
        assert!(within_bounds(&before), "{before:?}");
    }
}

#[test]
fn spec31_a_file_over_the_largest_buffer_is_wrapped_in_two_spans_and_gives_the_same_logits() {
    let _hw = hardware();
    let Some(f) = fixture() else { return };
    assert_eq!(f.weights.span_count(), 1);
    // a limit of 75 pages (16 KiB each) is under the 1.8 MB file, so the file needs two spans
    let two = Weights::load_with_limit(&dir(), &f.gpu, Some(75 * 16384)).unwrap();
    assert_eq!(two.span_count(), 2, "the file is wrapped in two buffers");
    let d = Decoder::new(&f.gpu, &f.kernels, &two, DecoderOptions { context: CONTEXT, margin: MARGIN, budget: None }).unwrap();
    let mut d = d;
    for (prompt, _) in f.prompts.iter().take(3) {
        let want = f.teacher_forced(prompt);
        d.reset();
        let got: Vec<Vec<f32>> = prompt.iter().map(|&t| d.step(t).unwrap()).collect();
        assert_eq!(want.iter().map(|v| bits(v)).collect::<Vec<_>>(), got.iter().map(|v| bits(v)).collect::<Vec<_>>(), "two spans give the same bits as one");
    }
    // and a limit under any whole-tensor split is refused with the reason
    let e = Weights::load_with_limit(&dir(), &f.gpu, Some(16384)).err().expect("refused").to_string();
    assert!(e.contains("two spans"), "{e}");
}
