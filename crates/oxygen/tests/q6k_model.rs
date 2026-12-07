//! The whole `tiny-q6k` model, whose tied embedding and output projection are Q6_K as in the pinned file (plan task
//! 7.2; owner's decision, plan §7 item 11; FR-11, FR-101, S-17, S-18, Spec §3.1, §5.1): logits at every position
//! against its 32-bit reference one position at a time and through the prompt pass, greedy continuations, the
//! quality harness's own measures, and a negative control (a wrong sub-block scale in the table is seen). The bounds
//! are those of `tiny-q40` (tests/decode.rs, tests/quality_harness.rs): the same measures, not looser ones.

use std::path::{Path, PathBuf};

use emberly_oxygen::gpu::kernels::Kernels;
use emberly_oxygen::model::{Decoder, DecoderOptions, Logits, Weights};
use emberly_oxygen::quality::{self, Hooks, Inputs, Options, ReferenceSet};
use emberly_oxygen::safetensors::SafeTensors;

#[path = "common/quality.rs"]
mod helper;
mod hardware;
use hardware::{gpu, hardware};

const CONTEXT: usize = 160;
const MARGIN: usize = 8;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/tiny/tiny-q6k")
}

struct Fixture {
    gpu: emberly_oxygen::gpu::Gpu,
    kernels: Kernels,
    weights: Weights,
    reference: SafeTensors,
    prompts: Vec<(Vec<u32>, Vec<u32>)>,
}

fn fixture_in(dir: &Path) -> Option<Fixture> {
    let gpu = gpu()?;
    let weights = Weights::load(dir, &gpu).unwrap();
    let kernels = Kernels::new(&gpu).unwrap();
    let reference = SafeTensors::open(&self::dir().join("reference.safetensors")).unwrap();
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(self::dir().join("reference.json")).unwrap()).unwrap();
    let ids = |v: &serde_json::Value| v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect::<Vec<_>>();
    let prompts = meta["prompts"].as_array().unwrap().iter().map(|p| (ids(&p["prompt"]), ids(&p["continuation"]))).collect();
    Some(Fixture { gpu, kernels, weights, reference, prompts })
}

impl Fixture {
    fn decoder(&self) -> Decoder<'_> {
        Decoder::new(&self.gpu, &self.kernels, &self.weights, DecoderOptions { context: CONTEXT, margin: MARGIN, budget: None }).unwrap()
    }
    fn logits(&self, name: &str) -> Vec<Vec<f32>> {
        let shape = self.reference.shape(name).unwrap().to_vec();
        let data = self.reference.tensor(name).unwrap().data().to_vec();
        data.chunks(shape[1]).map(|c| c.to_vec()).collect()
    }
    fn sequence(&self, k: usize) -> Vec<u32> {
        let (p, c) = &self.prompts[k];
        let mut seq = p.clone();
        seq.extend(&c[..c.len() - 1]);
        seq
    }
}

#[test]
fn fr101_the_q6_k_model_loads_and_its_decoder_runs_with_the_tied_projection_in_q6_k() {
    let _hw = hardware();
    let Some(f) = fixture_in(&dir()) else { return };
    let embed = f.weights.tensor("token_embd.weight").unwrap();
    assert_eq!(format!("{:?}", embed.info.kind), "Q6K");
    let mut d = f.decoder();
    let logits = d.step(2).unwrap();
    assert_eq!(logits.len(), 512);
    assert!(logits.iter().all(|x| x.is_finite()));
}

#[test]
fn s17_the_logits_at_every_position_match_the_32_bit_reference_one_position_at_a_time_and_in_chunks() {
    let _hw = hardware();
    let Some(f) = fixture_in(&dir()) else { return };
    for k in 0..f.prompts.len() {
        let seq = f.sequence(k);
        let want = f.logits(&format!("p{k}.seq_logits"));
        let mut d = f.decoder();
        let stepped: Vec<_> = seq.iter().map(|&t| d.step(t).unwrap()).collect();
        let chunked = f.decoder().prefill(&seq, MARGIN + 1, Logits::All).unwrap();
        for (what, got) in [("token by token", &stepped), ("in chunks", &chunked)] {
            let c = helper::compare(&want, got);
            let errors: Vec<f32> = want.iter().zip(got.iter()).map(|(a, b)| a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)).collect();
            let outliers = errors.iter().filter(|&&e| e > 3.5).count();
            println!("prompt {k} {what}: {c:?}, {outliers} positions beyond 3.5");
            if (k, what) == NEAR_TIE {
                // the oracle's router at layer 2, position 17 of this prompt has a relative gap of 1.5e-4 between its
                // second and third expert (the smallest of any prompt, below 16-bit noise): the token-by-token path
                // takes the other expert there, and that position's keys and values, which the global layer keeps
                // for every later position, carry it on. Everything before position 17 is inside the bounds.
                let first = errors.iter().position(|&e| e > 3.5);
                // (the alpha.4 kernels add in their own order, so the flip may or may not happen: either is inside S-18)
                assert!(first.is_none() || first == Some(17), "the first position beyond 3.5 is the near-tie's: {errors:?}");
                assert!(c.top_token_share >= 0.9, "{c:?}");
                continue;
            }
            // the rule of tests/prompt.rs: typical positions inside the Phase 5 bounds, and a flipped expert at a router
            // near-tie the only exception (at most 3% of positions)
            assert!(c.top_token_share >= 0.97 && c.median_logit_error <= 0.65 && c.mean_kl <= 5e-3 && outliers * 100 <= 3 * want.len(), "prompt {k} {what}: {c:?}, {outliers} positions beyond 3.5");
        }
    }
}

/// The one (prompt, path) of the six prompts whose router has a near-tie that the token-by-token path resolves the other
/// way and that the cache then carries on (found with the oracle, plan §5, task 7.2).
const NEAR_TIE: (usize, &str) = (3, "token by token");

#[test]
fn s18_greedy_continuations_equal_the_references_on_every_prompt() {
    let _hw = hardware();
    let Some(f) = fixture_in(&dir()) else { return };
    for (k, (prompt, cont)) in f.prompts.iter().enumerate() {
        let mut d = f.decoder();
        let mut logits = d.prefill(prompt, MARGIN + 1, Logits::Last).unwrap().pop().unwrap();
        let mut got = Vec::new();
        for t in 0..cont.len() {
            let token = emberly_oxygen::greedy(&logits);
            got.push(token);
            if t + 1 < cont.len() {
                logits = d.step(token).unwrap();
            }
        }
        assert_eq!(&got, cont, "prompt {k}");
    }
}

#[test]
fn fr7_the_quality_harness_gives_the_same_measures_on_the_q6_k_model_as_on_the_q4_0_model() {
    let _hw = hardware();
    let Some(_) = gpu() else { return };
    let same = ReferenceSet::open(&dir()).unwrap();
    let inputs = Inputs { model_dir: &dir(), same: &same, unquantized: None, manifest: None, conversations: None };
    let r = quality::evaluate(&inputs, &Options { context: CONTEXT, margin: MARGIN, bounds: None }, &Hooks::default()).unwrap();
    println!("{}", r.render());
    for c in &r.categories {
        let m = &c.measures;
        assert!(m.top_token_share >= 0.97 && m.median_logit_error <= 0.65 && m.mean_kl <= 5e-3, "{}: {m:?}", c.category);
    }
    for g in &r.greedy {
        assert_eq!(g.greedy.agreed, g.greedy.generated, "{}: {:?}", g.prompt, g.greedy.first_difference);
    }
    for d in &r.divergence {
        assert_eq!(d.first_layer, None, "{}: {:?}", d.prompt, d.layers);
    }
}

// ---- negative control ---------------------------------------------------------------------------------------------

#[test]
fn s17_control_a_wrong_sub_block_scale_in_the_embedding_table_is_seen_in_the_logits_and_the_continuation() {
    let _hw = hardware();
    let Some(good) = fixture_in(&dir()) else { return };
    let embed = good.weights.tensor("token_embd.weight").unwrap().offset;
    // a copy of the model whose table has one sub-block scale of every row changed: the kind of mistake a kernel that
    // read the wrong scale would make for every row at once
    let copy = std::env::temp_dir().join(format!("oxygen-q6k-control-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&copy);
    std::fs::create_dir_all(&copy).unwrap();
    for entry in std::fs::read_dir(dir()).unwrap().flatten() {
        std::fs::copy(entry.path(), copy.join(entry.file_name())).unwrap();
    }
    let gguf = copy.join("model.gguf");
    let mut bytes = std::fs::read(&gguf).unwrap();
    for row in 0..512 {
        let scale = embed + row * 210 + 192 + 3; // hidden 256: one block per row; sub-block 3's scale
        bytes[scale] = bytes[scale].wrapping_add(60);
    }
    std::fs::write(&gguf, bytes).unwrap();
    let bad = fixture_in(&copy).unwrap();
    let mut worst_share = 1.0f64;
    let mut differs = 0;
    for k in 0..bad.prompts.len() {
        let want = bad.logits(&format!("p{k}.seq_logits"));
        let mut d = bad.decoder();
        let got: Vec<_> = bad.sequence(k).iter().map(|&t| d.step(t).unwrap()).collect();
        let c = helper::compare(&want, &got);
        println!("prompt {k} with a wrong scale: {c:?}");
        worst_share = worst_share.min(c.top_token_share);
        if c.largest_logit_error > 3.5 || c.mean_kl > 5e-3 {
            differs += 1;
        }
    }
    std::fs::remove_dir_all(&copy).unwrap();
    assert!(differs >= 4 && worst_share < 0.97, "the wrong scale was not seen: {differs} prompts differ, worst share {worst_share}");
}
