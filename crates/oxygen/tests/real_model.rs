//! The real 26B model on the GPU, the parts that need no reference (plan tasks 7.1 and the sanity run before 7.4;
//! FR-89, FR-91, FR-92, S-6, Spec §3.1, §3.2, §4): the pinned file loads and every tensor is wired, the cache is
//! checked against a budget before anything is allocated, a chat reply in English and one in Thai are finite,
//! coherent and bit-identical on a second run. It reads no stored reference: the comparison with prompt A's
//! reference (7.4, 7.5) waits for the owner's go on the real-model reference runs, and `real_prompt_a_*` below is its
//! named placeholder. Needs `models/gemma-4-26b-a4b-it` (`cd oracle && uv run python download.py gemma-4-26b-a4b-it`).

use std::path::PathBuf;
use std::time::Instant;

use emberly_oxygen::chat::{render_ids, Message, RenderOptions, Role, Stops};
use emberly_oxygen::gpu::kernels::Kernels;
use emberly_oxygen::kv::KvPlan;
use emberly_oxygen::meter::memory_footprint;
use emberly_oxygen::model::{Decoder, DecoderOptions, Logits, Weights};
use emberly_oxygen::SpmTokenizer;

mod hardware;
use hardware::{gpu, hardware};

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/gemma-4-26b-a4b-it")
}

#[test]
fn fr91_the_real_configuration_is_budget_checked_before_allocation_and_its_cache_equals_the_plan() {
    let _hw = hardware();
    let Some(gpu) = gpu() else { return };
    let before = memory_footprint().unwrap();
    let weights = Weights::load(&dir(), &gpu).expect("the pinned model loads; fetch it with `cd oracle && uv run python download.py gemma-4-26b-a4b-it`");
    let kernels = Kernels::new(&gpu).unwrap();
    let after_load = memory_footprint().unwrap();
    println!(
        "loaded: file {} bytes in one buffer of {} bytes, {} tensors wired, load {:?} (map+parse {:?}, validate {:?}, wrap {:?}); footprint +{} MiB",
        weights.mapped_bytes(), weights.buffer().len(), weights.tensor_count(), weights.times.map_and_parse + weights.times.validate + weights.times.wrap,
        weights.times.map_and_parse, weights.times.validate, weights.times.wrap, after_load.saturating_sub(before) >> 20
    );
    let (context, margin) = (32_768, 1_024);
    let plan = KvPlan::new(&weights.config, context, margin);
    assert_eq!(plan.bytes(), 1_090_519_040, "the plan's figure (plan §5, Phase 5)");
    // a budget below the cache is refused before anything is allocated, naming both figures (FR-91)
    let refused = Decoder::new(&gpu, &kernels, &weights, DecoderOptions { context, margin, budget: Some(plan.bytes() - 1) });
    let message = refused.err().expect("a budget one byte short is refused").to_string();
    assert!(message.contains("1090519040") || message.contains("1,090,519,040") || message.contains("1090519039"), "{message}");
    assert!(memory_footprint().unwrap() < after_load + (256 << 20), "the refusal allocated no cache");
    // the real configuration under a 16 GB budget (FR-91)
    let d = Decoder::new(&gpu, &kernels, &weights, DecoderOptions { context, margin, budget: Some(16 << 30) }).unwrap();
    assert_eq!(d.kv_bytes(), plan.bytes(), "allocated cache equals the plan");
    let footprint = memory_footprint().unwrap();
    println!("decoder at the default context: cache {} bytes, footprint {} MiB ({} MiB over before loading)", d.kv_bytes(), footprint >> 20, footprint.saturating_sub(before) >> 20);
    assert!(footprint.saturating_sub(before) < (16u64 << 30), "FR-91's 16 GB");
}

struct Reply {
    tokens: Vec<u32>,
    text: String,
    hash: u64,
    seconds: f64,
}

fn fnv(h: &mut u64, bits: u32) {
    for b in bits.to_le_bytes() {
        *h = (*h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
}

/// One greedy reply of at most `max` tokens: the chat prompt through the prompt pass, then one step per token. Every
/// logit is checked finite; `hash` covers the bits of every logit vector.
fn reply(gpu: &emberly_oxygen::gpu::Gpu, kernels: &Kernels, weights: &Weights, tokenizer: &SpmTokenizer, stops: &Stops, question: &str, max: usize) -> Reply {
    let prompt = render_ids(tokenizer, &[Message { role: Role::User, content: question.into(), reasoning: None }], RenderOptions { thinking: false, generation_prompt: true }).unwrap();
    let mut d = Decoder::new(gpu, kernels, weights, DecoderOptions { context: 512, margin: 63, budget: None }).unwrap();
    let start = Instant::now();
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut check = |logits: &[f32]| {
        assert!(logits.iter().all(|x| x.is_finite()), "a logit is not finite");
        logits.iter().for_each(|x| fnv(&mut hash, x.to_bits()));
    };
    let mut logits = d.prefill(&prompt, 64, Logits::Last).unwrap().pop().unwrap();
    check(&logits);
    let (mut tokens, mut stream) = (Vec::new(), tokenizer.stream_decoder());
    let mut text = String::new();
    for i in 0..max {
        let token = emberly_oxygen::greedy(&logits);
        if stops.is_stop(token) {
            break;
        }
        tokens.push(token);
        text.push_str(&stream.push(token).unwrap());
        if i + 1 < max {
            logits = d.step(token).unwrap();
            check(&logits);
        }
    }
    text.push_str(&stream.finish());
    Reply { tokens, text, hash, seconds: start.elapsed().as_secs_f64() }
}

#[test]
fn s6_a_chat_reply_in_english_and_one_in_thai_are_finite_coherent_and_bit_identical_on_a_second_run() {
    let _hw = hardware();
    let Some(gpu) = gpu() else { return };
    let weights = Weights::load(&dir(), &gpu).unwrap();
    let kernels = Kernels::new(&gpu).unwrap();
    let tokenizer = SpmTokenizer::load(&dir()).unwrap();
    let stops = Stops::load(&dir(), &tokenizer).unwrap();
    for (question, is_thai) in [("What is the capital of France? Answer in one short sentence.", false), ("เมืองหลวงของประเทศไทยคืออะไร ตอบสั้นๆ หนึ่งประโยค", true)] {
        let a = reply(&gpu, &kernels, &weights, &tokenizer, &stops, question, 32);
        let b = reply(&gpu, &kernels, &weights, &tokenizer, &stops, question, 32);
        println!("{question}\n  reply ({} tokens, {:.1} tokens/s incl. the prompt pass): {:?}", a.tokens.len(), a.tokens.len() as f64 / a.seconds, a.text);
        assert_eq!((a.tokens.clone(), a.hash), (b.tokens.clone(), b.hash), "two runs are bit-identical (S-6)");
        assert!(!a.text.trim().is_empty() && !a.text.contains('\u{fffd}'), "{:?}", a.text);
        let mut distinct = a.tokens.clone();
        distinct.sort_unstable();
        distinct.dedup();
        assert!(distinct.len() >= 4, "a degenerate reply: {:?}", a.text);
        if is_thai {
            assert!(a.text.chars().any(|c| ('\u{0e00}'..='\u{0e7f}').contains(&c)), "the reply to a Thai question has no Thai: {:?}", a.text);
        } else {
            assert!(a.text.contains("Paris"), "{:?}", a.text);
        }
    }
}

#[test]
fn fr6_the_divergence_tools_layer_runner_runs_every_kind_of_real_layer_and_gives_finite_output() {
    use emberly_oxygen::gpu::Arena;
    use emberly_oxygen::model::{Layer, Scratch};
    let _hw = hardware();
    let Some(gpu) = gpu() else { return };
    let weights = Weights::load(&dir(), &gpu).unwrap();
    let kernels = Kernels::new(&gpu).unwrap();
    let h = weights.config.hidden as usize;
    // layer 0 is sliding, layer 5 is the first global layer of the real pattern: the tool feeds each layer the
    // reference's own input (the real references do not exist yet), so a fixed pseudo-random input stands in
    let mut x = 88172645463325252u64;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        ((x >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32
    };
    for index in [0usize, 5, 29] {
        let mut arena = Arena::new(&gpu, 8 << 20).unwrap();
        let scratch = Scratch::new(&mut arena, &weights.config).unwrap();
        let (input, output) = (arena.f16(h).unwrap(), arena.f16(h).unwrap());
        let mut layer = Layer::new(&gpu, &kernels, &weights, index, 4).unwrap();
        for p in 0..3 {
            arena.write_f16(input, &(0..h).map(|_| next()).collect::<Vec<_>>());
            let mut cmds = gpu.commands().unwrap();
            layer.encode(&mut cmds, &arena, &scratch, input, output, p);
            cmds.finish().unwrap();
            let out = arena.read_f16(output);
            assert!(out.iter().all(|v| v.is_finite()) && out.iter().any(|v| *v != 0.0), "layer {index} position {p}");
        }
    }
}

// ---- pending (7.4, 7.5, 7.6): need the stored same-weights reference of prompt A, after the owner's go ----------------

#[test]
#[ignore = "pending the owner's go on the real-model reference runs (plan §7 decision 3): prompt A's logits and 64 greedy tokens against its stored reference"]
fn real_prompt_a_logits_and_greedy_continuation_agree_with_the_stored_reference() {
    unreachable!("written when prompt A's reference exists: plan tasks 7.4, 7.6");
}
