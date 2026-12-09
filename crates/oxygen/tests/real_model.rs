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
        let layer = Layer::new(&gpu, &kernels, &weights, index, 4).unwrap();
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

// ---- 7.4: prompt A against its stored same-weights reference --------------------------------------------------------
// (7.5 and 7.6 wait for the rest of the references.)

/// Where the stored references live (outside git, plan §4): `$OXYGEN_REFERENCES`, else `~/emberly-oxygen-references`.
fn references() -> PathBuf {
    std::env::var_os("OXYGEN_REFERENCES")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(std::env::var_os("HOME").expect("HOME")).join("emberly-oxygen-references"))
}

#[test]
#[ignore = "real model and prompt A's stored reference (~/emberly-oxygen-references/prompt-a/same-weights, made by oracle/real_reference.py); a few seconds on the GPU"]
fn real_prompt_a_logits_and_greedy_continuation_agree_with_the_stored_reference() {
    use emberly_oxygen::gpu::Arena;
    use emberly_oxygen::model::{Layer, Scratch};
    use emberly_oxygen::quality::{greedy_agreement, position_measures, run_engine, summarize, Hooks, Options, ReferenceSet};
    let _hw = hardware();
    let Some(gpu) = gpu() else { return };
    let reference = ReferenceSet::open(&references().join("prompt-a/same-weights")).expect("prompt A's reference: run oracle/real_reference.py (plan task 3.5)");
    let entry = &reference.entries()[0];
    assert_eq!((entry.prompt.len(), entry.continuation.len()), (40, 8), "prompt A is 40 tokens with an 8-token continuation");
    let options = Options { context: entry.prompt.len() + entry.continuation.len(), margin: 511, bounds: None };
    let run = run_engine(&dir(), &reference, &options, &Hooks::default()).unwrap();

    // logits at every stored position (47: the prompt and the continuation but its last token)
    let rows = reference.rows(0).unwrap();
    assert_eq!(run.logits[0].len(), rows.len());
    assert!(run.logits[0].iter().flatten().all(|x| x.is_finite()), "every engine logit is finite");
    let measures = position_measures(&reference.positions(0), &rows, &run.logits[0]);
    let m = summarize(&measures);
    println!("prompt A, {} positions: top-token share {:.4}, largest error {:.3}, median error {:.3}, mean KL {:.3e}, largest KL {:.3e}", m.positions, m.top_token_share, m.largest_logit_error, m.median_logit_error, m.mean_kl, m.largest_kl);
    for p in &measures {
        if !p.top_matches || p.largest_error > 3.0 {
            println!("  position {}: error {:.3}, KL {:.3e}, top token {}, reference gap {:.3}", p.position, p.largest_error, p.kl, if p.top_matches { "equal" } else { "differs" }, p.reference_gap);
        }
    }
    // 8 greedy tokens against the stored continuation
    let gaps: Vec<f64> = (0..entry.continuation.len()).map(|t| measures[entry.prompt.len() - 1 + t].reference_gap).collect();
    let greedy = greedy_agreement(&entry.continuation, &run.continuations[0], &gaps);
    println!("greedy: {} of {} tokens equal; engine {:?}, reference {:?}", greedy.agreed, greedy.generated, run.continuations[0], entry.continuation);
    assert_eq!(greedy.agreed, greedy.generated, "{greedy:?}");

    // each layer from the reference's own input: its error relative to the layer's largest value, and where in
    // the prompt the worst position of the odd ones is
    let weights = Weights::load(&dir(), &gpu).unwrap();
    let kernels = Kernels::new(&gpu).unwrap();
    let h = weights.config.hidden as usize;
    let layers = run.layers[0].as_ref().expect("prompt A stores every layer's output");
    println!("layers, relative error: {}", layers.iter().enumerate().map(|(i, e)| format!("L{i} {:.1e}", e.relative_to_max)).collect::<Vec<_>>().join(", "));
    assert!(layers.iter().all(|e| e.relative_to_max.is_finite()));
    for index in [0usize, 28, 29] {
        let (n, want) = reference.layer_rows(0, &format!("layer{index}")).unwrap();
        let (_, input) = reference.layer_rows(0, &if index == 0 { "embed".to_string() } else { format!("layer{}", index - 1) }).unwrap();
        let mut arena = Arena::new(&gpu, 8 << 20).unwrap();
        let scratch = Scratch::new(&mut arena, &weights.config).unwrap();
        let (a, b) = (arena.f16(h).unwrap(), arena.f16(h).unwrap());
        let layer = Layer::new(&gpu, &kernels, &weights, index, n).unwrap();
        let mut per_position = Vec::new();
        for p in 0..n {
            arena.write_f16(a, &input[p * h..(p + 1) * h]);
            let mut cmds = gpu.commands().unwrap();
            layer.encode(&mut cmds, &arena, &scratch, a, b, p);
            cmds.finish().unwrap();
            let got = arena.read_f16(b);
            let err = got.iter().zip(&want[p * h..(p + 1) * h]).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            let big = want[p * h..(p + 1) * h].iter().map(|x| x.abs()).fold(0.0f32, f32::max);
            per_position.push((p, err, big));
        }
        per_position.sort_by(|x, y| y.1.partial_cmp(&x.1).unwrap());
        println!("layer {index}, positions with the largest error (position, error, that position's largest value): {:?}", &per_position[..4]);
    }
}

/// The fast tier's real-model smoke (plan task 7.6, Spec §17): one short prompt of the real set, 16 greedy tokens from
/// the engine, equal to the first 16 of the stored same-weights reference's continuation. It reads only the prompt's
/// tokens and the continuation from `reference.json` (not the 4 GB of tensors), so it costs the model's load, a
/// prompt pass and 15 steps: under a minute when the file is warm. The slow comparison (logits, every prompt) is the
/// ignored test above and the quality harness.
#[test]
fn smoke_one_short_prompt_16_greedy_tokens_equal_the_stored_same_weights_reference() {
    let _hw = hardware();
    let Some(gpu) = gpu() else { return };
    let path = references().join("same-weights/reference.json");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}; the real references are made by oracle/reference_session.py (plan task 3.8)", path.display()));
    let meta: serde_json::Value = serde_json::from_str(&text).unwrap();
    let entry = meta["prompts"].as_array().unwrap().iter().find(|p| p["id"] == "english-short").expect("english-short is in the reference");
    let ids = |v: &serde_json::Value| -> Vec<u32> { v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect() };
    let (prompt, stored) = (ids(&entry["prompt"]), ids(&entry["continuation"]));
    assert!(stored.len() >= 16 && prompt.len() < 64, "a short prompt with a continuation of at least 16 tokens");
    let stored = &stored[..16];

    let started = Instant::now();
    let kernels = Kernels::new(&gpu).unwrap();
    let weights = Weights::load(&dir(), &gpu).unwrap();
    let mut decoder = Decoder::new(&gpu, &kernels, &weights, DecoderOptions { context: prompt.len() + 16, margin: 511, budget: None }).unwrap();
    let mut logits = decoder.prefill(&prompt, 512, Logits::Last).unwrap().pop().unwrap();
    let mut engine = Vec::new();
    for t in 0..16 {
        let token = emberly_oxygen::greedy(&logits);
        engine.push(token);
        if t < 15 {
            logits = decoder.step(token).unwrap();
        }
    }
    println!("smoke: {} prompt tokens, 16 greedy tokens in {:.1} s; engine {engine:?}", prompt.len(), started.elapsed().as_secs_f64());
    assert_eq!(engine, stored, "the engine's 16 greedy tokens equal the stored reference's");

    // the control: the same comparison does see one different token
    let mut wrong = stored.to_vec();
    wrong[9] ^= 1;
    assert_ne!(engine, wrong, "a continuation with one token changed is told apart");
}

/// Plan task 14.4 (FR-93, S-22): on the real model, a second turn that goes back inside the ring's margin and a
/// prompt pass over the new positions gives the logits of a cold pass over the whole second turn. The difference is
/// printed (plan §5, Phase 14); it is bounded by S-17's per-category marks, here as: the same top token and a largest
/// error within the tightest alpha.1 mark (14.34); measured 0.51 on 2026-12-07 (a 3-position chunk against a 42-position one).
#[test]
fn smoke_s22_a_reused_second_turn_gives_the_logits_of_a_cold_pass_on_the_real_model() {
    let _hw = hardware();
    let Some(gpu) = gpu() else { return };
    let path = references().join("same-weights/reference.json");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let meta: serde_json::Value = serde_json::from_str(&text).unwrap();
    let entry = meta["prompts"].as_array().unwrap().iter().find(|p| p["id"] == "english-short").unwrap();
    let ids = |v: &serde_json::Value| -> Vec<u32> { v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect() };
    let (prompt, stored) = (ids(&entry["prompt"]), ids(&entry["continuation"]));
    let kernels = Kernels::new(&gpu).unwrap();
    let weights = Weights::load(&dir(), &gpu).unwrap();
    let margin = 511;
    let mut decoder = Decoder::new(&gpu, &kernels, &weights, DecoderOptions { context: 256, margin, budget: None }).unwrap();
    // turn 1: the prompt and eight reply tokens fed to the cache
    decoder.prefill(&prompt, 512, Logits::Last).unwrap();
    for &t in &stored[..8] {
        decoder.step(t).unwrap();
    }
    // turn 2: the history, then three tokens of the user's: the cache is reused up to the end of the reply
    let mut second = prompt.clone();
    second.extend(&stored[..8]);
    second.extend([106, 107, 108]);
    let common = prompt.len() + 8;
    decoder.rewind(common).unwrap();
    let reused = decoder.prefill(&second[common..], 512, Logits::Last).unwrap().pop().unwrap();
    decoder.reset();
    let cold = decoder.prefill(&second, 512, Logits::Last).unwrap().pop().unwrap();
    let largest = reused.iter().zip(&cold).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let top = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    println!("S-22 on the real model: {} positions reused, {} computed; largest logit difference {largest:.4}, top token {} against {}", common, second.len() - common, top(&reused), top(&cold));
    assert_eq!(top(&reused), top(&cold));
    assert!(largest < 14.34, "largest difference {largest}: not within the alpha.1 mark of the tightest category (code, 14.34)");
}

/// Plan task 17.6 (FR-98, FR-99): on the real model the idle unload frees memory and the next request loads the
/// model again and answers the same. The footprint figures are printed (plan §5, Phase 17).
#[test]
fn smoke_idle_unload_frees_the_real_models_memory_and_the_next_request_reloads_and_answers_the_same() {
    use emberly_oxygen::engine::{Engine, EngineOptions, Request};
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;
    use std::time::Duration;
    let _hw = hardware();
    let Some(_gpu) = gpu() else { return };
    let path = references().join("same-weights/reference.json");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let meta: serde_json::Value = serde_json::from_str(&text).unwrap();
    let entry = meta["prompts"].as_array().unwrap().iter().find(|p| p["id"] == "english-short").unwrap();
    let prompt: Vec<u32> = entry["prompt"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
    let engine = Engine::start(&dir(), EngineOptions { context: 256, margin: 64, kv_budget: None, idle_unload: Some(Duration::from_millis(1500)), reuse: true, comfort: None }).unwrap();
    let ask = |engine: &Engine| {
        let req = Request { prompt: prompt.clone(), max_new_tokens: 6, sampling: Default::default(), generator: None, stops: vec![], cancel: Arc::new(AtomicBool::new(false)) };
        let mut tokens = Vec::new();
        let finish = engine.run(req, &mut |t| {
            tokens.push(t);
            true
        });
        (tokens, finish.unwrap())
    };
    let (first, _) = ask(&engine);
    let loaded = memory_footprint().unwrap();
    let start = Instant::now();
    while engine.is_loaded() {
        assert!(start.elapsed() < Duration::from_secs(30), "the engine did not unload");
        std::thread::sleep(Duration::from_millis(100));
    }
    std::thread::sleep(Duration::from_millis(300));
    let unloaded = memory_footprint().unwrap();
    println!("footprint loaded {} MiB, unloaded {} MiB", loaded >> 20, unloaded >> 20);
    assert!(unloaded < loaded, "the unload frees memory: {} -> {} bytes", loaded, unloaded);
    let (again, finish) = ask(&engine);
    assert_eq!(again, first);
    println!("reload took {:?}", finish.load_time);
    assert!(finish.load_time.is_some());
}

/// Plan task 23.4 (FR-93, S-22): on the real model a three-turn chat with the read-ahead after each reply reuses the
/// whole earlier conversation from turn 2 on, and replies, greedily, as the same chat with the cache flushed before
/// every turn.
#[test]
fn smoke_a_three_turn_chat_reads_each_reply_ahead_and_replies_as_a_cold_one() {
    use emberly_oxygen::chat::{Session, SessionOptions};
    use emberly_oxygen::engine::{Engine, EngineOptions, Request};
    use emberly_oxygen::Sampling;
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;
    let _hw = hardware();
    let Some(_gpu) = gpu() else { return };
    let tokenizer = SpmTokenizer::load(&dir()).unwrap();
    let stops = Stops::load(&dir(), &tokenizer).unwrap();
    let engine = Engine::start(&dir(), EngineOptions { context: 512, margin: 64, kv_budget: None, idle_unload: None, reuse: true, comfort: None }).unwrap();
    let users = ["Name one planet.", "And another?", "Which is bigger?"];
    let run = |warm: bool| -> Vec<(String, usize, usize)> {
        let mut s = Session::new(None, SessionOptions { context: 512, max_new_tokens: 10, sampling: Sampling::default(), thinking: false }).unwrap();
        users
            .iter()
            .map(|u| {
                if !warm {
                    // an unrelated request: the cache no longer matches the conversation
                    for _ in 0..2 {
                        let req = Request { prompt: vec![2, 105, 106], max_new_tokens: 1, sampling: Sampling::default(), generator: None, stops: vec![], cancel: Arc::new(AtomicBool::new(false)) };
                        engine.run(req, &mut |_| true).unwrap();
                    }
                }
                let t = s.turn(&engine, &tokenizer, &stops, u, &mut |_| {}).unwrap();
                if warm {
                    s.warm_next(&engine, &tokenizer).unwrap().recv().unwrap();
                }
                (t.text, t.stats.reused_tokens, t.prompt_ids.len())
            })
            .collect()
    };
    let warm = run(true);
    let cold = run(false);
    println!("with the read-ahead (text, reused, prompt tokens): {warm:?}");
    assert_eq!(warm.iter().map(|x| &x.0).collect::<Vec<_>>(), cold.iter().map(|x| &x.0).collect::<Vec<_>>());
    for (i, w) in warm.iter().enumerate().skip(1) {
        assert!(w.2 - w.1 < 25, "turn {}: {} of {} tokens computed; only the new message and the start of the model's turn should be", i + 1, w.2 - w.1, w.2);
    }
}

/// The largest Metal buffer of the 24 GB MacBook the owner tried (2026-12-09): 14,302,248,960 bytes, under the pinned
/// file's 14,439,363,584.
const SMALLER_MAC_LARGEST_BUFFER: u64 = 14_302_248_960;

#[test]
fn spec31_the_real_file_is_wrapped_in_two_spans_for_a_device_with_the_smaller_macs_buffer_limit_and_replies_the_same() {
    let _hw = hardware();
    let Some(gpu) = gpu() else { return };
    let kernels = Kernels::new(&gpu).unwrap();
    let tokenizer = SpmTokenizer::load(&dir()).unwrap();
    let stops = Stops::load(&dir(), &tokenizer).unwrap();
    let two = Weights::load_with_limit(&dir(), &gpu, Some(SMALLER_MAC_LARGEST_BUFFER)).expect("the file loads under the smaller Mac's limit");
    assert_eq!(two.span_count(), 2);
    let question = "What is the capital of France? Answer in one short sentence.";
    let b = reply(&gpu, &kernels, &two, &tokenizer, &stops, question, 24);
    drop(two);
    let one = Weights::load(&dir(), &gpu).unwrap();
    let a = reply(&gpu, &kernels, &one, &tokenizer, &stops, question, 24);
    assert!(a.text.contains("Paris"), "{:?}", a.text);
    assert_eq!((a.tokens, a.hash), (b.tokens, b.hash), "two spans give the same tokens and the same bits as one");
}
