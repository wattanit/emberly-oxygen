//! Generation on the tiny model (plan tasks 9.1 to 9.3, 9.5; A-2, FR-16, FR-18, FR-26 to FR-28, FR-34 to FR-36, FR-98,
//! FR-99, S-6, S-10, Spec §2, §14): the engine thread, greedy and sampled generation, stops and limits, a session that a
//! failed or refused turn leaves as it was, the draw test at the real vocabulary's size, and the statistics report.
//! The real-model parts wait for Phase 7 (see the ignored placeholders at the end).

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::{Duration, Instant};

use emberly_oxygen::chat::{Session, SessionOptions, Stops};
use emberly_oxygen::engine::{Engine, EngineOptions, Event, Request, StopReason};
use emberly_oxygen::meter::{Energy, ThermalState};
use emberly_oxygen::stats::RunStats;
use emberly_oxygen::{distribution, Generator, Sampling, SpmTokenizer};
use serde_json::Value;

mod hardware;
use hardware::{gpu, hardware};

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/tiny/tiny-q40")
}

struct World {
    engine: Engine,
    tokenizer: SpmTokenizer,
    stops: Stops,
    prompts: Vec<(Vec<u32>, Vec<u32>)>,
}

fn world() -> Option<World> {
    gpu()?; // visible skip, or a failure when Metal is required
    let engine = Engine::start(&dir(), EngineOptions { context: 160, margin: 8, kv_budget: None, idle_unload: None, reuse: true, comfort: None }).unwrap();
    let tokenizer = SpmTokenizer::load(&dir()).unwrap();
    let stops = Stops::load(&dir(), &tokenizer).unwrap();
    let meta: Value = serde_json::from_str(&std::fs::read_to_string(dir().join("reference.json")).unwrap()).unwrap();
    let ids = |v: &Value| v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect::<Vec<_>>();
    let prompts = meta["prompts"].as_array().unwrap().iter().map(|p| (ids(&p["prompt"]), ids(&p["continuation"]))).collect();
    Some(World { engine, tokenizer, stops, prompts })
}

fn request(prompt: &[u32], max_new: usize) -> Request {
    Request { prompt: prompt.to_vec(), max_new_tokens: max_new, sampling: Sampling::default(), generator: None, stops: vec![], cancel: Arc::new(AtomicBool::new(false)) }
}

fn collect(w: &World, req: Request) -> (Vec<u32>, Result<emberly_oxygen::engine::Finish, String>) {
    let mut tokens = Vec::new();
    let result = w.engine.run(req, &mut |t| {
        tokens.push(t);
        true
    });
    (tokens, result.map_err(|e| e.to_string()))
}

#[test]
fn fr16_greedy_generation_from_a_prompt_equals_the_references_continuation_on_every_prompt() {
    let _hw = hardware();
    let Some(w) = world() else { return };
    for (k, (prompt, continuation)) in w.prompts.iter().enumerate() {
        let (tokens, finish) = collect(&w, request(prompt, continuation.len()));
        let finish = finish.unwrap();
        // S-18 (alpha.4: the kernels add in their own order): the continuation is the reference's until the first
        // position where the reference's own top two logits were close; the tiny model's logits are random, so close
        // means within 0.05 of each other
        if let Some(i) = tokens.iter().zip(continuation).position(|(a, b)| a != b) {
            let set = emberly_oxygen::quality::ReferenceSet::open(&dir()).unwrap();
            let rows = set.rows(k).unwrap();
            let row = &rows[prompt.len() - 1 + i];
            let mut top: Vec<f32> = row.clone();
            top.sort_by(|a, b| b.partial_cmp(a).unwrap());
            assert!(top[0] - top[1] < 0.05, "prompt {k}: token {i} is {}, the reference's is {}, and its top two logits were {} apart", tokens[i], continuation[i], top[0] - top[1]);
        } else {
            assert_eq!(tokens, *continuation, "prompt {k}");
        }
        assert_eq!(finish.reason, StopReason::Length);
        assert_eq!((finish.prompt_tokens, finish.generated_tokens), (prompt.len(), continuation.len()));
    }
}

#[test]
fn fr11_the_engine_runs_the_q6_k_model_and_its_greedy_generation_equals_the_references_continuation() {
    let _hw = hardware();
    let Some(_) = gpu() else { return };
    let q6k = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/tiny/tiny-q6k");
    let engine = Engine::start(&q6k, EngineOptions { context: 160, margin: 8, kv_budget: None, idle_unload: None, reuse: true, comfort: None }).unwrap();
    let meta: Value = serde_json::from_str(&std::fs::read_to_string(q6k.join("reference.json")).unwrap()).unwrap();
    let ids = |v: &Value| v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect::<Vec<_>>();
    for (k, p) in meta["prompts"].as_array().unwrap().iter().enumerate() {
        let (prompt, continuation) = (ids(&p["prompt"]), ids(&p["continuation"]));
        let mut tokens = Vec::new();
        engine.run(request(&prompt, continuation.len()), &mut |t| {
            tokens.push(t);
            true
        })
        .unwrap();
        assert_eq!(tokens, continuation, "prompt {k}");
    }
}

#[test]
fn fr34_a_reply_ends_at_a_stop_id_without_it_at_the_length_limit_and_a_zero_limit_generates_nothing() {
    let _hw = hardware();
    let Some(w) = world() else { return };
    // a prompt whose continuation has a token not seen before; the reply is cut where that token first appears
    let (prompt, continuation, at) = w.prompts.iter().find_map(|(p, c)| (1..c.len()).find(|&i| !c[..i].contains(&c[i])).map(|at| (p, c, at))).expect("a continuation with a second distinct token");
    let mut req = request(prompt, 64);
    req.stops = vec![continuation[at]];
    let (tokens, finish) = collect(&w, req);
    assert_eq!(tokens, continuation[..at], "the stop token itself is not delivered");
    assert_eq!(finish.unwrap().reason, StopReason::Stop);
    let (tokens, finish) = collect(&w, request(prompt, 5));
    assert_eq!((tokens.len(), finish.unwrap().reason), (5, StopReason::Length));
    let (tokens, finish) = collect(&w, request(prompt, 0));
    assert_eq!((tokens.len(), finish.unwrap().generated_tokens), (0, 0));
}

#[test]
fn a2_a_request_cancelled_or_dropped_stops_at_a_token_boundary_and_the_engine_serves_the_next() {
    let _hw = hardware();
    let Some(w) = world() else { return };
    let (prompt, continuation) = &w.prompts[1];
    // the consumer returns false after the third token
    let mut seen = 0;
    let finish = w.engine.run(request(prompt, 64), &mut |_| {
        seen += 1;
        seen < 3
    });
    let finish = finish.unwrap();
    // the engine may be one token ahead when the flag is set: it stops at the next boundary, and the consumer
    // received exactly what it asked for
    assert_eq!((seen, finish.reason), (3, StopReason::Cancelled));
    assert!((3..=5).contains(&finish.generated_tokens), "{}", finish.generated_tokens);
    // the receiver dropped without finishing
    let rx = w.engine.submit(request(prompt, 64)).unwrap();
    assert!(matches!(rx.recv().unwrap(), Event::Token(_)));
    drop(rx);
    // the next request is the same as ever
    let (tokens, finish) = collect(&w, request(prompt, continuation.len()));
    finish.unwrap();
    assert_eq!(tokens, *continuation);
}

#[test]
fn fr18_a_request_that_does_not_fit_the_context_or_names_a_bad_token_fails_before_any_computation_and_the_engine_goes_on() {
    let _hw = hardware();
    let Some(w) = world() else { return };
    let (prompt, continuation) = &w.prompts[4]; // 70 tokens
    let before = w.engine.computed_requests();
    let (tokens, finish) = collect(&w, request(prompt, 100)); // 70 + 100 > 160
    let e = finish.unwrap_err();
    assert!(tokens.is_empty() && e.contains("70") && e.contains("100") && e.contains("160"), "{e}");
    let (_, finish) = collect(&w, request(&[1, 512], 4)); // 512 is outside the vocabulary of 512
    let e = finish.unwrap_err();
    assert!(e.contains("512"), "{e}");
    let (_, finish) = collect(&w, request(&[], 4));
    assert!(finish.unwrap_err().contains("empty"), "an empty prompt");
    assert_eq!(w.engine.computed_requests(), before, "nothing was computed for any of the three");
    let (tokens, finish) = collect(&w, request(prompt, 8));
    finish.unwrap();
    assert_eq!(tokens, continuation[..8]);
}

#[test]
fn s6_the_same_seed_gives_the_same_tokens_another_seed_others_and_the_seed_is_reported() {
    let _hw = hardware();
    let Some(w) = world() else { return };
    let (prompt, _) = &w.prompts[3];
    let sampled = |seed: u64| {
        let mut req = request(prompt, 40);
        req.sampling = Sampling { temperature: 1.0, top_k: 64, top_p: 0.95, ..Sampling::default() };
        req.generator = Some(Generator::new(seed));
        let (tokens, finish) = collect(&w, req);
        let finish = finish.unwrap();
        assert_eq!(finish.generator.as_ref().map(Generator::seed), Some(seed), "the seed comes back with the run");
        tokens
    };
    let (a, b, c) = (sampled(7), sampled(7), sampled(8));
    assert_eq!(a, b);
    assert_ne!(a, c);
    let greedy = collect(&w, request(prompt, 40)).0;
    assert_ne!(a, greedy, "a sampled run is not the greedy one");
}

#[test]
fn fr28_a_sampled_request_without_a_generator_is_refused_naming_the_seed() {
    let _hw = hardware();
    let Some(w) = world() else { return };
    let mut req = request(&w.prompts[0].0, 4);
    req.sampling.temperature = 0.8;
    let e = collect(&w, req).1.unwrap_err();
    assert!(e.contains("seed"), "{e}");
}

#[test]
fn fr98_an_idle_engine_uses_almost_no_cpu() {
    let _hw = hardware();
    let Some(w) = world() else { return };
    collect(&w, request(&w.prompts[0].0, 4)).1.unwrap(); // warm
    let cpu = || {
        let mut u: libc::rusage = unsafe { std::mem::zeroed() };
        // SAFETY: getrusage writes a rusage into the struct we own.
        unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut u) };
        let t = |v: libc::timeval| v.tv_sec as f64 + v.tv_usec as f64 * 1e-6;
        t(u.ru_utime) + t(u.ru_stime)
    };
    let before = cpu();
    std::thread::sleep(Duration::from_secs(3));
    let used = cpu() - before;
    println!("CPU time of the process over 3 idle seconds: {used:.4} s");
    assert!(used < 0.05, "an idle engine must block, not poll: {used} s of CPU in 3 s");
}

// ---- the session (task 9.2) ------------------------------------------------------------------------------------

fn session(context: usize, max_new: usize, sampling: Sampling) -> Session {
    Session::new(None, SessionOptions { context, max_new_tokens: max_new, sampling, thinking: false }).unwrap()
}

#[test]
fn fr35_a_turn_keeps_the_text_the_user_saw_and_the_next_turn_renders_the_whole_history() {
    let _hw = hardware();
    let Some(w) = world() else { return };
    // a seed whose first reply holds no thinking marker (the template would cut it): found by looking
    let (mut s, t1, streamed) = (1..200u64)
        .find_map(|seed| {
            let mut s = session(160, 12, Sampling { temperature: 8.0, seed: Some(seed), ..Sampling::default() });
            let mut streamed = String::new();
            let t1 = s.turn(&w.engine, &w.tokenizer, &w.stops, "hello world", &mut |t| streamed.push_str(t)).unwrap();
            (!t1.text.contains("<|channel>") && !t1.text.contains("<channel|>")).then_some((s, t1, streamed))
        })
        .unwrap();
    assert_eq!(streamed, t1.text, "what was streamed is what the history holds");
    assert_eq!(s.history().messages().len(), 2);
    assert_eq!(s.history().messages()[1].content, t1.text);
    let t2 = s.turn(&w.engine, &w.tokenizer, &w.stops, "and more", &mut |_| {}).unwrap();
    let expected = w.tokenizer.encode(&format!("<bos><|turn>user\nhello world<turn|>\n<|turn>model\n{}<turn|>\n<|turn>user\nand more<turn|>\n<|turn>model\n<|channel>thought\n<channel|>", t1.text.trim())).unwrap();
    assert_eq!(t2.prompt_ids, expected, "each turn is computed from the whole conversation, from an empty cache");
    assert_eq!(s.history().messages().len(), 4);
}

#[test]
fn fr36_a_turn_that_does_not_fit_is_refused_before_computing_and_leaves_the_conversation_as_it_was() {
    let _hw = hardware();
    let Some(w) = world() else { return };
    let mut s = session(200, 20, Sampling::default());
    s.turn(&w.engine, &w.tokenizer, &w.stops, "hi", &mut |_| {}).unwrap();
    let (messages, computed) = (s.history().messages().to_vec(), w.engine.computed_requests());
    let e = s.turn(&w.engine, &w.tokenizer, &w.stops, &"a long message ".repeat(40), &mut |_| {}).unwrap_err().to_string();
    assert!(e.contains("200") && e.contains("20"), "the message names the context and the new tokens: {e}");
    assert_eq!(s.history().messages(), &messages[..]);
    assert_eq!(w.engine.computed_requests(), computed, "nothing was computed");
    s.turn(&w.engine, &w.tokenizer, &w.stops, "ok", &mut |_| {}).unwrap();
}

#[test]
fn a2_an_error_from_the_engine_leaves_the_session_and_its_generator_as_they_were() {
    let _hw = hardware();
    let Some(w) = world() else { return };
    // the session believes in a context of 1000, the engine holds 160: the engine refuses, the session must not change
    let sampling = Sampling { temperature: 8.0, seed: Some(5), ..Sampling::default() };
    let mut big = session(1000, 12, sampling);
    let long = "word ".repeat(200);
    let before = (big.history().messages().to_vec(), big.seed());
    let e = big.turn(&w.engine, &w.tokenizer, &w.stops, &long, &mut |_| {}).unwrap_err().to_string();
    assert!(e.contains("160"), "{e}");
    assert_eq!((big.history().messages().to_vec(), big.seed()), before);
    // the generator did not move: the same seed on a fresh session gives the same reply as this one now does
    let mut fresh = session(160, 12, sampling);
    let a = big.turn(&w.engine, &w.tokenizer, &w.stops, "hello", &mut |_| {}).unwrap().text;
    let b = fresh.turn(&w.engine, &w.tokenizer, &w.stops, "hello", &mut |_| {}).unwrap().text;
    assert_eq!(a, b);
}

#[test]
fn fr28_a_sampled_session_without_a_seed_takes_one_and_reports_it_and_a_given_seed_replays_the_conversation() {
    let _hw = hardware();
    let Some(w) = world() else { return };
    let sampled = Sampling { temperature: 8.0, ..Sampling::default() };
    let free = session(160, 12, sampled);
    assert!(free.seed().is_some(), "a seed taken from the clock, to be printed");
    let greedy = session(160, 12, Sampling::default());
    assert_eq!(greedy.seed(), None);
    let run = |seed| {
        let mut s = session(160, 12, Sampling { seed: Some(seed), ..sampled });
        let a = s.turn(&w.engine, &w.tokenizer, &w.stops, "tell me", &mut |_| {}).unwrap().text;
        let b = s.turn(&w.engine, &w.tokenizer, &w.stops, "more", &mut |_| {}).unwrap().text;
        (a, b)
    };
    assert_eq!(run(3), run(3));
    assert_ne!(run(3), run(4));
}

// ---- draws (task 9.3, S-10) --------------------------------------------------------------------------------------

/// Pearson's statistic of the observed counts against the expected probabilities over the tokens with any.
fn chi_square(counts: &std::collections::HashMap<u32, usize>, expected: &[f64], draws: usize) -> (f64, usize) {
    let mut stat = 0.0;
    let mut cells = 0;
    for (token, &p) in expected.iter().enumerate() {
        if p > 0.0 {
            let e = p * draws as f64;
            let o = *counts.get(&(token as u32)).unwrap_or(&0) as f64;
            stat += (o - e) * (o - e) / e;
            cells += 1;
        } else {
            assert!(!counts.contains_key(&(token as u32)), "token {token} has probability 0 and was drawn");
        }
    }
    (stat, cells)
}

#[test]
fn s10_draws_at_the_real_vocabulary_size_follow_the_adjusted_distribution_and_the_test_sees_a_wrong_one() {
    let _hw = hardware(); // keeps other tests off the CPU while this one times
    let vocab = 262_144;
    // logits: a spread of 40 clearly separated high scores over a long tail of low ones
    let mut state = 12345u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let logits: Vec<f32> = (0..vocab).map(|i| if i % 6553 == 17 { 6.0 + next() as f32 * 2.0 } else { next() as f32 * 3.0 - 6.0 }).collect();
    let sampling = Sampling { temperature: 0.8, top_k: 20, top_p: 0.9, ..Sampling::default() };
    let expected = distribution(&logits, &[], &sampling).unwrap();
    let kept = expected.iter().filter(|&&p| p > 0.0).count();
    assert!(kept > 3 && kept <= 20, "{kept} tokens kept");
    let draws = 3000;
    let mut g = Generator::new(2026);
    let mut counts = std::collections::HashMap::new();
    let start = Instant::now();
    for _ in 0..draws {
        *counts.entry(g.choose(&logits, &[], &sampling).unwrap()).or_insert(0) += 1;
    }
    println!("{draws} draws over {vocab} logits took {:?}", start.elapsed());
    let (stat, cells) = chi_square(&counts, &expected, draws);
    // critical value of chi-square at p = 0.001 for df = cells - 1, by the Wilson-Hilferty approximation
    let df = (cells - 1) as f64;
    let critical = df * (1.0 - 2.0 / (9.0 * df) + 3.090 * (2.0 / (9.0 * df)).sqrt()).powi(3);
    println!("chi-square {stat:.1} over {cells} tokens, critical {critical:.1}");
    assert!(stat < critical, "the draws do not follow the distribution: {stat} >= {critical}");
    // a wrong distribution (top-p ignored) is seen by the same test on the same draws
    let wrong = distribution(&logits, &[], &Sampling { top_p: 1.0, ..sampling }).unwrap();
    if wrong.iter().filter(|&&p| p > 0.0).count() > kept {
        let (wrong_stat, _) = chi_square(&counts, &wrong, draws);
        assert!(wrong_stat > critical, "the test cannot tell the controls apart: {wrong_stat}");
    }
}

// ---- statistics (task 9.5, FR-99) --------------------------------------------------------------------------------

fn stats(energy: Result<Energy, String>) -> RunStats {
    RunStats {
        prompt_tokens: 12,
        reused_tokens: 0,
        load_time: None,
        generated_tokens: 21,
        time_to_first_token: Duration::from_millis(250),
        decode_time: Duration::from_secs(2),
        energy,
        thermal_start: ThermalState::Nominal,
        thermal_end: ThermalState::Fair,
        memory_bytes: Some(3 << 30),
        idle_prefill: Duration::ZERO,
        idle_prefill_tokens: 0,
        governor: None,
    }
}

#[test]
fn fr99_the_report_gives_every_figure_and_says_unavailable_where_the_system_gives_none() {
    let none = stats(Err("no CPU reading".into())).report();
    for needle in ["12 prompt tokens, 21 generated tokens", "time to first token 0.250 s", "10.0 tokens/s", "package power unavailable", "nominal at start, fair at end", "3.00 GiB", "binding limit: none"] {
        assert!(none.contains(needle), "{needle}\n{none}");
    }
    // the GPU alone: package power unavailable, GPU figures present
    let gpu_only = Energy { cpu: None, gpu: Some(21.0), ane: None, dram: None, seconds: 2.0, system_watts: Some(40.0) };
    let r = stats(Ok(gpu_only)).report();
    assert!(r.contains("package power unavailable") && r.contains("GPU power 10.50 W") && r.contains("1.000 J per generated token") && r.contains("system power 40.00 W"), "{r}");
    // both CPU and GPU: package power and energy per token
    let full = Energy { cpu: Some(10.5), gpu: Some(21.0), ane: None, dram: Some(10.5), seconds: 2.0, system_watts: None };
    let r = stats(Ok(full)).report();
    assert!(r.contains("package power 21.00 W") && r.contains("2.000 J per generated token") && r.contains("system power unavailable"), "{r}");
    // one token: no speed
    let mut one = stats(Err("x".into()));
    one.generated_tokens = 1;
    assert!(one.report().contains("generation speed unavailable"));
}

#[test]
fn fr99_a_real_generation_carries_its_statistics() {
    let _hw = hardware();
    let Some(w) = world() else { return };
    let (_, finish) = collect(&w, request(&w.prompts[3].0, 20));
    let f = finish.unwrap();
    assert!(f.time_to_first_token > Duration::ZERO && f.decode_time > Duration::ZERO);
    let s = f.run_stats();
    assert_eq!((s.prompt_tokens, s.generated_tokens), (40, 20));
    assert!(s.tokens_per_second().unwrap() > 0.0 && s.memory_bytes.is_some());
    println!("{}", s.report());
}

// ---- pending for the real model (Phase 7) -------------------------------------------------------------------------

#[test]
#[ignore = "pending Phase 7: needs the real model running on the GPU and the owner's go for its references"]
fn real_model_one_greedy_chat_turn_equals_the_stored_references_reply() {
    unreachable!("written when the real model runs: plan task 9.7");
}

#[test]
#[ignore = "pending Phase 7: needs the real model running on the GPU and the owner's go for its references"]
fn real_model_greedy_and_sampled_chat_transcripts_in_english_and_thai_are_saved_for_the_owner() {
    unreachable!("written when the real model runs: plan task 9.7");
}
