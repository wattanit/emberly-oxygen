//! S-22 on the real model (plan task 19.3; FR-93, FR-104, S-22, S-17): three multi-turn conversations (English, Thai,
//! and one with thinking on), each run with the cache of the turn before reused and from an empty cache. Part one runs
//! them through the engine and a session and compares the replies (greedy, so equal tokens mean equal text and equal
//! reasoning); part two drives a decoder by hand and compares the logits of every generated position, reused against
//! cold, with S-17's marks of the category (Requirements §11). Slow tier: a few minutes on the GPU.
//! `cargo test --release -p emberly-oxygen --test reuse_real -- --ignored --nocapture --test-threads=1`

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use emberly_oxygen::chat::{History, Piece, Session, SessionOptions, Splitter, Stops};
use emberly_oxygen::engine::{Engine, EngineOptions, Request};
use emberly_oxygen::gpu::kernels::Kernels;
use emberly_oxygen::model::{Decoder, DecoderOptions, Logits, Weights};
use emberly_oxygen::{greedy, Sampling, SpmTokenizer};

#[path = "common/quality.rs"]
mod quality;
mod hardware;
use hardware::{gpu, hardware};

const MARGIN: usize = 1024;
const CONTEXT: usize = 4096;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/gemma-4-26b-a4b-it")
}

struct Conversation {
    name: &'static str,
    turns: &'static [&'static str],
    thinking: bool,
    max_new: usize,
    /// The S-17 marks of the category: top-token share at least, largest error, median error and mean KL within.
    marks: (f64, f64, f64, f64),
}

const ENGLISH_MARKS: (f64, f64, f64, f64) = (0.9540, 15.46, 0.946, 2.36e-2);
const THAI_MARKS: (f64, f64, f64, f64) = (0.995, 18.08, 0.595, 9.86e-3);

const CONVERSATIONS: [Conversation; 3] = [
    Conversation { name: "english", turns: &["What is the capital of France?", "And roughly how many people live there?", "Thank you. Name one museum worth visiting."], thinking: false, max_new: 48, marks: ENGLISH_MARKS },
    Conversation { name: "thai", turns: &["สวัสดี ช่วยแนะนำสถานที่ท่องเที่ยวในเชียงใหม่หน่อย", "แล้วอาหารที่ควรลองมีอะไรบ้าง", "ขอบคุณมาก"], thinking: false, max_new: 64, marks: THAI_MARKS },
    Conversation { name: "english with thinking on", turns: &["Is 91 a prime number?", "What about 97?", "Which of the two is larger?"], thinking: true, max_new: 160, marks: ENGLISH_MARKS },
];

/// Part one: the replies of a conversation through the engine, with the cache reused (`flush` false) or emptied by an
/// unrelated request before every turn.
fn through_the_engine(engine: &Engine, tokenizer: &SpmTokenizer, stops: &Stops, c: &Conversation, flush: bool) -> Vec<(String, Option<String>, usize, usize)> {
    let mut session = Session::new(None, SessionOptions { context: CONTEXT, max_new_tokens: c.max_new, sampling: Sampling::default(), thinking: c.thinking }).unwrap();
    c.turns
        .iter()
        .map(|user| {
            if flush {
                for _ in 0..2 {
                    let req = Request { prompt: vec![2, 9259, 236764], max_new_tokens: 1, sampling: Sampling::default(), generator: None, stops: vec![], cancel: Arc::new(AtomicBool::new(false)) };
                    engine.run(req, &mut |_| true).unwrap();
                }
            }
            let t = session.turn(engine, tokenizer, stops, user, &mut |_| {}).unwrap();
            (t.text, t.reasoning, t.stats.reused_tokens, t.stats.prompt_tokens)
        })
        .collect()
}

#[test]
#[ignore = "slow tier: the real model, about a minute"]
fn s22_three_conversations_reply_the_same_with_reuse_as_from_an_empty_cache_on_the_real_model() {
    let _hw = hardware();
    let Some(_gpu) = gpu() else { return };
    let engine = Engine::start(&dir(), EngineOptions { context: CONTEXT, margin: MARGIN, kv_budget: None, idle_unload: None, reuse: true, comfort: None }).unwrap();
    let tokenizer = SpmTokenizer::load(&dir()).unwrap();
    let stops = Stops::load(&dir(), &tokenizer).unwrap();
    for c in &CONVERSATIONS {
        let reused = through_the_engine(&engine, &tokenizer, &stops, c, false);
        let cold = through_the_engine(&engine, &tokenizer, &stops, c, true);
        for (k, (a, b)) in reused.iter().zip(&cold).enumerate() {
            println!("{} turn {}: prompt {} tokens, reused {} with the cache and {} after a flush; reply {:?}", c.name, k + 1, a.3, a.2, b.2, a.0.chars().take(60).collect::<String>());
            assert_eq!((&a.0, &a.1), (&b.0, &b.1), "{} turn {}: the reply with reuse differs from the reply from an empty cache", c.name, k + 1);
        }
        // the first turn reuses only what it shares with the cache of the conversation before (the start of the prompt)
        assert!(reused[0].2 <= 4 && reused[0].2 < reused[0].3, "the first turn has little to reuse: {reused:?}");
        assert!(reused[1..].iter().all(|r| r.2 > 0), "{}: every later turn reuses part of the cache: {reused:?}", c.name);
    }
}

/// Part two: a conversation driven through a decoder by hand. Each turn is rendered from the history with the chat
/// template; the reused path rewinds to the common prefix with the cache when it can; its logits at every generated
/// position are compared with a cold pass over the same tokens on a second decoder.
#[test]
#[ignore = "slow tier: the real model, a few minutes"]
fn s22_the_logits_of_reused_turns_agree_with_a_cold_pass_within_the_marks_of_their_category() {
    let _hw = hardware();
    let Some(gpu) = gpu() else { return };
    let kernels = Kernels::new(&gpu).unwrap();
    let weights = Weights::load(&dir(), &gpu).unwrap();
    let tokenizer = SpmTokenizer::load(&dir()).unwrap();
    let stops = Stops::load(&dir(), &tokenizer).unwrap();
    let stop_ids = stops.stop_ids();
    let options = DecoderOptions { context: CONTEXT, margin: MARGIN, budget: None };
    let mut reuse = Decoder::new(&gpu, &kernels, &weights, options).unwrap();
    let mut cold = Decoder::new(&gpu, &kernels, &weights, options).unwrap();
    for c in &CONVERSATIONS {
        reuse.reset();
        let mut cached: Vec<u32> = Vec::new();
        let mut history = History::new(None, c.thinking);
        let (mut reference, mut other) = (Vec::new(), Vec::new());
        for (k, user) in c.turns.iter().enumerate() {
            history.push_user(user);
            let ids = tokenizer.encode(&history.prompt().unwrap()).unwrap();
            let common = cached.iter().zip(&ids).take_while(|(a, b)| a == b).count().min(ids.len() - 1);
            let reused = if cached.len() - common <= MARGIN && reuse.rewind(common).is_ok() { common } else { 0 };
            if reused == 0 {
                reuse.reset();
            }
            // greedy reply, keeping the logits that chose each token
            let mut logits = reuse.prefill(&ids[reused..], MARGIN + 1, Logits::Last).unwrap().pop().unwrap();
            let (mut chosen, mut all_logits) = (Vec::new(), Vec::new());
            while chosen.len() < c.max_new {
                let token = greedy(&logits);
                all_logits.push(logits.clone());
                chosen.push(token);
                if stop_ids.contains(&token) {
                    break;
                }
                if chosen.len() < c.max_new {
                    logits = reuse.step(token).unwrap();
                }
            }
            let fed = reuse.len() - ids.len(); // reply tokens in the cache (the last one chosen was not fed)
            cached = ids.iter().copied().chain(chosen.iter().copied().take(fed)).collect();
            // the same tokens through a cold pass: the logits at the prompt's last position and at every reply token
            cold.reset();
            let cold_logits = cold.prefill(&cached, MARGIN + 1, Logits::All).unwrap();
            let cold_here: Vec<Vec<f32>> = cold_logits[ids.len() - 1..].to_vec();
            assert_eq!(cold_here.len(), all_logits.len(), "one set of logits per chosen token");
            reference.extend(cold_here);
            other.extend(all_logits);
            println!("{} turn {}: prompt {} tokens, {} reused; reply of {} tokens", c.name, k + 1, ids.len(), reused, chosen.len());
            // the reply as the session would keep it
            let text = tokenizer.decode(&chosen.iter().copied().filter(|t| !stop_ids.contains(t)).collect::<Vec<_>>()).unwrap();
            let (mut reply, mut reasoning) = (String::new(), String::new());
            if c.thinking {
                let mut s = Splitter::new();
                let mut pieces = s.push(&text);
                pieces.extend(s.finish());
                for p in pieces {
                    match p {
                        Piece::Reply(t) => reply.push_str(&t),
                        Piece::Reasoning(t) => reasoning.push_str(&t),
                    }
                }
                history.push_reply(&reply, Some(reasoning.trim()));
            } else {
                history.push_reply(&text, None);
            }
        }
        let measured = quality::compare(&reference, &other);
        println!("{}: reused against cold over {} positions: {measured:?}", c.name, other.len());
        let (share, largest, median, kl) = c.marks;
        assert!(measured.top_token_share >= share && measured.largest_logit_error <= largest && measured.median_logit_error <= median && measured.mean_kl <= kl, "{}: outside the marks of its category: {measured:?}", c.name);
    }
}
