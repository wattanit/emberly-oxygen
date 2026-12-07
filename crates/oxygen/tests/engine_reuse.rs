//! The engine reuses the cache of the turn before (plan tasks 14.2, 14.3; FR-93, FR-99, FR-104, S-22): the prompt
//! positions that agree with the cached tokens are not computed again, the reply equals a cold engine's, a rollback
//! longer than the ring's margin starts again from 0, and a failed, refused or cancelled request leaves the cache
//! either valid or unused.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use emberly_oxygen::chat::{Session, SessionOptions, Stops};
use emberly_oxygen::engine::{Engine, EngineOptions, Finish, Request};
use emberly_oxygen::stats::RunStats;
use emberly_oxygen::{Sampling, SpmTokenizer};

mod hardware;
use hardware::{gpu, hardware};

const MARGIN: usize = 8;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/tiny/tiny-q40")
}

fn engine() -> Option<Engine> {
    engine_with(MARGIN)
}

fn engine_with(margin: usize) -> Option<Engine> {
    gpu()?;
    Some(Engine::start(&dir(), EngineOptions { context: 160, margin, kv_budget: None, idle_unload: None, reuse: true, comfort: None }).unwrap())
}

fn stream() -> Vec<u32> {
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir().join("reference.json")).unwrap()).unwrap();
    let ids = |v: &serde_json::Value| v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect::<Vec<_>>();
    meta["prompts"].as_array().unwrap().iter().map(|p| [ids(&p["prompt"]), ids(&p["continuation"])].concat()).max_by_key(|s| s.len()).unwrap()
}

fn ask(e: &Engine, prompt: &[u32], max_new: usize) -> (Vec<u32>, Finish) {
    let req = Request { prompt: prompt.to_vec(), max_new_tokens: max_new, sampling: Sampling::default(), generator: None, stops: vec![], cancel: Arc::new(AtomicBool::new(false)) };
    let mut tokens = Vec::new();
    let finish = e
        .run(req, &mut |t| {
            tokens.push(t);
            true
        })
        .unwrap();
    (tokens, finish)
}

/// What a fresh engine answers: no cache, so no reuse.
fn cold(prompt: &[u32], max_new: usize) -> Vec<u32> {
    let e = engine().unwrap();
    let (tokens, finish) = ask(&e, prompt, max_new);
    assert_eq!(finish.reused_tokens, 0);
    tokens
}

#[test]
fn fr93_a_next_turn_that_extends_the_last_one_computes_only_its_new_positions_and_replies_as_a_cold_engine() {
    let _hw = hardware();
    let Some(e) = engine() else { return };
    let s = stream();
    let first = &s[..40];
    let (reply, f1) = ask(&e, first, 12);
    assert_eq!(f1.reused_tokens, 0);
    let mut second = first.to_vec();
    second.extend(&reply);
    second.extend(&s[70..80]);
    let (reply2, f2) = ask(&e, &second, 12);
    // the cache holds the prompt and every reply token that was fed: all but the last
    assert_eq!(f2.reused_tokens, first.len() + reply.len() - 1);
    assert_eq!(reply2, cold(&second, 12));
    // a third turn on the second
    let mut third = second.clone();
    third.extend(&reply2);
    third.push(9);
    let (reply3, f3) = ask(&e, &third, 12);
    assert_eq!(f3.reused_tokens, second.len() + reply2.len() - 1);
    assert_eq!(reply3, cold(&third, 12));
}

#[test]
fn fr93_the_same_prompt_again_reuses_all_but_its_last_position_which_gives_the_logits_for_the_reply() {
    let _hw = hardware();
    let Some(e) = engine() else { return };
    let s = stream();
    let prompt = &s[..30];
    let (a, _) = ask(&e, prompt, 4);
    let (b, f) = ask(&e, prompt, 4);
    assert_eq!(f.reused_tokens, prompt.len() - 1);
    assert_eq!(a, b);
}

#[test]
fn fr93_a_rollback_inside_the_margin_reuses_the_common_prefix_and_a_longer_one_starts_again_from_zero() {
    let _hw = hardware();
    let Some(e) = engine() else { return };
    let s = stream();
    let (reply, _) = ask(&e, &s[..60], 20); // the cache then holds 60 + 19 positions
    let mut held = s[..60].to_vec();
    held.extend(&reply[..19]);
    // differs from the cache from position held.len() - MARGIN on: exactly the margin is given up
    let p = held.len() - MARGIN;
    let mut near = held[..p].to_vec();
    near.extend([7, 8, 9]);
    let (r_near, f) = ask(&e, &near, 10);
    assert_eq!(f.reused_tokens, p);
    assert_eq!(r_near, cold(&near, 10));
    // the cache now holds near + its reply; roll back by more than the margin
    let (reply, _) = ask(&e, &s[..60], 20);
    let mut held = s[..60].to_vec();
    held.extend(&reply[..19]);
    let p = held.len() - MARGIN - 1;
    let mut far = held[..p].to_vec();
    far.extend([7, 8, 9]);
    let (r_far, f) = ask(&e, &far, 10);
    assert_eq!(f.reused_tokens, 0, "more than the margin given up: a pass from 0");
    assert_eq!(r_far, cold(&far, 10));
}

#[test]
fn fr93_an_unrelated_prompt_reuses_nothing_and_a_refused_or_cancelled_request_does_not_break_the_next() {
    let _hw = hardware();
    let Some(e) = engine() else { return };
    let s = stream();
    let (_, _) = ask(&e, &s[..30], 8);
    let (r, f) = ask(&e, &[400, 401, 402, 403], 6);
    assert_eq!(f.reused_tokens, 0);
    assert_eq!(r, cold(&[400, 401, 402, 403], 6));
    // a refused request (too long) leaves the cache as it was
    let mut long = s[..30].to_vec();
    long.extend(std::iter::repeat(5).take(200));
    let req = Request { prompt: long, max_new_tokens: 4, sampling: Sampling::default(), generator: None, stops: vec![], cancel: Arc::new(AtomicBool::new(false)) };
    assert!(e.run(req, &mut |_| true).is_err());
    let (r2, f2) = ask(&e, &[400, 401, 402, 403], 6);
    assert_eq!(f2.reused_tokens, 3);
    assert_eq!(r2, r);
    // a request cancelled after three tokens: the next one reuses what was really fed and replies as a cold engine
    let prompt = &s[..30];
    let cancel = Arc::new(AtomicBool::new(false));
    let req = Request { prompt: prompt.to_vec(), max_new_tokens: 20, sampling: Sampling::default(), generator: None, stops: vec![], cancel: cancel.clone() };
    let mut n = 0;
    let fin = e
        .run(req, &mut |_| {
            n += 1;
            n < 3
        })
        .unwrap();
    assert!((3..=4).contains(&fin.generated_tokens), "cancelled at a token boundary");
    let (r3, f3) = ask(&e, prompt, 12);
    assert!(f3.reused_tokens >= prompt.len() - 1);
    assert_eq!(r3, cold(prompt, 12));
    let _ = cancel.load(Ordering::SeqCst);
}

#[test]
fn fr99_the_statistics_report_the_reused_positions_only_when_there_were_some() {
    let _hw = hardware();
    let Some(e) = engine() else { return };
    let s = stream();
    let (_, f) = ask(&e, &s[..20], 4);
    let none = RunStats { reused_tokens: f.reused_tokens, ..f.run_stats() }.report();
    assert!(!none.contains("reused"), "{none}");
    let (_, f) = ask(&e, &s[..20], 4);
    let some = f.run_stats().report();
    assert!(some.contains("19 of the prompt tokens reused from the cache"), "{some}");
}

/// A conversation through a session, with the cache flushed before each turn (the cold run) or left alone (reuse).
fn conversation(e: &Engine, tokenizer: &SpmTokenizer, stops: &Stops, flush: bool, sampling: Sampling) -> Vec<(String, usize)> {
    let mut s = Session::new(None, SessionOptions { context: 160, max_new_tokens: 6, sampling, thinking: false }).unwrap();
    ["hello world", "tell me more", "and then", "thanks"]
        .iter()
        .map(|user| {
            if flush {
                ask(e, &[400, 401, 402], 1); // an unrelated request: the cache no longer matches
                ask(e, &[400, 401, 402], 1);
            }
            let t = s.turn(e, tokenizer, stops, user, &mut |_| {}).unwrap();
            (t.text, t.stats.reused_tokens)
        })
        .collect()
}

#[test]
fn s22_a_session_conversation_replies_the_same_with_reuse_as_from_an_empty_cache_greedy_and_seeded() {
    let _hw = hardware();
    // a turn gives up the template's empty thought channel and the reply as written (about ten tokens here), more
    // than the margin of 8 the other tests use; the real margin is 1,024
    let Some(e) = engine_with(24) else { return };
    let tokenizer = SpmTokenizer::load(&dir()).unwrap();
    let stops = Stops::load(&dir(), &tokenizer).unwrap();
    for sampling in [Sampling::default(), Sampling { temperature: 8.0, seed: Some(11), ..Sampling::default() }] {
        let reused = conversation(&e, &tokenizer, &stops, false, sampling);
        let cold = conversation(&e, &tokenizer, &stops, true, sampling);
        let texts = |c: &[(String, usize)]| c.iter().map(|x| x.0.clone()).collect::<Vec<_>>();
        assert_eq!(texts(&reused), texts(&cold), "temperature {}", sampling.temperature);
        assert!(reused[1..].iter().all(|x| x.1 > 0), "every later turn reuses part of the cache: {reused:?}");
        assert!(cold.iter().all(|x| x.1 <= 1), "after a flush only the start token can match: {cold:?}");
    }
}
