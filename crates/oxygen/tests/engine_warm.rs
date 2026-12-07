//! Reading the last reply into the cache while idle (plan task 23.1, 23.2; FR-93, FR-98, FR-99, S-22): the next turn
//! computes only its new message, replies as from an empty cache, a request arriving during the read-ahead (or a
//! cancel) leaves the cache consistent, and a rollback longer than the margin is not read ahead.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use emberly_oxygen::chat::{prefix_before_next_user, Message, Role, Session, SessionOptions, Stops};
use emberly_oxygen::engine::{Engine, EngineOptions, Finish, Request};
use emberly_oxygen::{Sampling, SpmTokenizer};

mod hardware;
use hardware::{gpu, hardware};

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/tiny/tiny-q40")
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
    let finish = e.run(req, &mut |t| { tokens.push(t); true }).unwrap();
    (tokens, finish)
}

fn cold(prompt: &[u32], max_new: usize) -> Vec<u32> {
    let e = engine_with(8).unwrap();
    let (tokens, finish) = ask(&e, prompt, max_new);
    assert_eq!(finish.reused_tokens, 0);
    tokens
}

#[test]
fn fr93_after_a_warm_up_the_next_request_computes_only_its_new_tokens_and_replies_as_a_cold_engine() {
    let _hw = hardware();
    let Some(e) = engine_with(8) else { return };
    let s = stream();
    let first = &s[..40];
    let (reply, _) = ask(&e, first, 6);
    // the conversation as the next prompt will begin: the prompt, the whole reply (the last token too), more
    let mut prefix = first.to_vec();
    prefix.extend(&reply);
    let report = e.warm(prefix.clone(), Default::default()).unwrap().recv().unwrap();
    assert!(!report.cancelled && report.skipped.is_none(), "{report:?}");
    assert_eq!(report.reused, first.len() + reply.len() - 1, "the cache held the prompt and the reply but its last token");
    assert_eq!(report.computed, 1);
    let mut second = prefix.clone();
    second.extend(&s[70..76]);
    let (r2, f2) = ask(&e, &second, 8);
    assert_eq!(f2.reused_tokens, prefix.len(), "all of the history is reused, not all but the reply's tail");
    assert_eq!(f2.idle_prefill_tokens, 1);
    assert!(f2.idle_prefill.as_nanos() > 0);
    assert_eq!(r2, cold(&second, 8));
    // a following request has no idle time to report
    let (_, f3) = ask(&e, &second, 2);
    assert_eq!(f3.idle_prefill_tokens, 0);
}

#[test]
fn fr93_a_warm_up_reads_a_long_stretch_in_chunks_and_the_cache_then_gives_a_cold_engines_reply() {
    let _hw = hardware();
    let Some(e) = engine_with(8) else { return };
    let s = stream();
    ask(&e, &s[..20], 4);
    // 60 tokens of a different conversation that share 10 with the cache: within the margin only from 17 to 23
    let mut other = s[..17].to_vec();
    other.extend(&s[30..90]);
    let report = e.warm(other.clone(), Default::default()).unwrap().recv().unwrap();
    assert_eq!(report.reused, 17);
    assert_eq!(report.computed, other.len() - 17);
    let mut next = other.clone();
    next.extend([5, 6, 7]);
    let (r, f) = ask(&e, &next, 6);
    assert_eq!(f.reused_tokens, other.len());
    assert_eq!(r, cold(&next, 6));
}

#[test]
fn fr93_a_cancelled_warm_up_and_a_request_that_arrives_during_one_leave_the_cache_consistent() {
    let _hw = hardware();
    let Some(e) = engine_with(8) else { return };
    let s = stream();
    ask(&e, &s[..20], 4);
    let mut long = s[..20].to_vec();
    long.extend(&s[30..110]);
    // cancelled before the first chunk: nothing computed, the cache as it was
    let cancel = Arc::new(AtomicBool::new(true));
    let report = e.warm(long.clone(), cancel).unwrap().recv().unwrap();
    assert!(report.cancelled);
    assert_eq!(report.computed, 0);
    let (r, f) = ask(&e, &s[..20], 6);
    assert!(f.reused_tokens >= 19, "the cache still holds the earlier prompt: {}", f.reused_tokens);
    assert_eq!(r, cold(&s[..20], 6));
    // a request queued right behind a long warm-up: it stops after a chunk or so and the answer is a cold engine's
    let rx = e.warm(long.clone(), Default::default()).unwrap();
    let mut asked = long[..50].to_vec();
    asked.extend([9, 8, 7]);
    let (r2, _) = ask(&e, &asked, 6);
    let report = rx.recv().unwrap();
    assert!(report.computed <= long.len());
    assert_eq!(r2, cold(&asked, 6));
}

#[test]
fn fr93_a_rollback_longer_than_the_margin_is_not_read_ahead_and_the_cache_is_untouched() {
    let _hw = hardware();
    let Some(e) = engine_with(8) else { return };
    let s = stream();
    let (reply, _) = ask(&e, &s[..60], 20); // the cache holds 79 positions
    let mut other = s[..60].to_vec();
    other.extend([3, 4]); // differs from position 60 on: 19 positions would be given up, margin 8
    let report = e.warm(other, Default::default()).unwrap().recv().unwrap();
    assert_eq!(report.skipped, Some("the rollback is longer than the margin"));
    assert_eq!(report.computed, 0);
    let mut held = s[..60].to_vec();
    held.extend(&reply[..19]);
    let (_, f) = ask(&e, &held, 2);
    assert_eq!(f.reused_tokens, held.len() - 1, "the cache is as the request before left it");
}

/// A conversation through a session; with `warm` the engine reads each reply ahead (waiting for it to finish, as
/// the user's reading time would), without it the next turn does that work itself.
fn conversation(e: &Engine, tokenizer: &SpmTokenizer, stops: &Stops, thinking: bool, warm: bool, users: &[&str]) -> Vec<(String, usize, usize)> {
    let mut s = Session::new(None, SessionOptions { context: 160, max_new_tokens: 6, sampling: Sampling::default(), thinking }).unwrap();
    users
        .iter()
        .map(|user| {
            let t = s.turn(e, tokenizer, stops, user, &mut |_| {}).unwrap();
            if warm {
                s.warm_next(e, tokenizer).unwrap().recv().unwrap();
            }
            (t.text, t.stats.reused_tokens, t.prompt_ids.len())
        })
        .collect()
}

#[test]
fn s22_a_conversation_replies_the_same_with_the_read_ahead_as_without_it_for_plain_thinking_and_thai_turns() {
    let _hw = hardware();
    // the margin must hold the template's empty thought channel and the reply (about ten tokens here)
    let Some(e) = engine_with(24) else { return };
    let tokenizer = SpmTokenizer::load(&dir()).unwrap();
    let stops = Stops::load(&dir(), &tokenizer).unwrap();
    let users = ["hello world", "สวัสดีครับ ช่วยเล่าให้ฟังหน่อย", "and then", "thanks"];
    for thinking in [false, true] {
        let without = conversation(&e, &tokenizer, &stops, thinking, false, &users);
        let with = conversation(&e, &tokenizer, &stops, thinking, true, &users);
        let texts = |c: &[(String, usize, usize)]| c.iter().map(|x| x.0.clone()).collect::<Vec<_>>();
        assert_eq!(texts(&with), texts(&without), "thinking {thinking}");
        // with the read-ahead a later turn finds the whole earlier conversation in the cache: what it computes is
        // its new message and the template's start of the model's turn, which is few tokens; without, the reply's tail
        for (i, (w, wo)) in with.iter().zip(&without).enumerate().skip(1) {
            let computed = w.2 - w.1;
            assert!(computed < wo.2 - wo.1, "turn {i}: computed {computed} with, {} without", wo.2 - wo.1);
            assert!(w.1 >= wo.1, "turn {i}: reused {} with, {} without", w.1, wo.1);
        }
    }
}

#[test]
fn fr35_the_prefix_the_next_prompt_will_start_with_drops_the_reasoning_of_the_last_reply_as_a_user_message_after_it_does() {
    let messages = vec![
        Message { role: Role::User, content: "2+2?".into(), reasoning: None },
        Message { role: Role::Assistant, content: "Four.".into(), reasoning: Some("Let me see.".into()) },
    ];
    let plain = prefix_before_next_user(&messages, true).unwrap();
    assert!(plain.ends_with("<|turn>model\nFour.<turn|>\n"), "{plain}");
    assert!(!plain.contains("Let me see."), "{plain}");
    // and it really is the start of the next prompt
    let mut next = messages.clone();
    next.push(Message { role: Role::User, content: "and 3+3?".into(), reasoning: None });
    let full = emberly_oxygen::chat::render(&next, emberly_oxygen::chat::RenderOptions { thinking: true, generation_prompt: true }).unwrap();
    assert!(full.starts_with(&plain), "{full}");
    let _ = Ordering::SeqCst;
}
