//! Chat with a drafter on the real pair (S-16, FR-84 to FR-87, Spec §11): the 135M drafts for the 360M.
//! The fast tier holds one short smoke (two turns, k of 4, f32); the sweep over the 360M's stored
//! conversations is marked slow and run once before the release (Phase 52).

mod common;

use common::fixtures::{discover_chat, workspace_root};
use emberly_oxygen::{check_pair, Chat, Message, Model, Sampling, Tokenizer, WeightFormat};
use std::path::PathBuf;

fn dirs() -> (PathBuf, PathBuf) {
    let models = workspace_root().join("models");
    (models.join("smollm2-360m-instruct"), models.join("smollm2-135m-instruct"))
}

/// The system message, when a conversation starts with one, and the user messages in order, of the stored
/// conversation `id` of the 360M (FR-39): the engine writes its own replies, the stored ones are not used.
fn stored(id: &str) -> (Option<String>, Vec<String>) {
    let chats = discover_chat(&workspace_root().join("fixtures")).unwrap_or_else(|e| panic!("{e}"));
    let f = chats.into_iter().find(|f| f.chat.model_id == "smollm2-360m-instruct").expect("360M chat fixtures");
    let c = f.chat.conversations.into_iter().find(|c| c.id == id).unwrap_or_else(|| panic!("conversation {id}"));
    let system = c.messages.first().filter(|m| m.role == "system").map(|m| m.content.clone());
    let users = c.messages.iter().filter(|m| m.role == "user").map(|m| m.content.clone()).collect();
    (system, users)
}

/// One turn's ids, streamed text and the messages after it.
type Turn = (Vec<u32>, String, Vec<Message>);

fn converse(chat: &mut Chat, users: &[String]) -> Vec<Turn> {
    users
        .iter()
        .map(|u| {
            let mut text = String::new();
            let g = chat.turn(u, &mut |t| text.push_str(t)).unwrap_or_else(|e| panic!("{e}"));
            (g.ids, text, chat.messages().to_vec())
        })
        .collect()
}

// The fast tier's one real-pair smoke (owner's directive of 2026-12-04): two turns of a stored
// conversation, greedy, k of 4, f32, at 1 thread and at the default; every reply, its text and the
// messages after each turn equal the same chat without a drafter (FR-85, S-16).
#[test]
fn s16_smoke_a_two_turn_chat_with_a_drafter_equals_the_chat_without_one() {
    let (target_dir, drafter_dir) = dirs();
    check_pair(&target_dir, &drafter_dir).unwrap();
    let tokenizer = Tokenizer::load(&target_dir).unwrap();
    let (system, users) = stored("multi-turn");
    let users = &users[..2];
    let default_threads = Model::load_with_default_threads(&target_dir, WeightFormat::F32).unwrap().threads();
    for threads in [1, default_threads] {
        let target = Model::load_with_format(&target_dir, threads, WeightFormat::F32).unwrap();
        let drafter = Model::load_with_format(&drafter_dir, threads, WeightFormat::F32).unwrap();
        let greedy = Sampling::default();
        let mut plain = Chat::new(&target, &tokenizer, system.clone(), &greedy, 24).unwrap();
        let mut spec = Chat::with_drafter(&target, &drafter, &tokenizer, system.clone(), &greedy, 24, 4).unwrap();
        assert_eq!(converse(&mut plain, users), converse(&mut spec, users), "threads={threads}");
        let s = spec.speculation().expect("speculation statistics");
        assert!(s.proposed > 0 && s.target_passes > 0, "{s:?}");
    }
}

/// The first difference between two runs of one conversation, as a sentence naming the turn and the position
/// of the first differing token (FR-6), or `None` when every turn's ids, text and messages are equal.
fn first_difference(a: &[Turn], b: &[Turn]) -> Option<String> {
    if a.len() != b.len() {
        return Some(format!("{} turns against {}", a.len(), b.len()));
    }
    for (turn, (x, y)) in a.iter().zip(b).enumerate() {
        if x.0 != y.0 {
            let at = x.0.iter().zip(&y.0).position(|(p, q)| p != q).unwrap_or(x.0.len().min(y.0.len()));
            return Some(format!("turn {}: ids differ at position {at} ({} against {} tokens)", turn + 1, x.0.len(), y.0.len()));
        }
        if x.1 != y.1 || x.2 != y.2 {
            return Some(format!("turn {}: equal ids but another text or messages", turn + 1));
        }
    }
    None
}

// S-16, FR-85, FR-86 on the stored conversations of the 360M (FR-39, FR-82), the slow group, run once before
// the release by `cargo test --release --test chat_speculation -- --ignored` (Spec §11): the user messages
// of each of the four conversations, greedy at `k` of 1 and 4, in both weight modes, at 1 thread and the
// default, each equal to the same conversation in a chat without a drafter; and a seeded run of each at `k`
// of 4, twice, in both weight modes, at 1 thread and the default: equal to itself and across thread counts.
#[test]
#[ignore = "slow: real pair"]
fn s16_stored_conversations_equal_the_chat_without_a_drafter_and_replay() {
    let (target_dir, drafter_dir) = dirs();
    check_pair(&target_dir, &drafter_dir).unwrap();
    let tokenizer = Tokenizer::load(&target_dir).unwrap();
    let ids = ["no-system", "with-system", "multi-turn", "thai"];
    let conversations: Vec<_> = ids.iter().map(|id| (*id, stored(id))).collect();
    let default_threads = Model::load_with_default_threads(&target_dir, WeightFormat::F32).unwrap().threads();
    let sampling = Sampling { temperature: 0.7, top_k: 0, top_p: 0.9, repetition_penalty: 1.0, seed: Some(13) };
    let greedy = Sampling::default();
    let mut failures = Vec::new();
    let mut turns = 0;
    for (format, name) in [(WeightFormat::F32, "f32"), (WeightFormat::Int8, "int8")] {
        let mut seeded_by_threads: Vec<Vec<Vec<Turn>>> = Vec::new();
        for threads in [1, default_threads] {
            let target = Model::load_with_format(&target_dir, threads, format).unwrap();
            let drafter = Model::load_with_format(&drafter_dir, threads, format).unwrap();
            let mut seeded_here = Vec::new();
            for (id, (system, users)) in &conversations {
                let mut plain = Chat::new(&target, &tokenizer, system.clone(), &greedy, 48).unwrap();
                let alone = converse(&mut plain, users);
                for k in [1, 4] {
                    let mut spec = Chat::with_drafter(&target, &drafter, &tokenizer, system.clone(), &greedy, 48, k).unwrap();
                    let got = converse(&mut spec, users);
                    turns += got.len();
                    if let Some(d) = first_difference(&alone, &got) {
                        failures.push(format!("greedy {id} {name} threads={threads} k={k}: {d}"));
                    }
                }
                let run = || {
                    let mut c = Chat::with_drafter(&target, &drafter, &tokenizer, system.clone(), &sampling, 48, 4).unwrap();
                    converse(&mut c, users)
                };
                let (first, second) = (run(), run());
                turns += first.len() + second.len();
                if let Some(d) = first_difference(&first, &second) {
                    failures.push(format!("seeded {id} {name} threads={threads}: replay: {d}"));
                }
                seeded_here.push(first);
            }
            seeded_by_threads.push(seeded_here);
        }
        for (c, (a, b)) in seeded_by_threads[0].iter().zip(&seeded_by_threads[1]).enumerate() {
            if let Some(d) = first_difference(a, b) {
                failures.push(format!("seeded {} {name}: 1 thread against {default_threads}: {d}", ids[c]));
            }
        }
    }
    println!("{turns} speculative turns checked");
    assert!(failures.is_empty(), "S-16 failed:\n{}", failures.join("\n"));
}
