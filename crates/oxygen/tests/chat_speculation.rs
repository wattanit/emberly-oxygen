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
