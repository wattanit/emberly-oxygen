//! Qwen2.5's chat (FR-63, FR-64, S-11): the markers are the model's own tokens, its rendering equals
//! the reference's character for character and token for token, a renderer that uses SmolLM2's
//! default system text fails S-11, and a real greedy turn ends at `<|im_end|>`.

mod common;

use common::compare::Verdict;
use common::fixtures::{discover_chat, require_model_dir, workspace_root, ChatFixtures};
use common::harness::check_chat_template;
use emberly_oxygen::{render, Chat, Family, Message, Model, Role, Sampling, Tokenizer};

const MODEL: &str = "qwen2.5-0.5b-instruct";

fn fixtures() -> ChatFixtures {
    discover_chat(&workspace_root().join("fixtures"))
        .unwrap_or_else(|e| panic!("{e}"))
        .into_iter()
        .find(|f| f.chat.model_id == MODEL)
        .expect("no Qwen chat fixtures: run the oracle's chat reference for qwen2.5-0.5b-instruct")
}

fn dir() -> std::path::PathBuf {
    let dir = workspace_root().join("models").join(MODEL);
    require_model_dir(&dir).unwrap_or_else(|e| panic!("{e}"));
    dir
}

fn tokenizer() -> Tokenizer {
    Tokenizer::load(&dir()).unwrap_or_else(|e| panic!("{e}"))
}

fn qwen(messages: &[Message], generation_prompt: bool) -> String {
    render(Family::Qwen2, messages, generation_prompt)
}

fn smollm2(messages: &[Message], generation_prompt: bool) -> String {
    render(Family::Llama, messages, generation_prompt)
}

// FR-33, FR-63, Spec §6: the markers encode as Qwen2.5's own IDs, one token each.
#[test]
fn the_markers_are_ids_151644_and_151645() {
    let t = tokenizer();
    assert_eq!(t.encode("<|im_start|>").unwrap(), [151_644]);
    assert_eq!(t.encode("<|im_end|>").unwrap(), [151_645]);
    let ids = t.encode(&qwen(&[Message::new(Role::User, "hi")], true)).unwrap();
    assert_eq!(ids.iter().filter(|&&i| i == 151_644).count(), 3, "system, user and assistant turns open");
    assert_eq!(ids.iter().filter(|&&i| i == 151_645).count(), 2, "system and user turns close");
}

// S-11: with Qwen2.5's renderer every stored conversation passes, text and ids.
#[test]
fn s11_every_qwen_conversation_passes_with_the_qwen_renderer() {
    let (fixtures, t) = (fixtures(), tokenizer());
    assert!(fixtures.chat.conversations.len() >= 4);
    for c in &fixtures.chat.conversations {
        let r = check_chat_template(MODEL, c, &qwen, &|text| t.encode(text));
        assert_eq!((&r.text, &r.tokens), (&Verdict::Pass, &Verdict::Pass), "{}", c.id);
    }
}

// S-11: a renderer that writes SmolLM2's default system text fails text and ids exactly on the
// conversations where the template adds a default one.
#[test]
fn s11_a_renderer_with_smollm2s_default_text_fails_on_qwen() {
    let (fixtures, t) = (fixtures(), tokenizer());
    let mut failing = 0;
    for c in &fixtures.chat.conversations {
        let r = check_chat_template(MODEL, c, &smollm2, &|text| t.encode(text));
        if c.messages[0].role != "system" {
            assert!(r.text.is_failure() && r.tokens.is_failure(), "{} should fail both", c.id);
            failing += 1;
        } else {
            assert!(!r.is_failure(), "{} has its own system message, so the fault changes nothing", c.id);
        }
    }
    assert!(failing >= 3, "no-system, multi-turn and thai add the default: {failing}");
}

// FR-34, FR-35, FR-63: a real greedy turn answers, stops at `<|im_end|>` (not streamed) and is kept.
#[test]
fn a_greedy_qwen_turn_answers_and_ends_at_im_end() {
    let (model, t) = (Model::load(&dir()).unwrap(), tokenizer());
    assert_eq!(model.config().family, Family::Qwen2);
    let mut chat = Chat::new(&model, &t, None, &Sampling::default(), 64).unwrap();
    let mut streamed = String::new();
    let generation = chat.turn("What is the capital of France?", &mut |x| streamed.push_str(x)).unwrap();
    assert!(streamed.contains("Paris"), "{streamed:?}");
    assert!(!streamed.contains("<|im_end|>"), "the end token is not streamed: {streamed:?}");
    assert!(generation.ids.len() < 64, "the reply ended before the limit");
    assert_eq!(chat.messages().len(), 2);
    assert_eq!(chat.messages()[1].content, streamed);
}
