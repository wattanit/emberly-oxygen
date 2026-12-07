//! Gemma 4's chat template in Rust, judged against the reference library's renderings (plan tasks 8.4, 8.5; S-11,
//! FR-33, FR-34, FR-35, Spec §6): 116 renderings (every stored conversation and 20 edge conversations, thinking flag
//! off and on, with and without the generation prompt) are compared character for character, then token for token.
//! The renderings are committed (`tests/data/chat/`, made by `oracle/chat_template_reference.py`), so the text
//! tests run without the model files; the token tests need the pinned `tokenizer.json`.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use emberly_oxygen::chat::{render, render_ids, History, Message, RenderOptions, Role, Stops};
use emberly_oxygen::SpmTokenizer;
use serde_json::Value;

const MODEL: &str = "gemma-4-26b-a4b-it";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn model_dir() -> PathBuf {
    root().join("models").join(MODEL)
}

fn tokenizer() -> &'static SpmTokenizer {
    static T: OnceLock<SpmTokenizer> = OnceLock::new();
    T.get_or_init(|| SpmTokenizer::load(&model_dir()).unwrap_or_else(|e| panic!("{e}; fetch the pinned files with `cd oracle && uv run python download.py {MODEL}`")))
}

fn reference() -> &'static Value {
    static R: OnceLock<Value> = OnceLock::new();
    R.get_or_init(|| {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/chat").join(format!("{MODEL}.json"));
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
    })
}

fn messages_of(v: &Value) -> Vec<Message> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|m| Message {
            role: match m["role"].as_str().unwrap() {
                "system" => Role::System,
                "developer" => Role::Developer,
                "user" => Role::User,
                "assistant" => Role::Assistant,
                other => panic!("role {other}"),
            },
            content: m["content"].as_str().unwrap().to_owned(),
            reasoning: m["reasoning"].as_str().or_else(|| m["reasoning_content"].as_str()).map(str::to_owned),
        })
        .collect()
}

fn options(r: &Value) -> RenderOptions {
    RenderOptions { thinking: r["thinking"].as_bool().unwrap(), generation_prompt: r["generation_prompt"].as_bool().unwrap() }
}

#[test]
fn s11_every_reference_rendering_is_reproduced_character_for_character() {
    let records = reference()["records"].as_array().unwrap();
    assert_eq!(records.len(), 116);
    let mut wrong = Vec::new();
    for r in records {
        let got = render(&messages_of(&r["messages"]), options(r)).unwrap();
        if got != r["text"].as_str().unwrap() {
            wrong.push(format!("{} thinking={} generation_prompt={}:\n got  {got:?}\n want {:?}", r["id"], r["thinking"], r["generation_prompt"], r["text"]));
        }
    }
    assert!(wrong.is_empty(), "{} of {} differ; first:\n{}", wrong.len(), records.len(), wrong[..wrong.len().min(2)].join("\n"));
}

/// Plan task 15.3: the stored set holds thinking-on conversations, with reasoning kept and dropped, and they are
/// reproduced character for character (and by ID in the next test) like the rest.
#[test]
fn s11_the_thinking_conversations_of_the_stored_set_are_reproduced_and_some_carry_reasoning() {
    let thinking: Vec<&Value> = reference()["records"].as_array().unwrap().iter().filter(|r| r["thinking"].as_bool().unwrap()).collect();
    assert!(thinking.len() >= 10, "{} thinking-on renderings", thinking.len());
    let mut with_reasoning = 0;
    for r in &thinking {
        assert_eq!(render(&messages_of(&r["messages"]), options(r)).unwrap(), r["text"].as_str().unwrap(), "{}", r["id"]);
        with_reasoning += r["text"].as_str().unwrap().contains("<|channel>thought\n") as usize;
    }
    assert!(with_reasoning > 0, "no stored thinking rendering carries a reasoning");
}

#[test]
fn s11_every_reference_rendering_encodes_to_the_reference_ids_with_markers_as_single_tokens() {
    let t = tokenizer();
    let mut wrong = Vec::new();
    for r in reference()["records"].as_array().unwrap() {
        let got = render_ids(t, &messages_of(&r["messages"]), options(r)).unwrap();
        let want: Vec<u32> = r["ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        assert_eq!(got.first(), Some(&2), "every prompt starts with the one <bos> token");
        if got != want {
            wrong.push(format!("{} thinking={} generation_prompt={}", r["id"], r["thinking"], r["generation_prompt"]));
        }
    }
    assert!(wrong.is_empty(), "{} differ: {:?}", wrong.len(), &wrong[..wrong.len().min(5)]);
}

#[test]
fn s11_the_thinking_flag_is_placed_in_the_system_turn_and_drops_the_empty_thought_channel() {
    let m = [Message { role: Role::User, content: "hi".into(), reasoning: None }];
    let off = render(&m, RenderOptions { thinking: false, generation_prompt: true }).unwrap();
    let on = render(&m, RenderOptions { thinking: true, generation_prompt: true }).unwrap();
    assert_eq!(off, "<bos><|turn>user\nhi<turn|>\n<|turn>model\n<|channel>thought\n<channel|>");
    assert_eq!(on, "<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\nhi<turn|>\n<|turn>model\n");
}

#[test]
fn fr33_a_role_the_template_has_no_place_for_is_refused_by_name() {
    // tool results and tool calls are outside alpha.1; the reference renders them, this engine says so
    let e = emberly_oxygen::chat::role_from_name("tool").unwrap_err().to_string();
    assert!(e.contains("tool"), "{e}");
    assert_eq!(emberly_oxygen::chat::role_from_name("assistant").unwrap(), Role::Assistant);
}

#[cfg(feature = "negative-controls")]
#[test]
fn s11_a_control_that_encodes_markers_as_characters_fails_the_token_comparison() {
    let t = tokenizer();
    let mut differ = 0;
    let records = reference()["records"].as_array().unwrap();
    for r in records {
        let text = render(&messages_of(&r["messages"]), options(r)).unwrap();
        let ids = t.encode_markers_as_text(&text).unwrap();
        let want: Vec<u32> = r["ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        if ids != want {
            differ += 1;
        }
    }
    assert_eq!(differ, records.len(), "every rendering carries markers, so the control must fail every comparison");
}

// ---- reply end and history (task 8.5; FR-34, FR-35) ------------------------------------------------------------

#[test]
fn fr34_the_stop_ids_come_from_the_pinned_files_and_the_end_of_turn_is_the_vocabularys_token() {
    let t = tokenizer();
    let stops = Stops::load(&model_dir(), t).unwrap();
    assert_eq!(stops.bos, 2);
    assert_eq!(stops.end_of_turn, 106);
    assert_eq!(stops.end_of_turn, t.token_id("<turn|>").unwrap());
    let mut eos = stops.eos.clone();
    eos.sort_unstable();
    assert_eq!(eos, [1, 50, 106], "generation_config.json's list");
    for id in [1, 50, 106] {
        assert!(stops.is_stop(id));
    }
    assert!(!stops.is_stop(2) && !stops.is_stop(107));
}

#[test]
fn fr34_other_files_give_other_stop_ids_nothing_is_built_in() {
    let t = tokenizer();
    let dir = std::env::temp_dir().join(format!("oxygen-stops-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("generation_config.json"), r#"{"eos_token_id": [7, 9]}"#).unwrap();
    std::fs::write(dir.join("tokenizer_config.json"), r#"{"bos_token": "<bos>", "eot_token": "<|turn>"}"#).unwrap();
    let stops = Stops::load(&dir, t).unwrap();
    assert_eq!(stops.end_of_turn, 105, "the file says which token ends a turn");
    assert!(stops.is_stop(7) && stops.is_stop(9) && stops.is_stop(105) && !stops.is_stop(106));
    // a token the vocabulary does not have is an error naming the file's key
    std::fs::write(dir.join("tokenizer_config.json"), r#"{"bos_token": "<bos>", "eot_token": "<no-such-token>"}"#).unwrap();
    let e = Stops::load(&dir, t).unwrap_err().to_string();
    assert!(e.contains("eot_token") && e.contains("<no-such-token>"), "{e}");
    // a single number instead of a list
    std::fs::write(dir.join("generation_config.json"), r#"{"eos_token_id": 1}"#).unwrap();
    std::fs::write(dir.join("tokenizer_config.json"), r#"{"bos_token": "<bos>", "eot_token": "<turn|>"}"#).unwrap();
    assert_eq!(Stops::load(&dir, t).unwrap().eos, [1]);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn fr34_a_reply_is_cut_at_the_first_stop_id_and_the_turn_is_closed_either_way() {
    let t = tokenizer();
    let stops = Stops::load(&model_dir(), t).unwrap();
    let body = t.encode("Hello there").unwrap();
    // ended by the end-of-turn token, by another stop id, and by the length limit (no stop at all)
    let mut with_eot = body.clone();
    with_eot.push(106);
    let mut with_other = body.clone();
    with_other.extend([50, 1234]);
    for (ids, stopped) in [(with_eot, true), (with_other, true), (body.clone(), false)] {
        let (kept, did) = stops.reply_ids(&ids);
        assert_eq!((kept, did), (&body[..], stopped));
        let seen = t.decode(kept).unwrap();
        let mut h = History::new(None, false);
        h.push_user("hi");
        h.push_reply(&seen, None);
        assert_eq!(h.closed().unwrap(), "<bos><|turn>user\nhi<turn|>\n<|turn>model\nHello there<turn|>\n", "the turn is closed as the template renders it");
    }
}

#[test]
fn fr35_the_history_holds_the_text_the_user_saw_and_renders_as_the_reference_does() {
    for r in reference()["records"].as_array().unwrap() {
        if !r["stored"].as_bool().unwrap() || r["thinking"].as_bool().unwrap() {
            continue;
        }
        let messages = messages_of(&r["messages"]);
        let (system, rest) = match messages.first() {
            Some(m) if m.role == Role::System => (Some(m.content.as_str()), &messages[1..]),
            _ => (None, &messages[..]),
        };
        let mut h = History::new(system, false);
        for m in rest {
            match m.role {
                Role::User => h.push_user(&m.content),
                Role::Assistant => h.push_reply(&m.content, m.reasoning.as_deref()),
                _ => unreachable!(),
            }
        }
        let want = r["text"].as_str().unwrap();
        if r["generation_prompt"].as_bool().unwrap() {
            assert_eq!(h.prompt().unwrap(), want, "{}", r["id"]);
        } else {
            assert_eq!(h.closed().unwrap(), want, "{}", r["id"]);
        }
    }
}
