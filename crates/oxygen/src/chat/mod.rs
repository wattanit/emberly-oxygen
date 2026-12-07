//! Gemma 4's chat template, implemented in Rust and not interpreted from its Jinja source (Spec §6; FR-33, FR-34,
//! FR-35, S-11). The engine implements the one template it has; the oracle's renderings of 116 conversations catch
//! any drift (`tests/chat_template.rs`). Gemma-specific code lives here, in `model/`, `kv/` and the kernels.
//!
//! Covered: the system or developer turn at the start, the thinking flag, user and model turns, the reasoning of a
//! reply after the last user message, thinking text inside a reply removed as the template removes it, consecutive
//! model messages continuing one turn, and the generation prompt. Not covered (outside alpha.1): tool declarations,
//! tool calls and tool responses, images, audio and video; a `tool` role is refused by name.
//!
//! Markers in the text (`<|turn>`, `<turn|>`, `<bos>`, ...) are written as text here and become their single IDs
//! when the text is encoded, wherever they stand, including in a user's own text, which is what the reference
//! library does with this template.

use std::path::Path;

mod session;
mod split;
pub use split::{Piece, Splitter};
pub use session::{Session, SessionOptions, TurnResult};

use serde_json::Value;

use crate::{Error, SpmTokenizer};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    System,
    Developer,
    User,
    Assistant,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Message {
    pub role: Role,
    pub content: String,
    /// Thinking text of a reply (the template's `reasoning` or `reasoning_content`).
    pub reasoning: Option<String>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct RenderOptions {
    /// The thinking flag: the template's `enable_thinking`.
    pub thinking: bool,
    /// End with the start of the model's turn.
    pub generation_prompt: bool,
}

#[derive(Debug, thiserror::Error)]
pub enum ChatError {
    #[error("role `{0}` is not supported: the template's tool turns are outside this engine (alpha.1)")]
    UnsupportedRole(String),
}

pub fn role_from_name(name: &str) -> Result<Role, ChatError> {
    match name {
        "system" => Ok(Role::System),
        "developer" => Ok(Role::Developer),
        "user" => Ok(Role::User),
        "assistant" => Ok(Role::Assistant),
        other => Err(ChatError::UnsupportedRole(other.to_owned())),
    }
}

/// Python's `str.strip()`, which the template's `trim` filter is: Unicode white space and also U+001C to U+001F.
fn py_trim(text: &str) -> &str {
    text.trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
}

/// The template's `strip_thinking`: every `<|channel>` up to the next `<channel|>` removed, then trimmed.
fn strip_thinking(text: &str) -> String {
    let mut result = String::new();
    for part in text.split("<channel|>") {
        match part.find("<|channel>") {
            Some(at) => result.push_str(&part[..at]),
            None => result.push_str(part),
        }
    }
    py_trim(&result).to_owned()
}

/// The template's text for a conversation.
pub fn render(messages: &[Message], options: RenderOptions) -> Result<String, ChatError> {
    let mut out = String::from("<bos>");
    let first_system = messages.first().filter(|m| matches!(m.role, Role::System | Role::Developer));
    let turns = if first_system.is_some() { &messages[1..] } else { messages };
    if options.thinking || first_system.is_some() {
        out.push_str("<|turn>system\n");
        if options.thinking {
            out.push_str("<|think|>\n");
        }
        if let Some(m) = first_system {
            out.push_str(py_trim(&m.content));
        }
        out.push_str("<turn|>\n");
    }
    let last_user = turns.iter().rposition(|m| m.role == Role::User);
    let mut previous: Option<Role> = None;
    for (i, m) in turns.iter().enumerate() {
        let name = match m.role {
            Role::System => "system",
            Role::Developer => "developer",
            Role::User => "user",
            Role::Assistant => "model",
        };
        let model = m.role == Role::Assistant;
        if !(model && previous == Some(Role::Assistant)) {
            out.push_str("<|turn>");
            out.push_str(name);
            out.push('\n');
        }
        // thinking text is kept for replies after the last user message only
        let after_last_user = last_user.is_none_or(|u| i > u);
        if let Some(reasoning) = m.reasoning.as_deref().filter(|r| !r.is_empty()) {
            if after_last_user {
                out.push_str("<|channel>thought\n");
                out.push_str(reasoning);
                out.push_str("\n<channel|>");
            }
        }
        if model {
            out.push_str(&strip_thinking(&m.content));
        } else {
            out.push_str(py_trim(&m.content));
        }
        let continues = model && turns.get(i + 1).is_some_and(|next| next.role == Role::Assistant);
        if !continues {
            out.push_str("<turn|>\n");
        }
        previous = Some(m.role);
    }
    if options.generation_prompt {
        out.push_str("<|turn>model\n");
        if !options.thinking {
            out.push_str("<|channel>thought\n<channel|>");
        }
    }
    Ok(out)
}

/// The IDs of the template's text: markers are single tokens, in the template and in the user's own text.
/// The text the next prompt of this conversation will start with, whatever the next user message is: the
/// messages as the template renders them once a user message follows, which drops the reasoning of the last reply
/// (FR-33), cut before that message. Used to read the last reply into the cache while the user types (plan 23.2).
pub fn prefix_before_next_user(messages: &[Message], thinking: bool) -> Result<String, ChatError> {
    let mut all = messages.to_vec();
    all.push(Message { role: Role::User, content: "x".to_owned(), reasoning: None });
    let text = render(&all, RenderOptions { thinking, generation_prompt: false })?;
    let at = text.rfind("<|turn>user\n").unwrap_or(text.len());
    Ok(text[..at].to_owned())
}

pub fn render_ids(tokenizer: &SpmTokenizer, messages: &[Message], options: RenderOptions) -> Result<Vec<u32>, Error> {
    let text = render(messages, options).map_err(|e| Error::Rejected(e.to_string()))?;
    tokenizer.encode(&text)
}

/// The sampling controls a chat samples with unless the user overrides them (FR-37): the model's published
/// `generation_config.json`, not built in.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GenerationDefaults {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
}

/// The controls the user gave on the command line; `None` is a control not given.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ChatControls {
    pub temperature: Option<f32>,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub seed: Option<u64>,
}

impl GenerationDefaults {
    /// Reads `temperature`, `top_k` and `top_p` from `generation_config.json`; a missing one is an error naming the key.
    pub fn load(dir: &Path) -> Result<GenerationDefaults, Error> {
        let path = dir.join("generation_config.json");
        let text = std::fs::read_to_string(&path).map_err(|source| Error::Io { path: path.clone(), source })?;
        let json: Value = serde_json::from_str(&text).map_err(|e| Error::Malformed { path: path.clone(), reason: e.to_string() })?;
        let number = |key: &str| json[key].as_f64().ok_or_else(|| Error::Malformed { path: path.clone(), reason: format!("{key} is missing") });
        Ok(GenerationDefaults { temperature: number("temperature")? as f32, top_k: number("top_k")? as usize, top_p: number("top_p")? as f32 })
    }

    /// The settings a chat samples with: each control the user gave, else the published default. When the temperature
    /// is 0 the controls the user did not set are neutral, so greedy chat asked for with `--temperature 0` alone is
    /// not answered with a warning about a control never set; one the user did set is still reported ignored by the
    /// library. The repetition penalty has no published default (off).
    pub fn chat_sampling(&self, user: &ChatControls) -> crate::Sampling {
        let temperature = user.temperature.unwrap_or(self.temperature);
        let greedy = temperature == 0.0;
        crate::Sampling {
            temperature,
            top_k: user.top_k.unwrap_or(if greedy { 0 } else { self.top_k }),
            top_p: user.top_p.unwrap_or(if greedy { 1.0 } else { self.top_p }),
            repetition_penalty: user.repetition_penalty.unwrap_or(1.0),
            seed: user.seed,
        }
    }
}

/// The IDs that end a reply, read from the pinned files and not built in (Spec §6).
#[derive(Debug, Clone)]
pub struct Stops {
    pub bos: u32,
    /// The end-of-turn token (`eot_token` of `tokenizer_config.json`).
    pub end_of_turn: u32,
    /// The generation configuration's `eos_token_id` list.
    pub eos: Vec<u32>,
}

impl Stops {
    /// Reads `tokenizer_config.json` and `generation_config.json` from the model directory; a token the vocabulary
    /// does not have is an error naming the key.
    pub fn load(dir: &Path, tokenizer: &SpmTokenizer) -> Result<Stops, Error> {
        let read = |name: &str| -> Result<(Value, std::path::PathBuf), Error> {
            let path = dir.join(name);
            let text = std::fs::read_to_string(&path).map_err(|source| Error::Io { path: path.clone(), source })?;
            let json = serde_json::from_str(&text).map_err(|e| Error::Malformed { path: path.clone(), reason: e.to_string() })?;
            Ok((json, path))
        };
        let (tconfig, tpath) = read("tokenizer_config.json")?;
        let token = |key: &str| -> Result<u32, Error> {
            let name = tconfig[key].as_str().ok_or_else(|| Error::Malformed { path: tpath.clone(), reason: format!("{key} is missing") })?;
            tokenizer.token_id(name).ok_or_else(|| Error::Malformed { path: tpath.clone(), reason: format!("{key} `{name}` is not a token of the vocabulary") })
        };
        let (gconfig, gpath) = read("generation_config.json")?;
        let eos = match &gconfig["eos_token_id"] {
            Value::Number(n) => vec![n.as_u64().unwrap_or(u64::MAX) as u32],
            Value::Array(a) => a.iter().map(|v| v.as_u64().unwrap_or(u64::MAX) as u32).collect(),
            _ => return Err(Error::Malformed { path: gpath, reason: "eos_token_id is missing".into() }),
        };
        if let Some(&bad) = eos.iter().find(|&&id| id as usize >= tokenizer.vocab_size()) {
            return Err(Error::Malformed { path: gpath, reason: format!("eos_token_id {bad} is not a token of the vocabulary") });
        }
        Ok(Stops { bos: token("bos_token")?, end_of_turn: token("eot_token")?, eos })
    }

    /// Every ID that ends a reply: the end-of-turn token and the generation configuration's list.
    pub fn stop_ids(&self) -> Vec<u32> {
        let mut ids = self.eos.clone();
        if !ids.contains(&self.end_of_turn) {
            ids.push(self.end_of_turn);
        }
        ids
    }

    pub fn is_stop(&self, id: u32) -> bool {
        id == self.end_of_turn || self.eos.contains(&id)
    }

    /// The reply's IDs up to the first stop ID (which is not part of the reply), and whether there was one.
    pub fn reply_ids<'a>(&self, ids: &'a [u32]) -> (&'a [u32], bool) {
        match ids.iter().position(|&id| self.is_stop(id)) {
            Some(at) => (&ids[..at], true),
            None => (ids, false),
        }
    }
}

/// A conversation as the engine keeps it. A reply enters as the text the user saw (FR-35), without any end token,
/// and the template closes its turn when it renders, whether the model produced the end-of-turn token or was
/// stopped by the length limit (FR-34).
#[derive(Debug, Clone)]
pub struct History {
    messages: Vec<Message>,
    thinking: bool,
}

impl History {
    pub fn new(system: Option<&str>, thinking: bool) -> Self {
        let messages = system.map(|s| Message { role: Role::System, content: s.to_owned(), reasoning: None }).into_iter().collect();
        Self { messages, thinking }
    }

    pub fn push_user(&mut self, text: &str) {
        self.messages.push(Message { role: Role::User, content: text.to_owned(), reasoning: None });
    }

    pub fn push_reply(&mut self, text_seen: &str, reasoning: Option<&str>) {
        self.messages.push(Message { role: Role::Assistant, content: text_seen.to_owned(), reasoning: reasoning.map(str::to_owned) });
    }

    pub fn messages(&self) -> &[Message] {
        &self.messages
    }

    /// The text to generate from: the history and the start of the model's turn.
    pub fn prompt(&self) -> Result<String, ChatError> {
        render(&self.messages, RenderOptions { thinking: self.thinking, generation_prompt: true })
    }

    /// What the next prompt starts with: see [`prefix_before_next_user`].
    pub fn next_prefix(&self) -> Result<String, ChatError> {
        prefix_before_next_user(&self.messages, self.thinking)
    }

    /// The history with every turn closed, as the template renders it.
    pub fn closed(&self) -> Result<String, ChatError> {
        render(&self.messages, RenderOptions { thinking: self.thinking, generation_prompt: false })
    }
}
