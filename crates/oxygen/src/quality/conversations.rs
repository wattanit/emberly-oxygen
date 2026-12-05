//! S-11: the stored conversations rendered by the engine's template, character for character and token for token
//! against the reference library's rendering (task 8.4 made the files; `tests/data/chat/`).

use std::path::Path;

use serde_json::Value;

use crate::chat::{render, render_ids, Message, RenderOptions, Role};
use crate::SpmTokenizer;

use super::reference::QualityError;

#[derive(Debug, Clone)]
pub struct ConversationResult {
    pub records: usize,
    /// One line per record whose text differs, naming it.
    pub text_differences: Vec<String>,
    /// The same for token IDs; empty when `ids_checked` is false.
    pub id_differences: Vec<String>,
    /// False when no tokenizer was given: the text was judged and the IDs were not.
    pub ids_checked: bool,
}

fn messages(v: &Value) -> Result<Vec<Message>, QualityError> {
    let bad = |what: &str| QualityError::Engine(format!("a stored conversation has {what}"));
    v.as_array()
        .ok_or_else(|| bad("no list of messages"))?
        .iter()
        .map(|m| {
            let role = match m["role"].as_str().ok_or_else(|| bad("a message without a role"))? {
                "system" => Role::System,
                "developer" => Role::Developer,
                "user" => Role::User,
                "assistant" => Role::Assistant,
                other => return Err(QualityError::Engine(format!("a stored conversation has the unsupported role `{other}`"))),
            };
            Ok(Message { role, content: m["content"].as_str().ok_or_else(|| bad("a message without text"))?.to_owned(), reasoning: m["reasoning"].as_str().or_else(|| m["reasoning_content"].as_str()).map(str::to_owned) })
        })
        .collect()
}

pub fn check(file: &Path, tokenizer: Option<&SpmTokenizer>) -> Result<ConversationResult, QualityError> {
    let text = std::fs::read_to_string(file).map_err(|e| QualityError::File { path: file.into(), reason: e.to_string() })?;
    let meta: Value = serde_json::from_str(&text).map_err(|e| QualityError::Malformed { path: file.into(), reason: e.to_string() })?;
    let records = meta["records"].as_array().ok_or_else(|| QualityError::Malformed { path: file.into(), reason: "no list of records".into() })?;
    let mut result = ConversationResult { records: records.len(), text_differences: Vec::new(), id_differences: Vec::new(), ids_checked: tokenizer.is_some() };
    for r in records {
        let name = format!("{} (thinking {}, generation prompt {})", r["id"].as_str().unwrap_or("?"), r["thinking"], r["generation_prompt"]);
        let msgs = messages(&r["messages"])?;
        let options = RenderOptions { thinking: r["thinking"].as_bool().unwrap_or(false), generation_prompt: r["generation_prompt"].as_bool().unwrap_or(false) };
        let got = render(&msgs, options).map_err(|e| QualityError::Engine(e.to_string()))?;
        if Some(got.as_str()) != r["text"].as_str() {
            result.text_differences.push(name.clone());
        }
        if let Some(t) = tokenizer {
            let want: Vec<u64> = r["ids"].as_array().map(|a| a.iter().filter_map(Value::as_u64).collect()).unwrap_or_default();
            let ids = render_ids(t, &msgs, options).map_err(|e| QualityError::Engine(e.to_string()))?;
            if ids.iter().map(|&x| x as u64).collect::<Vec<_>>() != want {
                result.id_differences.push(name);
            }
        }
    }
    Ok(result)
}
