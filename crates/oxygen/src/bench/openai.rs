//! The OpenAI-style chat request both baselines' servers accept, and the events they stream back.

use serde_json::{json, Value};

/// One message of the conversation sent to every engine.
#[derive(Debug, Clone, PartialEq)]
pub struct Msg {
    /// `user` or `assistant`.
    pub role: &'static str,
    pub text: String,
}

/// The request body: streamed, greedy (temperature 0), no prompt-cache reuse between requests, and the usage in the
/// last event. `extra` is merged in for the fields only one server understands.
pub fn request_body(model: Option<&str>, messages: &[Msg], max_tokens: usize, extra: Value) -> String {
    let messages: Vec<Value> = messages.iter().map(|m| json!({"role": m.role, "content": m.text})).collect();
    let mut body = json!({
        "messages": messages,
        "stream": true,
        "stream_options": {"include_usage": true},
        "temperature": 0.0,
        "max_tokens": max_tokens,
    });
    let object = body.as_object_mut().expect("a request is an object");
    if let Some(model) = model {
        object.insert("model".into(), json!(model));
    }
    if let Value::Object(more) = extra {
        object.extend(more);
    }
    body.to_string()
}

/// What one `data:` payload of the stream says.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    /// Text of the reply (a token's worth, as the server splits it).
    Text(String),
    /// Text of the model's reasoning, which a server may stream apart from the reply.
    Reasoning(String),
    Usage { prompt_tokens: usize, completion_tokens: usize },
    Done,
    /// A payload with nothing the harness uses (a role announcement, a finish reason).
    Other,
}

/// All the events one payload carries (a payload can carry text and usage together).
pub fn parse_event(data: &str) -> Result<Vec<Event>, String> {
    if data.trim() == "[DONE]" {
        return Ok(vec![Event::Done]);
    }
    let v: Value = serde_json::from_str(data).map_err(|e| format!("an event that is not JSON ({e}): {data}"))?;
    if let Some(err) = v.get("error") {
        return Err(format!("the server reported an error: {err}"));
    }
    let mut events = vec![];
    if let Some(delta) = v.pointer("/choices/0/delta") {
        if let Some(t) = delta.get("content").and_then(Value::as_str).filter(|t| !t.is_empty()) {
            events.push(Event::Text(t.to_owned()));
        }
        for key in ["reasoning_content", "reasoning"] {
            if let Some(t) = delta.get(key).and_then(Value::as_str).filter(|t| !t.is_empty()) {
                events.push(Event::Reasoning(t.to_owned()));
            }
        }
    }
    if let Some(u) = v.get("usage").filter(|u| u.is_object()) {
        let n = |k: &str| u.get(k).and_then(Value::as_u64).map(|n| n as usize);
        if let (Some(prompt_tokens), Some(completion_tokens)) = (n("prompt_tokens"), n("completion_tokens")) {
            events.push(Event::Usage { prompt_tokens, completion_tokens });
        }
    }
    if events.is_empty() {
        events.push(Event::Other);
    }
    Ok(events)
}
