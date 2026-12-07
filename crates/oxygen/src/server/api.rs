//! The shape of the HTTP API (Spec §8.2; FR-103, FR-90, FR-30, FR-96): the chat-completions request, checked field by
//! field with every refusal naming the field, and the replies in OpenAI's shapes. No sockets here.

use serde_json::{json, Map, Value};

use crate::chat::{role_from_name, ChatControls, Message, Role};

/// An error reply in OpenAI's shape: `{"error": {"message", "type", "param", "code"}}`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApiError {
    pub status: u16,
    pub message: String,
    pub param: Option<String>,
    pub code: Option<&'static str>,
}

impl ApiError {
    pub fn new(status: u16, message: impl Into<String>) -> Self {
        ApiError { status, message: message.into(), param: None, code: None }
    }
    pub fn param(mut self, param: impl Into<String>) -> Self {
        self.param = Some(param.into());
        self
    }
    pub fn code(mut self, code: &'static str) -> Self {
        self.code = Some(code);
        self
    }
    pub fn body(&self) -> String {
        let kind = if self.status >= 500 { "server_error" } else { "invalid_request_error" };
        json!({"error": {"message": self.message, "type": kind, "param": self.param, "code": self.code}}).to_string()
    }
}

/// A checked chat-completions request.
#[derive(Debug)]
pub struct ChatParams {
    pub messages: Vec<Message>,
    pub controls: ChatControls,
    pub max_tokens: Option<usize>,
    pub stream: bool,
    /// The extension `thinking`; `None` takes the server's setting.
    pub thinking: Option<bool>,
}

fn bad(message: String, param: &str) -> ApiError {
    ApiError::new(400, message).param(param)
}

fn number(v: &Value, key: &str) -> Result<f64, ApiError> {
    v.as_f64().filter(|x| x.is_finite()).ok_or_else(|| bad(format!("invalid `{key}`: {v} is not a number"), key))
}

fn whole(v: &Value, key: &str, least: u64) -> Result<u64, ApiError> {
    match v.as_u64() {
        Some(n) if n >= least => Ok(n),
        _ => Err(bad(format!("invalid `{key}`: {v} must be a whole number, at least {least}"), key)),
    }
}

/// Fields the engine does not support: accepted only at their default value (FR-103: never silently ignored).
fn unsupported_default(key: &str, v: &Value) -> bool {
    v.is_null()
        || match key {
            "n" => v.as_u64() == Some(1),
            "presence_penalty" | "frequency_penalty" => v.as_f64() == Some(0.0),
            "logprobs" => v == &Value::Bool(false),
            "stop" | "tools" | "functions" | "modalities" => v.as_array().is_some_and(|a| a.is_empty()),
            "logit_bias" | "metadata" => v.as_object().is_some_and(|o| o.is_empty()),
            "response_format" => v.get("type").and_then(Value::as_str) == Some("text") && v.as_object().is_some_and(|o| o.len() == 1),
            "parallel_tool_calls" => true,
            _ => false,
        }
}

pub fn parse_chat(body: &[u8]) -> Result<ChatParams, ApiError> {
    let value: Value = serde_json::from_slice(body).map_err(|e| ApiError::new(400, format!("the request body is not valid JSON: {e}")))?;
    let Some(object) = value.as_object() else {
        return Err(ApiError::new(400, "the request body must be a JSON object"));
    };
    let mut controls = ChatControls::default();
    let (mut max_tokens, mut max_completion) = (None, None);
    let (mut stream, mut thinking, mut messages) = (false, None, None);
    for (key, v) in object {
        match key.as_str() {
            "model" => {
                if !v.is_string() {
                    return Err(bad(format!("invalid `model`: {v} is not a string"), "model"));
                }
            }
            "messages" => messages = Some(parse_messages(v)?),
            "temperature" => {
                let t = number(v, key)?;
                if t < 0.0 {
                    return Err(bad(format!("invalid `temperature` {t}: must be at least 0"), key));
                }
                controls.temperature = Some(t as f32);
            }
            "top_p" => {
                let p = number(v, key)?;
                if !(p > 0.0 && p <= 1.0) {
                    return Err(bad(format!("invalid `top_p` {p}: must be greater than 0 and at most 1"), key));
                }
                controls.top_p = Some(p as f32);
            }
            "top_k" => controls.top_k = Some(whole(v, key, 0)? as usize),
            "repetition_penalty" => {
                let r = number(v, key)?;
                if r <= 0.0 {
                    return Err(bad(format!("invalid `repetition_penalty` {r}: must be greater than 0"), key));
                }
                controls.repetition_penalty = Some(r as f32);
            }
            "seed" => controls.seed = Some(whole(v, key, 0)?),
            "max_tokens" => {
                if !v.is_null() {
                    max_tokens = Some(whole(v, key, 1)? as usize);
                }
            }
            "max_completion_tokens" => {
                if !v.is_null() {
                    max_completion = Some(whole(v, key, 1)? as usize);
                }
            }
            "stream" => stream = v.as_bool().ok_or_else(|| bad(format!("invalid `stream`: {v} is not true or false"), key))?,
            "thinking" => thinking = Some(v.as_bool().ok_or_else(|| bad(format!("invalid `thinking`: {v} is not true or false"), key))?),
            "stream_options" => {
                // the usage figures are always sent; the one option clients send is accepted
                let ok = v.is_null() || v.as_object().is_some_and(|o| o.iter().all(|(k, x)| k == "include_usage" && x.is_boolean()));
                if !ok {
                    return Err(bad("invalid `stream_options`: only `include_usage` (true or false) is supported".into(), key));
                }
            }
            other => {
                if !unsupported_default(other, v) {
                    return Err(bad(format!("unsupported field `{other}`: this engine does not support it"), other));
                }
            }
        }
    }
    let max_tokens = match (max_tokens, max_completion) {
        (Some(a), Some(b)) if a != b => return Err(bad("`max_tokens` and `max_completion_tokens` are both given and differ".into(), "max_completion_tokens")),
        (a, b) => b.or(a),
    };
    let messages = messages.ok_or_else(|| bad("`messages` is required".into(), "messages"))?;
    Ok(ChatParams { messages, controls, max_tokens, stream, thinking })
}

fn parse_messages(v: &Value) -> Result<Vec<Message>, ApiError> {
    let Some(list) = v.as_array().filter(|a| !a.is_empty()) else {
        return Err(bad("invalid `messages`: must be a non-empty array".into(), "messages"));
    };
    list.iter().enumerate().map(|(i, m)| parse_message(i, m)).collect()
}

fn parse_message(i: usize, m: &Value) -> Result<Message, ApiError> {
    let at = |field: &str| format!("messages[{i}].{field}");
    let Some(object) = m.as_object() else {
        return Err(bad(format!("invalid `messages[{i}]`: must be an object"), &format!("messages[{i}]")));
    };
    let role_name = object.get("role").and_then(Value::as_str).ok_or_else(|| bad(format!("`{}` is required and must be a string", at("role")), &at("role")))?;
    let role: Role = role_from_name(role_name).map_err(|_| bad(format!("invalid `{}` `{role_name}`: only system, developer, user and assistant are supported (no tool turns)", at("role")), &at("role")))?;
    let mut content = None;
    let mut reasoning = None;
    for (key, v) in object {
        match key.as_str() {
            "role" => {}
            "content" => content = Some(parse_content(i, v)?),
            "reasoning_content" | "reasoning" => {
                if role != Role::Assistant {
                    return Err(bad(format!("`{}` belongs on an assistant message", at(key)), &at(key)));
                }
                reasoning = v.as_str().map(str::to_owned).or_else(|| v.is_null().then(String::new));
                if reasoning.is_none() {
                    return Err(bad(format!("invalid `{}`: not a string", at(key)), &at(key)));
                }
            }
            other => return Err(bad(format!("unsupported field `{}`: this engine does not support it", at(other)), &at(other))),
        }
    }
    let content = content.ok_or_else(|| bad(format!("`{}` is required", at("content")), &at("content")))?;
    Ok(Message { role, content, reasoning: reasoning.filter(|r| !r.is_empty()) })
}

fn parse_content(i: usize, v: &Value) -> Result<String, ApiError> {
    match v {
        Value::String(s) => Ok(s.clone()),
        Value::Array(parts) => {
            let mut text = String::new();
            for (j, part) in parts.iter().enumerate() {
                let kind = part.get("type").and_then(Value::as_str);
                let param = format!("messages[{i}].content[{j}].type");
                match kind {
                    Some("text") => match part.get("text").and_then(Value::as_str) {
                        Some(t) => text.push_str(t),
                        None => return Err(bad(format!("`messages[{i}].content[{j}].text` is required for a text part"), &format!("messages[{i}].content[{j}].text"))),
                    },
                    Some(other) => return Err(bad(format!("content part of type `{other}` is not supported: only text (images, audio and video are outside this engine)"), &param)),
                    None => return Err(bad(format!("`{param}` is required"), &param)),
                }
            }
            Ok(text)
        }
        _ => Err(bad(format!("invalid `messages[{i}].content`: must be a string or an array of text parts"), &format!("messages[{i}].content"))),
    }
}

/// Token counts of a reply (`usage`).
#[derive(Debug, Clone, Copy)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
}

impl Usage {
    pub fn json(&self) -> Value {
        json!({"prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens, "total_tokens": self.prompt_tokens + self.completion_tokens})
    }
}

pub fn models_json(model: &str, created: u64) -> String {
    json!({"object": "list", "data": [{"id": model, "object": "model", "created": created, "owned_by": "emberly-oxygen"}]}).to_string()
}

/// The whole reply.
pub fn completion_json(id: &str, created: u64, model: &str, content: &str, reasoning: Option<&str>, finish_reason: &str, usage: Usage, extra: Option<Value>) -> String {
    let mut message = Map::new();
    message.insert("role".into(), json!("assistant"));
    message.insert("content".into(), json!(content));
    if let Some(r) = reasoning {
        message.insert("reasoning_content".into(), json!(r));
    }
    let mut out = json!({"id": id, "object": "chat.completion", "created": created, "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}], "usage": usage.json()});
    if let Some(x) = extra {
        out["x_oxygen"] = x;
    }
    out.to_string()
}

/// One server-sent event's chunk: a delta, or the last one with the finish reason and the usage.
pub fn chunk_json(id: &str, created: u64, model: &str, delta: Value, finish_reason: Option<&str>, usage: Option<(Usage, Option<Value>)>) -> String {
    let mut out = json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]});
    if let Some((u, extra)) = usage {
        out["usage"] = u.json();
        if let Some(x) = extra {
            out["x_oxygen"] = x;
        }
    }
    out.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(text: &str) -> Result<ChatParams, ApiError> {
        parse_chat(text.as_bytes())
    }

    fn refused(text: &str, names: &[&str]) {
        let e = parse(text).unwrap_err();
        assert_eq!(e.status, 400, "{text}: {e:?}");
        for n in names {
            assert!(e.message.contains(n) || e.param.as_deref().is_some_and(|p| p.contains(n)), "{n:?} not named by {e:?} for {text}");
        }
        let body: Value = serde_json::from_str(&e.body()).unwrap();
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert!(body["error"]["message"].is_string());
    }

    #[test]
    fn a_request_with_every_supported_field_is_read() {
        let p = parse(r#"{"model":"x","messages":[{"role":"system","content":"be brief"},{"role":"user","content":[{"type":"text","text":"he"},{"type":"text","text":"llo"}]},{"role":"assistant","content":"hi","reasoning_content":"thinking"}],
            "temperature":0.5,"top_p":0.9,"top_k":40,"repetition_penalty":1.1,"seed":7,"max_tokens":20,"stream":true,"thinking":true,"stream_options":{"include_usage":true},"n":1,"presence_penalty":0,"stop":null}"#).unwrap();
        assert_eq!(p.messages.len(), 3);
        assert_eq!(p.messages[1].content, "hello");
        assert_eq!(p.messages[2].reasoning.as_deref(), Some("thinking"));
        assert_eq!((p.controls.temperature, p.controls.top_p, p.controls.top_k, p.controls.repetition_penalty, p.controls.seed), (Some(0.5), Some(0.9), Some(40), Some(1.1), Some(7)));
        assert_eq!((p.max_tokens, p.stream, p.thinking), (Some(20), true, Some(true)));
        let q = parse(r#"{"messages":[{"role":"user","content":"x"}],"max_completion_tokens":5}"#).unwrap();
        assert_eq!((q.max_tokens, q.stream, q.thinking), (Some(5), false, None));
    }

    #[test]
    fn every_refusal_names_the_field() {
        refused("not json", &["JSON"]);
        refused("[1]", &["object"]);
        refused(r#"{}"#, &["messages"]);
        refused(r#"{"messages":[]}"#, &["messages"]);
        refused(r#"{"messages":[{"role":"tool","content":"x"}]}"#, &["messages[0].role", "tool"]);
        refused(r#"{"messages":[{"role":"user"}]}"#, &["messages[0].content"]);
        refused(r#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}]}"#, &["image_url", "messages[0].content[0].type"]);
        refused(r#"{"messages":[{"role":"user","content":"x","name":"bob"}]}"#, &["messages[0].name"]);
        refused(r#"{"messages":[{"role":"user","content":"x"}],"temperature":-1}"#, &["temperature"]);
        refused(r#"{"messages":[{"role":"user","content":"x"}],"temperature":"hot"}"#, &["temperature"]);
        refused(r#"{"messages":[{"role":"user","content":"x"}],"top_p":0}"#, &["top_p"]);
        refused(r#"{"messages":[{"role":"user","content":"x"}],"top_k":-3}"#, &["top_k"]);
        refused(r#"{"messages":[{"role":"user","content":"x"}],"repetition_penalty":0}"#, &["repetition_penalty"]);
        refused(r#"{"messages":[{"role":"user","content":"x"}],"seed":-1}"#, &["seed"]);
        refused(r#"{"messages":[{"role":"user","content":"x"}],"max_tokens":0}"#, &["max_tokens"]);
        refused(r#"{"messages":[{"role":"user","content":"x"}],"max_tokens":3,"max_completion_tokens":4}"#, &["max_tokens", "max_completion_tokens"]);
        refused(r#"{"messages":[{"role":"user","content":"x"}],"stream":"yes"}"#, &["stream"]);
        refused(r#"{"messages":[{"role":"user","content":"x"}],"thinking":1}"#, &["thinking"]);
        refused(r#"{"messages":[{"role":"user","content":"x"}],"n":2}"#, &["`n`"]);
        refused(r#"{"messages":[{"role":"user","content":"x"}],"tools":[{"type":"function"}]}"#, &["tools"]);
        refused(r#"{"messages":[{"role":"user","content":"x"}],"stop":["a"]}"#, &["stop"]);
        refused(r#"{"messages":[{"role":"user","content":"x"}],"logprobs":true}"#, &["logprobs"]);
        refused(r#"{"messages":[{"role":"user","content":"x"}],"response_format":{"type":"json_object"}}"#, &["response_format"]);
        refused(r#"{"messages":[{"role":"user","content":"x"}],"unheard_of":1}"#, &["unheard_of"]);
        refused(r#"{"messages":[{"role":"user","content":"x"}],"stream_options":{"other":1}}"#, &["stream_options"]);
    }

    #[test]
    fn the_replies_have_openais_shapes() {
        let u = Usage { prompt_tokens: 5, completion_tokens: 3 };
        let whole: Value = serde_json::from_str(&completion_json("chatcmpl-1", 10, "m", "hi", Some("why"), "stop", u, Some(json!({"seed": 1})))).unwrap();
        assert_eq!(whole["object"], "chat.completion");
        assert_eq!(whole["choices"][0]["message"]["content"], "hi");
        assert_eq!(whole["choices"][0]["message"]["reasoning_content"], "why");
        assert_eq!(whole["usage"]["total_tokens"], 8);
        assert_eq!(whole["x_oxygen"]["seed"], 1);
        let plain: Value = serde_json::from_str(&completion_json("c", 1, "m", "hi", None, "length", u, None)).unwrap();
        assert!(plain["choices"][0]["message"].get("reasoning_content").is_none() && plain.get("x_oxygen").is_none());
        let chunk: Value = serde_json::from_str(&chunk_json("c", 1, "m", json!({"content": "a"}), None, None)).unwrap();
        assert_eq!(chunk["object"], "chat.completion.chunk");
        assert!(chunk["choices"][0]["finish_reason"].is_null() && chunk.get("usage").is_none());
        let e = ApiError::new(400, "m").param("p").code("context_length_exceeded");
        let body: Value = serde_json::from_str(&e.body()).unwrap();
        assert_eq!((body["error"]["param"].as_str(), body["error"]["code"].as_str()), (Some("p"), Some("context_length_exceeded")));
    }
}
