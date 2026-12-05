//! SentencePiece-style BPE with byte fallback (Gemma 4), built beside the 0.x byte-level tokenizer (Spec §6;
//! FR-12, FR-13, FR-14, FR-15).
//!
//! What `tokenizer.json` declares is exactly what is built, and anything else is rejected naming it: a normalizer
//! that turns every space into `▁` (U+2581), a split on spaces that finds nothing after it (so the text between
//! two special tokens is one sequence), a BPE whose merges are two-element lists, byte fallback to the 256
//! `<0xNN>` tokens, `fuse_unk`, special tokens matched in the raw text as single IDs, and a decoder that turns `▁`
//! back into a space, reads runs of byte tokens as UTF-8 and fuses the pieces. Merging is a priority queue over
//! adjacent pairs, so a 30,000-token prompt costs `n log n`, not `n²`.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use crate::Error;

const SPACE_MARK: char = '\u{2581}';

pub struct SpmTokenizer {
    /// The text of each token ID.
    tokens: Vec<String>,
    by_text: HashMap<String, u32>,
    /// Pair of IDs to (rank, ID of the merged token).
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// The ID of the byte token `<0xNN>` of each byte, when the vocabulary has it.
    byte_ids: [Option<u32>; 256],
    /// The byte a token stands for (`<0xNN>` read as the reference's decoder reads it), by ID.
    byte_of: Vec<Option<u8>>,
    unk: Option<u32>,
    fuse_unk: bool,
    byte_fallback: bool,
    /// Added tokens, matched in raw text: longest first at a given position.
    added: Vec<(String, u32)>,
}

fn unsupported(component: &str, value: impl std::fmt::Display) -> Error {
    Error::Unsupported { component: component.to_owned(), value: value.to_string() }
}

/// The components the engine builds, written as the file writes them.
fn normalizer() -> Value {
    json!({"type": "Replace", "pattern": {"String": " "}, "content": "\u{2581}"})
}
fn pre_tokenizer() -> Value {
    json!({"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": false})
}
fn decoder() -> Value {
    json!({"type": "Sequence", "decoders": [{"type": "Replace", "pattern": {"String": "\u{2581}"}, "content": " "}, {"type": "ByteFallback"}, {"type": "Fuse"}]})
}

fn check_components(json: &Value) -> Result<(), Error> {
    if json["normalizer"] != normalizer() {
        return Err(unsupported("normalizer", &json["normalizer"]));
    }
    // after the normalizer there is no space left to split on, so this component does nothing, and is accepted
    // only in that form
    if json["pre_tokenizer"] != pre_tokenizer() {
        return Err(unsupported("pre_tokenizer", &json["pre_tokenizer"]));
    }
    if json["decoder"] != decoder() {
        return Err(unsupported("decoder", &json["decoder"]));
    }
    let post = &json["post_processor"];
    let plain = post["type"] == "TemplateProcessing" && post["single"] == json!([{"Sequence": {"id": "A", "type_id": 0}}]) && post["special_tokens"] == json!({});
    if !post.is_null() && !plain {
        return Err(unsupported("post_processor", post));
    }
    let model = &json["model"];
    if model["type"] != "BPE" {
        return Err(unsupported("model.type", &model["type"]));
    }
    for key in ["dropout", "continuing_subword_prefix", "end_of_word_suffix"] {
        if !model[key].is_null() {
            return Err(unsupported(&format!("model.{key}"), &model[key]));
        }
    }
    if model["ignore_merges"] != json!(false) && !model["ignore_merges"].is_null() {
        return Err(unsupported("model.ignore_merges", &model["ignore_merges"]));
    }
    for (i, token) in json["added_tokens"].as_array().into_iter().flatten().enumerate() {
        for key in ["normalized", "lstrip", "rstrip", "single_word"] {
            if token[key] != json!(false) {
                return Err(unsupported(&format!("added_tokens[{i}].{key}"), &token[key]));
            }
        }
    }
    Ok(())
}

impl SpmTokenizer {
    /// Reads `tokenizer.json` from a model directory.
    pub fn load(dir: &Path) -> Result<Self, Error> {
        let path = dir.join("tokenizer.json");
        let text = std::fs::read_to_string(&path).map_err(|source| Error::Io { path: path.clone(), source })?;
        let json: Value = serde_json::from_str(&text).map_err(|e| Error::Malformed { path: path.clone(), reason: e.to_string() })?;
        Self::from_value(&json, &path)
    }

    /// Builds the tokenizer from a parsed file; `path` names the file in errors.
    pub fn from_value(json: &Value, path: &Path) -> Result<Self, Error> {
        check_components(json)?;
        let malformed = |reason: String| Error::Malformed { path: PathBuf::from(path), reason };
        let model = &json["model"];
        let vocab = model["vocab"].as_object().ok_or_else(|| malformed("model.vocab is not an object".into()))?;
        let mut tokens = vec![String::new(); vocab.len()];
        let mut seen = vec![false; vocab.len()];
        let mut by_text = HashMap::with_capacity(vocab.len());
        for (text, id) in vocab {
            let id = id.as_u64().ok_or_else(|| malformed(format!("the ID of `{text}` is not a number")))? as usize;
            if id >= tokens.len() || std::mem::replace(&mut seen[id], true) {
                return Err(malformed(format!("the IDs of the vocabulary are not 0 to {} once each (`{text}` has {id})", vocab.len() - 1)));
            }
            tokens[id] = text.clone();
            by_text.insert(text.clone(), id as u32);
        }

        let mut merges = HashMap::with_capacity(model["merges"].as_array().map_or(0, Vec::len));
        for (rank, merge) in model["merges"].as_array().ok_or_else(|| malformed("model.merges is not a list".into()))?.iter().enumerate() {
            let pair = merge.as_array().filter(|p| p.len() == 2).ok_or_else(|| unsupported("model.merges", format!("entry {rank} is not a two-element list")))?;
            let (a, b) = (pair[0].as_str().unwrap_or_default(), pair[1].as_str().unwrap_or_default());
            let id = |t: &str| by_text.get(t).copied().ok_or_else(|| malformed(format!("merge {rank}: `{t}` is not in the vocabulary")));
            let merged = by_text.get(&format!("{a}{b}")).copied().ok_or_else(|| malformed(format!("merge {rank}: `{a}` + `{b}` is not in the vocabulary")))?;
            merges.insert((id(a)?, id(b)?), (rank as u32, merged)); // a repeated pair keeps its later rank, as the reference does
        }

        let mut byte_ids = [None; 256];
        for (b, slot) in byte_ids.iter_mut().enumerate() {
            *slot = by_text.get(&format!("<0x{b:02X}>")).copied();
        }
        let byte_of = tokens.iter().map(|t| byte_of(t)).collect();
        let unk = model["unk_token"].as_str().map(|u| by_text.get(u).copied().ok_or_else(|| malformed(format!("unk_token `{u}` is not in the vocabulary")))).transpose()?;
        let mut added = Vec::new();
        for token in json["added_tokens"].as_array().into_iter().flatten() {
            let content = token["content"].as_str().ok_or_else(|| malformed("an added token has no content".into()))?;
            let id = token["id"].as_u64().ok_or_else(|| malformed(format!("added token `{content}` has no ID")))? as u32;
            if tokens.get(id as usize).map(String::as_str) != Some(content) {
                return Err(malformed(format!("added token `{content}` ({id}) is not the vocabulary's token {id}")));
            }
            added.push((content.to_owned(), id));
        }
        added.sort_by_key(|(c, _)| Reverse(c.len()));
        Ok(Self {
            tokens,
            by_text,
            merges,
            byte_ids,
            byte_of,
            unk,
            fuse_unk: model["fuse_unk"].as_bool().unwrap_or(false),
            byte_fallback: model["byte_fallback"].as_bool().unwrap_or(false),
            added,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn token_id(&self, text: &str) -> Option<u32> {
        self.by_text.get(text).copied()
    }

    pub fn token_text(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(String::as_str)
    }

    /// Text to IDs. Added tokens spelled in the text are single IDs wherever they stand (the longest at a position);
    /// the text between them is normalized and merged on its own.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, Error> {
        let mut ids = Vec::with_capacity(text.len() / 3 + 1);
        let mut segment_start = 0;
        let mut at = 0;
        while at < text.len() {
            let rest = &text[at..];
            match self.added.iter().find(|(c, _)| rest.starts_with(c.as_str())) {
                Some((content, id)) => {
                    self.encode_segment(&text[segment_start..at], &mut ids);
                    ids.push(*id);
                    at += content.len();
                    segment_start = at;
                }
                None => at += rest.chars().next().map_or(1, char::len_utf8),
            }
        }
        self.encode_segment(&text[segment_start..], &mut ids);
        Ok(ids)
    }

    /// A deliberate fault for the negative controls: the whole text is encoded as ordinary characters, so a marker
    /// such as `<turn|>` is spelled out in pieces instead of being its single ID.
    #[cfg(feature = "negative-controls")]
    pub fn encode_markers_as_text(&self, text: &str) -> Result<Vec<u32>, Error> {
        let mut ids = Vec::new();
        self.encode_segment(text, &mut ids);
        Ok(ids)
    }

    /// One stretch of plain text: the space marker, then BPE over the whole stretch.
    fn encode_segment(&self, segment: &str, out: &mut Vec<u32>) {
        if segment.is_empty() {
            return;
        }
        let normalized = segment.replace(' ', "\u{2581}");
        let mut symbols = self.initial_symbols(&normalized);
        self.merge_all(&mut symbols);
        out.extend(symbols.iter().filter(|s| s.alive).map(|s| s.id));
    }

    /// One symbol per character; a character outside the vocabulary becomes its byte tokens, or the unknown token
    /// (consecutive unknowns fused into one when `fuse_unk`).
    fn initial_symbols(&self, text: &str) -> Vec<Symbol> {
        let mut symbols: Vec<Symbol> = Vec::with_capacity(text.len());
        let mut unknown_run = false;
        let mut buf = [0u8; 4];
        let mut push = |symbols: &mut Vec<Symbol>, id: u32| symbols.push(Symbol { id, prev: usize::MAX, next: usize::MAX, alive: true });
        for ch in text.chars() {
            if let Some(&id) = self.by_text.get(&*ch.encode_utf8(&mut buf)) {
                push(&mut symbols, id);
                unknown_run = false;
                continue;
            }
            if self.byte_fallback {
                let spelled: Option<Vec<u32>> = ch.encode_utf8(&mut buf).bytes().map(|b| self.byte_ids[b as usize]).collect();
                if let Some(spelled) = spelled {
                    for id in spelled {
                        push(&mut symbols, id);
                    }
                    unknown_run = false;
                    continue;
                }
            }
            if let Some(unk) = self.unk {
                if !(self.fuse_unk && unknown_run) {
                    push(&mut symbols, unk);
                }
                unknown_run = true;
            }
        }
        let n = symbols.len();
        for (i, s) in symbols.iter_mut().enumerate() {
            s.prev = if i == 0 { usize::MAX } else { i - 1 };
            s.next = if i + 1 == n { usize::MAX } else { i + 1 };
        }
        symbols
    }

    /// The lowest-ranked adjacent pair first, equal ranks left to right, until no pair is a merge.
    fn merge_all(&self, symbols: &mut [Symbol]) {
        let mut queue: BinaryHeap<Reverse<(u32, usize, u32)>> = BinaryHeap::new();
        for i in 0..symbols.len().saturating_sub(1) {
            if let Some(&(rank, merged)) = self.merges.get(&(symbols[i].id, symbols[i + 1].id)) {
                queue.push(Reverse((rank, i, merged)));
            }
        }
        while let Some(Reverse((_, pos, merged))) = queue.pop() {
            if !symbols[pos].alive || symbols[pos].next == usize::MAX {
                continue;
            }
            let right = symbols[pos].next;
            // an entry for a pair that has since changed is stale
            if self.merges.get(&(symbols[pos].id, symbols[right].id)).map(|m| m.1) != Some(merged) {
                continue;
            }
            symbols[pos].id = merged;
            symbols[pos].next = symbols[right].next;
            symbols[right].alive = false;
            if symbols[right].next != usize::MAX {
                let after = symbols[right].next;
                symbols[after].prev = pos;
            }
            if symbols[pos].prev != usize::MAX {
                let before = symbols[pos].prev;
                if let Some(&(rank, m)) = self.merges.get(&(symbols[before].id, symbols[pos].id)) {
                    queue.push(Reverse((rank, before, m)));
                }
            }
            if symbols[pos].next != usize::MAX {
                let after = symbols[pos].next;
                if let Some(&(rank, m)) = self.merges.get(&(symbols[pos].id, symbols[after].id)) {
                    queue.push(Reverse((rank, pos, m)));
                }
            }
        }
    }

    fn check(&self, id: u32) -> Result<(), Error> {
        if (id as usize) < self.tokens.len() {
            Ok(())
        } else {
            Err(Error::Rejected(format!("token ID {id} is outside the vocabulary of {}", self.tokens.len())))
        }
    }

    /// IDs to text as the reference decodes: the space marker back to a space, each run of byte tokens read as UTF-8
    /// (a run that is not valid gives one U+FFFD per byte), the pieces fused. Special tokens appear as their text.
    pub fn decode(&self, ids: &[u32]) -> Result<String, Error> {
        let mut out = String::with_capacity(ids.len() * 4);
        let mut run: Vec<u8> = Vec::new();
        for &id in ids {
            self.check(id)?;
            match self.byte_of[id as usize] {
                Some(b) => run.push(b),
                None => {
                    flush_run(&mut run, &mut out);
                    out.push_str(&self.tokens[id as usize].replace(SPACE_MARK, " "));
                }
            }
        }
        flush_run(&mut run, &mut out);
        Ok(out)
    }

    /// A decoder fed one token at a time, which holds back the start of a character until it is complete (FR-15).
    pub fn stream_decoder(&self) -> SpmStream<'_> {
        SpmStream { tokenizer: self, pending: Vec::new() }
    }
}

struct Symbol {
    id: u32,
    prev: usize,
    next: usize,
    alive: bool,
}

/// `<0xNN>` read as the reference's decoder reads it: six characters, two hexadecimal digits.
fn byte_of(token: &str) -> Option<u8> {
    if token.len() == 6 && token.starts_with("<0x") && token.ends_with('>') {
        u8::from_str_radix(&token[3..5], 16).ok()
    } else {
        None
    }
}

fn flush_run(run: &mut Vec<u8>, out: &mut String) {
    if run.is_empty() {
        return;
    }
    match std::str::from_utf8(run) {
        Ok(text) => out.push_str(text),
        Err(_) => out.extend(std::iter::repeat_n('\u{fffd}', run.len())),
    }
    run.clear();
}

/// Decodes one token at a time. Everything pushed and finished, joined, equals [`SpmTokenizer::decode`] of the same
/// IDs, except where a run of byte tokens starts validly and then turns invalid: the one-shot decode replaces the
/// whole run, a stream has already sent the valid start.
pub struct SpmStream<'a> {
    tokenizer: &'a SpmTokenizer,
    /// The start of a character that is not complete yet: at most 3 bytes.
    pending: Vec<u8>,
}

impl SpmStream<'_> {
    /// Feeds one token and returns the text that is now complete (empty while a character is being assembled). Bytes
    /// that cannot start or continue a valid sequence come out at once, as one U+FFFD each. An ID outside the
    /// vocabulary is rejected and the stream is left as it was.
    pub fn push(&mut self, id: u32) -> Result<String, Error> {
        self.tokenizer.check(id)?;
        let mut text = String::new();
        match self.tokenizer.byte_of[id as usize] {
            Some(b) => {
                let mut bytes = std::mem::take(&mut self.pending);
                bytes.push(b);
                let mut at = 0;
                while at < bytes.len() {
                    match std::str::from_utf8(&bytes[at..]) {
                        Ok(valid) => {
                            text.push_str(valid);
                            at = bytes.len();
                        }
                        Err(e) => {
                            let (valid, _) = bytes[at..].split_at(e.valid_up_to());
                            text.push_str(std::str::from_utf8(valid).expect("checked by valid_up_to"));
                            at += valid.len();
                            match e.error_len() {
                                Some(len) => {
                                    text.extend(std::iter::repeat_n('\u{fffd}', len));
                                    at += len;
                                }
                                None => {
                                    self.pending = bytes[at..].to_vec();
                                    return Ok(text);
                                }
                            }
                        }
                    }
                }
            }
            None => {
                text.push_str(&self.finish());
                text.push_str(&self.tokenizer.tokens[id as usize].replace(SPACE_MARK, " "));
            }
        }
        Ok(text)
    }

    /// The end of the stream: bytes of a character that never completed, one U+FFFD each.
    pub fn finish(&mut self) -> String {
        let mut out = String::new();
        let mut held = std::mem::take(&mut self.pending);
        flush_run(&mut held, &mut out);
        out
    }
}
