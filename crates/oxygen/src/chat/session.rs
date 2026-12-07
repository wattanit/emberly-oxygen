//! The session of one conversation (Spec §3.3, §7; FR-18, FR-35, FR-36, FR-28): the history, the settings and the
//! generator that serves every turn. A turn is rendered from the whole history, checked against the context before
//! anything is computed, run on the engine (which reuses the cache of the turn before as far as the prompts agree, FR-93), and added to the history only when it has succeeded;
//! a refused or failed turn leaves the history and the generator as they were.

use std::time::{SystemTime, UNIX_EPOCH};

use crate::engine::{Engine, Request};
use crate::stats::RunStats;
use crate::{Error, Generator, Sampling, SpmTokenizer};

use super::{History, Stops};

#[derive(Debug, Clone, Copy)]
pub struct SessionOptions {
    /// The context the conversation must fit: its rendered prompt plus the reply limit (FR-18, FR-36).
    pub context: usize,
    pub max_new_tokens: usize,
    pub sampling: Sampling,
    pub thinking: bool,
}

pub struct Session {
    history: History,
    options: SessionOptions,
    generator: Option<Generator>,
    system: Option<String>,
}

#[derive(Debug)]
pub struct TurnResult {
    /// The reply as the user saw it, which is what the history holds.
    pub text: String,
    pub prompt_ids: Vec<u32>,
    pub stats: RunStats,
    pub reason: crate::engine::StopReason,
}

impl Session {
    /// `options.sampling` is validated; a sampled session without a seed takes one from the clock, reported by
    /// [`Session::seed`] so that the caller can print it (FR-28).
    pub fn new(system: Option<&str>, mut options: SessionOptions) -> Result<Session, Error> {
        options.sampling.validate()?;
        let generator = (options.sampling.temperature > 0.0).then(|| {
            let seed = options.sampling.seed.unwrap_or_else(|| SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64));
            Generator::new(seed)
        });
        options.sampling.seed = generator.as_ref().map(Generator::seed);
        Ok(Session { history: History::new(system, options.thinking), options, generator, system: system.map(str::to_owned) })
    }

    pub fn history(&self) -> &History {
        &self.history
    }

    /// The conversation's seed when it samples; `None` when greedy.
    pub fn seed(&self) -> Option<u64> {
        self.options.sampling.seed
    }

    pub fn system(&self) -> Option<&str> {
        self.system.as_deref()
    }

    /// One turn: `on_text` receives the reply as it streams, never half a character (FR-15, FR-17).
    pub fn turn(&mut self, engine: &Engine, tokenizer: &SpmTokenizer, stops: &Stops, user: &str, on_text: &mut dyn FnMut(&str)) -> Result<TurnResult, Error> {
        let mut next = self.history.clone();
        next.push_user(user);
        let prompt = next.prompt().map_err(|e| Error::Rejected(e.to_string()))?;
        let prompt_ids = tokenizer.encode(&prompt)?;
        let SessionOptions { context, max_new_tokens, sampling, .. } = self.options;
        if prompt_ids.len() + max_new_tokens > context {
            return Err(Error::Rejected(format!(
                "a conversation of {} tokens plus {max_new_tokens} new tokens does not fit the context of {context}",
                prompt_ids.len()
            )));
        }
        let mut stream = tokenizer.stream_decoder();
        let mut text = String::new();
        let mut failure = None;
        let request = Request {
            prompt: prompt_ids.clone(),
            max_new_tokens,
            sampling,
            generator: self.generator.clone(),
            stops: stops.stop_ids(),
            cancel: Default::default(),
        };
        let finish = engine.run(request, &mut |id| match stream.push(id) {
            Ok(piece) => {
                if !piece.is_empty() {
                    on_text(&piece);
                    text.push_str(&piece);
                }
                true
            }
            Err(e) => {
                failure = Some(e);
                false
            }
        });
        let finish = finish.map_err(|e| Error::Rejected(e.to_string()))?;
        if let Some(e) = failure {
            return Err(e);
        }
        let tail = stream.finish();
        if !tail.is_empty() {
            on_text(&tail);
            text.push_str(&tail);
        }
        next.push_reply(&text, None);
        // the turn succeeded: now the conversation and the generator move
        self.history = next;
        if let Some(g) = finish.generator.clone() {
            self.generator = Some(g);
        }
        Ok(TurnResult { text, prompt_ids, stats: finish.run_stats(), reason: finish.reason })
    }
}
