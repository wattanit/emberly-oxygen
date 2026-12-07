//! The session of one conversation (Spec §3.3, §7; FR-18, FR-35, FR-36, FR-28): the history, the settings and the
//! generator that serves every turn. A turn is rendered from the whole history, checked against the context before
//! anything is computed, run on the engine (which reuses the cache of the turn before as far as the prompts agree, FR-93), and added to the history only when it has succeeded;
//! a refused or failed turn leaves the history and the generator as they were.

use std::time::{SystemTime, UNIX_EPOCH};

use crate::engine::{Engine, EngineError, Finish, Request};
use crate::stats::RunStats;
use crate::{Error, Generator, Sampling, SpmTokenizer};

use super::{History, Piece, Splitter, Stops};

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
    /// With thinking on, the reasoning that came before the reply (also kept in the history, FR-96); else `None`.
    pub reasoning: Option<String>,
}

/// What a turn's decoded text becomes: without thinking all of it is the reply; with thinking the splitter gives
/// the reasoning to one callback and the reply to another, and both are kept for the history (FR-96).
struct TurnText {
    splitter: Option<Splitter>,
    reply: String,
    reasoning: String,
}

impl TurnText {
    fn new(thinking: bool) -> Self {
        TurnText { splitter: thinking.then(Splitter::new), reply: String::new(), reasoning: String::new() }
    }

    fn feed(&mut self, text: &str, on_text: &mut dyn FnMut(&str), on_reasoning: &mut dyn FnMut(&str)) {
        let pieces = match self.splitter.as_mut() {
            Some(s) => s.push(text),
            None if text.is_empty() => Vec::new(),
            None => vec![Piece::Reply(text.to_owned())],
        };
        self.deliver(pieces, on_text, on_reasoning);
    }

    fn finish(&mut self, on_text: &mut dyn FnMut(&str), on_reasoning: &mut dyn FnMut(&str)) {
        let pieces = self.splitter.take().map(Splitter::finish).unwrap_or_default();
        self.deliver(pieces, on_text, on_reasoning);
    }

    fn deliver(&mut self, pieces: Vec<Piece>, on_text: &mut dyn FnMut(&str), on_reasoning: &mut dyn FnMut(&str)) {
        for piece in pieces {
            match piece {
                Piece::Reply(t) => {
                    on_text(&t);
                    self.reply.push_str(&t);
                }
                Piece::Reasoning(t) => {
                    on_reasoning(&t);
                    self.reasoning.push_str(&t);
                }
            }
        }
    }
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

    /// Asks the engine to read the conversation so far, the last reply included, into its cache now, while the user
    /// reads and types (plan 23.2): the next turn then computes only its new message. Returns at once; the engine
    /// stops at the next chunk when a request arrives, skips it when more than the margin would be given up (a long
    /// reply), and the report arrives on the receiver (which may be dropped). Nothing here changes the history.
    pub fn warm_next(&self, engine: &Engine, tokenizer: &SpmTokenizer) -> Result<std::sync::mpsc::Receiver<crate::engine::WarmReport>, Error> {
        let text = self.history.next_prefix().map_err(|e| Error::Rejected(e.to_string()))?;
        let ids = tokenizer.encode(&text)?;
        engine.warm(ids, Default::default()).map_err(|e| Error::Rejected(e.to_string()))
    }

    /// One turn: `on_text` receives the reply as it streams, never half a character (FR-15, FR-17).
    pub fn turn(&mut self, engine: &Engine, tokenizer: &SpmTokenizer, stops: &Stops, user: &str, on_text: &mut dyn FnMut(&str)) -> Result<TurnResult, Error> {
        self.turn_with_reasoning(engine, tokenizer, stops, user, on_text, &mut |_| {})
    }

    /// As [`Session::turn`], with the reasoning of a thinking turn (FR-96) going to `on_reasoning`, never half a
    /// character, and never into `on_text`. The history keeps the reply as the user saw it and the reasoning beside
    /// it, which the template renders only for a reply after the last user message (FR-33).
    pub fn turn_with_reasoning(
        &mut self,
        engine: &Engine,
        tokenizer: &SpmTokenizer,
        stops: &Stops,
        user: &str,
        on_text: &mut dyn FnMut(&str),
        on_reasoning: &mut dyn FnMut(&str),
    ) -> Result<TurnResult, Error> {
        self.turn_on(&mut |request, on_token| engine.run(request, on_token), tokenizer, stops, user, on_text, on_reasoning)
    }

    /// The turn with the engine replaced by `run`, which computes a request and passes each token to its callback
    /// (returning false cancels). `turn_with_reasoning` gives it the engine; tests give it a scripted token sequence.
    #[allow(clippy::too_many_arguments)]
    pub fn turn_on(
        &mut self,
        run: &mut dyn FnMut(Request, &mut dyn FnMut(u32) -> bool) -> Result<Finish, EngineError>,
        tokenizer: &SpmTokenizer,
        stops: &Stops,
        user: &str,
        on_text: &mut dyn FnMut(&str),
        on_reasoning: &mut dyn FnMut(&str),
    ) -> Result<TurnResult, Error> {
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
        let mut turn_text = TurnText::new(self.options.thinking);
        let mut failure = None;
        let request = Request {
            prompt: prompt_ids.clone(),
            max_new_tokens,
            sampling,
            generator: self.generator.clone(),
            stops: stops.stop_ids(),
            cancel: Default::default(),
        };
        let finish = run(request, &mut |id| match stream.push(id) {
            Ok(piece) => {
                turn_text.feed(&piece, on_text, on_reasoning);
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
        turn_text.feed(&tail, on_text, on_reasoning);
        turn_text.finish(on_text, on_reasoning);
        let reasoning = self.options.thinking.then(|| turn_text.reasoning.trim().to_owned());
        let text = turn_text.reply;
        next.push_reply(&text, reasoning.as_deref());
        // the turn succeeded: now the conversation and the generator move
        self.history = next;
        if let Some(g) = finish.generator.clone() {
            self.generator = Some(g);
        }
        Ok(TurnResult { text, prompt_ids, stats: finish.run_stats(), reason: finish.reason, reasoning })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Feeds `text` in chunks of `size` characters; the streams the callbacks saw, and what was kept.
    fn run(thinking: bool, text: &str, size: usize) -> (String, String, TurnText) {
        let mut t = TurnText::new(thinking);
        let (mut seen, mut thought) = (String::new(), String::new());
        let chars: Vec<char> = text.chars().collect();
        for c in chars.chunks(size) {
            t.feed(
                &c.iter().collect::<String>(),
                &mut |p| seen.push_str(p),
                &mut |p| thought.push_str(p),
            );
        }
        t.finish(&mut |p| seen.push_str(p), &mut |p| thought.push_str(p));
        (seen, thought, t)
    }

    #[test]
    fn with_thinking_the_reasoning_goes_to_its_callback_and_only_the_reply_to_the_text_and_the_history()
     {
        for size in [1, 2, 7, 1000] {
            let (seen, thought, t) = run(
                true,
                "<|channel>thought\nLet me see.\n<channel|>Four.",
                size,
            );
            assert_eq!(
                (seen.as_str(), thought.as_str()),
                ("Four.", "Let me see.\n"),
                "{size}"
            );
            assert_eq!(
                (t.reply.as_str(), t.reasoning.as_str()),
                ("Four.", "Let me see.\n")
            );
        }
    }

    #[test]
    fn without_thinking_the_text_is_untouched_and_a_turn_cut_in_its_thinking_keeps_the_reasoning_only()
     {
        let (seen, thought, _) = run(false, "<|channel>thought\nx<channel|>y", 3);
        assert_eq!(
            (seen.as_str(), thought.as_str()),
            ("<|channel>thought\nx<channel|>y", "")
        );
        let (seen, thought, t) = run(true, "<|channel>thought\nstill going", 4);
        assert_eq!(
            (seen.as_str(), thought.as_str(), t.reply.as_str()),
            ("", "still going", "")
        );
    }

    #[test]
    fn the_history_renders_the_reasoning_only_for_a_reply_after_the_last_user_message() {
        let mut h = History::new(None, true);
        h.push_user("2+2?");
        h.push_reply("Four.", Some("Let me see."));
        assert!(
            h.clone()
                .prompt()
                .unwrap()
                .contains("<|channel>thought\nLet me see.\n<channel|>Four."),
            "kept until the next user message"
        );
        h.push_user("and 3+3?");
        let next = h.prompt().unwrap();
        assert!(!next.contains("Let me see."), "dropped after it: {next}");
        assert!(next.contains("<|turn>model\nFour.<turn|>"), "{next}");
        assert!(
            next.ends_with("<|turn>model\n"),
            "with thinking on, the generation prompt has no empty thought: {next}"
        );
    }
}
