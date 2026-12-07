//! The reasoning and the reply of a thinking-mode turn (Spec §6; FR-96, FR-15): the model writes
//! `<|channel>thought\n`, its reasoning, `<channel|>` and then its reply, as the template spells them. The splitter
//! takes the decoded text as it streams, in pieces of any size, and gives the two streams with no marker text in
//! either, never holding back more than a possible beginning of a marker.

const OPEN: &str = "<|channel>";
const HEADER: &str = "thought\n";
const CLOSE: &str = "<channel|>";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Piece {
    Reasoning(String),
    Reply(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    /// Nothing decided: the text so far is no more than a beginning of the opening marker.
    Start,
    /// After the opening marker: the word `thought` and its line end are dropped.
    Header,
    Reasoning,
    Reply,
}

#[derive(Debug)]
pub struct Splitter {
    state: State,
    held: String,
}

impl Default for Splitter {
    fn default() -> Self {
        Self::new()
    }
}

impl Splitter {
    pub fn new() -> Self {
        Splitter {
            state: State::Start,
            held: String::new(),
        }
    }

    /// True once the closing marker has gone by (or the text was no thinking at all): what follows is the reply.
    pub fn in_reply(&self) -> bool {
        self.state == State::Reply
    }

    /// The pieces that `text` completes, in order; the end of a marker's beginning stays held.
    pub fn push(&mut self, text: &str) -> Vec<Piece> {
        self.held.push_str(text);
        let mut out = Vec::new();
        loop {
            match self.state {
                State::Start => {
                    if self.held.starts_with(OPEN) {
                        self.held.drain(..OPEN.len());
                        self.state = State::Header;
                    } else if OPEN.starts_with(self.held.as_str()) {
                        break;
                    } else {
                        self.state = State::Reply;
                    }
                }
                State::Header => {
                    if self.held.starts_with(HEADER) {
                        self.held.drain(..HEADER.len());
                        self.state = State::Reasoning;
                    } else if HEADER.starts_with(self.held.as_str()) {
                        break;
                    } else {
                        self.state = State::Reasoning; // no `thought` line: everything after the marker is reasoning
                    }
                }
                State::Reasoning => {
                    if let Some(i) = self.held.find(CLOSE) {
                        if i > 0 {
                            out.push(Piece::Reasoning(self.held[..i].to_owned()));
                        }
                        self.held.drain(..i + CLOSE.len());
                        self.state = State::Reply;
                    } else {
                        // keep the longest end that could still become the closing marker (ASCII: a boundary)
                        let keep = (1..CLOSE.len())
                            .rev()
                            .find(|&k| self.held.ends_with(&CLOSE[..k]))
                            .unwrap_or(0);
                        let release = self.held.len() - keep;
                        if release > 0 {
                            out.push(Piece::Reasoning(self.held[..release].to_owned()));
                            self.held.drain(..release);
                        }
                        break;
                    }
                }
                State::Reply => {
                    if !self.held.is_empty() {
                        out.push(Piece::Reply(std::mem::take(&mut self.held)));
                    }
                    break;
                }
            }
        }
        out
    }

    /// The end of the text: what is held is released as what it would have been.
    pub fn finish(self) -> Vec<Piece> {
        match self.state {
            State::Start if !self.held.is_empty() => vec![Piece::Reply(self.held)],
            State::Reasoning if !self.held.is_empty() => vec![Piece::Reasoning(self.held)],
            _ => Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Joins the pieces of a text fed in chunks of the given sizes (cycled), as (reasoning, reply).
    fn split(text: &str, sizes: &[usize]) -> (String, String) {
        let mut s = Splitter::new();
        let (mut reasoning, mut reply) = (String::new(), String::new());
        let mut add = |pieces: Vec<Piece>| {
            for p in pieces {
                match p {
                    Piece::Reasoning(t) => {
                        assert!(!t.is_empty());
                        reasoning.push_str(&t)
                    }
                    Piece::Reply(t) => {
                        assert!(!t.is_empty());
                        reply.push_str(&t)
                    }
                }
            }
        };
        let chars: Vec<char> = text.chars().collect();
        let (mut at, mut k) = (0, 0);
        while at < chars.len() {
            let n = sizes[k % sizes.len()].max(1).min(chars.len() - at);
            add(s.push(&chars[at..at + n].iter().collect::<String>()));
            at += n;
            k += 1;
        }
        add(s.finish());
        (reasoning, reply)
    }

    const SIZES: [&[usize]; 6] = [&[1], &[2], &[3], &[5], &[100], &[1, 7, 2, 11]];

    #[test]
    fn text_with_no_thinking_is_all_reply() {
        for sizes in SIZES {
            assert_eq!(
                split("Hello, world.", sizes),
                (String::new(), "Hello, world.".to_string()),
                "{sizes:?}"
            );
        }
    }

    #[test]
    fn thinking_then_reply_gives_each_stream_without_a_marker_at_every_chunk_size() {
        for sizes in SIZES {
            let (r, a) = split(
                "<|channel>thought\nFirst, add 2 and 2.\n<channel|>The answer is 4.",
                sizes,
            );
            assert_eq!(
                (r.as_str(), a.as_str()),
                ("First, add 2 and 2.\n", "The answer is 4."),
                "{sizes:?}"
            );
        }
    }

    #[test]
    fn an_empty_thought_gives_no_reasoning_and_the_reply() {
        for sizes in SIZES {
            assert_eq!(
                split("<|channel>thought\n<channel|>Hi!", sizes),
                (String::new(), "Hi!".to_string()),
                "{sizes:?}"
            );
        }
    }

    #[test]
    fn a_reply_cut_inside_the_thinking_is_reasoning_only_and_a_cut_marker_is_released() {
        for sizes in SIZES {
            assert_eq!(
                split("<|channel>thought\nStill thinking", sizes),
                ("Still thinking".to_string(), String::new()),
                "{sizes:?}"
            );
            // the text ends in what could have become the closing marker: it was not one
            assert_eq!(
                split("<|channel>thought\nx <chan", sizes),
                ("x <chan".to_string(), String::new()),
                "{sizes:?}"
            );
        }
        // the text ends in what could have become the opening marker
        assert_eq!(split("<|chan", &[2]), (String::new(), "<|chan".to_string()));
    }

    #[test]
    fn a_marker_split_across_tokens_is_still_found_and_multibyte_text_survives() {
        for sizes in SIZES {
            let (r, a) = split(
                "<|channel>thought\nคิดก่อน <not a marker> ok\n<channel|>คำตอบ: 4 😀",
                sizes,
            );
            assert_eq!(
                (r.as_str(), a.as_str()),
                ("คิดก่อน <not a marker> ok\n", "คำตอบ: 4 😀"),
                "{sizes:?}"
            );
        }
    }

    #[test]
    fn the_splitter_knows_when_the_reply_has_begun() {
        let mut s = Splitter::new();
        s.push("<|channel>thought\nabc");
        assert!(!s.in_reply());
        s.push("<channel|>x");
        assert!(s.in_reply());
    }
}
