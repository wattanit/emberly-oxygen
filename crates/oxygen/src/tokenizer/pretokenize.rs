//! The pre-tokenizer SmolLM2 declares (Spec §6): digits are isolated one by
//! one, then each remaining stretch is split by the byte-level pattern
//!
//! ```text
//! 's|'t|'re|'ve|'m|'ll|'d | ?L+ | ?N+ | ?[^\s L N]+ | \s+(?!\S) | \s+
//! ```
//!
//! where L is a Unicode letter, N a number and `\s` white space. It is a
//! hand-written scanner: the pattern needs lookahead, and a regex crate is
//! not a dependency. At each position the alternatives are tried in the order
//! above and the first that matches wins, as in the reference.
//!
//! Character classes come from `unicode_classes`, measured from the reference
//! itself rather than from Rust's standard library, so the two cannot disagree
//! about what a letter is (Thai vowel and tone marks are not letters).

use super::unicode_classes::{LETTERS, NUMBERS, QWEN_NUMBERS, SPACES};

fn in_class(table: &[(u32, u32)], c: char) -> bool {
    let c = c as u32;
    table
        .binary_search_by(|&(lo, hi)| {
            if c < lo {
                std::cmp::Ordering::Greater
            } else if c > hi {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

fn is_letter(c: char) -> bool {
    in_class(LETTERS, c)
}

fn is_number(c: char) -> bool {
    in_class(NUMBERS, c)
}

fn is_space(c: char) -> bool {
    in_class(SPACES, c)
}

/// Splits `text` into pieces that, joined, give back `text` exactly.
pub(super) fn split(text: &str) -> Vec<&str> {
    let mut pieces = Vec::new();
    for stretch in isolate_numbers(text) {
        split_byte_level(stretch, &mut pieces);
    }
    pieces
}

/// Qwen2.5's pattern, matched as text by the component check (Spec §6).
pub(super) const QWEN_PATTERN: &str =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

/// Splits `text` by Qwen2.5's pattern into pieces that, joined, give back `text` exactly.
pub(super) fn split_qwen(text: &str) -> Vec<&str> {
    let mut pieces = Vec::new();
    let mut at = 0;
    while at < text.len() {
        let len = match_qwen_at(&text[at..]);
        debug_assert!(len > 0, "the pattern always consumes something");
        pieces.push(&text[at..at + len]);
        at += len;
    }
    pieces
}

/// Case folding as `(?i:...)` does it for the letters of the contractions: ASCII, and U+017F (long s) is `s`.
fn fold(c: char) -> char {
    if c == '\u{17f}' { 's' } else { c.to_ascii_lowercase() }
}

/// A number character of Qwen's pattern (`\p{N}` of the regex engine, not the Digits stage's class).
fn is_qwen_number(c: char) -> bool {
    in_class(QWEN_NUMBERS, c)
}

/// Neither white space, a letter nor a number of Qwen's pattern.
fn is_qwen_other(c: char) -> bool {
    !is_space(c) && !is_letter(c) && !is_qwen_number(c)
}

/// Length in bytes of the match at the start of `rest` (non-empty): the alternatives of
/// [`QWEN_PATTERN`] in order, the first that matches wins, each with the backtracking the
/// regex engine would do.
fn match_qwen_at(rest: &str) -> usize {
    let first = rest.chars().next().expect("rest is not empty");

    // (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if first == '\'' {
        let after = &rest[1..];
        for suffix in ["s", "t", "re", "ve", "m", "ll", "d"] {
            let mut theirs = after.chars();
            let mut len = 1;
            if suffix.chars().all(|want| {
                theirs.next().is_some_and(|got| {
                    len += got.len_utf8();
                    fold(got) == want
                })
            }) {
                return len;
            }
        }
    }

    // [^\r\n\p{L}\p{N}]?\p{L}+ : one leading character that is none of those, then letters.
    if is_letter(first) {
        return run_len(rest, is_letter);
    }
    if first != '\r' && first != '\n' && !is_qwen_number(first) {
        let lead = first.len_utf8();
        let run = run_len(&rest[lead..], is_letter);
        if run > 0 {
            return lead + run;
        }
    }

    // \p{N} : one number character.
    if is_qwen_number(first) {
        return first.len_utf8();
    }

    //  ?[^\s\p{L}\p{N}]+[\r\n]* : an optional space, other characters, then line breaks.
    let lead = usize::from(first == ' ');
    let run = run_len(&rest[lead..], is_qwen_other);
    if run > 0 {
        let end = lead + run;
        let breaks = rest[end..].find(|c| c != '\r' && c != '\n').unwrap_or(rest.len() - end);
        return end + breaks;
    }

    // \s*[\r\n]+ : white space up to and including its last line break.
    let space = run_len(rest, is_space);
    debug_assert!(space > 0, "any other character is matched above");
    if let Some(last_break) = rest[..space].rfind(['\r', '\n']) {
        return last_break + 1;
    }

    // \s+(?!\S) then \s+ : the whole run, except that when something other than white space
    // follows, the last character is left behind so it can lead the next piece.
    if space == rest.len() {
        return space;
    }
    let last = rest[..space].chars().next_back().expect("run is non-empty").len_utf8();
    if space > last { space - last } else { space }
}

/// The digit stage: every number character becomes a piece of its own.
fn isolate_numbers(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    for (i, c) in text.char_indices() {
        if is_number(c) {
            if start < i {
                out.push(&text[start..i]);
            }
            out.push(&text[i..i + c.len_utf8()]);
            start = i + c.len_utf8();
        }
    }
    if start < text.len() {
        out.push(&text[start..]);
    }
    out
}

/// The byte-level stage over one stretch.
fn split_byte_level<'a>(text: &'a str, out: &mut Vec<&'a str>) {
    let mut at = 0;
    while at < text.len() {
        let len = match_at(&text[at..]);
        debug_assert!(len > 0, "the pattern always consumes something");
        out.push(&text[at..at + len]);
        at += len;
    }
}

/// Length in bytes of the match at the start of `rest` (non-empty).
fn match_at(rest: &str) -> usize {
    // 's|'t|'re|'ve|'m|'ll|'d
    if let Some(after) = rest.strip_prefix('\'') {
        for suffix in ["s", "t", "re", "ve", "m", "ll", "d"] {
            if after.starts_with(suffix) {
                return 1 + suffix.len();
            }
        }
    }

    // ` ?` then a run of one class, tried for letters, numbers, then everything else.
    let lead = if rest.starts_with(' ') { 1 } else { 0 };
    let body = &rest[lead..];
    for class in [is_letter as fn(char) -> bool, is_number, is_other] {
        let run = run_len(body, class);
        if run > 0 {
            return lead + run;
        }
    }

    // `\s+(?!\S)` then `\s+`: the whole white-space run, except that when
    // something other than white space follows, the last character is left
    // behind so it can lead the next piece.
    let run = run_len(rest, is_space);
    debug_assert!(run > 0, "any other character is matched above");
    let end = rest[run..].chars().next().is_none();
    if end {
        return run;
    }
    let last = rest[..run].chars().next_back().expect("run is non-empty").len_utf8();
    if run > last { run - last } else { run }
}

/// Neither white space, a letter nor a number.
fn is_other(c: char) -> bool {
    !is_space(c) && !is_letter(c) && !is_number(c)
}

fn run_len(text: &str, class: fn(char) -> bool) -> usize {
    text.char_indices()
        .find(|&(_, c)| !class(c))
        .map_or(text.len(), |(i, _)| i)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::byte_map::ByteMap;

    // FR-13, Spec §6: pieces always join back to the input, and match the expected split.
    fn check(text: &str, expected: &[&str]) {
        let pieces = split(text);
        assert_eq!(pieces, expected, "{text:?}");
        assert_eq!(pieces.concat(), text);
    }

    // FR-13, Spec §6: a word takes the single space before it.
    #[test]
    fn words_and_leading_spaces() {
        check("Hello world", &["Hello", " world"]);
        check("Hello  world", &["Hello", " ", " world"]);
        check("a b c", &["a", " b", " c"]);
        check("", &[]);
    }

    // The contraction alternatives come first and are case-sensitive.
    // FR-13, Spec §6: contractions split off, case-sensitively.
    #[test]
    fn contractions() {
        check("it's", &["it", "'s"]);
        check("I'm you're we've they'll he'd don't", &["I", "'m", " you", "'re", " we", "'ve", " they", "'ll", " he", "'d", " don", "'t"]);
        check("IT'S", &["IT", "'", "S"]);
        check("'ss", &["'s", "s"]);
        check("'", &["'"]);
        check("rock 'n' roll", &["rock", " '", "n", "'", " roll"]);
    }

    // The digit stage runs first, so every digit stands alone and takes no space.
    // FR-13, Spec §6: the digit stage isolates every number character.
    #[test]
    fn digits() {
        check("a123", &["a", "1", "2", "3"]);
        check("12 34", &["1", "2", " ", "3", "4"]);
        check("1,234.56", &["1", ",", "2", "3", "4", ".", "5", "6"]);
        check("\u{0661}\u{2167}", &["\u{0661}", "\u{2167}"]);
    }

    // FR-13, Spec §6: a run of other symbols is one piece, with an optional leading space.
    #[test]
    fn punctuation_runs() {
        check("!!", &["!!"]);
        check(" !!", &[" !!"]);
        check("a !b", &["a", " !", "b"]);
        check("...", &["..."]);
        check("(a)", &["(", "a", ")"]);
    }

    // `\s+(?!\S)`: the last white-space character before a word leads the word.
    // FR-13, Spec §6: white-space runs follow the lookahead rule.
    #[test]
    fn white_space_runs() {
        check("a  b", &["a", " ", " b"]);
        check("a \n\n x", &["a", " \n\n", " x"]);
        check("a\n\nb", &["a", "\n", "\n", "b"]);
        check("a   ", &["a", "   "]);
        check("\t\t x", &["\t\t", " x"]);
        check("\n", &["\n"]);
        check("a\u{a0}b", &["a", "\u{a0}", "b"]);
    }

    // Thai vowel and tone marks are not letters, so they split off.
    // FR-13, Spec §6: Thai vowel and tone marks are not letters, so they split off.
    #[test]
    fn thai() {
        check("\u{0e01}\u{0e47}", &["\u{0e01}", "\u{0e47}"]);
        check("\u{0e44}\u{0e14}\u{0e49}", &["\u{0e44}\u{0e14}", "\u{0e49}"]);
        check("\u{0e51}\u{0e52}", &["\u{0e51}", "\u{0e52}"]);
        check("a\u{0e31}b", &["a", "\u{0e31}", "b"]);
    }

    // FR-13, Spec §6: emoji and mixed text.
    #[test]
    fn emoji_and_mixed() {
        check("a\u{1f600}b", &["a", "\u{1f600}", "b"]);
        check("\u{1f468}\u{200d}\u{1f469}", &["\u{1f468}\u{200d}\u{1f469}"]);
        check("x=1+2", &["x", "=", "1", "+", "2"]);
    }

    // Spec §14: any input is split without panicking and without losing text.
    #[test]
    fn every_scalar_value_is_covered() {
        for cp in (0..=0x10FFFFu32).filter_map(char::from_u32) {
            let text = format!("a{cp} {cp}\u{0301}");
            assert_eq!(split(&text).concat(), text, "U+{:04X}", cp as u32);
        }
    }

    // FR-13: the splitter agrees with the reference on the whole differential
    // corpus (prompts, edge cases and seeded random mixtures).
    #[test]
    fn matches_the_reference_on_the_corpus() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/smollm2-135m/tokenizer-corpus.json");
        let text = std::fs::read_to_string(path).unwrap_or_else(|e| {
            panic!("{path}: {e}; run `cd oracle && uv run python tokenizer_corpus.py`")
        });
        let corpus: serde_json::Value = serde_json::from_str(&text).unwrap();
        let cases = corpus["cases"].as_array().unwrap();
        assert!(cases.len() > 3000, "corpus looks truncated: {} cases", cases.len());

        let map = ByteMap::new();
        let mut failures = Vec::new();
        for case in cases {
            let input = case["text"].as_str().unwrap();
            let expected: Vec<&str> = case["pieces"]
                .as_array()
                .unwrap()
                .iter()
                .map(|p| p.as_str().unwrap())
                .collect();
            let ours: Vec<String> = split(input)
                .iter()
                .map(|piece| piece.bytes().map(|b| map.char_for(b)).collect())
                .collect();
            if ours != expected {
                failures.push(format!("{input:?}: ours {ours:?}, reference {expected:?}"));
            }
        }
        assert!(
            failures.is_empty(),
            "{} of {} differ, first: {:#?}",
            failures.len(),
            cases.len(),
            &failures[..failures.len().min(5)]
        );
    }

    fn check_qwen(text: &str, expected: &[&str]) {
        let pieces = split_qwen(text);
        assert_eq!(pieces, expected, "{text:?}");
        assert_eq!(pieces.concat(), text);
    }

    // FR-62, Spec §6: the pattern is the one the file declares, written out here as the definition.
    #[test]
    fn qwen_pattern_is_the_one_the_file_declares() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/qwen2.5-0.5b-instruct/tokenizer.json");
        let json: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap_or_else(|e| {
            panic!("{path}: {e}; run `cd oracle && uv run python download.py qwen2.5-0.5b-instruct`")
        }))
        .unwrap();
        assert_eq!(json["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"], QWEN_PATTERN);
    }

    // FR-62: contractions are matched in either case, before anything else.
    #[test]
    fn qwen_contractions_in_either_case() {
        check_qwen("it's", &["it", "'s"]);
        check_qwen("IT'S", &["IT", "'S"]);
        check_qwen("I'M you'Re we'VE they'LL he'D don'T", &["I", "'M", " you", "'Re", " we", "'VE", " they", "'LL", " he", "'D", " don", "'T"]);
        check_qwen("'ss", &["'s", "s"]);
        check_qwen("'", &["'"]);
        check_qwen("'\u{17f}s", &["'\u{17f}", "s"]); // (?i:s) folds the long s to s
        check_qwen("rock 'n' roll", &["rock", " '", "n", "'", " roll"]);
    }

    // FR-62: one optional character that is not a letter, number or line break leads a word.
    #[test]
    fn qwen_words_take_any_one_leading_character() {
        check_qwen("Hello world", &["Hello", " world"]);
        check_qwen("!hello", &["!hello"]);
        check_qwen("\thello", &["\thello"]);
        check_qwen("(a)", &["(a", ")"]);
        check_qwen("\nhello", &["\n", "hello"]);
        check_qwen("\r\nhello", &["\r\n", "hello"]);
        check_qwen("a_b", &["a", "_b"]);
        check_qwen("", &[]);
    }

    // FR-62: every number character is a piece of its own and takes no leading space.
    #[test]
    fn qwen_numbers_are_single_characters() {
        check_qwen("a123", &["a", "1", "2", "3"]);
        check_qwen(" 12", &[" ", "1", "2"]);
        check_qwen("1,234.56", &["1", ",", "2", "3", "4", ".", "5", "6"]);
        check_qwen("\u{661}\u{2167}", &["\u{661}", "\u{2167}"]);
        // The number class of the pattern is the regex engine's: U+11DE0 is not one of its numbers.
        assert!(QWEN_NUMBERS.iter().all(|&(a, b)| !(a..=b).contains(&0x11DE0)));
        check_qwen("a\u{11de0}b", &["a", "\u{11de0}b"]);
    }

    // FR-62: a run of other characters is one piece, with an optional space and trailing line breaks.
    #[test]
    fn qwen_symbol_runs_take_trailing_line_breaks() {
        check_qwen("!!", &["!!"]);
        check_qwen(" !!", &[" !!"]);
        check_qwen("a !b", &["a", " !", "b"]);
        check_qwen("!!\n\n", &["!!\n\n"]);
        check_qwen("x;\r\n y", &["x", ";\r\n", " y"]);
        check_qwen("...", &["..."]);
    }

    // FR-62: white space ending in line breaks, then the lookahead rule.
    #[test]
    fn qwen_white_space_runs() {
        check_qwen("a\n\nb", &["a", "\n\n", "b"]);
        check_qwen("a \n\n x", &["a", " \n\n", " x"]);
        check_qwen("a\n b", &["a", "\n", " b"]);
        check_qwen("a  b", &["a", " ", " b"]);
        check_qwen("a   ", &["a", "   "]);
        check_qwen("\t\t x", &["\t\t", " x"]);
        check_qwen("a\u{a0}b", &["a", "\u{a0}b"]);
        check_qwen("a \u{3000}\u{3000}", &["a", " \u{3000}\u{3000}"]);
    }

    // FR-62: Thai vowel and tone marks are not letters; a mark leads a word.
    #[test]
    fn qwen_thai() {
        check_qwen("\u{e01}\u{e47}", &["\u{e01}", "\u{e47}"]);
        check_qwen("\u{e44}\u{e14}\u{e49}", &["\u{e44}\u{e14}", "\u{e49}"]);
        check_qwen("\u{e31}\u{e01}", &["\u{e31}\u{e01}"]);
        check_qwen("\u{e51}\u{e52}", &["\u{e51}", "\u{e52}"]);
        check_qwen("a\u{1f600}b", &["a", "\u{1f600}b"]);
        check_qwen("\u{1f468}\u{200d}\u{1f469}", &["\u{1f468}\u{200d}\u{1f469}"]);
    }

    // Spec §14: any input is split without panicking and without losing text.
    #[test]
    fn qwen_every_scalar_value_is_covered() {
        for cp in (0..=0x10FFFFu32).filter_map(char::from_u32) {
            let text = format!("a{cp} {cp}\u{301}{cp}\n{cp}");
            assert_eq!(split_qwen(&text).concat(), text, "U+{:04X}", cp as u32);
        }
    }

    // FR-62: the splitter agrees with the reference, piece by piece, on the whole Qwen2.5 corpus
    // (the reference splits the normalized text).
    #[test]
    fn qwen_matches_the_reference_on_the_corpus() {
        let corpus = crate::tokenizer::tests::qwen_corpus();
        let cases = corpus["cases"].as_array().unwrap();
        assert!(cases.len() > 7000, "corpus looks truncated: {} cases", cases.len());
        let map = ByteMap::new();
        let mut failures = Vec::new();
        for case in cases {
            let input = case["normalized"].as_str().unwrap();
            let expected: Vec<&str> = case["pieces"].as_array().unwrap().iter().map(|p| p.as_str().unwrap()).collect();
            let ours: Vec<String> = split_qwen(input).iter().map(|piece| piece.bytes().map(|b| map.char_for(b)).collect()).collect();
            if ours != expected {
                failures.push(format!("{input:?}: ours {ours:?}, reference {expected:?}"));
            }
        }
        assert!(failures.is_empty(), "{} of {} differ, first: {:#?}", failures.len(), cases.len(), &failures[..failures.len().min(5)]);
    }
}
