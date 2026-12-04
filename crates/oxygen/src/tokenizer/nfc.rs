//! Unicode NFC (Spec §6, §19), built here from the generated tables of `nfc_tables`
//! (measured from the reference's normalizer, not copied from a database): full
//! canonical decomposition, canonical reordering of each run of non-starters by
//! combining class, then canonical composition. Hangul syllables are arithmetic.
//! ASCII text is already in NFC and is returned as it is.

use std::borrow::Cow;

use super::nfc_tables::{CCC, COMPOSITIONS, DECOMPOSITION_DATA, DECOMPOSITION_INDEX};

const S_BASE: u32 = 0xAC00;
const L_BASE: u32 = 0x1100;
const V_BASE: u32 = 0x1161;
const T_BASE: u32 = 0x11A7;
const L_COUNT: u32 = 19;
const V_COUNT: u32 = 21;
const T_COUNT: u32 = 28;
const N_COUNT: u32 = V_COUNT * T_COUNT;
const S_COUNT: u32 = L_COUNT * N_COUNT;

/// The text in NFC. Text that is already NFC (ASCII always is) comes back borrowed.
pub(super) fn normalize(text: &str) -> Cow<'_, str> {
    if text.is_ascii() {
        return Cow::Borrowed(text);
    }
    let mut chars: Vec<u32> = Vec::with_capacity(text.len());
    for c in text.chars() {
        decompose(c as u32, &mut chars);
    }
    reorder(&mut chars);
    let composed: String = compose(&chars).into_iter().filter_map(char::from_u32).collect();
    if composed == text {
        Cow::Borrowed(text)
    } else {
        Cow::Owned(composed)
    }
}

/// The full canonical decomposition of one character, appended.
fn decompose(c: u32, out: &mut Vec<u32>) {
    // The first character with a decomposition is U+00C0.
    if c < 0xC0 {
        out.push(c);
    } else if (S_BASE..S_BASE + S_COUNT).contains(&c) {
        let i = c - S_BASE;
        out.push(L_BASE + i / N_COUNT);
        out.push(V_BASE + (i % N_COUNT) / T_COUNT);
        if i % T_COUNT != 0 {
            out.push(T_BASE + i % T_COUNT);
        }
    } else if let Ok(at) = DECOMPOSITION_INDEX.binary_search_by_key(&c, |&(cp, _, _)| cp) {
        let (_, start, len) = DECOMPOSITION_INDEX[at];
        out.extend_from_slice(&DECOMPOSITION_DATA[start as usize..start as usize + len as usize]);
    } else {
        out.push(c);
    }
}

/// The canonical combining class: 0 for a starter.
fn class(c: u32) -> u8 {
    if c < 0x300 {
        return 0;
    }
    match CCC.binary_search_by(|&(lo, hi, _)| {
        if c < lo {
            std::cmp::Ordering::Greater
        } else if c > hi {
            std::cmp::Ordering::Less
        } else {
            std::cmp::Ordering::Equal
        }
    }) {
        Ok(at) => CCC[at].2,
        Err(_) => 0,
    }
}

/// Canonical ordering: a stable sort of every run of non-starters by class.
fn reorder(chars: &mut [u32]) {
    let mut i = 0;
    while i < chars.len() {
        if class(chars[i]) == 0 {
            i += 1;
            continue;
        }
        let mut j = i;
        while j < chars.len() && class(chars[j]) != 0 {
            j += 1;
        }
        chars[i..j].sort_by_key(|&c| class(c));
        i = j;
    }
}

/// Canonical composition: a character composes with the last starter unless something between
/// them has class 0 or a class not below its own (the run is sorted, so the last one decides).
fn compose(chars: &[u32]) -> Vec<u32> {
    let mut out: Vec<u32> = Vec::with_capacity(chars.len());
    let mut starter: Option<usize> = None;
    let mut last_class = 0u8;
    for &c in chars {
        let k = class(c);
        if let Some(s) = starter {
            let adjacent = s == out.len() - 1;
            if adjacent || last_class < k {
                if let Some(composite) = compose_pair(out[s], c) {
                    out[s] = composite;
                    continue;
                }
            }
        }
        if k == 0 {
            starter = Some(out.len());
        }
        last_class = k;
        out.push(c);
    }
    out
}

fn compose_pair(first: u32, second: u32) -> Option<u32> {
    if (L_BASE..L_BASE + L_COUNT).contains(&first) && (V_BASE..V_BASE + V_COUNT).contains(&second) {
        return Some(S_BASE + ((first - L_BASE) * V_COUNT + (second - V_BASE)) * T_COUNT);
    }
    if (S_BASE..S_BASE + S_COUNT).contains(&first) && (first - S_BASE) % T_COUNT == 0 && second > T_BASE && second < T_BASE + T_COUNT {
        return Some(first + (second - T_BASE));
    }
    let at = COMPOSITIONS.binary_search_by_key(&(first, second), |&(a, b, _)| (a, b)).ok()?;
    Some(COMPOSITIONS[at].2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    // FR-62: the reference's examples of each rule, written by hand.
    fn check(input: &str, expected: &str) {
        assert_eq!(normalize(input), expected, "{:?}", input.chars().map(|c| c as u32).collect::<Vec<_>>());
    }

    // FR-62, HC-1: ASCII is returned without a copy.
    #[test]
    fn ascii_is_borrowed_unchanged() {
        for text in ["", "Hello, world!", "tab\tand\nnewline", "\u{7f}"] {
            assert!(matches!(normalize(text), Cow::Borrowed(s) if s == text), "{text:?}");
        }
        assert!(matches!(normalize("caf\u{e9}"), Cow::Borrowed(_)), "text that is already NFC is not copied either");
        assert!(matches!(normalize("cafe\u{301}"), Cow::Owned(_)));
    }

    // FR-62: a base and a mark compose, decomposed text composes, composed text stays.
    #[test]
    fn composition_and_decomposition() {
        check("e\u{301}", "\u{e9}");
        check("\u{e9}", "\u{e9}");
        check("E\u{301}", "\u{c9}");
        check("A\u{30a}", "\u{c5}");
        check("\u{212b}", "\u{c5}"); // the angstrom sign is a singleton
        check("\u{2126}", "\u{3a9}"); // ohm
        check("\u{340}", "\u{300}");
        check("\u{344}", "\u{308}\u{301}");
        check("\u{1e9b}\u{323}", "\u{1e9b}\u{323}");
        check("\u{1e69}", "\u{1e69}");
        check("s\u{323}\u{307}", "\u{1e69}");
        check("s\u{307}\u{323}", "\u{1e69}");
    }

    // FR-62: marks are put in order of their class, and a blocked mark does not compose.
    #[test]
    fn reordering_and_blocking() {
        check("a\u{323}\u{307}", "\u{1ea1}\u{307}");
        check("a\u{307}\u{323}", "\u{1ea1}\u{307}");
        check("a\u{301}\u{301}", "\u{e1}\u{301}");
        check("a\u{316}\u{301}", "\u{e1}\u{316}");
        check("\u{301}a", "\u{301}a");
        check("a\u{e48}\u{301}", "\u{e1}\u{e48}"); // Thai mai ek has class 107, below 230, so it does not block the acute
        check("\u{e01}\u{e48}\u{e38}", "\u{e01}\u{e38}\u{e48}"); // a Thai tone mark (107) moves behind a vowel sign (103)
        check("\u{e01}\u{e49}\u{e48}", "\u{e01}\u{e49}\u{e48}"); // two marks of the same class keep their order
        check("\u{e19}\u{e4d}\u{e32}", "\u{e19}\u{e4d}\u{e32}");
    }

    // FR-62: exclusions and non-starter decompositions do not compose back.
    #[test]
    fn exclusions_stay_decomposed() {
        check("\u{958}", "\u{915}\u{93c}");
        check("\u{915}\u{93c}", "\u{915}\u{93c}");
        check("\u{f900}", "\u{8c48}");
        check("\u{1d15e}", "\u{1d157}\u{1d165}");
    }

    // FR-62: Hangul is arithmetic: jamo compose, syllables with a final decompose and compose again.
    #[test]
    fn hangul() {
        check("\u{1112}\u{1161}\u{11ab}", "\u{d55c}");
        check("\u{d55c}", "\u{d55c}");
        check("\u{1100}\u{1161}", "\u{ac00}");
        check("\u{ac00}\u{11a8}", "\u{ac01}");
        check("\u{ac01}\u{11a8}", "\u{ac01}\u{11a8}");
        check("\u{1100}\u{1100}\u{1161}", "\u{1100}\u{ac00}");
    }

    // FR-62: NFC equals the reference's on the whole corpus (composed, decomposed, reordered,
    // Hangul, Thai, singletons and ASCII), and on every case's own text.
    #[test]
    fn matches_the_reference_on_the_corpus() {
        let corpus = crate::tokenizer::tests::qwen_corpus();
        let cases = corpus["cases"].as_array().unwrap();
        assert!(cases.len() > 7000, "corpus looks truncated: {} cases", cases.len());
        let mut failures = Vec::new();
        let mut changed = 0;
        for case in cases {
            let input = case["text"].as_str().unwrap();
            let expected = case["normalized"].as_str().unwrap();
            let ours = normalize(input);
            changed += usize::from(expected != input);
            if ours != expected {
                failures.push(format!("{input:?}: ours {ours:?}, reference {expected:?}"));
            }
        }
        assert!(changed > 1000, "the corpus must exercise NFC: only {changed} cases change");
        assert!(failures.is_empty(), "{} of {} differ, first: {:#?}", failures.len(), cases.len(), &failures[..failures.len().min(5)]);
        let _: &Value = &corpus;
    }

    // Spec §14: any scalar value, alone or after a base, is normalized without panicking, and a second pass changes nothing.
    #[test]
    fn every_scalar_value_is_covered_and_normalization_is_idempotent() {
        for cp in (0..=0x10FFFFu32).filter_map(char::from_u32) {
            let text = format!("a{cp}\u{301}{cp}");
            let once = normalize(&text).into_owned();
            assert_eq!(normalize(&once), once.as_str(), "U+{:04X}", cp as u32);
        }
    }
}
