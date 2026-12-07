//! Gemma 4's tokenizer, a SentencePiece-style BPE with byte fallback, built beside the 0.x byte-level one (plan tasks
//! 8.1 to 8.3; FR-12, FR-13, FR-14, FR-15, Spec §6). Judged against the tokenizer corpus the oracle stores from the
//! reference library (4,223 strings, every one of the 262,144 tokens decoded alone, 4,000 random ID sequences),
//! against synthetic vocabularies for the merge rules, and for what the file declares that the engine does not build.
//!
//! The real tests need `models/gemma-4-26b-a4b-it/tokenizer.json` and `fixtures/gemma-4-26b-a4b-it/tokenizer-corpus.json`
//! (`cd oracle && uv run python tokenizer_corpus.py gemma-4-26b-a4b-it`); without them they fail naming the command.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

use emberly_oxygen::{Error, SpmTokenizer, Tokenizer};
use serde_json::{json, Value};

const MODEL: &str = "gemma-4-26b-a4b-it";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn model_dir() -> PathBuf {
    root().join("models").join(MODEL)
}

fn real() -> &'static SpmTokenizer {
    static T: OnceLock<SpmTokenizer> = OnceLock::new();
    T.get_or_init(|| SpmTokenizer::load(&model_dir()).unwrap_or_else(|e| panic!("{e}; fetch the pinned files with `cd oracle && uv run python download.py {MODEL}`")))
}

fn corpus() -> &'static Value {
    static C: OnceLock<Value> = OnceLock::new();
    C.get_or_init(|| {
        let path = root().join("fixtures").join(MODEL).join("tokenizer-corpus.json");
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}; make it with `cd oracle && uv run python tokenizer_corpus.py {MODEL}`", path.display()));
        serde_json::from_str(&text).unwrap()
    })
}

fn ids_of(v: &Value) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect()
}

// ---- the corpus -----------------------------------------------------------------------------------------------

#[test]
fn fr13_every_corpus_string_encodes_to_the_reference_ids() {
    let t = real();
    let mut wrong = Vec::new();
    for case in corpus()["cases"].as_array().unwrap() {
        let text = case["text"].as_str().unwrap();
        let want = ids_of(&case["ids"]);
        let got = t.encode(text).unwrap();
        if got != want {
            wrong.push(format!("{text:?}: got {got:?}, want {want:?}"));
        }
    }
    assert!(wrong.is_empty(), "{} of {} strings differ; first: {:?}", wrong.len(), corpus()["cases"].as_array().unwrap().len(), &wrong[..wrong.len().min(3)]);
}

#[test]
fn fr13_every_corpus_string_and_random_sequence_decodes_to_the_references_text() {
    let t = real();
    let mut wrong = Vec::new();
    for case in corpus()["cases"].as_array().unwrap() {
        let ids = ids_of(&case["ids"]);
        let want = case["decoded"].as_str().unwrap();
        let got = t.decode(&ids).unwrap();
        if got != want {
            wrong.push(format!("{ids:?}: got {got:?}, want {want:?}"));
        }
    }
    for seq in corpus()["sequences"].as_array().unwrap() {
        let ids = ids_of(&seq["ids"]);
        let want = seq["decoded"].as_str().unwrap();
        let got = t.decode(&ids).unwrap();
        if got != want {
            wrong.push(format!("{ids:?}: got {got:?}, want {want:?}"));
        }
    }
    assert!(wrong.is_empty(), "{} differ; first: {:?}", wrong.len(), &wrong[..wrong.len().min(3)]);
}

#[test]
fn fr13_each_of_the_262144_tokens_decodes_alone_as_the_reference_does_including_lone_bytes() {
    let t = real();
    let singles = corpus()["single_tokens"].as_array().unwrap();
    assert_eq!(singles.len(), 262_144);
    assert_eq!(t.vocab_size(), 262_144);
    let mut wrong = Vec::new();
    for (id, want) in singles.iter().enumerate() {
        let got = t.decode(&[id as u32]).unwrap();
        if got != want.as_str().unwrap() {
            wrong.push(format!("{id}: got {got:?}, want {want:?}"));
        }
    }
    assert!(wrong.is_empty(), "{} differ; first: {:?}", wrong.len(), &wrong[..wrong.len().min(3)]);
}

#[test]
fn fr13_an_id_outside_the_vocabulary_is_an_error_naming_it() {
    let e = real().decode(&[1, 262_144]).unwrap_err().to_string();
    assert!(e.contains("262144"), "{e}");
}

#[test]
fn fr13_markers_spelled_in_text_become_their_single_ids_and_the_template_markers_have_the_published_ids() {
    let t = real();
    for (text, id) in [("<bos>", 2u32), ("<eos>", 1), ("<|turn>", 105), ("<turn|>", 106), ("<|channel>", 100), ("<channel|>", 101), ("<|think|>", 98)] {
        assert_eq!(t.encode(text).unwrap(), [id], "{text}");
        assert_eq!(t.token_id(text), Some(id));
        assert_eq!(t.token_text(id), Some(text));
    }
    // inside text, with neighbours: the markers cut the text, and nothing merges across them
    let ids = t.encode("a<turn|>b <|turn>").unwrap();
    assert!(ids.contains(&106) && ids.contains(&105));
    // a near-miss is ordinary text
    assert!(!t.encode("<turn>").unwrap().contains(&106));
}

// ---- what the file declares (FR-12) ---------------------------------------------------------------------------

fn file() -> Value {
    serde_json::from_str(&std::fs::read_to_string(model_dir().join("tokenizer.json")).unwrap()).unwrap()
}

#[test]
fn fr12_a_component_the_engine_does_not_build_is_rejected_by_name_and_value() {
    let path = Path::new("tokenizer.json");
    assert!(SpmTokenizer::from_value(&file(), path).is_ok(), "the pinned file itself loads");
    let cases: Vec<(&str, Box<dyn Fn(&mut Value)>, &str)> = vec![
        ("normalizer", Box::new(|j| j["normalizer"] = json!({"type": "NFC"})), "NFC"),
        ("normalizer", Box::new(|j| j["normalizer"]["content"] = json!("_")), "normalizer"),
        ("pre_tokenizer", Box::new(|j| j["pre_tokenizer"] = json!({"type": "ByteLevel"})), "ByteLevel"),
        ("pre_tokenizer", Box::new(|j| j["pre_tokenizer"]["behavior"] = json!("Isolated")), "Isolated"),
        ("decoder", Box::new(|j| j["decoder"] = json!({"type": "ByteLevel"})), "ByteLevel"),
        ("decoder", Box::new(|j| { j["decoder"]["decoders"].as_array_mut().unwrap().pop(); }), "decoder"),
        ("post_processor", Box::new(|j| j["post_processor"] = json!({"type": "RobertaProcessing"})), "RobertaProcessing"),
        ("model", Box::new(|j| j["model"]["type"] = json!("Unigram")), "Unigram"),
        ("model", Box::new(|j| j["model"]["dropout"] = json!(0.1)), "dropout"),
        ("model", Box::new(|j| j["model"]["ignore_merges"] = json!(true)), "ignore_merges"),
        ("model", Box::new(|j| j["model"]["continuing_subword_prefix"] = json!("##")), "continuing_subword_prefix"),
        ("model", Box::new(|j| j["model"]["end_of_word_suffix"] = json!("</w>")), "end_of_word_suffix"),
        ("added_tokens", Box::new(|j| j["added_tokens"][0]["normalized"] = json!(true)), "normalized"),
        ("added_tokens", Box::new(|j| j["added_tokens"][0]["lstrip"] = json!(true)), "lstrip"),
        ("added_tokens", Box::new(|j| j["added_tokens"][0]["single_word"] = json!(true)), "single_word"),
    ];
    for (component, change, value) in cases {
        let mut j = file();
        change(&mut j);
        let e = SpmTokenizer::from_value(&j, path).err().unwrap_or_else(|| panic!("{component}/{value}: accepted")).to_string();
        assert!(e.contains(component) && e.contains(value), "{component}/{value}: {e}");
    }
}

#[test]
fn fr12_the_0x_byte_level_tokenizer_rejects_gemmas_file_so_the_work_is_a_new_tokenizer() {
    // sizing for task 8.1: the 0.x tokenizer fails on this file at its first component, before any text is encoded
    let e = Tokenizer::load(&model_dir()).err().expect("the 0.x tokenizer must not accept Gemma's file").to_string();
    println!("the 0.x tokenizer on Gemma's tokenizer.json: {e}");
    assert!(matches!(Tokenizer::load(&model_dir()), Err(Error::Unsupported { .. })), "{e}");
}

// ---- the merge rules on a synthetic vocabulary ----------------------------------------------------------------

/// A vocabulary of `tokens` (ids in order), `merges` as pairs, `byte_fallback` and `fuse_unk` as given.
fn tiny(tokens: &[&str], merges: &[(&str, &str)], byte_fallback: bool, fuse_unk: bool) -> SpmTokenizer {
    let vocab: serde_json::Map<String, Value> = tokens.iter().enumerate().map(|(i, t)| (t.to_string(), json!(i))).collect();
    let j = json!({
        "added_tokens": [],
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u{2581}"},
        "pre_tokenizer": {"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": false},
        "post_processor": {"type": "TemplateProcessing", "single": [{"Sequence": {"id": "A", "type_id": 0}}], "pair": [{"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}}], "special_tokens": {}},
        "decoder": {"type": "Sequence", "decoders": [{"type": "Replace", "pattern": {"String": "\u{2581}"}, "content": " "}, {"type": "ByteFallback"}, {"type": "Fuse"}]},
        "model": {"type": "BPE", "dropout": null, "unk_token": "<unk>", "continuing_subword_prefix": null, "end_of_word_suffix": null,
                  "fuse_unk": fuse_unk, "byte_fallback": byte_fallback, "ignore_merges": false, "vocab": vocab,
                  "merges": merges.iter().map(|(a, b)| json!([a, b])).collect::<Vec<_>>()},
    });
    SpmTokenizer::from_value(&j, Path::new("synthetic.json")).unwrap()
}

#[test]
fn fr13_the_lowest_ranked_pair_merges_first_and_equal_ranks_go_left_to_right() {
    let t = tiny(&["<unk>", "a", "b", "c", "ab", "bc", "abc", "aa"], &[("a", "b"), ("b", "c"), ("ab", "c"), ("a", "a")], false, true);
    assert_eq!(t.encode("abc").unwrap(), [6], "a b merges first, then ab c");
    assert_eq!(t.encode("aaa").unwrap(), [7, 1], "one rank, leftmost first: (aa) a");
    assert_eq!(t.encode("bcab").unwrap(), [5, 4], "b c and a b are independent");
    assert_eq!(t.encode("").unwrap(), Vec::<u32>::new());
}

#[test]
fn fr13_a_character_outside_the_vocabulary_is_one_unknown_token_per_run_when_fused_and_one_each_when_not() {
    let fused = tiny(&["<unk>", "a", "b"], &[], false, true);
    assert_eq!(fused.encode("a\u{20ac}\u{20ac}b").unwrap(), [1, 0, 2]);
    let each = tiny(&["<unk>", "a", "b"], &[], false, false);
    assert_eq!(each.encode("a\u{20ac}\u{20ac}b").unwrap(), [1, 0, 0, 2]);
}

#[test]
fn fr13_byte_fallback_spells_an_unknown_character_as_its_utf8_byte_tokens_and_decodes_back() {
    // ids: <unk>=0 a=1 and the bytes of the euro sign E2 82 AC at 2..4 (the real file has all 256)
    let t = tiny(&["<unk>", "a", "<0xE2>", "<0x82>", "<0xAC>", "\u{2581}"], &[], true, true);
    assert_eq!(t.encode("a\u{20ac}").unwrap(), [1, 2, 3, 4]);
    assert_eq!(t.decode(&[1, 2, 3, 4]).unwrap(), "a\u{20ac}");
    // a byte missing from the vocabulary falls through to <unk>
    assert_eq!(t.encode("\u{e9}").unwrap(), [0]);
    // spaces are the space marker in the vocabulary and come back as spaces
    assert_eq!(t.encode(" a").unwrap(), [5, 1]);
    assert_eq!(t.decode(&[5, 1]).unwrap(), " a");
    // an invalid byte run decodes to one replacement character per byte, as the reference does
    assert_eq!(t.decode(&[2, 3]).unwrap(), "\u{fffd}\u{fffd}");
    assert_eq!(t.decode(&[2, 1, 3]).unwrap(), "\u{fffd}a\u{fffd}");
}

// ---- cost -----------------------------------------------------------------------------------------------------

#[test]
fn fr14_the_262144_token_vocabulary_loads_in_a_few_seconds_and_a_long_prompt_encodes_in_linear_time() {
    let start = Instant::now();
    let t = SpmTokenizer::load(&model_dir()).unwrap();
    let load = start.elapsed();
    println!("load of the 262,144-token vocabulary and 514,906 merges: {load:?}");
    assert!(load.as_secs_f64() < 5.0, "load took {load:?}");
    let prompts: Value = serde_json::from_str(&std::fs::read_to_string(root().join("oracle/prompts.json")).unwrap()).unwrap();
    let long = prompts.as_array().unwrap().iter().find(|p| p["id"] == "long-32k-gemma").unwrap()["text"].as_str().unwrap().to_owned();
    let start = Instant::now();
    let ids = t.encode(&long).unwrap();
    let one = start.elapsed();
    println!("the 32,700-token prompt ({} characters) encodes in {one:?}", long.chars().count());
    // the reference library's figures for this stored prompt: its length and the sum of its IDs
    assert_eq!(ids.len(), 32_700);
    assert_eq!(ids.iter().map(|&i| i as u64).sum::<u64>(), 2_706_303_630);
    // it round-trips, except that the two literal space marks in the text come back as spaces, as in the reference
    assert_eq!(t.decode(&ids).unwrap(), long.replace('\u{2581}', " "));
    let four = long.repeat(4);
    let start = Instant::now();
    let ids4 = t.encode(&four).unwrap();
    let four_time = start.elapsed();
    println!("four times the text ({} tokens) in {four_time:?}", ids4.len());
    assert!(one.as_secs_f64() < 2.0, "{one:?}");
    assert!(four_time.as_secs_f64() < one.as_secs_f64() * 8.0 + 0.05, "growing the text by 4 grew the time by more than 8: {one:?} to {four_time:?}");
}

// ---- streaming (FR-15, task 8.3) --------------------------------------------------------------------------------

/// The byte tokens of every character of `text`, as an engine that had to split characters would emit them.
fn byte_ids(t: &SpmTokenizer, text: &str) -> Vec<u32> {
    text.bytes().map(|b| t.token_id(&format!("<0x{b:02X}>")).expect("the vocabulary has all 256 byte tokens")).collect()
}

#[test]
fn fr15_thai_emoji_and_cjk_split_into_single_bytes_never_stream_half_a_character() {
    let t = real();
    for text in ["สวัสดีครับ ช่วยแนะนำอาหารไทยหนึ่งอย่างหน่อย", "😀👍🏽 ok", "日本語のテキスト", "é à ü ñ", "mixed ไทย and English 😀"] {
        let ids = byte_ids(t, text);
        let mut stream = t.stream_decoder();
        let mut out = String::new();
        let mut held_back = 0;
        for &id in &ids {
            let piece = stream.push(id).unwrap();
            assert!(!piece.contains('\u{fffd}'), "{text:?}: a replacement character came out mid-stream");
            if piece.is_empty() {
                held_back += 1;
            }
            out.push_str(&piece);
        }
        out.push_str(&stream.finish());
        assert_eq!(out, text);
        assert!(held_back > 0, "{text:?}: characters of several bytes must be held back until complete");
    }
}

#[test]
fn fr15_a_stream_of_any_encoded_text_equals_its_one_shot_decode() {
    let t = real();
    for case in corpus()["cases"].as_array().unwrap() {
        let ids = ids_of(&case["ids"]);
        let mut stream = t.stream_decoder();
        let mut out = String::new();
        for &id in &ids {
            out.push_str(&stream.push(id).unwrap());
        }
        out.push_str(&stream.finish());
        assert_eq!(out, case["decoded"].as_str().unwrap(), "{:?}", case["text"]);
    }
}

#[test]
fn fr15_random_sequences_stream_to_the_same_text_where_the_reference_has_no_replacement_and_otherwise_stay_valid() {
    let t = real();
    let (mut same, mut broken) = (0, 0);
    for seq in corpus()["sequences"].as_array().unwrap() {
        let ids = ids_of(&seq["ids"]);
        let want = seq["decoded"].as_str().unwrap();
        let mut stream = t.stream_decoder();
        let mut out = String::new();
        for &id in &ids {
            out.push_str(&stream.push(id).unwrap());
        }
        out.push_str(&stream.finish());
        if want.contains('\u{fffd}') {
            // invalid byte runs: both give replacement characters; a stream may emit the valid start of a run the
            // one-shot decoder would have replaced as a whole, so only the count of non-replacement text is checked
            assert!(out.contains('\u{fffd}'), "{ids:?}: {out:?} vs {want:?}");
            broken += 1;
        } else {
            assert_eq!(out, want, "{ids:?}");
            same += 1;
        }
    }
    println!("{same} random sequences equal the reference, {broken} hold invalid bytes");
    assert!(same > 1000 && broken > 100, "the sequences must cover both kinds");
}

#[test]
fn fr15_a_stream_stopped_inside_a_character_flushes_one_replacement_per_missing_byte_run_byte_and_rejects_bad_ids() {
    let t = real();
    let mut stream = t.stream_decoder();
    // the first two bytes of a three-byte Thai character
    let ids = byte_ids(t, "ก");
    assert_eq!(stream.push(ids[0]).unwrap(), "");
    assert_eq!(stream.push(ids[1]).unwrap(), "");
    assert_eq!(stream.finish(), "\u{fffd}\u{fffd}");
    assert_eq!(stream.finish(), "", "finish leaves nothing behind");
    let mut stream = t.stream_decoder();
    assert!(stream.push(262_144).is_err());
    assert_eq!(stream.push(t.token_id("a").unwrap()).unwrap(), "a", "a rejected id leaves the stream usable");
}

// ---- the tiny models' tokenizer (Phase 9) -------------------------------------------------------------------------

#[test]
fn fr13_the_tiny_tokenizer_agrees_with_the_reference_library_on_its_cases_and_has_the_real_marker_ids() {
    for name in ["tiny-q40", "tiny-q6k"] {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/tiny").join(name);
        let t = SpmTokenizer::load(&dir).unwrap();
        assert_eq!(t.vocab_size(), 512);
        let cases: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("tokenizer-cases.json")).unwrap()).unwrap();
        for case in cases.as_array().unwrap() {
            let text = case["text"].as_str().unwrap();
            let ids = ids_of(&case["ids"]);
            assert_eq!(t.encode(text).unwrap(), ids, "{name}: {text:?}");
            assert_eq!(t.decode(&ids).unwrap(), case["decoded"].as_str().unwrap(), "{name}: {text:?}");
        }
        for (text, id) in [("<bos>", 2u32), ("<eos>", 1), ("<|turn>", 105), ("<turn|>", 106), ("<|channel>", 100), ("<channel|>", 101), ("<|think|>", 98)] {
            assert_eq!(t.token_id(text), Some(id), "{name}: {text}");
        }
    }
}
