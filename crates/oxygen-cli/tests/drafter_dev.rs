//! The development commands of the Phase 29 gate (plan tasks 29.3, 29.4) on the tiny model: `dump-drafter-inputs`
//! writes a header and a binary of the size its header says, and `verify-cost` times a step against chunks.

mod common;

use common::{root, run};

fn tiny() -> String {
    root().join("crates/oxygen/tests/data/tiny/tiny-q40").to_str().unwrap().to_owned()
}

#[test]
fn a_dump_of_a_chat_has_the_tokens_the_hidden_vectors_and_the_keys_and_values_its_header_describes() {
    let dir = std::env::temp_dir().join(format!("oxygen-drafter-dump-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let prompts = dir.join("prompts.json");
    std::fs::write(&prompts, r#"[{"id": "a", "language": "English", "text": "hello there"}, {"id": "b", "language": "Thai", "text": "สวัสดี"}]"#).unwrap();
    let out = dir.join("out");
    let r = run(&["dump-drafter-inputs", "--model-dir", &tiny(), "--prompts", prompts.to_str().unwrap(), "--out", out.to_str().unwrap(), "--max-new-tokens", "5"], None);
    assert_eq!(r.code, 0, "{}", r.stderr);
    for id in ["a", "b"] {
        let header: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(out.join(format!("{id}.json"))).unwrap()).unwrap();
        let (prompt_len, tokens) = (header["prompt_len"].as_u64().unwrap() as usize, header["tokens"].as_array().unwrap().len());
        let generated = tokens - prompt_len;
        assert!(generated >= 1 && generated <= 5, "{generated}");
        let (hidden, fed, hp) = (header["hidden"].as_u64().unwrap() as usize, header["fed"].as_u64().unwrap() as usize, header["hidden_positions"].as_u64().unwrap() as usize);
        // every position from the last prompt token on went through a step; the last token chosen was not fed
        assert_eq!(fed, prompt_len - 1 + generated);
        assert_eq!(hp, generated);
        let row = |k: &str| header[k]["kv_heads"].as_u64().unwrap() as usize * header[k]["head_dim"].as_u64().unwrap() as usize;
        let want = 2 * (2 * hp * hidden + 2 * fed * row("sliding") + 2 * fed * row("global"));
        assert_eq!(std::fs::metadata(out.join(format!("{id}.bin"))).unwrap().len() as usize, want);
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
