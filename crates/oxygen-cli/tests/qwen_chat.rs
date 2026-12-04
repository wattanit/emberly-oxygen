//! The chat command on Qwen2.5 (FR-37, FR-63, FR-64, Spec §9): its own defaults apply without a
//! flag, a user's option replaces one control, `--temperature 0` is greedy without a warning, and
//! the model's own default system message is the one the prompt starts with.

mod common;

use common::{qwen_chat, Run};

const FRANCE: &str = "What is the capital of France?\n";

fn out(r: &Run) -> String {
    String::from_utf8(r.stdout.clone()).unwrap()
}

/// The `kept` counts of a `-vv` log: tokens left after the controls at each step.
fn kept(r: &Run) -> Vec<usize> {
    r.stderr
        .lines()
        .filter_map(|l| l.find(" kept=").map(|at| l[at + 6..].split_whitespace().next().unwrap().parse().unwrap()))
        .collect()
}

// FR-64: with no flag a Qwen chat samples with 0.7, 0.8, 20 and 1.1: spelling them out gives the same
// replies for the same seed, and another temperature does not.
#[test]
fn fr64_the_defaults_are_qwens_published_constants() {
    let input = "Tell me about the sea.\n";
    let base = ["--max-new-tokens", "24", "--seed", "11"];
    let default = qwen_chat(&base, input);
    assert_eq!(default.code, 0, "{}", default.stderr);
    let mut explicit = base.to_vec();
    explicit.extend(["--temperature", "0.7", "--top-p", "0.8", "--top-k", "20", "--repetition-penalty", "1.1"]);
    assert_eq!(out(&qwen_chat(&explicit, input)), out(&default));
    let mut hotter = base.to_vec();
    hotter.extend(["--temperature", "1.0"]);
    assert_ne!(out(&qwen_chat(&hotter, input)), out(&default));
    // SmolLM2's values are not what a Qwen chat uses.
    let mut smollm2s = base.to_vec();
    smollm2s.extend(["--temperature", "0.2", "--top-p", "0.9", "--top-k", "0", "--repetition-penalty", "1"]);
    assert_ne!(out(&qwen_chat(&smollm2s, input)), out(&default));
}

// FR-64: the default top-k really filters: no more than 20 tokens are left at any step, and with
// `--top-k 0 --top-p 1` the whole 151,936-token vocabulary stays.
#[test]
fn fr64_the_default_top_k_filters_the_vocabulary() {
    let input = "Tell me about the sea.\n";
    let default = qwen_chat(&["-vv", "--max-new-tokens", "6", "--seed", "3"], input);
    assert!(kept(&default).len() >= 6 && kept(&default).iter().all(|&k| k <= 20), "{:?}", kept(&default));
    // Top-k alone bounds it: with top-p off the default 20 still leaves at most 20.
    let only_k = qwen_chat(&["-vv", "--max-new-tokens", "6", "--seed", "3", "--top-p", "1"], input);
    assert!(kept(&only_k).len() >= 6 && kept(&only_k).iter().all(|&k| k <= 20), "{:?}", kept(&only_k));
    let open = qwen_chat(&["-vv", "--max-new-tokens", "6", "--seed", "3", "--top-k", "0", "--top-p", "1"], input);
    assert!(kept(&open).iter().any(|&k| k == 151_665 || k == 151_936), "{:?}", kept(&open));
}

// FR-37, Spec §9: `--temperature 0` alone is greedy with no warning about controls never set, and it answers.
#[test]
fn fr37_temperature_zero_alone_is_greedy_without_a_warning() {
    let r = qwen_chat(&["--temperature", "0", "--max-new-tokens", "48"], FRANCE);
    assert_eq!(r.code, 0, "{}", r.stderr);
    assert!(out(&r).contains("Paris"), "{:?}", out(&r));
    assert!(!r.stderr.to_lowercase().contains("ignored") && !r.stderr.contains("WARN"), "{:?}", r.stderr);
    assert!(!r.stderr.contains("seed:"), "greedy reports no seed: {:?}", r.stderr);
}

// FR-26: a control the user did set is still reported ignored under temperature 0.
#[test]
fn fr37_a_control_the_user_set_is_reported_ignored() {
    let r = qwen_chat(&["--temperature", "0", "--repetition-penalty", "1.3", "--max-new-tokens", "4"], FRANCE);
    assert_eq!(r.code, 0, "{}", r.stderr);
    assert!(r.stderr.contains("ignored"), "{:?}", r.stderr);
}

// FR-28: a sampled Qwen chat (the default) reports its seed once.
#[test]
fn fr28_the_default_qwen_chat_samples_and_reports_a_seed() {
    let r = qwen_chat(&["--max-new-tokens", "4"], FRANCE);
    assert_eq!(r.code, 0, "{}", r.stderr);
    assert_eq!(r.stderr.matches("seed: ").count(), 1, "{:?}", r.stderr);
}

// FR-63: Qwen's default system message is the one the prompt starts with (greedy, so the same every
// run: the model names itself from it), given explicitly it is the same prompt, and `--system` replaces it.
#[test]
fn fr63_system_replaces_qwens_default_message() {
    let ask = |extra: &[&str]| {
        let mut args = vec!["--temperature", "0", "--max-new-tokens", "12"];
        args.extend(extra);
        let r = qwen_chat(&args, "Who are you? Answer with your name only.\n");
        assert_eq!(r.code, 0, "{}", r.stderr);
        out(&r)
    };
    let default = ask(&[]);
    assert!(default.contains("Qwen"), "the default system text names Qwen: {default:?}");
    assert_eq!(default, ask(&["--system", "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."]));
    let other = ask(&["--system", "You are a helpful AI assistant named SmolLM, trained by Hugging Face"]);
    assert!(!other.contains("Qwen"), "{other:?}");
}
