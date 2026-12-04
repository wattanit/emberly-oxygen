//! The speculation group's pure helpers (FR-83, Spec §12), unit-tested from `tests/bench_support.rs`.
//!
//! The owner's reduced set of 2026-12-04 replaces the specification's 48-cell group: six prompts of
//! `oracle/prompts.json`, one draft length, the default thread count, and the weight format of the run.
//! One cell is one prompt, run in a child process that loads both models once and generates four times
//! (the target alone and with the drafter, greedy and sampled), so the speeds that are compared share a
//! process, a machine state and a load; a fifth generation repeats the sampled speculation to show that
//! its seed replays.

use serde_json::{json, Value};

/// The prompts of `oracle/prompts.json`: one of each category (english, code, thai, utf8-split, long)
/// and a second code prompt.
pub const PROMPTS: [&str; 6] = ["english-medium", "code-rust", "thai-short", "utf8-split-emoji", "long-prose", "code-python"];

/// The one draft length measured (the default, FR-77).
pub const DRAFT_LENGTH: usize = 4;

/// Tokens generated per generation.
pub const NEW_TOKENS: usize = 64;

/// The fewest tokens the target alone must generate for a cell to give a speed (a model may end its
/// answer early on a raw prompt).
pub const MIN_TOKENS: usize = 16;

/// The sampled mode: the instruct model's chat defaults (FR-37) and a fixed seed.
pub const SAMPLED_TEMPERATURE: f32 = 0.2;
pub const SAMPLED_TOP_P: f32 = 0.9;
pub const SEED: u64 = 20241204;

/// One of the four generations of a cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mode {
    speculative: bool,
    sampled: bool,
}

/// In the order they run: the target alone first, so the speculative runs never warm it for the plain one.
pub const MODES: [Mode; 4] = [
    Mode { speculative: false, sampled: false },
    Mode { speculative: false, sampled: true },
    Mode { speculative: true, sampled: false },
    Mode { speculative: true, sampled: true },
];

impl Mode {
    pub fn speculative(self) -> bool {
        self.speculative
    }

    pub fn sampled(self) -> bool {
        self.sampled
    }

    /// `k`, 0 for the target alone.
    pub fn draft_length(self) -> usize {
        if self.speculative { DRAFT_LENGTH } else { 0 }
    }

    pub fn name(self) -> &'static str {
        match (self.speculative, self.sampled) {
            (false, false) => "plain_greedy",
            (false, true) => "plain_sampled",
            (true, false) => "speculative_greedy",
            (true, true) => "speculative_sampled",
        }
    }
}

/// The fields of a row of a mode (the conditions are added by `record::row`): its group, the pair, the
/// prompt, `k` (0 for the target alone) and the sampling.
pub fn fields(target: &str, drafter: &str, prompt: &str, prompt_tokens: usize, new_tokens: usize, mode: Mode) -> Value {
    json!({
        "group": "speculation",
        "target": target,
        "drafter": drafter,
        "prompt": prompt,
        "prompt_tokens": prompt_tokens,
        "new_tokens": new_tokens,
        "k": mode.draft_length(),
        "sampling": if mode.sampled { "sampled" } else { "greedy" },
    })
}

/// The metrics a child reports for a mode, in the order they are summarized.
pub fn metrics(mode: Mode) -> Vec<&'static str> {
    let mut names = vec!["time_to_first_token_ms", "generation_tokens_per_s", "ms_per_generated_token", "generated_tokens"];
    if mode.speculative {
        names.extend(["acceptance_rate", "tokens_per_pass", "rounds", "proposed", "accepted"]);
    }
    names
}

/// Whether a check held in every child: all true, and at least one child.
pub fn all_true(values: &[Value]) -> bool {
    !values.is_empty() && values.iter().all(|v| v == &Value::Bool(true))
}

/// The dry run's lines: a header naming the run and its cost in child processes, then one line per cell.
pub fn dry_run_lines(target: &str, drafter: &str, weights: &str, warmup: usize, recorded: usize) -> Vec<String> {
    let children = warmup + recorded;
    let mut lines = vec![format!(
        "speculation: {target} drafted by {drafter}, {weights}, k {DRAFT_LENGTH}: {} cells, {} child runs",
        PROMPTS.len(),
        PROMPTS.len() * children
    )];
    lines.extend(PROMPTS.iter().map(|id| format!("  cell {id}: {children} child runs ({warmup} warm-up, {recorded} recorded)")));
    lines
}
