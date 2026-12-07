# Phase 8 — Tokenizer and Gemma 4 chat template: To-do

Working checklist for Phase 8 of the [implementation plan](../emberly-oxygen-implementation-plan-1.0.0-alpha.1.md) (M1, step 8). Tick items as they land; one phase is one commit, tests first.

Proves: Text encodes and decodes exactly as the reference tokenizer does for the corpus, streaming never breaks a character, and conversations render, character for character and token for token, as the reference's template renders them.

Satisfies: FR-13, FR-14, FR-15, FR-33, FR-34, FR-35, S-11, Spec §6.

Out of scope: cache reuse across turns, thinking behaviour, the HTTP API, presets and the governor, kernel tuning, any benchmark before Phase 13, a sustained workload, other models.

## 8.1

- [x] The oracle's tokenizer corpus from the library's tokenizer: English, Thai, code, prompts that split multi-byte characters, marker-like text, and the byte-fallback cases. Cites: FR-13, Spec §6. Full text: the plan's task 8.1.

## 8.2

- [x] A new SentencePiece-style BPE with byte fallback beside the 0.x byte-level one (`▁` normalizer, whole-text merging with a priority queue, merges as pairs, `<0xNN>` fallback, special tokens, decoder), tests first against the corpus; measure the vocabulary's load time. Cites: FR-13, FR-14, FR-12, Spec §6. Full text: the plan's task 8.2.

## 8.3

- [x] The streaming decoder on the real vocabulary: Thai and other multi-byte text split across tokens never yields an incomplete UTF-8 sequence. Cites: FR-15, Spec §6. Full text: the plan's task 8.3.

## 8.4

- [x] `chat/`: Gemma 4's template implemented in Rust (not interpreted from Jinja): roles, the generation prompt, markers encoded as the vocabulary's single tokens, user text that spells a marker encoded as the marker (the 2026-11-08 decision), the thinking flag's rendering. Cites: FR-33, S-11, Spec §6. Full text: the plan's task 8.4.

## 8.5

- [x] Reply end: the end-of-turn ID and any other stop IDs read from the pinned files, not hard-coded; the history records the turn closed as the template renders it whether or not the model produced the token (FR-34); a reply enters the history as the text the user saw (FR-35). Cites: FR-34, FR-35, Spec §6. Full text: the plan's task 8.5.

## 8.6

- [x] Gate: fast tier. Cites: Spec §17. Full text: the plan's task 8.6.

Exit check: Every corpus entry and every stored conversation equals the reference; streaming never breaks a character; fast tier passes.

Notes: tool turns, images, audio and video of the template are outside alpha.1 (a `tool` role is refused by name). Slow or real-model runs in this phase: none. Nothing is pushed, tagged or merged.
