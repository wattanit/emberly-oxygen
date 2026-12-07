# Phase 15 — Thinking mode: To-do

Working checklist for Phase 15 of the [alpha.2 implementation plan](../emberly-oxygen-implementation-plan-1.0.0-alpha.2.md) (M2). Tick items as they land; one phase is one commit, tests first.

Proves: With `--thinking` the model reasons first, the reasoning goes to its own stream, the reply is the text after it, and the history carries the reasoning only as the template does.

Satisfies: FR-96, FR-38, FR-33, FR-20, S-11, S-22, Spec §6, §8.1.

Out of scope: the API's `reasoning_content` field (Phase 17), presets.

Effort: 5 to 8 agent-hours. Gate: the fast tier only.

## 15.1

- [x] Tests first: a streaming splitter that takes decoded text (and the special tokens for the thinking channel that the template names) and gives two streams, reasoning and reply, never splitting a marker or a character across a chunk, with no marker text in either stream. Cases: no thinking, thinking then reply, a reply cut at the token limit inside the thinking, a marker split across tokens, an empty thought. Cites: FR-96, FR-15, Spec §6. Full text: the plan's task 15.1.

## 15.2

- [x] `Session` with `thinking` on routes the stream through the splitter, hands the reasoning to its own callback, and records the reply with its reasoning in the history as the template expects (`Message.reasoning`; earlier turns' reasoning dropped by the template's rule). A turn cut inside its thinking is recorded closed as FR-34 says. Tests on the tiny model with a scripted token sequence. Cites: FR-96, FR-34, FR-35. Full text: the plan's task 15.2.

## 15.3

- [x] `--thinking` on `chat` and `generate`: reasoning to standard error, the reply to standard output, nothing else on standard output (FR-20); the seed is still reported once. The S-11 conversations with thinking on already pass (alpha.1); a test names them. Cites: FR-38, FR-20, S-11. Full text: the plan's task 15.3.

## 15.4

- [x] S-22 with thinking: a multi-turn chat with thinking on, where the next turn's rendering drops the earlier reasoning, gives the same tokens with reuse as from an empty cache. This is the case where `L - p` is large (the reasoning is dropped) and the cache rolls back past the margin, so it uses the cold fallback of Phase 14. Gate: fast tier. Cites: S-22, FR-93. Full text: the plan's task 15.4.

Exit check: The splitter and session tests pass; a thinking chat from a pipe puts reasoning on standard error only; the thinking S-22 case passes; fast tier passes.
