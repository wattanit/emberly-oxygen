# Phase 14 — Cache reuse across turns: To-do

Working checklist for Phase 14 of the [alpha.2 implementation plan](../emberly-oxygen-implementation-plan-1.0.0-alpha.2.md) (M2). Tick items as they land; one phase is one commit, tests first.

Proves: A turn computes only what is new, and its output equals the output from an empty cache (greedy, seeded, and logits within a stated bound), including after a rollback longer than the ring margin (which is a prompt pass from 0: plan §5, Phase 14).

Satisfies: FR-93, FR-104 (engine side), FR-35, FR-36, S-22, S-6, Spec §3.2, §3.3, §7.

Out of scope: the HTTP server, thinking behaviour, the benchmark.

Effort: 8 to 12 agent-hours. Gate: the fast tier only.

## 14.1

- [x] Tests first, on the tiny models: for a conversation of several turns, each turn through the engine with reuse equals the same turn from an empty cache: the same greedy tokens, the same tokens for the same seed, and logits within S-17\'s per-category marks (decision 4: the owner chose the existing marks; no tighter bound is proposed; the tests also record the measured difference). Include a turn whose rendering changes earlier tokens (a re-tokenized reply, the template's end-of-turn) and a rollback longer than the ring margin. Seen to fail against the current engine, which resets the cache at every request. Cites: FR-93, S-22. Full text: the plan's task 14.1.

## 14.2

- [x] Settle Spec §7's long rollback by experiment before building it. The Specification says the engine recomputes "the last 1,024 positions before p" when `L - p` is over the margin. A sliding layer's recompute of position `j` needs the keys and values of `j-1023 .. j-1` in its own earlier layers, and the ring has overwritten them, so the reach grows by one window per sliding layer (25 layers). On a tiny model with a small window, show whether recomputing only the last window is exact. If it is not (the expected result), the long rollback restarts the prompt pass from position 0, which is always exact; the shortcut is a §6 row for the next bump. Cites: FR-93, Spec §7, §3.2. Full text: the plan's task 14.2.

## 14.3

- [x] `Decoder::rewind(p)` in `model/`: set the position to `p` when `len - p <= margin` (global entries below `p` and the ring both still valid); otherwise report that a cold pass is needed. The engine keeps the token IDs whose keys and values are in the cache; a request takes the longest common prefix `p` with them (always leaving at least the last prompt token to compute, so there are logits), rewinds, and runs the prompt pass from `p`. The engine\'s default margin becomes 1,024 and its default context 32,768 (decisions 2 and 3; the cap of 8,192 goes). A failed or cancelled request leaves the cache and its token list consistent (the tokens actually fed), never half-described. Cites: FR-93, FR-36, Spec §7. Full text: the plan's task 14.3.

## 14.4

- [x] `Session` gives the engine the whole rendered prompt each turn (it already renders the whole history, FR-35) and no longer assumes an empty cache. `RunStats` gains the number of prompt tokens reused and computed, printed by `--stats` (FR-99) and recorded for S-22. The negative controls: a rollback not done, a position off by one, and the ring's margin not honoured are each seen to fail the S-22 tests. Cites: FR-35, FR-99, S-22, Spec §17. Full text: the plan's task 14.4.

## 14.5

- [x] Measure the reuse noise on the real model in the fast tier's smoke only (one two-turn chat, seconds): the second turn computes fewer tokens than the first prompt and its greedy tokens equal the cold ones. Set S-22's logit bound from the tiny-model and smoke measurements as a proposal in §5 (decision 4). Gate: fast tier. Cites: S-22, Spec §17. Full text: the plan's task 14.5.

Exit check: The S-22 tests pass on the tiny models with and without a long rollback and the controls fail on a fault; the smoke shows a second turn computing fewer tokens with equal greedy output; the long-rollback result is in §5 and §6; fast tier passes.
