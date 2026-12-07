# Phase 23 — Reuse the whole history: a batch prefill after each turn: To-do

Working checklist for Phase 23 of the [alpha.3 implementation plan](../emberly-oxygen-implementation-plan-1.0.0-alpha.3.md) (M3). Tick items as they land; one phase is one commit, tests first.

Proves: A turn reuses everything before the new user message, not only what came before the last reply, and the work is done while the user reads and types.

Satisfies: FR-93, FR-104, FR-98, FR-35, S-22, Spec §7.

Out of scope: a second cache for the server; reuse beyond the ring margin (a reply longer than the margin is not pre-rendered and costs what it costs today).

Effort: 5 to 8 agent-hours. Gate: the fast tier only.

## 23.1

- [ ] Tests first, on the tiny models: after a turn, with the batch prefill done, the next turn's reused tokens equal the whole previous history and it computes only the new message; its tokens equal the same turn from an empty cache, greedily and for the same seed (S-22), for a plain turn, a thinking turn whose reasoning the template drops, and a Thai turn; a request that arrives during the prefill cancels it and finds the cache consistent; a reply longer than the margin skips it; a failed or cancelled turn leaves nothing half-described. Seen to fail against the alpha.2 engine. Cites: FR-93, S-22. Full text: the plan's task 23.1.

## 23.2

- [ ] The engine: when a reply ends and it fits the rewind rule, rewind to the end of the prompt and batch-prefill the reply as the next prompt will render it (the text re-tokenized, without the empty thought channel, and the end-of-turn the template adds). The work runs on the engine's thread, cancels at once when a request arrives, and is bounded (one prefill of the reply's length, then the engine is idle, FR-98). A setting turns it off (default on). Cites: FR-93, FR-98, Spec §7. Full text: the plan's task 23.2.

## 23.3

- [ ] Statistics: tokens reused and computed per turn as now, and the milliseconds the engine spent on the prefill outside any request, so the saving is visible and not claimed as speed. `chat` and `serve` both gain it with no change of interface. Cites: FR-99. Full text: the plan's task 23.3.

## 23.4

- [ ] In the fast tier's smoke on the real model, a three-turn chat reuses the whole history from turn 2 and its greedy tokens equal the cold ones. Gate: fast tier. Cites: S-22. Full text: the plan's task 23.4.

Exit check: The next turn computes only the new message on the tiny models and in the smoke; S-22 holds on the tiny models for all three kinds of turn; the fast tier passes.
