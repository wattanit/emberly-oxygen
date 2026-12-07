# Phase 18 — The task check (S-20): To-do (moved to alpha.3 by the owner, 2026-12-07; not built in alpha.2)

Working checklist for Phase 18 of the [alpha.2 implementation plan](../emberly-oxygen-implementation-plan-1.0.0-alpha.2.md) (M2). Tick items as they land; one phase is one commit, tests first.

Proves: A fixed set of about 40 chat tasks with exact answers is run by the engine, scored, and reported in the harness, and the owner has a measurement to set S-20's threshold from.

Satisfies: FR-102, S-20, FR-7, FR-3, Spec §11.

Out of scope: a new reference run (unless the owner chooses option (b) of decision 1), the S-21 preset sweep (alpha.3).

Effort: 6 to 10 agent-hours. Gate: the fast tier only.

## 18.1

- [ ] Author the task set (`oracle/tasks.json`, about 40 tasks, fixed once): arithmetic, facts with one short answer, a Thai question answered in Thai, "what does this code print" instead of running code (the harness needs no interpreter, FR-7; Spec §11), a format instruction, a short list of items. Each task has the chat messages, an exact-match rule (a normalised string or a set of accepted strings) and a maximum of 48 new tokens. A fast test checks that the file is well formed, that every task has an answer and that the answer matcher accepts and rejects what it should. Cites: FR-102, FR-7, Spec §11. Full text: the plan's task 18.1.

## 18.2

- [ ] The harness part: `emberly-oxygen quality --tasks FILE` runs every task on the engine with the chat template and greedy decoding, thinking off, and reports per task and per kind what the engine answered and whether it matched, the share correct, and the tasks whose reply was cut at the token limit. No threshold is applied: S-20 has none until the owner sets it (decision 1). Tests on the tiny model with scripted answers. Cites: S-20, FR-102. Full text: the plan's task 18.2.

## 18.3

- [ ] Run it once on the real model (about 40 tasks of up to 48 tokens, a few minutes, in the pre-release phase) and write the share and each failed task in §5, with the proposal of decision 1. Cites: S-20. Full text: the plan's task 18.3.

Exit check: The task file and matcher tests pass; the harness reports the task check on the tiny model; fast tier passes. The real-model run is Phase 19's.
