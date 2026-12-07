# Phase 18 — The task check (S-20): method 1a, moved from alpha.2: To-do

Working checklist for Phase 18 of the [alpha.3 implementation plan](../emberly-oxygen-implementation-plan-1.0.0-alpha.3.md) (M3). Tick items as they land; one phase is one commit, tests first.

Proves: A fixed set of about 40 chat tasks with known answers is run by the engine, scored and reported, and the owner has a measurement to set S-20's threshold from.

Satisfies: FR-102, S-20, FR-7, FR-3, Spec §11.

Out of scope: a reference run (owner, 1a, 2026-12-07: scored against known answers), the S-21 sweep over presets (Phase 24 and 25).

Effort: 5 to 8 agent-hours. Gate: the fast tier only.

## 18.1

- [ ] Author the task set (`oracle/tasks.json`, about 40 tasks, fixed once): arithmetic, facts with one short answer, a Thai question answered in Thai, "what does this code print", a format instruction, a short list. Each task has the messages, an exact-match rule (a normalised string or a set of accepted strings) and at most 48 new tokens. A fast test checks the file is well formed, that every task has an answer, and that the matcher accepts and rejects what it should. Cites: FR-102, FR-7, FR-3. Full text: the plan's task 18.1.

## 18.2

- [ ] `emberly-oxygen quality --tasks FILE`: every task on the engine with the chat template and greedy decoding, thinking off; report per task and per kind what was answered and whether it matched, the share correct, and the tasks cut at the token limit. No threshold until the owner sets one. Tests on the tiny model with scripted answers. Cites: S-20, FR-102. Full text: the plan's task 18.2.

## 18.3

- [ ] The quality harness's scorecard text "not run in alpha.1" is hard-coded; make it say "not run in this release" (and name the release from the version), with a test. A small fix carried from alpha.2. Cites: S-17 to S-19 (reporting). Full text: the plan's task 18.3.

## 18.4

- [ ] The real run is part of Phase 25 (tasks 25.3). The share and each failed task go to §5 with a proposed threshold by the 0.x rule (about twice the worst measured value) for the owner. Gate: fast tier. Cites: S-20. Full text: the plan's task 18.4.

Exit check: The task file, matcher and scorecard tests pass; the harness reports the task check on the tiny model; the fast tier passes. The real-model run is Phase 25's.
