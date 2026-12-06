# Phase 10 — Removal of the 0.x model code: To-do

Working checklist for Phase 10 of the [implementation plan](../emberly-oxygen-implementation-plan-1.0.0-alpha.1.md) (M1, step 10). Tick items as they land; one phase is one commit, tests first.

Proves: The tree contains the new engine and what Spec §1.2 keeps, nothing of the 0.x forward pass, and every restated requirement that a 0.x test used to cover is covered by a surviving or new test.

Satisfies: Spec §1.2, Requirements §2.3, §13, HC-1.

Out of scope: cache reuse across turns, thinking behaviour, the HTTP API, presets and the governor, kernel tuning, any benchmark before Phase 13, a sustained workload, other models.

## 10.1

- [x] **Done 2026-12-06; one gap, FR-37, closed by new tests first** (`docs/phase-10-coverage.md`). Before deleting, list every 0.x test with the requirement ID it verified. Cites: Req §13, Spec §1.2, §17. Full text: the plan's task 10.1.

## 10.2

- [x] Delete `src/legacy/` (CPU forward pass, thread pool, kernels, int8, speculation, SmolLM2 and Qwen2.5 model and configuration code), their tests, fixtures and the 0.x criterion-style benchmarks; keep the tokenizer, sampler and generator, error and logging structure, safetensors reader and the command-line skeleton. Cites: Spec §1.2, Req §2.3, §12. Full text: the plan's task 10.2.

## 10.3

- [x] Lift the new types to the crate root, tidy `lib.rs` and its documentation; remove the dependencies nothing uses (for example `matrixmultiply`); the HC-1 dependency test of Phase 1 still passes. Cites: HC-1, Spec §15. Full text: the plan's task 10.3.

## 10.4

- [x] The oracle: remove the 64-bit parts-per-million scripts and the SmolLM2 and Qwen2.5 references; keep what Phases 3 and 8 use. Cites: Req §13, HC-3. Full text: the plan's task 10.4.

## 10.5

- [x] `scripts/fast-tier.sh` and `scripts/slow-tests.sh` rewritten for the new tiers (Spec §17); the README states the new direction and the alpha.1 status; the count of deleted tests and the reason are written in §5. Cites: Spec §17, Req §14. Full text: the plan's task 10.5.

## 10.6

- [x] Gate: fast tier, run on the tree after the deletion. Cites: Spec §17. Full text: the plan's task 10.6.

Exit check: No 0.x model code remains; the coverage list has no gap; dependency test passes; fast tier passes.

Status: done 2026-12-06 (plan §5); the review after Phase 10 decides whether M1 splits (plan §7 item 6).

Notes: slow or real-model runs in this phase: none. Nothing is pushed, tagged or merged.
