# Phase 13 — Pre-release run, first measurement and release: To-do

Working checklist for Phase 13 of the [implementation plan](../emberly-oxygen-implementation-plan-1.0.0-alpha.1.md) (M1, step 13). Tick items as they land; one phase is one commit, tests first.

Proves: The engine passes the real-model sweep as far as it can be judged (measures reported, thresholds proposed), and the first baseline numbers against llama.cpp and MLX exist, with the release note saying what was and was not shown.

Satisfies: S-17, S-18, S-19, S-11, S-6, FR-28, FR-8, FR-100, HC-4, Req §11, §12, Spec §12, §17, §18.

Out of scope: cache reuse across turns, thinking behaviour, the HTTP API, presets and the governor, kernel tuning, any benchmark before Phase 13, a sustained workload, other models.

## 13.1

- [x] Fast tier on the final tree and a clean `git status`. Cites: Spec §17. Full text: the plan's task 13.1.

## 13.2

- [x] The slow real-model sweep, once, detached and polled in this turn at growing intervals: the whole prompt set against both references (S-17 to S-19), the stored conversations (S-11), two runs of the same prompts for bit-identical logits (S-6) and a seeded chat twice (FR-28). Cites: S-6, S-11, S-17 to S-19, FR-28, Spec §17. Full text: the plan's task 13.2.

## 13.3

- [x] A failure is investigated with the divergence report (FR-6); a test is not weakened. Cites: HC-4, Req §11, S-5. Full text: the plan's task 13.3.

## 13.4

- [~] **Moved to alpha.3 by the owner (2026-12-07); not run in alpha.1.** Benchmarks, once, on a quiet machine, engines one at a time with cool-down between them: ours, llama.cpp, MLX; both workloads; rows appended from the clean tree of Phase 12. Cites: FR-8, FR-9, FR-100, S-7, Spec §10, §12. Full text: the plan's task 13.4.

## 13.5

- [x] Release note `docs/releases/1.0.0-alpha.1.md` and the README: what changed, what was measured and against what, what was learned, and plainly that alpha.1 has no cache reuse, API, presets or sustained run; the first bar against the baselines posed as the owner's open question (Requirements §15). Cites: Req §12, FR-100. Full text: the plan's task 13.5.

## 13.6

- [x] Settle the SFD: this plan's §6 rows are the owner's to absorb by a bump (the owner decides the statuses); compliance review of the pins here and in the note. Cites: SFD, Spec §19. Full text: the plan's task 13.6.

## 13.7

- [ ] Owner's review. Cites: Spec §16. Full text: the plan's task 13.7.

Exit check: The sweep ran once and its report is in §5; thresholds set by the owner; rows are recorded from a clean tree; note and README exist; the owner has reviewed.

Notes: slow or real-model runs in this phase: see §4: sweep 20 to 45 minutes, benchmarks 1 to 2 hours. Nothing is pushed, tagged or merged.
