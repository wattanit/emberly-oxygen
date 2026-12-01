# Phase 26 — The profile, the decision and the guard: To-do

Working checklist for Phase 26 of the [implementation plan](../emberly-oxygen-implementation-plan-0.4.3.md) (before milestone M19). Tick items as they land; this phase commits no code, and its results go to §5 of the plan.

Proves: where a prompt's time goes after 0.4.2, that the owner has approved the scope with that in hand, and that 0.4.2's exact output is recorded before anything changes. Satisfies FR-51, FR-50, Requirements §13.

Layout: a scratchpad outside the repository. Behavior: Specification §4, §17.

Dependencies: none new. Out of scope: any change to the engine.

## 26.1 The opening profile (FR-51)

- [x] Time of every operation of the batched pass at 1 and 12 threads, 128 and 644 tokens; of a decode step at 32 and 512 tokens; of a sampling step. First pass recorded in §5 (2026-12-01).
- [x] Split RoPE from the cache append; repeat each cell until it is stable to a few percent. Four runs at each count, recorded in §5.

## 26.2 The owner's approval

- [x] **Stop.** Requirements 0.11 and Specification 0.9 (scope A, decided 2026-12-01) approved by the owner on 2026-12-01.

## 26.3 The guard on the 0.4.2 build (FR-50, FR-29)

- [x] Ids of the 30 runs (greedy and seeded generation on the 12 prompts, greedy and seeded chat over three turns); a digest of the bits of the last logits of every prompt, the all-position logits of the harness prompts and every chat turn, at 1 and at the default thread count. Kept in the scratchpad.
