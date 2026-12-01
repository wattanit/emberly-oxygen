# Phase 29 — The profile, the approval and the guard: To-do

Working checklist for Phase 29 of the [implementation plan](../emberly-oxygen-implementation-plan-0.4.4.md) (before milestone M21). Tick items as they land; one phase is one commit, and this phase commits no code: its results go to §5 of the plan.

Proves: where the packing and the copy spend their time after 0.4.3, that the owner has approved the scope with that in hand, and that 0.4.3's exact output is recorded before anything changes. Satisfies FR-54, FR-53, Requirements §13.

Layout: a scratchpad outside the repository. Behavior: Specification §4, §17.

Dependencies: none new. Out of scope: any change to the engine.

## 29.1 The opening profile (FR-54)

- [x] On the 0.4.3 build, at 1 and 12 threads, 128 and 644 tokens, and for each of the four product shapes: the packing, the copy of the input into the shared handle, the products' arithmetic, the join of the workers' results and the transposed copy. Repeated until stable to a few percent; recorded in §5.

## 29.2 The owner's approval

- [x] **Stop.** Requirements 0.12 and Specification 0.10 approved by the owner on 2026-12-01. Nothing after this starts before.

## 29.3 The guard on the 0.4.3 build (FR-53, FR-29)

- [x] Ids of the 30 runs (greedy and seeded generation on the 12 prompts, greedy and seeded chat over three turns); a digest of the bits of the last logits of every prompt, the all-position logits with the capture and every chat turn, at 1 and at the default thread count. Kept in the scratchpad.
