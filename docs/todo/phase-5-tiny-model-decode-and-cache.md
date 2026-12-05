# Phase 5 — The whole tiny model: decode step and key-value cache: To-do

Working checklist for Phase 5 of the [implementation plan](../emberly-oxygen-implementation-plan-1.0.0-alpha.1.md) (M1, step 5). Tick items as they land; one phase is one commit, tests first.

Proves: A full decode step (all layers, final norm, tied output projection, softcap) runs as one command buffer and the tiny model's logits at every position match the 32-bit reference, the cache is right across the sliding ring's wrap-around, and the output is identical run to run.

Satisfies: S-17, S-6, FR-91, FR-92, FR-101, Spec §2, §3.2, §14, §17.

Out of scope: cache reuse across turns, thinking behaviour, the HTTP API, presets and the governor, kernel tuning, any benchmark before Phase 13, a sustained workload, other models.

## 5.1

- [x] `kv/`: the sliding ring (window plus margin positions), the global cache for the context in use, K and V both stored for global layers; the cache size computed before allocation (FR-91). Cites: FR-91, FR-92, Spec §3.2. Full text: the plan's task 5.1.

## 5.2

- [x] The decode step: one command buffer for all layers, the routing result feeding the expert kernels without the host, the logits read back once (about 1 MB). Cites: A-2, Spec §2, §14. Full text: the plan's task 5.2.

## 5.3

- [x] Tiny model end to end, positions fed one at a time: logits at every position against the stored reference (top-token share, largest and median error, KL), greedy continuation equal to the reference's until its margin rule (S-18's rule, with the tiny model's own measured error). Cites: S-17, S-18, FR-101, Spec §11. Full text: the plan's task 5.3.

## 5.4

- [x] A tiny model with a small window and a continuation of many times the window, so the ring wraps repeatedly; and a context length setting too large for the budget is refused with both figures before anything is allocated. Cites: FR-91, FR-92, Spec §3.2. Full text: the plan's task 5.4.

## 5.5

- [x] Reproducibility: the same input twice gives bit-identical logits, in one process and across two. Cites: S-6, Spec §5.1. Full text: the plan's task 5.5.

## 5.6

- [x] Controls: a cache position off by one and an off-by-one ring wrap fail the tests (not added to a normal build). Cites: Spec §17. Full text: the plan's task 5.6.

## 5.7

- [x] Gate: fast tier. Cites: Spec §17. Full text: the plan's task 5.7.

Exit check: Tiny logits and continuations match; the ring wraps correctly; two runs are bit-identical; controls fail; fast tier passes.

Notes: tiny-q6k's whole model was run later, with the Q6_K kernels of task 7.2 (owner decision 11, plan §7); it was refused by name until then. Slow or real-model runs in this phase: none. Nothing is pushed, tagged or merged.
