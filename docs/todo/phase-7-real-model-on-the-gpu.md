# Phase 7 — The real model on the GPU (a real-model gate): To-do

Working checklist for Phase 7 of the [implementation plan](../emberly-oxygen-implementation-plan-1.0.0-alpha.1.md) (M1, step 7). Tick items as they land; one phase is one commit, tests first.

Proves: The 26B model runs on Metal and agrees with the stored same-weights reference of prompt A (and with every prompt the background run has finished), and the first diverging position and layer can be named when it does not.

Satisfies: FR-89, FR-91, FR-92, FR-6, S-17, S-18, Spec §3.1, §3.2, §4, §5, §17.

Out of scope: cache reuse across turns, thinking behaviour, the HTTP API, presets and the governor, kernel tuning, any benchmark before Phase 13, a sustained workload, other models.

## 7.1

- [x] Run the engine's real configuration: load the pinned GGUF through the tensor table, wire every tensor by Phase 2's name map, check the memory budget and the cache size before allocating (FR-91, FR-92). Cites: FR-89, FR-91, FR-92, Spec §3.1, §4. Full text: the plan's task 7.1.

## 7.2

- [x] **Done on the tiny models (owner decision 11, option (a), 2026-12-05); the real file's first read is 7.1/7.4.** `embed_q6_k` and `matvec_q6_k_f32`, tests first against an exact reference with a wrong-scale control; `tiny-q6k` end to end; no Q6_K matrix-matrix kernel (nothing calls one: see plan §5). Original: If Phase 2's inventory found types other than Q4_0, F32, F16, add the kernels the owner approved for them here, tests first against an exact reference; otherwise this task is empty and is marked so. Cites: Spec §3.1, §5.1. Full text: the plan's task 7.2.

## 7.3

- [x] The first-divergence tool (FR-6): given a stored reference with intermediates, report the first position whose logits differ beyond a bound and, from the layer outputs, the first layer that differs. Cites: FR-6, Spec §11. Full text: the plan's task 7.3.

## 7.4

- [x] **Done 2026-12-05 on prompt A** (ignored real-model test `real_prompt_a_logits_and_greedy_continuation_agree_with_the_stored_reference`; figures and the divergence in plan §5): greedy 8 of 8, top-token share 0.894, largest error 7.73, mean KL 3.06e-2; the first leaving is a router near-tie at layer 29, position 5; no rule added.

## 7.5

- [x] **Done 2026-12-06, report only** (plan §5, Phase 3 sessions entry; `docs/references/quality-real-first-report.txt`). Run every prompt the background references have finished so far, once, as a check on the first measures (reported only; the sweep is Phase 13). Cites: S-17, Spec §17. Full text: the plan's task 7.5.

## 7.6

- [ ] **PENDING: needs prompt A's stored reference (the owner's go on reference runs).** The fast tier's real-model smoke: one short prompt, 16 greedy tokens, equal to the stored reference's, under the budget of about a minute warm. Cites: Spec §17. Full text: the plan's task 7.6.

## 7.7

- [ ] Gate: fast tier. Cites: Spec §17. Full text: the plan's task 7.7.

Exit check: Prompt A's logits and greedy continuation agree with the reference within the measures; the divergence tool names a fault in a test; the smoke is in the fast tier and passes; fast tier passes.

Status: 7.1, 7.2, 7.3, a reference-free sanity run and 7.4 (prompt A) are done (plan §5); 7.5 and 7.6 are pending the full references, on the owner's go; Phase 10 waits for them.

Notes: slow or real-model runs in this phase: this phase's own real-model gate: 2 to 5 minutes per check. Nothing is pushed, tagged or merged.
