# Phase 52 — The pre-release run and the release: To-do

Working checklist for Phase 52 of the [implementation plan](../emberly-oxygen-implementation-plan-0.7.1.md) (M41). Tick items as they land; one phase is one commit, tests first.

Proves: chat speculation is correct on the real pair's stored conversations and replays, and the release says what was and was not measured.

Dependencies: none new. Out of scope: SIMD intrinsics, `unsafe`, a new kernel, tree speculation or a tree mask, cache reuse across chat turns, a new benchmark group or measurement, 4-bit weights, quantized activations or KV cache, a Qwen2.5 drafter, other families or pairs, a change to the default k.

## 52.1

- [x] See the plan's task 52.1.

## 52.2

- [x] See the plan's task 52.2.

## 52.3

- [x] See the plan's task 52.3.

## 52.4

- [x] See the plan's task 52.4.

## 52.5

- [x] Done by the lead (Requirements 0.20, Specification 0.17); see the plan's task 52.5.

## 52.6

- [ ] See the plan's task 52.6.

Notes: 52.5 and 52.6 are the lead's and the owner's. The slow test is run once, detached and polled in the turn that starts it.
