# Phase 42 — Int8 on Qwen2.5: To-do

Working checklist for Phase 42 of the [implementation plan](../emberly-oxygen-implementation-plan-0.6.0.md) (M31). Tick items as they land; one phase is one commit, tests first.

Proves: the lossy mode is judged on a model it was not designed on.

Dependencies: none new. Out of scope: SIMD intrinsics, `unsafe`, 4-bit weights, quantized activations or KV cache, Qwen3, hybrid attention, sliding window, other Qwen sizes, a family trait.

## 42.1

- [x] See the plan's task 42.1.

## 42.2

- [x] See the plan's task 42.2.

## 42.3

- [x] See the plan's task 42.3.

## 42.4

- [x] See the plan's task 42.4.

Notes: the exit check's S-12 clause waits on the owner's ruling for Qwen int8 `utf8-split` top-1 (plan §9, §10); 42.2 is recorded as a stop, not as a pass.
