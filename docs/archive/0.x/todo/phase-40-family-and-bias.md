# Phase 40 — The family and the bias: To-do

Working checklist for Phase 40 of the [implementation plan](../emberly-oxygen-implementation-plan-0.6.0.md) (M29). Tick items as they land; one phase is one commit, tests first.

Proves: the forward pass runs a second family correctly, the harness fails when it should, and the first family did not move.

Dependencies: none new. Out of scope: SIMD intrinsics, `unsafe`, 4-bit weights, quantized activations or KV cache, Qwen3, hybrid attention, sliding window, other Qwen sizes, a family trait.

## 40.1

- [x] See the plan's task 40.1.

## 40.2

- [x] See the plan's task 40.2.

## 40.3

- [x] See the plan's task 40.3.

## 40.4

- [x] See the plan's task 40.4.

## 40.5

- [x] See the plan's task 40.5.

## 40.6

- [x] See the plan's task 40.6.

## 40.7

- [x] See the plan's task 40.7.

Notes: Qwen int8 `utf8-split` top-1 is a named exception pending the owner's S-12 ruling (plan §9, §10); `chat.json` of the Qwen fixtures is parked until Phase 41.
