# Phase 22 — Prompt-pass speed: many tokens at once: To-do

Working checklist for Phase 22 of the [alpha.3 implementation plan](../emberly-oxygen-implementation-plan-1.0.0-alpha.3.md) (M3). Tick items as they land; one phase is one commit, tests first.

Proves: A prompt is read several times faster: each expert's weights are read once per chunk, not once per token, and attention over a prompt is tiled.

Satisfies: FR-8 (time to first token), FR-93 (a cold turn is cheaper), S-6, S-17, Spec §5.1, §14.

Out of scope: decode kernels (Phase 21), any change to the chunk rule (a chunk is at most the ring margin plus one position, alpha.2).

Effort: 12 to 18 agent-hours. Gate: the fast tier only.

## 22.1

- [ ] Tests first: a prompt chunk through the new kernels equals the same tokens fed one by one through the decode path, within the alpha.1 marks on the tiny models and with the kernel guard on the real model; bit-identical from run to run; chunk edges, the ring's wrap and a chunk of one token covered. Seen to fail against a wrong kernel. Cites: S-6, S-17, Spec §17. Full text: the plan's task 22.1.

## 22.2

- [ ] Expert products by expert: for a chunk, list the (token, slot) pairs, group them by expert, and run a tiled matrix-matrix product per expert over its tokens, so each of the 128 experts is read once per chunk (a chunk of 512 tokens sends about 32 tokens to each expert). The weighted sum is done in a fixed order. Target: the largest share of the prompt speed gain; at least 500 tokens/s at a 512-token prompt (alpha.1: about 70). Cites: Spec §5.1, §14. Full text: the plan's task 22.2.

## 22.3

- [ ] Dense matrix-matrix products (Q4_0, tiled through threadgroup memory; Metal's `simdgroup_matrix` is allowed, being the language and not a library), and the output projection computed for the last position only unless every position's logits are asked for. Cites: Spec §5.1. Full text: the plan's task 22.3.

## 22.4

- [ ] Prompt attention, both shapes: tiled with online softmax, a sliding layer reading only its window, a global layer reading from the start. Target: the speed at a 4,096-token prompt at least 70% of the speed at 512 (the quadratic cost is controlled). Cites: Spec §5.1, §14. Full text: the plan's task 22.4.

## 22.5

- [ ] Tune the chunk size within the ring margin (at most 1,025), then write the prompt speed at 32, 128, 512, 2,000 and 4,096 tokens, and the estimated time of the 32k prompt, in §5. Gate: fast tier. Cites: Spec §14. Full text: the plan's task 22.5.

Exit check: A 512-token prompt runs at 500 tokens/s or more (the aim is 1,000); the kernel guard and the fast tier pass; the speeds are in §5.
