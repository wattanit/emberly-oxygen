# Phase 22 — Prompt-pass speed: many tokens at once: To-do

Working checklist for Phase 22 of the [alpha.3 implementation plan](../emberly-oxygen-implementation-plan-1.0.0-alpha.3.md) (M3). Tick items as they land; one phase is one commit, tests first.

Proves: A prompt is read several times faster: the router is batched over the chunk, each expert's weights are read once per chunk, and the dense products and attention are tiled.

Satisfies: FR-8 (time to first token), FR-93 (a cold turn is cheaper), S-6, S-17, Spec §5.1, §14.

Out of scope: decode kernels (Phase 21), any change to the chunk rule (a chunk is at most the ring margin plus one position, alpha.2).

Effort: 8 to 14 agent-hours. Gate: the fast tier only.

## 22.1

- [x] Tests first: a prompt chunk through the new kernels equals the same tokens fed one by one through the decode path, within the alpha.1 marks on the tiny models and with the kernel guard on the real model; bit-identical from run to run; chunk edges, the ring's wrap and a chunk of one token covered. Seen to fail against a wrong kernel. Cites: S-6, S-17, Spec §17. Full text: the plan's task 22.1.

## 22.2

- [x] The router over a chunk (profile of 20.2: 15,360 launches, 4.7 s of the 7.5 s of a 512-token prompt, 63%): one dispatch over the whole chunk with the 21.2 kernel's coalesced reads, instead of one threadgroup per token. Target: under 0.2 s per 512 tokens. Cites: Spec §5.1, §14. Full text: the plan's task 22.2.

## 22.3

- [x] Expert products by expert (15% now: 30,720 launches, 1.1 s): list the (token, slot) pairs, group them by expert, and run a tiled matrix-matrix product per expert over its tokens, so each of the 128 experts is read once per chunk (a chunk of 512 tokens sends about 32 tokens to each); the weighted sum in a fixed order. Target: under 0.3 s per 512 tokens. Cites: Spec §5.1, §14. Full text: the plan's task 22.3.

## 22.4

- [x] Dense matrix-matrix products (16% now, 1.17 s: a scalar 8 by 8 tile): tiled through threadgroup memory with `simdgroup_matrix` (Metal's own language, not a library). The output projection only for the last position unless every position's logits are asked for. Target: under 0.3 s per 512 tokens. Cites: Spec §5.1. Full text: the plan's task 22.4.

## 22.5

- [x] (norm and RoPE done; prompt attention not changed, see §5) Prompt attention, both shapes (3% at 512 tokens, but quadratic: the 4,096-token prompt took 66.7 s in total), and RMSNorm (30,961 launches, 3%): tiled attention with online softmax, a sliding layer reading only its window; the 21.3 norm. Target: the speed at a 4,096-token prompt at least 70% of the speed at 512. Cites: Spec §5.1, §14. Full text: the plan's task 22.5.

## 22.6

- [x] Tune the chunk size within the ring margin (at most 1,025), then write the prompt speed at 32, 128, 512, 2,000 and 4,096 tokens, and the estimated time of the 32k prompt, in §5. Gate: fast tier. Cites: Spec §14. Full text: the plan's task 22.6.

Exit check: A 512-token prompt runs at 500 tokens/s or more (the aim is 1,000); the kernel guard and the fast tier pass; the speeds are in §5.
