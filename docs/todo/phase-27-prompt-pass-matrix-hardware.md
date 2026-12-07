# Phase 27 — Prompt pass on the GPU matrix hardware, and tiled prompt attention: To-do

Working checklist for Phase 27 of the [alpha.4 implementation plan](../emberly-oxygen-implementation-plan-1.0.0-alpha.4.md) (M4). Tick items as they land; one phase is one commit, tests first.

Proves: A prompt is read at the speed of llama.cpp and MLX: the dense products and the experts run on `simdgroup_matrix` (the GPU's 8 by 8 matrix units, in Metal's own language), and the prompt attention is tiled with an online softmax so a long prompt does not fall off a cliff.

Satisfies: FR-8, FR-93, S-6, S-17, Spec §5.1, §14.

Out of scope: Decode kernels (Phase 28); a change to the chunk rule (a chunk is at most the ring margin plus one position).

Effort (wall-clock): see the plan's §2. Gate: the fast tier only.

## 27.1

- [x] Tests first: each new kernel against a 64-bit CPU reference on random data at the real model's shapes, within a stated tolerance (relative 2e-3 for f16 inputs with f32 accumulation), and bit-identical from run to run (S-6: no atomics); a chunk of 1, 7, 512 and 1,025 tokens, the ring's wrap, and an expert that gets no token or one token. Replaces the alpha.3 tests that asked for bit-for-bit equality with the decode kernels (they held the order fixed; that rule is gone). Seen to fail against a wrong kernel. Cites: S-6, S-17. Full text: the plan's task 27.1.

## 27.2

- [x] Dense products on `simdgroup_matrix`: Q4_0 and Q6_K weights dequantized to half in threadgroup memory, 8 by 8 half tiles, float accumulation, 64 by 32 tiles per threadgroup (llama.cpp's `kernel_mul_mm` uses this shape, to be confirmed from its source). Target: 345 ms to 60 ms or less per 512 tokens (alpha.3 profile), at least 4 times. Cites: Spec §5.1. Full text: the plan's task 27.2.

## 27.3

- [x] Expert products on `simdgroup_matrix`: the (token, slot) lists of alpha.3 stay; each expert runs a tiled product over its tokens, gate and up together, then down, then the combine. Target: 640 ms to 150 ms or less per 512 tokens. Cites: Spec §5.1. Full text: the plan's task 27.3.

## 27.4

- [x] Prompt attention, flash style: `Q·Kᵀ` and `P·V` on `simdgroup_matrix`, online softmax over key tiles, a sliding layer reading only its window, a global layer reading all earlier keys. Target: 251 ms to 60 ms or less at 512 tokens, and the speed at an 8,000-token prompt at least 70% of the speed at 512 (alpha.3: 93 against 394 tokens/s, 24%). Cites: Spec §5.1, §14. Full text: the plan's task 27.4.

## 27.5

- [x] What is left per chunk: RMSNorm, RoPE, norms and cache writes (profile again); fuse the ones above 5% of the chunk. Tune the chunk size within the ring margin. Write the prompt speed at 32, 128, 512, 2,000, 4,096 and 8,000 tokens and the estimated time of the 32k prompt to §5, and the guard's figures after each lever. Cites: Spec §14. Full text: the plan's task 27.5.

## 27.6

- [x] Fast tier, §5 results (before and after for each lever; a lever that misses its target is kept only if it still pays and the miss is recorded), commit `[phase-27]`. Cites: Spec §17. Full text: the plan's task 27.6.

Exit check: A 512-token prompt reads at 1,000 tokens/s or more (llama.cpp 1,127, MLX 1,428 in the alpha.3 benchmark); an 8,000-token prompt's first token comes in 16 s or less (2 times llama.cpp's 7.8 s; the aim is 8 s); the guard passes the alpha.4 marks; the fast tier passes.
