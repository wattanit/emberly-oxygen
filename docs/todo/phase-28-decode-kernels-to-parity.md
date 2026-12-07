# Phase 28 — Decode kernels to parity: dispatches, matrix-vector and per-token overhead: To-do

Working checklist for Phase 28 of the [alpha.4 implementation plan](../emberly-oxygen-implementation-plan-1.0.0-alpha.4.md) (M4). Tick items as they land; one phase is one commit, tests first.

Proves: A token is generated at the speed of llama.cpp: the 899 dispatches of a token (about 11 microseconds of launch each, alpha.3 §5) are cut to a few hundred, the matrix-vector kernels reach 80% of the memory bandwidth, and nothing waits on the CPU between tokens.

Satisfies: FR-8, FR-94, S-6, S-17, Spec §5.1, §14.

Out of scope: Prompt kernels (Phase 27); speculation (Phase 29).

Effort (wall-clock): see the plan's §2. Gate: the fast tier only.

## 28.1

- [x] Tests first and the census: each changed or fused kernel against the unfused path in 64-bit on random data within a stated tolerance, bit-identical run to run; the dispatch count of a step on the tiny models named in a test (the plain step has a stated number of dispatches, so a fusion that is lost shows). Then the profile of the alpha.3 build at positions 32, 512, 4,096 and 8,000, and a short note in §5 on where llama.cpp's and MLX's decode time goes, read from their source (llama.cpp's ggml-metal: the `mul_mv` kernels with SIMD-group reductions, the fusion of RMSNorm with the multiply and add after it, a concurrent encoder with barriers, `flash_attn_ext_vec`; MLX: fused RMSNorm, `qmv`, the SDPA vector kernel, lazy graph with asynchronous evaluation; all from memory of their source here, unverified until this task reads it). Cites: S-6, Spec §14. Full text: the plan's task 28.1.

## 28.2

- [x] Cut the dispatch count: fuse RMSNorm into the input read of the matvec that follows, RoPE and the K/V norms and the cache write into one, the three router kernels into one or two, the combine, residual and next norm into one; run the encoder concurrently with barriers only where a result is read. Target: 350 dispatches a token or fewer (899 now) and 8 ms a token or less at position 32 with the matvecs unchanged. Cites: Spec §5.1. Full text: the plan's task 28.2.

## 28.3

- [x] Matrix-vector kernels (Q4_0 3.1 ms at 298 GB/s, Q6_K 1.8 ms at 334 GB/s of 477): rewrite in llama.cpp's shape (SIMD-group reduction, several rows per threadgroup, the activation in registers), free to add in any order. Target: 80% of the measured bandwidth or more (about 380 GB/s). Cites: Spec §5.1. Full text: the plan's task 28.3.

## 28.4

- [x] Decode experts: the 8 chosen experts' gate-up and down in one dispatch each, reading at 80% of the bandwidth. Target: 1.4 and 0.9 ms to 1.0 and 0.6 ms or less. Cites: Spec §5.1. Full text: the plan's task 28.4.

## 28.5

- [x] (in part: the draw; GPU-side token choice cut) Per-token overhead and attention at depth: the greedy token chosen on the GPU and fed to the next step without a read-back of the 1 MB of logits (sampling reads them only when the draw needs them), the next command buffer encoded while the GPU runs; decode attention at 4,096 and 8,000 positions tuned (alpha.3: 6.9 ms at 4,096). Target: the gap between steps 0.2 ms or less; 90 tokens/s or more after an 8,000-token prompt (llama.cpp 101.9). Cites: FR-8, Spec §14. Full text: the plan's task 28.5.

## 28.6

- [x] Write the decode speed at positions 32, 512, 4,096 and 8,000 and the profile by kernel to §5, with the guard's figures after each lever; fast tier; commit `[phase-28]`. Cites: Spec §17. Full text: the plan's task 28.6.

Exit check: A short chat generates at 120 tokens/s or more through `serve` (llama.cpp 120.8, MLX 93.1; the floor from the bytes read per token is about 200); 110 or more with a 512-token prompt and 90 or more after an 8,000-token one; the guard passes the alpha.4 marks; the fast tier passes.
