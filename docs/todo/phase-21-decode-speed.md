# Phase 21 — Decode speed: the kernels for one token: To-do

Working checklist for Phase 21 of the [alpha.3 implementation plan](../emberly-oxygen-implementation-plan-1.0.0-alpha.3.md) (M3). Tick items as they land; one phase is one commit, tests first.

Proves: Generation is faster at the same tokens: each lever lands alone, measured by the profile, kept only if it reaches its target, and checked by the kernel guard.

Satisfies: FR-8 (the engine's speed side), FR-94, S-6, S-17, Spec §5.1, §14.

Out of scope: prompt-pass kernels (Phase 22), the governor (Phase 24), speculation, any change to the weights as published (FR-11).

Effort: 10 to 16 agent-hours. Gate: the fast tier only.

## 21.1

- [x] Tests first: for every kernel that changes, a test on random data at the real model's dimensions against the current kernel kept in the test as a scalar reference: within a stated tolerance, bit-identical from run to run (S-6, no float atomics), and for attention both head shapes (256 with 8 KV heads and 512 with 2) at positions before, at and after the ring's wrap. Seen to fail against a deliberately wrong kernel. Cites: S-6, S-17, Spec §17. Full text: the plan's task 21.1.

## 21.2

- [x] The router (profile of 20.2: 9.3 ms per token, 23% at position 32, 0.31 ms per layer): one threadgroup of 128 threads reads 128 rows of 2,816 32-bit weights one thread per row, uncoalesced. Several SIMD groups, each taking experts with lane-strided coalesced reads and `simd_sum`; the selection stays exact (the lowest index wins a tie). The same kernel is 63% of the 512-token prompt pass, so 22.2 batches it. Target: under 1 ms per token. Cites: Spec §5.1, §14. Full text: the plan's task 21.2.

## 21.3

- [x] RMSNorm (301 dispatches, 11.7 ms per token, 28%: 39 microseconds each, one SIMD group per row of 2,816): a threadgroup per row with several SIMD groups and wide loads, the fixed reduction order kept. Target: under 2 ms per token. Cites: Spec §5.1, §14. Full text: the plan's task 21.3.

## 21.4

- [x] Decode attention, both shapes (12.5 ms per token at position 32, 95 ms at 512, 331 ms at 4,096: one SIMD group per head runs the positions one after another, 16 of them on the whole GPU): split the positions across SIMD groups and threadgroups with online-softmax partials merged in a fixed order. Target: at most 3 ms per token at position 32 and at most 4 ms at 512 and at 4,096 (the cache read per token is 16, 124 and 294 MB). Cites: Spec §5.1, §14. Full text: the plan's task 21.4.

## 21.5

- [x] (skipped, see §5) The matrix-vector kernels (Q4_0 dense 59 to 63% of the measured 477 GB/s, Q6_K output projection 70%, expert gate-up 83% and down 65%): the profile leaves under 2 ms per token to gain. Taken only if, after 21.2 to 21.4, they are 15% or more of a token; then wider loads of the 18-byte blocks and more rows in flight. Target: at least 80% of the measured bandwidth. Cites: Spec §5.1, §14. Full text: the plan's task 21.5.

## 21.6

- [x] (skipped, see §5) Fuse the small operations (RMSNorm with RoPE, the residual add with the next RMSNorm, GeGLU into the down product's input), only if the profile after 21.2 to 21.4 shows the 809 dispatches and their gaps are 10% or more of a token. Target: fewer than 400 dispatches per token. Cites: Spec §14. Full text: the plan's task 21.6.

## 21.7

- [x] (skipped, see §5) Per-token overhead: the profile shows 0.4 ms outside the GPU (0.16 ms encoding, 0.05 ms read-back), so this is skipped unless the profile after the levers shows 5% or more of a token outside the GPU; the figure goes to §5 either way. Cites: Spec §14. Full text: the plan's task 21.7.

## 21.8

- [x] After each lever: the profile, the kernel guard and the fast tier; record the lever's before and after in §5, including a lever that did not pay (it is reverted). The levers are separate tasks inside the one phase commit, each measured before the next starts. Gate: fast tier. Cites: Spec §17. Full text: the plan's task 21.8.

Exit check: Decode reaches at least 60 tokens/s on a short chat and holds within 20% of that at 4,096 positions (the aim is 100); each lever has its figures in §5; the kernel guard and the fast tier pass.
