# Phase 21 — Decode speed: the kernels for one token: To-do

Working checklist for Phase 21 of the [alpha.3 implementation plan](../emberly-oxygen-implementation-plan-1.0.0-alpha.3.md) (M3). Tick items as they land; one phase is one commit, tests first.

Proves: Generation is faster at the same tokens: each lever lands alone, measured by the profile, kept only if it reaches its target, and checked by the kernel guard.

Satisfies: FR-8 (the engine's speed side), FR-94, S-6, S-17, Spec §5.1, §14.

Out of scope: prompt-pass kernels (Phase 22), the governor (Phase 24), speculation, any change to the weights as published (FR-11).

Effort: 14 to 22 agent-hours. Gate: the fast tier only.

## 21.1

- [ ] Tests first: for every kernel that changes, a test on random data at the real model's dimensions against the current kernel kept in the test as a scalar reference: within a stated tolerance, bit-identical from run to run (S-6, no float atomics), and for attention both head shapes (256 with 8 KV heads and 512 with 2) at positions before, at and after the ring's wrap. Seen to fail against a deliberately wrong kernel. Cites: S-6, S-17, Spec §17. Full text: the plan's task 21.1.

## 21.2

- [ ] Q4_0 matrix-vector product (the dense layers): wide aligned loads of the 18-byte blocks, more rows or more bytes in flight per SIMD group, the activation vector kept in registers or threadgroup memory, a fixed reduction order. Target: at least 70% of the measured copy bandwidth on the dense layers. Cites: Spec §5.1. Full text: the plan's task 21.2.

## 21.3

- [ ] Q6_K output projection (tied table, 262,144 rows, about 0.6 GB read per token, the largest single read): the same treatment. Target: at least 70% of the measured bandwidth. The logits stay whole and in 32-bit (S-17 needs them); only how they are computed and read back changes. Cites: Spec §5.1, FR-8. Full text: the plan's task 21.3.

## 21.4

- [ ] Expert kernels (gate and up, then down, for the 8 chosen experts; one launch each): more threads per expert, the router's indices read once, GeGLU fused into the down product's input. Target: at least 60% of the measured bandwidth. Cites: Spec §5.1, §14. Full text: the plan's task 21.4.

## 21.5

- [ ] Decode attention, both shapes: split the positions across SIMD groups with online-softmax partials merged in a fixed order, so long context does not collapse the speed (the alpha.1 dry run went from 24 to 8 tokens/s between 32 and 512 prompt tokens). Target: speed at 4,096 positions within 20% of the speed at 32. Cites: Spec §5.1, §14. Full text: the plan's task 21.5.

## 21.6

- [ ] Fuse the small operations (RMSNorm with RoPE, the residual add with the next RMSNorm, the softcap with the readback), so a token has far fewer dispatches. Target: below 300 dispatches per token (the count is in the profile). Only if 20.2 shows the dispatch gaps matter. Cites: Spec §14. Full text: the plan's task 21.6.

## 21.7

- [ ] Per-token overhead, only what 20.2 shows: the command-buffer commit and wait gap, the CPU encoding (encode once and patch the token and position, if encoding is over 1 ms), the 1 MB readback. Skipped with its figure in §5 if the profile shows less than 1 ms. Cites: Spec §14. Full text: the plan's task 21.7.

## 21.8

- [ ] After each lever: the profile, the kernel guard and the fast tier; record the lever's before and after in §5, including a lever that did not pay (it is reverted). The levers are separate tasks inside the one phase commit, each measured before the next starts. Gate: fast tier. Cites: Spec §17. Full text: the plan's task 21.8.

Exit check: Decode reaches at least 60 tokens/s on a short chat and holds within 20% of that at 4,096 positions (the aim is 100); each lever has its figures in §5; the kernel guard and the fast tier pass.
