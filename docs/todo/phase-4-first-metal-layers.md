# Phase 4 — The first correct Metal layers on a tiny model: To-do

Working checklist for Phase 4 of the [implementation plan](../emberly-oxygen-implementation-plan-1.0.0-alpha.1.md) (M1, step 4). Tick items as they land; one phase is one commit, tests first.

Proves: Every kind of layer (sliding attention, global attention with `attention_k_eq_v`, the dense GeGLU path and the routed experts) computes on Metal what the 32-bit reference computes, within tight bounds, and a deliberate fault is seen to fail.

Satisfies: S-17 (tiny, tight), S-6, FR-101, Spec §5, §5.1, §14, §17.

Out of scope: cache reuse across turns, thinking behaviour, the HTTP API, presets and the governor, kernel tuning, any benchmark before Phase 13, a sustained workload, other models.

## 4.1

- [ ] The comparison helper (`tests/common/quality.rs`): top-token share, largest and median logit error and the KL divergence between two next-token distributions, with tests on synthetic data (identical inputs give zero, a known shift gives a known KL). Cites: S-17, Spec §11. Full text: the plan's task 4.1.

## 4.2

- [ ] `gpu/` infrastructure: the activation arena (16-bit storage), a command-encoding wrapper that carries each kernel's name for errors (Spec §14), the embedded MSL library, a test fixture that skips with a clear message when no Metal device exists (never silently passes). Cites: HC-1, A-1, Spec §3.2, §5.1, §14. Full text: the plan's task 4.2.

## 4.3

- [ ] Small kernels, each tests first against a straightforward Rust reference in the test and then against the oracle's intermediate values: embedding scaled by the square root of hidden, RMSNorm with and without scale, RoPE (sliding: θ = 10,000 over the whole head; global: θ = 1,000,000 over a quarter of the head), residual add with the layer scalar, tanh-GELU GeGLU, the softcap. Cites: FR-101, Spec §5, §5.1. Full text: the plan's task 4.3.

## 4.4

- [ ] Q4_0 matrix-vector kernel: blocks of 32 weights with a 16-bit scale, dequantized in registers, 32-bit accumulation, one SIMD group per output row in a fixed order, no float atomics. Cites: S-6, FR-89, Spec §3.1, §5.1. Full text: the plan's task 4.4.

## 4.5

- [ ] Decode attention for both head shapes (256 with 8 KV heads; 512 with 2 KV heads and K = V from one projection), online softmax with fixed reduction order, scale 1.0, causal mask, sliding window. Cites: S-17, Spec §3.2, §5, §5.1. Full text: the plan's task 4.5.

## 4.6

- [ ] Router and experts: the router's RMSNorm, scale, projection, softmax, top-k with the lowest index winning ties, renormalization and per-expert scale on the GPU; one launch that computes the chosen experts' gate, up and down products from the index buffer; the dense GeGLU path in parallel and the layer's sum. Cites: FR-101, A-2, Spec §2, §5, §5.1. Full text: the plan's task 4.6.

## 4.7

- [ ] One layer of each kind on the tiny model, a short sequence token by token, against the oracle's per-layer outputs; fix until within bounds. Cites: S-17, Spec §17. Full text: the plan's task 4.7.

## 4.8

- [ ] Gate: fast tier. Cites: Spec §17. Full text: the plan's task 4.8.

Exit check: Each layer kind matches its reference within the bounds and the tests were seen to fail first; both controls fail as intended; fast tier passes.

Notes: slow or real-model runs in this phase: none. Nothing is pushed, tagged or merged.
