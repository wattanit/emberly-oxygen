# Phase 6 — The prompt pass: batched kernels and chunking: To-do

Working checklist for Phase 6 of the [implementation plan](../emberly-oxygen-implementation-plan-1.0.0-alpha.1.md) (M1, step 6). Tick items as they land; one phase is one commit, tests first.

Proves: A prompt runs as one pass over its positions in chunks, on the tiny models it matches the 32-bit reference as the token-by-token path does, and chunk boundaries change nothing beyond arithmetic order.

Satisfies: S-17, S-6, FR-93 (premise only: a pass over a span), Spec §2, §5.1, §17.

Out of scope: cache reuse across turns, thinking behaviour, the HTTP API, presets and the governor, kernel tuning, any benchmark before Phase 13, a sustained workload, other models.

## 6.1

- [x] Q4_0 matrix-matrix kernel tiled through threadgroup memory, in the same block format and a fixed order of additions; tests against the 64-bit exact reference and against the matrix-vector kernel (equal within one rounding of the 16-bit output). Cites: S-6, Spec §5.1. Full text: the plan's task 6.1.

## 6.2

- [x] Prompt attention for both head shapes, chunked in queries, online softmax, sliding window and causal mask across chunk boundaries; tests at chunk sizes of 1, 3, 7 and 512 and prompts shorter than, equal to and longer than the window. Cites: S-17, Spec §2, §5.1. Full text: the plan's task 6.2.

## 6.3

- [x] Prompt MoE: tokens grouped by expert for the expert products and routed back in a fixed order. Cites: A-2, Spec §5.1. Full text: the plan's task 6.3.

## 6.4

- [x] The prompt pass writes the ring and the global cache so that decoding continues from it; the decode path of Phase 5 is unchanged. Cites: S-17, Spec §2, §3.2. Full text: the plan's task 6.4.

## 6.5

- [x] The decode step defined over a span of positions (a span of one is the decode of Phase 5), so a later verify pass has its door (Requirements §2.2). Cites: Req §2.2, Spec §2. Full text: the plan's task 6.5.

## 6.6

- [x] Gate: fast tier. Cites: Spec §17. Full text: the plan's task 6.6.

Exit check: The prompt pass matches the reference at every chunk size; decode continues correctly from it; two runs are bit-identical; fast tier passes.

Notes: the experts and the key/value stores run one token at a time inside the chunk (task 6.3's grouping by expert is not done: plan §5, §6). Slow or real-model runs in this phase: none. Nothing is pushed, tagged or merged.
