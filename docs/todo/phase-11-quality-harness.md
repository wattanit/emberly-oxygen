# Phase 11 — The quality harness: To-do

Working checklist for Phase 11 of the [implementation plan](../emberly-oxygen-implementation-plan-1.0.0-alpha.1.md) (M1, step 11). Tick items as they land; one phase is one commit, tests first.

Proves: One offline command judges the engine against the two stored references per category and reports S-17, S-18, S-19 and S-11 and the first diverging position and layer, and the same code run on a tiny model fails when a fault is injected.

Satisfies: FR-101, FR-3, FR-4, FR-6, FR-7, S-5, S-11, S-17, S-18, S-19, Spec §11, §17.

Out of scope: cache reuse across turns, thinking behaviour, the HTTP API, presets and the governor, kernel tuning, any benchmark before Phase 13, a sustained workload, other models.

## 11.1

- [x] **Done 2026-12-06 on the real references** (plan §5, Phase 3 sessions entry; manifests in `docs/references/`). (Written before the sessions:) Done on the tiny references: the files and tensors are checked (finite, present, the right length), sizes and FNV-1a hashes recorded in a manifest, a tampered copy detected. Still to do when the real references finish: record their manifest, write their total run time in §5 against Phase 3's price. Original: Check the references: both finished (if a session is still owed, ask the owner for the next go), every stored file present and finite, sizes and hashes recorded, total run time written in §5 against Phase 3's price. Cites: FR-4, FR-101, Spec §11. Full text: the plan's task 11.1.

## 11.2

- [x] (tiny-model part; the real-model run is the ignored `tests/quality_real.rs`, Phase 13) The harness in Rust, reading the stored outputs: the prompt token IDs equal the library tokenizer's for every prompt (FR-13); logits at every stored position per prompt; per category (never averaged, S-5) the top-token share, largest and median logit error and KL against the same-weights reference (S-17); greedy agreement up to the first position where the reference's top two logits are closer than twice the measured largest error (S-18); perplexity, top-token share and KL against the unquantized reference beside the same-weights reference's own (S-19); the rendered conversations (S-11). Cites: S-5, S-11, S-17 to S-19, Spec §11. Full text: the plan's task 11.2.

## 11.3

- [x] Divergence report: first diverging position and, for the prompts with stored intermediates, the first diverging layer (Phase 7's tool). Cites: FR-6, Spec §11. Full text: the plan's task 11.3.

## 11.4

- [x] The report prints every measure and states that no threshold is set (Requirements §11): it never prints a pass. Cites: FR-7, Req §11, Spec §17. Full text: the plan's task 11.4.

## 11.5

- [x] Negative controls at the harness level: a fault injected into the tiny model's engine (a wrong RoPE base, a skipped expert, a cache position off by one) is reported by category and layer; a reference tampered with is detected. Cites: S-17, Spec §17. Full text: the plan's task 11.5.

## 11.6

- [ ] Gate: fast tier, run on the final tree of the tiny-model part (the commit says so); the harness on the real references joins it in Phase 13. Cites: Spec §17. Full text: the plan's task 11.6.

Exit check: The report on the tiny model is complete and fails under every control; the stored real references are verified; the slow real-model test exists and is ignored; fast tier passes.

Status: the tiny-model part is done (11.2 to 11.5); 11.1 and the real-model runs wait for Phase 7 and the oracle's finished references.

Notes: slow or real-model runs in this phase: none run here (the slow test is written, ignored, and run in Phase 13). Nothing is pushed, tagged or merged.
