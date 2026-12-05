# Phase 3 — The oracle: feasibility, tiny models, prompt set, background references: To-do

Working checklist for Phase 3 of the [implementation plan](../emberly-oxygen-implementation-plan-1.0.0-alpha.1.md) (M1, step 3). Tick items as they land; one phase is one commit, tests first.

Proves: The reference library's Gemma 4 layers run layer by layer in 32-bit and equal its whole-model result on a tiny model, the real model runs end to end on one prompt through that path, the run time of the full references is measured and priced (Spec §19 item 3), and the full references are started in capped sessions on the owner's go.

Satisfies: FR-101, FR-3, FR-4, FR-6, S-5, HC-3, Spec §11, §19 (item 3).

Out of scope: cache reuse across turns, thinking behaviour, the HTTP API, presets and the governor, kernel tuning, any benchmark before Phase 13, a sustained workload, other models.

## 3.1

- [x] Oracle environment: Python 3.12 (as `oracle/.python-version`), the `transformers` release that contains Gemma 4's text model and a matching `torch`, `gguf` for reading and writing GGUF, all pinned in `uv.lock`; no new dependency of the engine (HC-1, HC-3). Cites: HC-3, FR-4, Spec §11. Full text: the plan's task 3.1.

## 3.2

- [x] Tiny Gemma-4-shaped models: random weights drawn on the Q4_0 grid so that the GGUF represents them exactly; a few layers of each kind (for example 5 sliding plus 1 global), 4 experts with top-2, head sizes and inner sizes that are multiples of 32 and keep the real ratios, a small vocabulary and tokenizer. Cites: FR-101, S-17, Spec §11, §17. Full text: the plan's task 3.2.

## 3.3

- [x] Layer-by-layer runner (`oracle/reference_layers.py`): one layer's weights at a time through the library's own decoder-layer module with its rotary and mask inputs, hidden states stored between layers, prompt attention in query chunks. Cites: FR-101, Spec §11, §19. Full text: the plan's task 3.3.

## 3.4

- [x] Continuations: choose, by measurement on a tiny model, between a dequantized 32-bit weight cache on disk (about 100 GB for the real model, read once per step for all prompts together) and dequantizing every layer at every step, for the 64-token greedy continuations. Cites: FR-101, FR-4, Spec §11. Full text: the plan's task 3.4.

## 3.5

- [x] Real same-weights run on one 40-token prompt and an 8-token continuation, timed per layer (dequantize, load, compute), peak memory, logits finite, top token sane, layer norms in a plausible range. Cites: FR-101, FR-6, Spec §19. Full text: the plan's task 3.5. Done 2026-12-05: 5 min 24 s, prompt A stored (plan §5).

## 3.6

- [x] The same for the unquantized path, the original `gemma-4-26B-A4B-it` (decision 2; download approved after 3.5's timing, decision 1): load one layer's bf16 weights, then the one prompt end to end, timed. Cites: FR-101, Spec §11, §19. Full text: the plan's task 3.6. Done 2026-12-05: 10 min 22 s, plus a teacher-forced pass for S-19 (plan §5).

## 3.7

- [x] Finalize the prompt set and conversations (`prompts.json`, `conversations.json`): the 0.x categories kept, Thai and split-UTF-8 prompts checked against Gemma's vocabulary, one long prompt near 32,768 tokens built, conversations with and without a system message, several turns, Thai, thinking on, and a user text that spells a marker. Cites: FR-3, FR-13, S-5, S-11, Spec §11. Full text: the plan's task 3.7.

## 3.8

- [ ] Price the full references from the measured per-layer times (prefill tokens in total, continuation steps, the long prompt's chunked attention, disk reads), write the table in §5, resolve Spec §19 item 3, and give the owner the figure before starting (decision 3). CPU only, at most 6 threads, `nice`d; each session only on the owner's explicit go after cooling is set up; resumable, stops at a checkpoint on thermal state serious or on the owner's stop. Cites: FR-101, FR-4, FR-6, Spec §11, §19. Full text: the plan's task 3.8. Priced 2026-12-05 (about 53 and 92 minutes at 6 threads; plan §5); the sessions wait for the owner's go, so this stays open.

## 3.9

- [x] Gate: fast tier, including the oracle's own Python tests (layer-by-layer equals whole-model on the tiny models). Cites: Spec §17. Full text: the plan's task 3.9.

Exit check: The tiny references and the layer-by-layer equality hold; prompt A's real reference is stored; the price of the full references is in §5 and Spec §19 item 3 is answered; the owner has the price and the first reference session has run on the owner's go (or the owner has chosen to wait); fast tier passes.

Notes: slow or real-model runs in this phase: see §4: one-prompt real runs 15 to 40 minutes each; full references 4 to 10 hours of CPU (estimate), capped at 6 threads, in sessions on the owner's go. Nothing is pushed, tagged or merged.

## 3.8 session runner (code done; sessions S1 to S4 wait for the owner's go)

- [x] `oracle/reference_session.py`: layer-major, cached continuation, chunked long prompt, position subsets, resumable per layer, stop file and thermal stop; tests `test_reference_session.py`; smoke on prompt A against the stored reference.
- [x] S1 to S4 run 2026-12-05 to 06 (2 h 48 min, no stop; plan §5).
