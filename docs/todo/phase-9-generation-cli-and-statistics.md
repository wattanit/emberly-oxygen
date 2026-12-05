# Phase 9 — Generation, the command line and the statistics: To-do

Working checklist for Phase 9 of the [implementation plan](../emberly-oxygen-implementation-plan-1.0.0-alpha.1.md) (M1, step 9). Tick items as they land; one phase is one commit, tests first.

Proves: `generate` and `chat` work on the real model, greedily and with sampling, with a clean output stream, the settings and limits enforced, and the statistics of FR-99 printed on request including power from the meter.

Satisfies: FR-16 to FR-18, FR-19 to FR-24, FR-26 to FR-28, FR-30, FR-34 to FR-38, FR-91, FR-92, FR-98, FR-99, A-2, S-6, S-8, S-10, Spec §2, §3.3, §8.1, §14.

Out of scope: cache reuse across turns, thinking behaviour, the HTTP API, presets and the governor, kernel tuning, any benchmark before Phase 13, a sustained workload, other models.

## 9.1

- [x] The engine thread (Spec §2): it owns the weights, the cache and the queue; requests and tokens pass over channels; it blocks when idle. Cites: A-2, FR-98, Spec §2, §14. Full text: the plan's task 9.1.

## 9.2

- [x] The session of one conversation: tokens, messages, seed, generator. Cites: FR-18, FR-35, FR-36, Spec §3.3, §7. Full text: the plan's task 9.2.

## 9.3

- [x] Greedy (the lowest ID on an exact tie) and sampled generation with the kept 0.x sampler on the real vocabulary: the order of controls, repetition penalty, the seed reported, the same build and seed give the same tokens; S-10's draw test at the vocabulary size of 262,144. Cites: FR-16, FR-26 to FR-28, S-6, S-10, Spec §2. Full text: the plan's task 9.3.

## 9.4

- [x] The command line: `generate` and `chat` with their options (prompt, maximum new tokens, the sampling options and seed, `--system`, `--context`, `--model-dir`, `-v` levels, `--log-file`, `--stats`), errors on a value out of range naming the option and value, standard output carrying text only, a rejected turn printing its error and the chat continuing. Cites: FR-19 to FR-24, FR-30, FR-38, FR-20, Spec §8.1. Full text: the plan's task 9.4.

## 9.5

- [x] Statistics on request: tokens, time to first token, generation speed, average package power and energy per generated token from the meter, the thermal state at start and end, memory in use, and the binding limit stated as none (no governor before M3). Cites: FR-99, FR-21, Spec §9, §10. Full text: the plan's task 9.5.

## 9.6

- [x] Logging changes nothing: through the binary on a tiny model the output is identical at every verbosity level and with or without statistics. Cites: S-8, FR-23, Spec §14. Full text: the plan's task 9.6.

## 9.7

- [ ] **OPEN, pending Phase 7** (ignored placeholders `real_model_*` in `tests/engine.rs` and the CLI's `tests/gemma.rs`). Real-model smoke through the binary: one chat turn, greedy, equal to the stored reference's reply; and a transcript of a real greedy chat and a real sampled chat (English and Thai) saved in §5 for the owner to read, because matching logits does not show that a reply is good. Cites: FR-38, FR-102 (premise), Spec §17. Full text: the plan's task 9.7.

## 9.8

- [ ] Gate: fast tier, run on the final tree of the tiny-model part (the commit says so); the real-model smoke joins it after Phase 7. Cites: Spec §17. Full text: the plan's task 9.8.

Exit check: A real chat works end to end from the binary; the tiny-model tests for limits, seeds, verbosity and stdout pass; the smoke passes; fast tier passes.

Status: the tiny-model part is done (9.1 to 9.6); 9.7 and the real-model half of the exit check wait for Phase 7.

Notes: slow or real-model runs in this phase: the fast tier's smoke only. Nothing is pushed, tagged or merged.
