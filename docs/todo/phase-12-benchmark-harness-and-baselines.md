# Phase 12 — Benchmark harness, baselines installed, version bump (no measurement): To-do

Working checklist for Phase 12 of the [implementation plan](../emberly-oxygen-implementation-plan-1.0.0-alpha.1.md) (M1, step 12). Tick items as they land; one phase is one commit, tests first.

Proves: The harness drives three engines the same way and records rows with their conditions, on a tiny model and on dry runs only, and the tree is at 1.0.0-alpha.1 and clean, so that Phase 13's rows match a commit.

Satisfies: FR-8, FR-9, FR-10, FR-100, FR-99, S-7, HC-2, HC-3, Spec §10, §12, §16.

Out of scope: cache reuse across turns, thinking behaviour, the HTTP API, presets and the governor, kernel tuning, any benchmark before Phase 13, a sustained workload, other models.

## 12.1

- [ ] Owner-approved installs outside the repository (decision 4): llama.cpp and `mlx-lm` with their versions recorded, the llama.cpp server on the same GGUF file as ours, and the MLX 4-bit conversion chosen by the owner (decision 5). Cites: FR-100, HC-2, Spec §12. Full text: the plan's task 12.1.

## 12.2

- [ ] `bench/` and the `bench` command, in Rust, with no Python (HC-3): the same request sequence sent to each engine, time to first token and generation speed measured at the client, package energy and thermal state from the meter around each request, idle power measured just before, peak memory, three runs after a warm-up, median and spread (S-7). Cites: FR-8, FR-99, S-7, Spec §12. Full text: the plan's task 12.2.

## 12.3

- [ ] Workloads: a short chat (a few turns, 32 to 512 prompt tokens each) and one long-prompt turn near the default context. Cites: FR-8, Req §9, Spec §12. Full text: the plan's task 12.3.

## 12.4

- [ ] Rows: release, commit, dirty flag, machine, power source, battery level, starting thermal state, build profile, engine versions and settings; a debug build is refused (FR-10); the existing record conventions are reused. Cites: FR-9, FR-10, S-7, Spec §12. Full text: the plan's task 12.4.

## 12.5

- [ ] The `powermetrics` cross-check script: samples the same interval as the meter; it needs administrator rights, which the owner supplies (decision 9); the script is written and dry-run only on the parts that need none. Cites: FR-99, Spec §10, §12. Full text: the plan's task 12.5.

## 12.6

- [ ] Bump the workspace to 1.0.0-alpha.1 in this phase's commit, so that the tree Phase 13 measures is committed and clean. Cites: Spec §16, Req §12. Full text: the plan's task 12.6.

Exit check: The dry runs of all three engines produce well-formed rows that are not recorded; the debug build is refused; the tree is committed at 1.0.0-alpha.1; fast tier passes.

Notes: slow or real-model runs in this phase: baseline downloads and one dry run per engine, 10 to 30 minutes. Nothing is pushed, tagged or merged.
