# Phase 31 — The sweeps and the release: To-do

Working checklist for Phase 31 of the [implementation plan](../emberly-oxygen-implementation-plan-0.4.4.md) (milestone M22). Tick items as they land; one phase is one commit (the version bump may be its own commit, so the rows are recorded from a clean tree), tests first where code is written.

Proves: what threading the packing and the output copy is worth against 0.4.3 at every length and count, and that decode did not change. Satisfies FR-54, FR-8, FR-9, S-7, HC-4.

Layout: `crates/oxygen/benches/`, `results/benchmarks.jsonl`, `docs/releases/`, `README.md`. Behavior: Specification §12, §16.

Dependencies: none new. Out of scope: SIMD intrinsics, `unsafe`, lower-precision weights.

## 31.1 Version (FR-44)

- [x] Bump the workspace version to 0.4.4; clean tree. The default thread count re-read by the rule after 31.2: the rule picks 8, kept at 12 under the owner's decision of 2026-12-01 (no rerun).

## 31.2 Test, then benchmark (FR-8, FR-9, FR-53)

- [x] `cargo test --no-fail-fast`, then `cargo bench` at the default log level, under `caffeinate`; the guard of 29.3 rerun.

## 31.3 Record the measurements (FR-54)

- [x] Prefill sweep and workloads against 0.4.3; thread sweep against 0.4.3; decode unchanged; peak memory; the profile repeated on the 0.4.4 build with the packing, the input copy, the transposed copy and the join separated; what the release is worth and what is left on one thread.

## 31.4 Release note and README

- [x] `docs/releases/0.4.4.md`; README status, version note and the equality rule.

## 31.5 Settle the SFD

- [x] §6 rows absorbed (Specification 0.10's decisions were written into the draft before approval; the ledgers and cross-references are bookkeeping); compliance review run with the `sfd-standard` skill, findings in plan §6; pins checked (Requirements 0.12, Specification 0.10, in the plan and the note). Statuses `approved` by the owner's instruction.

## 31.6 Owner's review

- [ ] Rows and note reviewed; then stop and ask before merge or tag. **Waiting for the owner; nothing is merged, pushed or tagged.**
