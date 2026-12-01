# Phase 28 — The sweeps and the release: To-do

Working checklist for Phase 28 of the [implementation plan](../emberly-oxygen-implementation-plan-0.4.3.md) (milestone M20). Tick items as they land; one phase is one commit, tests first where code is written.

Proves: what threading the rest of the pass is worth against 0.4.2 at every length and count, and that decode did not change. Satisfies FR-51, FR-8, FR-9, S-7, HC-4.

Layout: `crates/oxygen/benches/`, `results/benchmarks.jsonl`, `docs/releases/`, `README.md`. Behavior: Specification §12, §16.

Dependencies: none new. Out of scope: SIMD intrinsics, `unsafe`, lower-precision weights.

## 28.1 Version (FR-44)

- [x] Bump the workspace version to 0.4.3; clean tree (its own commit, so the rows are recorded from a clean tree). The rule picks 8; left at 12 for the owner's decision (plan §6), as FR-44 and the Specification name 12.

## 28.2 Test, then benchmark (FR-8, FR-9, FR-50)

- [x] `cargo test --no-fail-fast` (469 passed), then `cargo bench` at the default log level, under `caffeinate`; the guard of 26.3 rerun.

## 28.3 Record the measurements (FR-51)

- [x] Prefill sweep and workloads against 0.4.2; thread sweep against 0.4.2; decode unchanged; peak memory; the profile repeated on the 0.4.3 build; what the release is worth and what is left on one thread.

## 28.4 Release note and README

- [x] `docs/releases/0.4.3.md`; README status, version note and the equality rule.

## 28.5 Settle the SFD

- [ ] §6 rows absorbed as the owner permits; compliance review; pins checked; statuses. **Waiting for the owner:** the two documents are approved and are not edited without permission; plan §6 holds the rows (two proposals from Phase 27, the default thread count, the packing and output copy).

## 28.6 Owner's review

- [ ] Rows and note reviewed; then stop and ask before merge or tag. **Waiting for the owner; nothing is merged, pushed or tagged.**
