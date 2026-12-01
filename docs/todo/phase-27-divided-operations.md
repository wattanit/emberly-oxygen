# Phase 27 — The divided operations: To-do

Working checklist for Phase 27 of the [implementation plan](../emberly-oxygen-implementation-plan-0.4.3.md) (milestone M19). Tick items as they land; one phase is one commit, tests first (27.2 is a measurement; its §5 record goes in the phase's commit).

Proves: every operation of FR-49 equals its plain form at every thread count, `prefill` equals the 0.4.2 build's output exactly, and the gate can still fail. Satisfies FR-49, FR-50, FR-43, S-1 to S-6, HC-4.

Layout: `crates/oxygen/src/ops.rs`, `forward.rs`. Behavior: Specification §4, §7, §17.

Dependencies: none new. Out of scope: any change to the arithmetic, `unsafe`, SIMD intrinsics, the blocked product's packing and output copy (0.4.4), the decode step, sampling.

## 27.1 Tests for the divided forms (FR-49, FR-43)

- [x] RMSNorm and RoPE by row, SiLU with the multiply, the residual add: each equal bit for bit to its plain form at counts 1, 2, 3, 4, 7, 16, at the sweep's row counts and the model's widths, at odd counts, with fewer rows than threads, with one row, on both sides of the threshold.
- [x] Each seen failing against a stub; a dropped range fails each.

## 27.2 The hand-over threshold (FR-49)

- [x] Hand-over cost against serial cost by element count at 2, 4, 8 and 12 threads; thresholds set by the rule of §5 (for the owner's review; Specification §19 is not edited, plan §6 proposes the text); the multiply and the add never pay and are left serial.

## 27.3 RMSNorm and RoPE by row (FR-49)

- [x] RoPE and the cache append timed apart first (task 26.1: the append is under 0.5%, left serial); then the two operations through the pool.

## 27.4 SiLU with the multiply, and the residual add (FR-49)

- [x] By runs of elements through the pool; the saving of sharing a hand-over measured (0% to 6%, about 0.1% of a prompt), so not built; the figures are in §5 for the owner.

## 27.5 `prefill` and the gate (FR-50, S-1 to S-6)

- [x] `prefill` uses the divided forms; the guard of 26.3 equal at 1 and at the default count; S-1 to S-4 and S-11 unchanged; five faults fail the harness; `cargo test --no-fail-fast`, whole summary read; harness table in §5.
