# Phase 30 — The divided output copy: To-do

Working checklist for Phase 30 of the [implementation plan](../emberly-oxygen-implementation-plan-0.4.4.md) (milestone M21). Tick items as they land; one phase is one commit, tests first (30.2 is a measurement; its record in §5 goes in the phase's commit).

Proves: the divided output copy equals its plain form at every thread count, `prefill` equals the 0.4.3 build's output exactly, and the gate can still fail. Satisfies FR-52, FR-53, FR-43, S-1 to S-6, HC-4.

Layout: `crates/oxygen/src/ops.rs`, possibly `pool.rs` (Specification §19). Behavior: Specification §4, §7, §17.

Dependencies: none new. Out of scope: any change to the arithmetic or the tile, `unsafe`, SIMD intrinsics, packing each input once for the products that share it, computing the product in the output layout, RoPE's tables, the decode step, sampling.

## 30.1 Tests for the divided steps (FR-52, FR-43)

- [x] `run_parts` returns each range's result in order and `run` equals its concatenation; the pooled blocked product with the divided copy equal bit for bit to the single-threaded one at counts 1, 2, 3, 4, 7, 16, at input counts 1, 15, 16, 17, 31, 32, 33, 67, 128, 644, at the model's widths, at odd row counts, with fewer tile groups than threads, with every output element written, on both sides of the threshold.
- [x] Each seen failing against a stub; a dropped range fails each.

## 30.2 The threshold and the way the blocks are placed (FR-52)

- [x] (Measured in a scratchpad before the approval, at the owner's request; §5: the pool hands the blocks back unjoined, 98,304 output values, the packing stays on the calling thread as a negative result.) Divided packing against plain by product size; the two ways of placing the workers' blocks against today's strided pass, at 2, 4, 8 and 12 threads; recorded in §5; threshold by the rule of plan 0.4.3 §5 and the way chosen with the owner; a step that never pays is left serial and recorded.

## 30.3 The pool's `run_parts` (FR-52)

- [x] `run_parts`, with `run` written on it and the dropped-range control acting in it. The packing stays serial (measured); nothing to build.

## 30.4 The output copy (FR-52)

- [x] Worker-local transposition, the blocks handed back unjoined, from 98,304 output values.

## 30.5 The gate (FR-53, S-1 to S-6)

- [x] The guard of 29.3 equal at 1 and at the default count; S-1 to S-4 and S-11 unchanged; five faults fail the harness; `cargo test --no-fail-fast`, whole summary read; harness table in §5.
