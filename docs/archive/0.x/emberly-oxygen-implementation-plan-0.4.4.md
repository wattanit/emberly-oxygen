# Emberly Oxygen — Implementation Plan for Release 0.4.4

Dec 1, 2026 · @Wattanit

**Target release:** 0.4.4
**Owner:** Wattanit
**Built against:** Emberly Oxygen — Requirements 0.12 (upstream; approved 2026-12-01), Emberly Oxygen — Technical Specification 0.10 (upstream; approved 2026-12-01)

This is a living working document, not part of the SFD suite: it has no document version or status and is edited in place as work proceeds. It expands the Technical Specification's milestones M21 and M22 into three phases with ordered tasks and exit checks. It owns sequencing and task breakdown only; WHAT stays in the Requirements and HOW stays in the Specification, and every task cites the IDs it satisfies.

Phases are numbered on from 0.4.3's (Phases 26 to 28), so their to-do files in `docs/todo/` keep unique names.

**What this release is.** One technique: running the single-thread copy of every batched product's results into the `[input][row]` layout on the pool's threads (FR-52 to FR-54), by having each worker return its rows already transposed and the pool hand the blocks back unjoined. The other single-thread step, the packing of the inputs, was measured divided by panel and repaid nothing, so it stays serial (§5). Neither contains a sum. It changes which thread does a step and no arithmetic, so its output is identical to 0.4.3's (FR-53). The decode step, sampling, the attention, the products' arithmetic, the small operations of 0.4.3, the tokenizer and chat do not change.

**What the profile says (§5).** On the 0.4.3 build at 12 threads the transposed copy is 201 of 563 ms (36%) of a 644-token prompt and the packing 32 ms (6%); at 128 tokens 29 and 6 of 87 ms (33% and 7%). The copy runs at about 2 GB/s on one thread whatever the thread count. It is the largest cost left, so this release can shorten a prompt by a good deal more than 0.4.3's tenth; there is still no numeric target, and a smaller gain is a recorded negative result, not a defect.

**The design choice (decided 2026-12-01, §5).** The pool hands the blocks back unjoined (variant 2), from 98,304 output values; both ways and the packing were measured in task 30.2 before any code was written.

## 1. Working rules

All of 0.4.3's rules hold. The ones this release leans on, and what it adds:

- **Phase order is fixed.** Phase 29 ends at the owner's approval of the two documents; Phase 30 does not start until it is given, and Phase 31 does not start until Phase 30's exit check passes.
- **What is not touched.** The tile, `blocked_rows`' arithmetic, `matvec`, `dot_lanes`, `matmul`, the decode step, the attention, the small operations of 0.4.3, the pool's design (but for the one method `run_parts` that the owner chose, Specification §19), the tokenizer, `sampling.rs`, `chat.rs` and the thresholds of S-1 to S-4, S-9 and S-11 stay as they are. If a task seems to need a change to one of them, it stops and the issue goes to the owner.
- **One technique only.** Dividing work among the pool's threads. No new arithmetic, no `unsafe`, no SIMD intrinsics, no parallelism crate. Packing each input once for the products that share it, computing the product in the output layout and RoPE's tables are different techniques and are not touched (Requirements §2.2).
- **No sum is divided.** Neither step has one; the arithmetic of the product is the single-threaded code unchanged, and every divided step is checked equal, bit for bit, to its plain form at every thread count (FR-43, FR-53).
- **Tests before code.** Each divided step gets its tests first, seen to fail against a stub before the code exists.
- **Output must equal 0.4.3's exactly (FR-53).** The guard listing is taken on the unchanged 0.4.3 build (task 29.3) and compared after Phase 30's last task and again at 31.2. A difference is a defect, not a finding; it is fixed, not recorded and absorbed.
- **0.4.4 is compared with 0.4.3 directly** (FR-54), at the same lengths and thread counts; the figures of 0.4.3 are in plan 0.4.3 §5 and release note 0.4.3.
- **One phase, one commit** (the owner's decision of 2026-12-01), with a body paragraph listing the phase's tasks and **no attribution line**; check `git log -1 --format=%B` afterwards. A separate commit for the version bump is allowed only because the benchmark records a clean tree at a commit, and the report says so. Docs-only commits carry the `[docs]` prefix, and docs are committed once, when approved, never as drafts.
- **Every test names the HC, FR or S item it verifies.** No new Rust or Python dependency (Specification §15).
- **Throwaway scripts and copies of the source stay out of the repository**; their results go in §5 with how they were produced.
- **Approved documents are not edited without the owner's permission.** What the work finds goes in §6.
- **The SFD is settled before any merge** (task 31.5).
- **Work happens on `release/0.4.4`.** The owner pushes; nothing is pushed, tagged or merged without the owner's explicit order at that moment.
- **Benchmarks run under `caffeinate`, lid open, from a clean tree.**

## 2. Phase 29 — The profile, the approval and the guard (before M21)

**Proves:** where the packing and the copy spend their time after 0.4.3, that the owner has approved the scope with that in hand, and that 0.4.3's exact output is recorded before anything changes. **Satisfies:** FR-54, FR-53, Requirements §13.

| # | Task | Cites |
| --- | --- | --- |
| 29.1 | The opening profile on the 0.4.3 build (a scratchpad copy of the source with timers, not in the repository), at 1 and 12 threads, at 128 and 644 tokens, and for each of the four product shapes (192 × 576, 576 × 576, 1536 × 576, 576 × 1536): the time of the packing, of the copy of the input into the shared handle, of the products' arithmetic, of the join of the workers' results and of the transposed copy. Each cell repeated until stable to a few percent. Recorded in §5 beside the 0.4.3 profile, so the split of the 36% and the 6% is known before the design is fixed. **Done (2026-12-01), recorded in §5.** | FR-54, Spec §4 |
| 29.2 | The owner approves Requirements 0.12 and Specification 0.10 (approved 2026-12-01, with variant 2 and the 98,304 threshold of task 30.2). Nothing after this starts before the approval. | Requirements §2.2, §13 |
| 29.3 | On the unchanged 0.4.3 build, record the guard listing in the scratchpad (the program of plan 0.4.3 task 26.3: the ids of the 30 runs and a digest of the bits of the last logits, the all-position logits with the capture and every chat turn, at 1 and at the default thread count). It is the 0.4.3 reference for tasks 30.5 and 31.2. **Done (2026-12-01), recorded in §5.** | FR-53, FR-29 |

**Exit check:** §5 holds the opening profile; the owner has approved the two documents; the guard listing exists.

## 3. Phase 30 — The divided output copy (M21)

**Proves:** the divided output copy equals its plain form at every thread count, `prefill` equals the 0.4.3 build's output exactly, and the gate can still fail. **Satisfies:** FR-52, FR-53, FR-43, S-1 to S-6, HC-4.

| # | Task | Cites |
| --- | --- | --- |
| 30.1 | Tests first: `run_parts` returns each range's result in order and `run` equals its concatenation, and the pooled blocked product with the divided copy equals the single-threaded one with every output element written, bit for bit, at thread counts 1, 2, 3, 4, 7 and 16, at input counts 1, 15, 16, 17, 31, 32, 33, 67, 128 and 644, at the model's widths, at row counts that are not a multiple of the tile or the thread count, with fewer tile groups than threads, on both sides of the threshold. Each is seen failing against a stub, and a version that drops a range (the pool's `SkippedRows`) must fail each. | FR-52, FR-43, Spec §17 |
| 30.2 | **Measured in a scratchpad before the approval, at the owner's request; recorded in §5: variant 2, 98,304 output values, the packing stays serial.** Measure in a scratchpad: the divided packing against the plain one by product size; and the two ways of putting the blocks in place (the caller copies runs out of the joined result; the pool hands blocks back unjoined) against today's strided pass, at 2, 4, 8 and 12 threads. Recorded in §5. Set the threshold by the rule of plan 0.4.3 §5 and choose the way to put the blocks in place, with the owner; a step that never repays a hand-over is left serial and recorded as a negative result. | FR-52, Spec §4, §19 |
| 30.3 | The pool's `run_parts`, with `run` written on it, and the dropped-range control acting in it. The packing stays serial (measured, task 30.2); nothing to build. | FR-52, Spec §4 |
| 30.4 | The output copy by worker-local transposition, the blocks handed back unjoined, from 98,304 output values. The copy of the input into the shared handle (0.9% of a prompt) and the join (3.7%, not used by the divided copy) are not touched. | FR-52, Spec §4, §19 |
| 30.5 | Run the guard of 29.3: every id and every digest equal, at 1 and at the default count. Run the correctness test: S-1 to S-4 and S-11 with the same thresholds, and all five faults fail the harness (`SkippedRows` now also through the new steps, `UnfinishedTile` still). Then the full gate: `cargo test --no-fail-fast`, whole summary read, the harness table recorded in §5 against 0.4.3's. | FR-53, FR-43, S-1 to S-6, HC-4 |

**Exit check:** the divided output copy equals its plain form exactly at every tested count; the guard is identical to 0.4.3's; S-1 to S-4 pass with unchanged thresholds; all five faults fail the harness; no existing test changed.

## 4. Phase 31 — The sweeps and the release (M22)

**Proves:** what threading the packing and the output copy is worth against 0.4.3 at every length and count, and that decode did not change. **Satisfies:** FR-54, FR-8, FR-9, S-7, HC-4.

| # | Task | Cites |
| --- | --- | --- |
| 31.1 | Bump the workspace version to 0.4.4 and confirm a clean tree (its own commit, so the rows are recorded from a clean tree at a commit that names the version). The default thread count is re-read by the sweep's rule after the run of 31.2; the owner decides whether it moves (it stays 12 for 0.4.3 although the rule picked 8; §7). | FR-44, Spec §12, §16 |
| 31.2 | Run `cargo test --no-fail-fast`, then `cargo bench` straight after, at the default log level, under `caffeinate`. A failing test run stops here. Rerun the guard of 29.3. | FR-8, FR-9, S-7, FR-53 |
| 31.3 | Record in §5: the prefill sweep and the two workloads against 0.4.3's rows; the thread sweep against 0.4.3's at every count; decode shown unchanged; peak memory; and the profile of 29.1 repeated on the 0.4.4 build with the packing, the input copy, the transposed copy and the join separated, naming what is left on one thread. Say what the release is worth, and a negative result as one. | FR-54, FR-9, S-7 |
| 31.4 | Release note `docs/releases/0.4.4.md` and the README (status, version note, speed figures, the equality rule). | Requirements §12 |
| 31.5 | Settle the SFD before the merge question: §6's rows written into the documents as the owner permits, the sfd-standard compliance review over both, every pin checked here and in the release note, and the owner's approval of the statuses. | G-14, G-16, G-24, G-25 |
| 31.6 | Owner's review of the rows and the note. Then **stop and ask** before merging or tagging `v0.4.4`. | Spec §16 |

**Exit check:** the 0.4.4 rows, including both sweeps, are in `results/benchmarks.jsonl` from a clean tree; the release note exists; both foundation documents are approved and pinned.

## 5. Measurements to record

Machine: the benchmark machine (Apple M4 Max, macOS 27.2.1). Baseline: 469 tests at 0.4.3; the 0.4.3 rows are in `results/benchmarks.jsonl` (commit `f872d96`) and in release note 0.4.3, and its profile in plan 0.4.3 §5.

**The reference profile (0.4.3 build, 2026-12-01, plan 0.4.3 §5), at 12 threads, ms per prompt and share:**

| Operation | 128 tokens | 644 tokens |
| --- | --- | --- |
| Total | 87.2 | 562.8 |
| **Transposed copy of the results** | 29.1 (33%) | 200.7 (36%) |
| **Packing of the inputs** | 5.9 (7%) | 31.6 (6%) |
| Products' arithmetic | about 36 (41%) | about 170 (30%) |
| Attention | about 6 (7%) | about 113 (20%) |
| The small operations of 0.4.3 | 8.9 (10%) | 41.0 (7%) |

The copy is a strided write of every product's result (about 417 MB of floats at 644 tokens, 30 layers, 7 products), 190 to 200 ms at any thread count, about 2 GB/s. The packing is done once for each of the seven products, so the normalized input of the query, key and value is packed three times a layer and the gate and up input twice; that repetition is a technique of its own (Requirements §2.2) and stays.

**The opening profile (task 29.1, 2026-12-01).** A scratchpad copy of the 0.4.3 source (`f872d96`, in `/tmp/oxy-prof3`, not in the repository) with an `Instant` timer around the steps of every batched product and around the pool's joining of results, release build, synthetic token ids, the benchmark machine at rest; a prompt is the mean of 5 calls after 2 warm-up calls; four runs per thread count, each its own process; a cell is the median, and the runs agree to 1% to 10% (the cells under 2 ms are the noisiest). Milliseconds per prompt, summed over the 210 products of a prompt, at 12 threads (1 thread in brackets where it differs):

| Step | 128 tokens | 644 tokens |
| --- | --- | --- |
| Total | 87.3 (337.8) | 564.1 (2820) |
| Products' arithmetic and the wait for it (the pool's `run`, join included) | 34.2 (245.0) | 163.1 (1363) |
| of which the join of the workers' results into one vector | 2.5 (0) | 20.6 (0) |
| **Transposed copy of the results** | 28.8 (28.7) | 200.4 (199.9) |
| **Packing of the inputs** | 6.0 (5.9) | 31.7 (31.5) |
| Copy of the input into the shared handle | 1.1 | 5.1 |

By product shape, the transposed copy at 644 tokens (the same at 1 thread): 192 × 576 (key, value) 9.5 ms, 576 × 576 (query, output) 37.7, **1536 × 576 (gate, up) 134.6**, 576 × 1536 (down) 18.6. At 128 tokens it is 0.6, 1.7, **25.7** and 0.8 ms. Per value the 1536-row products cost 2.2 ns at both lengths and the 576-row ones 0.4 ns at 128 tokens and 1.3 to 1.7 ns at 644: the pass writes each result with a stride of `rows` floats (6,144 bytes for the gate and up products, 2,304 for the others), and the 1536-row stride is the expensive one even when the result fits in cache. The packing is 7.0 ms for each of three groups of products and 10.6 ms for the down product (its input is 1536 wide), and does not change with the thread count.

What this means for the design (for the owner at task 30.2): the single-thread work this release can divide is 232 ms (41%) of a 644-token prompt (the copy and the packing), plus a join of 20.6 ms (3.7%) and an input copy of 5.1 ms (0.9%) that the plan treats as in scope only if they stay large; the gate and up products carry two thirds of the copy, and a transposition done by each worker on its own block turns the stride from the whole product's `rows` into the block's width, which may also remove part of the 2.2 ns a value costs. The first attempt at the design is measured, not assumed (task 30.2).

**The guard listing (task 29.3, 2026-12-01).** The program of plan 0.4.3 task 26.3 (`/tmp/oxy-guard-now`, not in the repository), run on the tree of `release/0.4.4` before any change, whose code is that of `v0.4.3`: 54 lines, the ids of the 30 runs and the digests of every prompt's last-position logits, of its all-position logits with the capture, and of every chat turn's prompt logits, at 1 thread and at 12. The two listings are identical to each other and, line for line, to the 0.4.2 listing of plan 0.4.3 §5, as FR-50 promised. Kept in the scratchpad (`out/043.t1.txt`, `out/043.t12.txt`); tasks 30.5 and 31.2 compare with them.

**The design measurement (task 30.2, 2026-12-01, run before the approval at the owner's request; scratch only, nothing in the repository).** A scratchpad copy of the 0.4.3 source (`/tmp/oxy-thr2`) with both ways of placing the workers' blocks and the packing divided by panel, each product timed (median of 7 timings of many calls, microseconds per product) against today's `matmul_blocked_pooled`, at the four product shapes, 32 to 644 inputs, 2, 4, 8 and 12 threads. Both variants have each worker return its rows already transposed into `[input][row-in-range]`; **variant 1** lets the pool join the blocks and the caller copy runs out of the joined result, **variant 2** has the pool hand the blocks back unjoined (`run_parts`, a copy of `run` without the concatenation) and the caller copy runs out of them. Every cell was first checked equal to today's output bit for bit. Microseconds per product at 12 threads, today / variant 1 / variant 2:

| Shape, inputs | Today | Variant 1 | Variant 2 |
| --- | --- | --- | --- |
| 192 × 576, 644 | 447 | 321 | 312 |
| 576 × 576, 644 | 1234 | 646 | 605 |
| 1536 × 576, 128 | 668 | 312 | 294 |
| 1536 × 576, 644 | 3699 | 1708 | 1405 |
| 576 × 1536, 644 | 2170 | 1520 | 1661 |

Summed over the 210 products of a prompt (the four shapes, 30 layers) at 12 threads: **644 tokens 387.9 ms today, 206.1 ms variant 1, 189.1 ms variant 2**; 128 tokens 66.5, 44.4 and 42.4 ms; 67 tokens 42.4, 39.1 and 37.6 ms; 32 tokens 17.8, 19.1 and 18.0 ms. At 8 threads 644 tokens: 420.4, 239.3, 230.6; at 4 threads 674.5, 502.2, 486.9. Both variants are therefore worth about **190 to 200 ms of a 644-token prompt at 12 threads (35% of the prompt) and 24 ms of a 128-token one (28%)**, and nothing below about 67 inputs (the 32-input cells are 0% to 18% slower).

*Variant 2 against variant 1:* 17.0 ms at 644 tokens and 12 threads (3.0% of the prompt), 8.6 ms at 8 threads, 15.3 ms at 4, 2.0 ms at 128 tokens, and never slower in the sums; per product it is 0% to 22% faster, the most on the large gate and up products. The cost of variant 2 is one method on the pool that is `run` without its last step (`run` can be written as `run_parts` and the concatenation, so no code is duplicated); the dropped-range control, which acts in `run`, must act in `run_parts` too.

*The packing divided by panel* gave nothing: summed over a prompt, variant 2 with the divided packing is 189.1 ms at 644 tokens and 12 threads and variant 2 with the packing left on the calling thread 184.9 ms (and 8.4 ms better at 8 threads, 7.3 at 4, within the noise of the timings); alone, one packing of 576 × 644 values takes 110 µs serial and 86 to 105 µs through the pool at 4 to 12 threads, and one of 1536 × 644 values 297 µs against 244 to 381. The packing is a strided copy of its input, so dividing it adds a copy in and a copy out of the same size and repays almost nothing: **the packing stays on the calling thread, a recorded negative result** (FR-52 names it). What would remove most of its 31.7 ms is packing each input once for the products that share it (Requirements §2.2, a technique of its own).

*The threshold.* Over the grid of the four shapes and five input counts, a divided product of at least **98,304 output values** (rows × inputs) was faster than today's at 4, 8 and 12 threads in every cell (worst ratio 0.92, that is at least 8% faster; all but two cells at least 10%): 192 × 576 from 512 inputs, 1536 × 576 from 67, 576 × 576 and 576 × 1536 from 512. Below it the ratio was 0.86 to 1.37, a loss in about half of the cells. The strict rule of plan 0.4.3 (10% at every larger size) would give per-shape counts and a threshold of 370,944 to cover the 576 × 1536 cell at 512 inputs, which would leave the gate and up products at 67 to 512 inputs, where they gain 13% to 63%, serial. Proposed: one threshold, 98,304 output values, initial, tune with use; the existing `MIN_THREADED_MADDS` still decides whether a product is divided at all.

*Expected effect on a 644-token prompt at 12 threads, if the figures held in the pass:* about 199 ms of 564 ms (35%), leaving about 365 ms. Measured, not claimed: the pass has colder data, as 0.4.3's showed (hot-loop 4%, pass 5.5%).

**The choice (the owner delegated it, 2026-12-01: the better balance of performance and complexity): variant 2**, the pool handing back the blocks unjoined: 2% to 3% of a prompt more than variant 1 for about twenty lines in the pool, with the packing left serial. Task 30.2's record is this section; the choice is binding once the owner approves the documents (task 29.2).

**The gate (tasks 30.1 to 30.5, 2026-12-01).** The pool gained `parts_of` and `run_parts` (`run` is now `run_parts` and the concatenation, and the dropped-range control acts in `run_parts`); the blocked product divides its copy from 98,304 output values (`MIN_DIVIDED_COPY_OUTPUTS`): each worker returns its rows transposed into `[input][row-in-range]`, the blocks come back unjoined, and the caller copies the runs into place. Tests were written first and seen failing against stubs (five of the six new ones, and the real-model thread-count test, which the stub also broke); a dropped range makes the divided copy and `run_parts` differ. The guard listing of the new tree equals 0.4.3's, line for line, at 1 and at 12 threads. `cargo test --no-fail-fast`: **475 passed, 0 failed** (469 at 0.4.3; six tests new, none changed). The harness table is 0.4.3's to the digit (worst logit error 2.717e-4, worst relative intermediate error 7.98e-6, every category passing), and the faults still fail it (`negative_controls`: 11 passed).

**The sweeps and the profile on the 0.4.4 build (tasks 31.2 and 31.3, 2026-12-01).** Commit `eb010f3`, clean tree, version 0.4.4; `cargo test --no-fail-fast` first (**475 passed, 0 failed**), then `cargo bench` under `caffeinate`, one run, 50 rows appended to `results/benchmarks.jsonl` (8 minutes); the guard listing of the final tree equals 0.4.3's at 1 and at 12 threads. All figures are medians of 5 and are set out in the release note (`docs/releases/0.4.4.md`); against 0.4.3's rows (commit `f872d96`, same macOS 27.2.1):

| | 0.4.3 | 0.4.4 | Change |
| --- | --- | --- | --- |
| Batched prompt at 12 threads, 32 / 67 / 128 / 512 / 644 tokens (ms) | 23.0 / 52.0 / 85.9 / 401.6 / 574.1 | 23.4 / 46.6 / 63.4 / 257.7 / 381.7 | +1.6% / −10.4% / −26.2% / −35.8% / −33.5% |
| One-token path (control; untouched) | 179.4 / 384.6 / 772.1 / 3434 / 4412 | 175.6 / 379.0 / 756.8 / 3416 / 4390 | −2.1% to −0.5% |
| Workload, 32 tokens: prompt tok/s, first token ms, generation tok/s | 1281.1, 25.0, 156.8 | 1326.4, 24.1, 159.6 | +3.5%, −3.4%, +1.8% |
| Workload, 512 tokens | 1266.2, 404.4, 132.7 | 1975.0, 259.2, 133.9 | +56%, −36%, +0.9% |
| Peak memory | 812.4 and 813.0 MB | 812.4 and 812.9 MB | 0% |

Thread sweep, prompt at 128 / 644 tokens against 0.4.3: 1 thread −0.3% / +0.5% (no drift), 2 −9.0% / −11.6%, 4 −16.1% / −19.0%, 8 −24.6% / −28.4%, 12 **−27.7% / −33.7%**, 16 −25.9% / −28.0%; decode after 32 and 512 tokens moved −0.4% to +2.4% at every count (the session's swing; the decode step has no batched product).

**The default thread count (task 31.1).** The rule picks **8** again: decode after 512 tokens 7.203 ms at 8 threads and 7.459 at 12 (12 is 3.6% off, outside the band), against 455.0 and 378.4 ms for the 644-token prompt (12 faster by 17%). Kept at **12** under the owner's decision of 2026-12-01: pick the rule's count when no rerun of the benchmark is needed and keep 12 when it is; moving to 8 needs the release's rows retaken at 8 (the workloads run at the default), so 12 stays.

**The profile on the 0.4.4 build (task 31.3).** The scratchpad of 29.1 on the new source (`/tmp/oxy-prof4`), four runs per count, medians (the runs agree to 0% to 6%). At 12 threads, 644 tokens, ms (0.4.3 in brackets): total 351.6 (564.1); the products' arithmetic and the wait 146.1 (163.1, join 20.6 included); **output copy by the caller 18.0 (200.4)**, plus about 4 ms more of the workers' transposition inside the products' row; packing 30.4 (31.7); input copy into the shared handle 5.2 (5.1). By shape the caller's copy is gate and up 11.5, query and output 3.3, key and value 1.6, down 1.7. At 128 tokens only the gate and up products reach the threshold (copy 1.8, from 25.7). What is left on one thread at 644 tokens: the packing 9%, the caller's copy 5%, the input copy 1.5%. The one-thread profile is 0.4.3's within 1%: nothing divides at one thread.

**What the release is worth.** A batched prompt 26% to 36% shorter at 128 to 644 tokens at the default thread count (nothing below 67 tokens), 16% to 34% at 4 to 12 threads, decode unchanged, output identical; the packing a negative result. Larger than 0.4.3's gain and than the profile's tenth-or-more expectation: the profile put the copy at 36% and the loop measurement estimated 35%, and the pass gave 33.5%.

Filled in as the phases land.

## 6. Upstream feedback

Recorded here for the upstream owner; the approved documents are not edited from this plan without the owner's permission. This section is a permanent record.

| Raised | Upstream item | What and why |
| --- | --- | --- |
| Task 30.2 (the design measurement, 2026-12-01) | Specification §4, §19, §17, §18; Requirements FR-52 | The packing divided by panel repaid nothing and stays serial (a recorded negative result; FR-52's "work too small to repay a hand-over" and §12 allow it, so Requirements 0.12 is unchanged); the divided copy is chosen as the pool handing blocks back unjoined from 98,304 output values. **Written into Specification 0.10 before it was approved on 2026-12-01 (§4, §17, §18 M21, the resolved ledger of §19).** |
| Task 31.1 | Requirements FR-44; Specification §2, §9 | The sweep's rule picks 8 threads again on 0.4.4's rows (decode after 512 tokens 3.6% off the best at 12; 12's 644-token prompt 17% faster). The default stays 12 under the owner's decision of 2026-12-01 (no rerun, so 12). No change to the documents, as for 0.4.3. |
| Task 31.3 | Requirements §2.2 | After 0.4.4 the packing (9% of a prompt at 12 threads, 644 tokens), the caller's copy of the blocks (5%) and the copy of the input into the shared handle (1.5%) are what is left on one thread; packing each input once for the products that share it, already deferred in §2.2, is the largest of them to remove. |
| Task 31.5 (compliance review of 2026-12-01, `sfd-standard`) | Requirements 0.12; Specification 0.10 | Both documents: header, pinned companions (0.12 and 0.10), charter, IDs (FR-52 to FR-54 continue the numbering; no minted prefixes), three scope tiers, Open Questions with resolvers and a resolved ledger, no stubs, no routing violations: pass. Findings, all absorbed: (1) neither document had a "Feedback absorbed" section for plan 0.4.4's rows (G-24, G-25): written; (2) three cross-references and one sentence still said the packing and the copy were threaded in 0.4.4 or sent a reader to §2.2, after the packing was measured and left: reworded. Statuses were set `approved` by the owner's instruction of 2026-12-01 before the work; in-place absorption without a version bump follows 0.4.1 to 0.4.3's precedent with the owner's permission (G-17 asks for a bump): the owner's permission for 0.4.4 covers the drafts' wording, and these ledger and cross-reference edits are bookkeeping that the owner may revert. |

## 7. Open Questions

None open. Resolved: how the divided output copy puts the blocks in place, and the thresholds (Specification §19): variant 2, 98,304 output values, the packing left serial, approved by the owner on 2026-12-01 (§5). The default thread count stays 12 although the sweep's rule picks 8, by the owner's decision of 2026-12-01 (§5).
