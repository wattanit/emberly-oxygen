# Emberly Oxygen — Implementation Plan for Release 0.4.3

Dec 1, 2026 · @Wattanit

**Target release:** 0.4.3
**Owner:** Wattanit
**Built against:** Emberly Oxygen — Requirements 0.11 (upstream; approved 2026-12-01), Emberly Oxygen — Technical Specification 0.9 (upstream; approved 2026-12-01)

This is a living working document, not part of the SFD suite: it has no document version or status and is edited in place as work proceeds. It expands the Technical Specification's milestones M19 and M20 into three phases with ordered tasks and exit checks. It owns sequencing and task breakdown only; WHAT stays in the Requirements and HOW stays in the Specification, and every task cites the IDs it satisfies.

Phases are numbered on from 0.4.2's (Phases 23 to 25), so their to-do files in `docs/todo/` keep unique names.

**What this release is.** One technique: running the small operations of the batched prompt pass on the pool's threads (FR-49 to FR-51): normalization, RoPE, SiLU, the elementwise multiply and the residual add, each divided by output element and none inside a sum. It changes which thread does an operation and no arithmetic, so its output is identical to 0.4.2's (FR-50). The packing and the output copy of the blocked product are 0.4.4's, by the owner's decision of 2026-12-01, so each step is measured alone. The decode step, sampling, the attention, the products, the tokenizer and chat do not change.

**What the opening profile found (§5), and the owner's decision.** The named operations are 11% to 13% of a prompt at 12 threads and about 2% of a decode step; the packing and the output copy, which were not named, are 38% to 39%. On 2026-12-01 the owner chose option A: the named operations in 0.4.3, the packing and output copy in 0.4.4. Expect a gain of about a tenth of a prompt at most; a smaller one is a recorded negative result, not a defect. Task 26.2 is now the owner's approval of the two documents, and no task after it starts before that.

## 1. Working rules

All of 0.4.2's rules hold. The ones this release leans on, and what it adds:

- **Phase order is fixed.** Phase 26 ends at the owner's decision; Phase 27 does not start until it is made and the documents are approved, and Phase 28 does not start until Phase 27's exit check passes.
- **What is not touched.** `matvec`, `dot_lanes`, `matmul`, `matmul_blocked`'s arithmetic, the decode step, the attention, the pool's design, the tokenizer, `sampling.rs`, `chat.rs` and the thresholds of S-1 to S-4, S-9 and S-11 stay as they are. If a task seems to need a change to one of them, it stops and the issue goes to the owner.
- **One technique only.** Dividing work among the pool's threads. No new arithmetic, no `unsafe`, no SIMD intrinsics, no parallelism crate. The blocked product, its packing and its output copy are not touched (HC-1, FR-43, FR-49; they are 0.4.4's).
- **No sum is divided.** A normalization's sum of squares is taken whole by one thread, in index order. Every divided operation is checked equal, bit for bit, to its plain form at every thread count (FR-43, FR-50).
- **Tests before code.** Each divided operation gets its tests first, seen to fail against a stub before the code exists.
- **Output must equal 0.4.2's exactly (FR-50).** The guard listing is taken on the unchanged 0.4.2 build (task 26.3) and compared after every phase's last task. A difference is a defect, not a finding; it is not recorded and absorbed, it is fixed.
- **0.4.3 is compared with 0.4.2 directly** (FR-51), at the same lengths and thread counts; the figures of 0.4.2 are in plan 0.4.2 §5.
- **One phase, one commit** (the owner's decision of 2026-12-01, replacing 0.4.2's one commit per task), with a body paragraph listing the phase's tasks and **no attribution line** (the owner's standing rule); check `git log -1 --format=%B` afterwards. Docs-only commits carry the `[docs]` prefix, and docs are committed once, when approved, never as drafts.
- **Every test names the HC, FR or S item it verifies.** No new Rust or Python dependency (Specification §15).
- **Throwaway scripts stay out of the repository**; their results go in §5 with how they were produced.
- **Approved documents are not edited without the owner's permission.** What the work finds goes in §6.
- **The SFD is settled before any merge** (task 28.5).
- **Work happens on `release/0.4.3`.** The owner pushes; nothing is pushed, tagged or merged without the owner's explicit order at that moment.
- **Benchmarks run under `caffeinate`, lid open.**

## 2. Phase 26 — The profile, the decision and the guard (before M19)

**Proves:** where a prompt's time goes after 0.4.2, that the owner has approved the scope with that in hand, and that 0.4.2's exact output is recorded before anything changes. **Satisfies:** FR-51, FR-50, Requirements §13.

| # | Task | Cites |
| --- | --- | --- |
| 26.1 | The opening profile (a scratchpad copy of the 0.4.2 source with timers, `prof`, not in the repository): the time of every operation of the batched pass at 1 and 12 threads at 128 and 644 tokens, of a decode step at 32 and 512 tokens of context, and of a sampling step. Recorded in §5. **Done in the first draft of this plan (2026-12-01).** Still to do: split RoPE from the cache append, which §5 lumps, and repeat each cell until it is stable to a few percent; the first run was one pass of five repetitions. | FR-51, Spec §4 |
| 26.2 | The owner approves Requirements 0.11 and Specification 0.9 (scope A, decided 2026-12-01). Nothing after this starts before the approval. | Requirements §2.2, §13 |
| 26.3 | On the unchanged 0.4.2 build, record the guard listing in the scratchpad: the ids of the 30 runs of 0.4.1's guard (greedy and seeded generation on the 12 prompts, greedy and seeded chat over three turns), and a digest of the bits of the last logits of every prompt, of the all-position logits of the harness prompts, and of every chat turn, at 1 and at the default thread count. It is the 0.4.2 reference for tasks 27.6 and 28.2. | FR-50, FR-29 |

**Exit check:** §5 holds the profile; the owner has approved the two documents; the guard listing exists.

## 3. Phase 27 — The divided operations (M19)

**Proves:** every operation of FR-49 equals its plain form at every thread count, `prefill` equals the 0.4.2 build's output exactly, and the gate can still fail. **Satisfies:** FR-49, FR-50, FR-43, S-1 to S-6, HC-4.

| # | Task | Cites |
| --- | --- | --- |
| 27.1 | Tests first for each divided form: RMSNorm and RoPE by row, SiLU with the multiply, the residual add. Each equals the plain single-threaded operation bit for bit at thread counts 1, 2, 3, 4, 7 and 16, at the prefill sweep's row counts (32, 67, 128, 512, 644) and the model's three widths, at row counts that are not a multiple of the thread count, with fewer rows than threads and with one row, on both sides of the threshold. Each is seen failing against a stub, and a version that drops a range (the pool's `SkippedRows`) must fail each. | FR-49, FR-43, Spec §17 |
| 27.2 | Measure the cost of a hand-over against the serial cost of each operation, by element count, at 2, 4, 8 and 12 threads (a scratchpad, recorded in §5). Set the threshold of Specification §19 from it, with the owner; an operation that never repays a hand-over at the model's sizes is left serial and recorded as a negative result. | FR-49, Spec §4, §19 |
| 27.3 | RMSNorm and RoPE by row through the pool. First time RoPE and the cache append apart and record the split (§5); the append stays on the calling thread unless it is a large share. | FR-49, Spec §4 |
| 27.4 | SiLU with the multiply, and the residual add, by runs of elements through the pool. Measure whether sharing a hand-over between adjacent operations (Specification §19) buys anything, and take it to the owner before building it if it does. | FR-49, Spec §4, §19 |
| 27.5 | `prefill` uses the divided forms (the decode step does not). Run the guard of 26.3: every id and every digest equal, at 1 and at the default count. Run the correctness test: S-1 to S-4 and S-11 with the same thresholds, and all five faults fail the harness (`SkippedRows` now also through the new operations). Then the full gate: `cargo test --no-fail-fast`, whole summary read, the harness table recorded in §5 against 0.4.2's. | FR-50, FR-43, S-1 to S-6, HC-4 |

**Exit check:** every divided operation equals its plain form exactly at every tested count; the guard is identical to 0.4.2's; S-1 to S-4 pass with unchanged thresholds; all five faults fail the harness; no existing test changed.

## 4. Phase 28 — The sweeps and the release (M20)

**Proves:** what threading the rest of the pass is worth against 0.4.2 at every length and count, and that decode did not change. **Satisfies:** FR-51, FR-8, FR-9, S-7, HC-4.

| # | Task | Cites |
| --- | --- | --- |
| 28.1 | Bump the workspace version to 0.4.3 and confirm a clean tree. The default thread count is re-chosen by the sweep's rule after the run of 28.2 (Specification §12) and changed only if the rule picks another count; the margin at which 0.4.2's pick flipped between 8 and 12 is read again. | FR-44, Spec §12, §16 |
| 28.2 | Run `cargo test --no-fail-fast`, then `cargo bench` straight after, at the default log level, under `caffeinate`. A failing test run stops here. Rerun the guard of 26.3. | FR-8, FR-9, S-7, FR-50 |
| 28.3 | Record in §5: the prefill sweep and the two workloads against 0.4.2's rows; the thread sweep against 0.4.2's at every count; decode shown unchanged; peak memory; and the profile of 26.1 repeated on the 0.4.3 build, so that the share by operation is shown before and after and what is left on one thread (the packing and the output copy, for 0.4.4) is named. Say what the release is worth, and a negative result as one. | FR-51, FR-9, S-7 |
| 28.4 | Release note `docs/releases/0.4.3.md` and the README (status, version note, the equality rule). | Requirements §12 |
| 28.5 | Settle the SFD before the merge question: §6's rows written into the documents as the owner permits, the sfd-standard compliance review over both, every pin checked here and in the release note, and the owner's approval of the statuses. | G-14, G-16, G-24, G-25 |
| 28.6 | Owner's review of the rows and the note. Then **stop and ask** before merging or tagging `v0.4.3`. | Spec §16 |

**Exit check:** the 0.4.3 rows, including both sweeps, are in `results/benchmarks.jsonl` from a clean tree; the release note exists; both foundation documents are approved and pinned.

## 5. Measurements to record

Machine: the benchmark machine (Apple M4 Max). Baseline: 463 tests at 0.4.2; the 0.4.2 rows are in plan 0.4.2 §5 and release note 0.4.2.

**The opening profile of 2026-12-01** (task 26.1, first pass). A scratchpad program (`prof`, in `/tmp`, not in the repository): a copy of the 0.4.2 source (`f269191`) with an `Instant` timer around each operation's calls, accumulated per operation, release build, synthetic token ids, the benchmark machine at rest; a prompt is the mean of 5 calls after 2 warm-up calls, a decode step the mean of 64 steps. One pass only, so a cell is good to a few percent at best (task 26.1 repeats it). The product's packing and output copy are timed inside the product, and the product's arithmetic is its time less those two. Milliseconds per call, and the share of the call:

| Operation | 128 tokens, 1 thread | 128, 12 threads | 644 tokens, 1 thread | 644, 12 threads |
| --- | --- | --- | --- | --- |
| Total | 328.9 | 90.8 | 2749.0 | 582.5 |
| Products' arithmetic | 240.4 (73%) | 36.5 (40%) | 1349.3 (49%) | 170.9 (29%) |
| **Output copy (transposition)** | 27.3 (8%) | **28.8 (32%)** | 189.6 (7%) | **196.5 (34%)** |
| **Input packing** | 5.7 (2%) | **5.9 (6%)** | 30.9 (1%) | **31.8 (5%)** |
| Attention (threaded) | 41.0 (12%) | 6.0 (7%) | 1113.3 (41%) | 113.7 (20%) |
| **SiLU and multiply** | 6.5 (2%) | **6.7 (7%)** | 34.0 (1%) | **34.8 (6%)** |
| **Normalization** | 2.6 (1%) | **2.6 (3%)** | 12.1 (0.4%) | **12.8 (2%)** |
| **RoPE and cache append** | 2.5 (1%) | **2.4 (3%)** | 13.2 (0.5%) | **13.0 (2%)** |
| **Residual adds** | 0.4 | **0.4** | 1.7 | **1.8** |
| Other (the last position's unembedding, allocation) | 2.6 | 1.6 | 4.7 | 7.1 |

The rows in bold are on one thread at every count. At 12 threads they are **292 of 583 ms (50%)** at 644 tokens and **47 of 91 ms (51%)** at 128; the named operations alone (normalization, RoPE with the append, SiLU and multiply, adds) are **63 ms (11%)** and **12 ms (13%)**, and the packing with the output copy **228 ms (39%)** and **35 ms (38%)**. The products' arithmetic is 7.9× faster at 12 threads at 644 tokens (1349 to 171 ms) and the attention 9.8× (1113 to 114 ms), which is what leaves this work as half of the prompt. The output copy is a strided write of every product's result (about 400 MB of floats at 644 tokens, 30 layers); it takes 190 to 197 ms at any thread count, about 2 GB/s.

A decode step at 12 threads (ms per step; share of the step): after 32 tokens of context, 6.04 ms: the products 5.37 (89%), attention 0.43 (7%), normalization 0.023, RoPE and append 0.028, SiLU and multiply 0.063, adds 0.004 (the four together 0.12, **2.0%**), other 0.12. After 512 tokens, 7.57 ms: the products 5.40 (71%), attention 1.92 (25%), the same four 0.024, 0.037, 0.063 and 0.021 (**0.145, 1.9%**), other 0.11. Each is under a microsecond per call (60 normalizations, 30 RoPE pairs, 30 SiLU-multiplies and 60 adds a step). One sampling step on 49,152 synthetic logits (200 repetitions, a 512-token context): **0.10 ms** with greedy selection and **0.54 to 0.56 ms** with temperature 0.8, top-k 40, top-p 0.95 and a repetition penalty of 1.1. Decode is limited by the products' reading of the weights; this release cannot reach it.

Also seen, not in scope (Requirements §2.2): `rope_angles` recomputes a sine and a cosine for every frequency of every row, once for the query and once for the key, in every one of the 30 layers, though the table depends only on the position; at 644 tokens that is 38,640 tables where 644 would do. The profile lumps it with the cache append (2% of a prompt), so its share is not yet known.

**The profile repeated (task 26.1, done, 2026-12-01).** The same scratchpad with RoPE and the cache append timed apart (a timer per call inside the row loop), run four times at 1 thread and four at 12, each run its own process; a cell below is the median of the four runs, and the runs agree to 1% to 7% in every cell over 1 ms (the largest spreads were the first, cold run of each set). Milliseconds per call, and the share of the call, at 12 threads:

| Operation | 128 tokens | 644 tokens |
| --- | --- | --- |
| Total | 90.8 | 583.3 |
| Products' arithmetic | 36.3 (40%) | 169.9 (29%) |
| Output copy | 28.7 (32%) | 199.2 (34%) |
| Input packing | 5.9 (6%) | 31.6 (5%) |
| Attention | 6.1 (7%) | 113.6 (19%) |
| SiLU and multiply | 6.8 (7.4%) | 34.5 (5.9%) |
| Normalization | 2.6 (2.8%) | 13.1 (2.2%) |
| RoPE | 2.0 (2.2%) | 11.4 (2.0%) |
| Cache append | 0.37 (0.4%) | 1.5 (0.26%) |
| Residual adds | 0.39 (0.4%) | 1.9 (0.3%) |
| Other | 1.7 | 6.9 |

At 1 thread: 337.7 ms and 2816 ms in all; SiLU and multiply 6.8 and 34.5, normalization 2.6 and 13.1, RoPE 2.1 and 12.1, the append 0.32 and 1.6, the adds 0.37 and 1.8. The named operations are therefore **12.1 ms (13%)** and **62.4 ms (11%)** of a prompt at 12 threads, as the first pass found; **RoPE is 2.0% to 2.2% and the append under 0.5%**, so the append stays on the calling thread (task 27.3) and RoPE is what gets divided. A decode step is unchanged from the first pass (6.0 ms after 32 tokens and 7.5 ms after 512 at 12 threads; the four operations 0.12 to 0.14 ms; sampling 0.10 ms greedy and 0.55 ms with all four controls).

**The guard listing (task 26.3, done, 2026-12-01).** `/tmp/oxy-guard` (a scratch program, not in the repository) built against `v0.4.2` extracted with `git archive` into `/tmp/oxy-042`: for each of the 12 prompts, a digest (FNV-1a over the little-endian bytes of the f32 bits) of the last-position logits and of the all-position logits with the capture (embedding, every layer's output, final norm), and the ids of 32 greedy tokens and of 32 tokens seeded (temperature 0.8, top-k 40, top-p 0.95, penalty 1.1, seed 7); and on the instruct model a three-turn chat, greedy and seeded (temperature 0.7, top-k 40, top-p 0.9, penalty 1.1, seed 11), 48 tokens a turn, each turn's prompt-logits digest and reply ids. That is 54 lines, the 30 runs of ids among them. At 1 thread and at 12 the two listings are **identical**, as FR-43 says. They are kept in the scratchpad (`out/042.t1.txt`, `out/042.t12.txt`) and are what tasks 27.5 and 28.2 compare with.

**The hand-over measurement (task 27.2, 2026-12-01).** A scratchpad copy of the new source with a timing program: each divided operation against its plain form on the same data, in a loop (median of seven timings of many calls), at 2, 4, 8 and 12 threads, at 1 to 644 rows of the model's widths (normalization, the adds 576 values a row; RoPE the query's 9 heads and the key's 3 of 64; SiLU and multiply 1,536 values a row). Hot-loop figures, so the pass itself may differ; microseconds per call, plain against 4, 8 and 12 threads:

| Operation, values | Plain | 4 threads | 8 | 12 |
| --- | --- | --- | --- | --- |
| Normalization, 73,728 (128 rows) | 42.9 | 36.6 | 44.9 | 48.1 |
| Normalization, 147,456 (256) | 86.0 | 60.9 | 64.5 | 66.7 |
| Normalization, 370,944 (644) | 202 | 133 | 124 | 127 |
| RoPE (query), 147,456 (256 rows) | 70.7 | 59.5 | 67.1 | 73.3 |
| RoPE (query), 370,944 (644) | 193 | 140 | 155 | 140 |
| RoPE (key), 49,152 (256) | 62.0 | 43.9 | 53.4 | 52.7 |
| RoPE (key), 123,648 (644) | 167 | 85.3 | 107 | 95.0 |
| SiLU, 24,576 (16 rows) | 26.3 | 23.1 | 30.7 | 39.3 |
| SiLU, 49,152 (32) | 53.1 | 34.1 | 42.4 | 45.0 |
| SiLU, 98,304 (64) | 105 | 56.1 | 56.3 | 64.0 |
| SiLU, 989,184 (644) | 1059 | 468 | 337 | 489 |
| Multiply, 989,184 (644) | 92.5 | 263 | 274 | 435 |
| Residual add, 370,944 (644) | 29.7 | 107 | 119 | 122 |

The rule, fixed before reading the table: the smallest size on the grid from which the divided form is at least 10% faster than the plain one at 4, 8 and 12 threads and at every larger size measured. It gives **normalization 147,456 values, RoPE 370,944 (the key's rows pay from 49,152, the query's not until 644 rows, and the two are called together), SiLU 49,152**, and **no size at all for the multiply and the residual add**: one operation per value over a vector that is copied into the pool and back is slower at every size and count, up to 989,184 values (3 to 5 times slower at 644 rows). Those two stay on the calling thread, which is the negative result FR-49 names; the divided forms stay in the library, tested, with a threshold that no size reaches, so a later pool that does not copy can be measured again. At 12 threads a hand-over is dearer than at 8 (SiLU at 644 rows, 489 against 337 µs); the thresholds are set by the rule over all three counts, not by the best. Expected saving at 644 tokens, if the hot-loop figures held in the pass: SiLU 570 µs a layer, normalization 75 µs a call, RoPE about 50 µs, so about 25 ms of 583 ms (4%) at the outside.

**Pairing (task 27.4, 2026-12-01).** SiLU with the multiply in one hand-over against the pooled SiLU followed by the plain multiply, 49,152 to 989,184 values at 4, 8 and 12 threads: the joined form was 0% to 6% faster (989,184 values at 8 threads, 435 against 459 µs; 12 threads, 583 against 617), about 25 µs a layer and 0.1% of a prompt. The multiply is not worth a hand-over of its own and the join is not worth a function that does two things: **not built**; the numbers are for the owner's review (Specification §19).

**The gate (task 27.5, 2026-12-01).** The new forms in `prefill`. The guard listing of the new tree equals 0.4.2's, line for line, at 1 thread and at 12 (`diff` empty both times): the ids of the 30 runs, the digests of every prompt's last and all-position logits, the capture and every chat turn's prompt logits. `cargo test --no-fail-fast`: **469 passed, 0 failed** (463 at 0.4.2; six tests new, none changed). The harness table is 0.4.2's to the digit: worst logit error against the 64-bit reference 2.717e-4 (code and long, S-1's tolerance 1e-3), worst relative intermediate error 7.98e-6 (long), every prompt of every category passing S-1 to S-4, S-9 and S-11; as the output is bit-identical, it cannot differ. The five faults (`InterleavedRope`, `PerturbedLogit`, `NoFinalNorm`, `UnmaskedAttention`, `SkippedRows`, with `UnfinishedTile`) fail the harness as before, and a dropped range makes each divided operation differ from its plain form (`a_dropped_range_makes_every_divided_operation_differ`).

**The sweeps and the profile on the 0.4.3 build (tasks 28.2 and 28.3, 2026-12-01).** Commit `f872d96`, clean tree, version 0.4.3; `cargo test --no-fail-fast` first (**469 passed, 0 failed**), then `cargo bench` under `caffeinate`, one run, 50 rows appended to `results/benchmarks.jsonl` (9 minutes). The macOS version is 27.2.1 now and was 26.3 for 0.4.2's rows, so a few percent of drift is the machine's: the one-thread rows, which run the 0.4.2 code, are 1.7% to 2.5% slower. All figures are medians of 5 and are set out in the release note (`docs/releases/0.4.3.md`); the comparison with 0.4.2's last run (the 50 rows of 2026-11-11T18:48Z):

| | 0.4.2 | 0.4.3 | Change |
| --- | --- | --- | --- |
| Batched prompt at 12 threads, 32 / 67 / 128 / 512 / 644 tokens (ms) | 24.6 / 57.2 / 92.8 / 428.4 / 607.8 | 23.0 / 52.0 / 85.9 / 401.6 / 574.1 | −6.3% / −9.1% / −7.4% / −6.2% / −5.5% |
| One-token path, same lengths (control; untouched) | 180.7 / 388.2 / 774.0 / 3440 / 4410 | 179.4 / 384.6 / 772.1 / 3434 / 4412 | −0.9% to 0.0% |
| Workload, 32 tokens: prompt tok/s, first token ms, generation tok/s | 1248.5, 25.6, 156.9 | 1281.1, 25.0, 156.8 | +2.6%, −2.5%, −0.1% |
| Workload, 512 tokens | 1197.0, 427.7, 133.3 | 1266.2, 404.4, 132.7 | +5.8%, −5.5%, −0.4% |
| Peak memory | 811.9 MB | 812.4 and 813.0 MB | +0.1% |

Thread sweep, prompt at 128 / 644 tokens against 0.4.2: 1 thread +2.5% / +1.7% (drift), 2 −0.1% / −0.4%, 4 −1.5% / −1.2%, 8 **−11.7% / −5.7%**, 12 **−9.5% / −5.6%**, 16 −3.8% / −6.0%; decode after 32 and 512 tokens moved −2.9% to +2.2% at every count (the session's swing; the decode step is unchanged). The gain grows with the count because the operations are a fixed cost beside products and attention that shrink with it.

**The default thread count (task 28.1).** The rule picks **8**: decode after 512 tokens 7.169 ms at 8 threads and 7.393 at 12 (12 is 3.1% off, outside the 2% band), against 570.5 and 635.3 ms for the 644-token prompt (12 faster by 10%). 0.4.2's two runs gave 12 and 8 at the band's edge; this one is clear of it. **Not changed:** FR-44 and Specification §2 and §9, both approved, name 12; the change needs the owner's permission, so it is kept at 12 by the owner's decision of 2026-12-01 (plan §6), 8 having been one constant (`DEFAULT_THREADS`), three test constants and the documents' wording away, and the rows then taken again at the new default.

**The profile on the 0.4.3 build (task 28.3).** The scratchpad of 26.1 with the new forms timed; four runs per count, medians, the runs within 0% to 2% of each other except the first-run cells of cold small operations. At 12 threads, 128 / 644 tokens, ms (0.4.2 in brackets): total 87.2 (90.8) / 562.8 (583.3); SiLU with multiply 3.4 (6.8) / 19.9 (34.5); normalization 2.6 (2.6) / 9.6 (13.1); RoPE 2.1 (2.0) / 9.9 (11.4); residual adds 0.40 / 1.9 (unchanged); cache append 0.37 / 1.7 (unchanged); output copy 29.1 (33%) / 200.7 (36%); input packing 5.9 (7%) / 31.6 (6%). The named operations fell from 12.1 and 62.4 ms (13% and 11%) to 8.9 and 41.0 ms (10% and 7%). What is left on one thread, for 0.4.4: the output copy and the packing, 40% to 41% of a prompt. (In this profile the attention is timed twice by a leftover timer, so its row is left out; the benchmark does not carry the timers.) The one-thread profile is 0.4.2's within 1% to 3%: nothing divides at one thread.

**What the release is worth.** A batched prompt 5.5% to 9.1% shorter at the default thread count, 6% to 12% at 8 and 12 threads, nothing at 1 to 4, decode unchanged, output identical; inside the tenth the profile allowed, so not a negative result as a whole, with two of the five operations (multiply and add) a negative result on their own.

Filled in as the phases land.

## 6. Upstream feedback

Recorded here for the upstream owner; the approved documents are not edited from this plan without the owner's permission. This section is a permanent record.

| Raised | Upstream item | What and why |
| --- | --- | --- |
| Task 26.1 (the opening profile, 2026-12-01) | Requirements §2.1, §2.2, §13, FR-49 to FR-51; Specification §2, §4, §7, §12, §16 to §19 | The profile finds that the operations the 2026-11-12 decision named are 11% to 13% of a prompt at 12 threads and about 2% of a decode step, and that two single-thread costs it did not name, the input packing and the output copy, are 38% to 39% of a prompt. **Decided by the owner on 2026-12-01: scope A in 0.4.3, the packing and output copy in 0.4.4; written into Requirements 0.11 and Specification 0.9, both approved on 2026-12-01.** |
| Task 26.1 | Requirements §2.2 | RoPE recomputes its sine and cosine tables for every layer and for the query and the key alike. Deferred in the drafts as a technique of its own; its share, measured apart from the cache append's in task 26.1, is 2.0% to 2.2% of a prompt at 12 threads. **Absorbed in Requirements §2.2 (0.11): a technique of its own, entering by version bump.** |
| Task 27.2 | Specification §4, §19, §17; Requirements FR-49 | FR-49 and §4 name the multiply and the residual add among the divided operations and §19 expects one threshold. Measured: those two never repay a hand-over at any size (the pool copies each operand in and the result out), so they stay on the calling thread; the others have a threshold each (normalization 147,456 values, RoPE 370,944, SiLU 49,152; plan §5). **Approved by the owner on 2026-12-01 and absorbed in place into Specification 0.9 (§4, M19, §19), no version bump:** the multiply and the add are left serial as a negative result, and the three thresholds are given. FR-49's text allows it ("work too small to repay a hand-over stays on the calling thread"), so Requirements 0.11 is unchanged. |
| Task 27.4 | Specification §19 | The pairing of SiLU with the multiply saves 0% to 6% of those two operations, about 0.1% of a prompt; not built. **Approved by the owner on 2026-12-01 and absorbed in place into Specification 0.9 (§4, §19).** |
| Task 28.1 | Requirements FR-44; Specification §2, §9, §12 | The sweep's rule picks 8 threads on 0.4.3's rows (decode at 512 tokens 3.1% off the best at 12, outside the 2% band; 12's prompt at 644 tokens 10% faster). FR-44 and the Specification name 12. **Decided by the owner on 2026-12-01: the default stays 12; the machine's maximum was considered and rejected because 16 threads is slower than 12 here** (the lesser of the cores available and 12; 16 threads is slower than 12 on this machine, and the benchmark pins its count explicitly). Nothing to change in the approved documents. | FR-44 still reads "chosen by the release's thread sweep"; the owner chose on 2026-12-01 to leave the wording as it is.
| Task 28.3 | Requirements §2.2 | After 0.4.3 the packing and the output copy of the blocked product are 40% to 41% of a prompt at 12 threads, the largest single-thread cost left (0.4.4, by the owner's decision of 2026-12-01). RoPE's recomputed sine and cosine tables (2% of a prompt) remain a technique of their own. |
| Task 28.5 (compliance review of 2026-12-01, `sfd-standard`) | Requirements 0.11; Specification 0.9 | Both documents: header, pinned companions (0.11 and 0.9), charter, IDs (FR-49 to FR-51 continue the numbering; no minted prefixes), three scope tiers, Open Questions with resolvers and a resolved ledger, no stubs (the two empty "Feedback absorbed" sections are written), no routing violations: pass. Findings, all absorbed: (1) the feedback sections of both documents were placeholders (G-24, G-25): filled; (2) Specification §16 named macOS 26.3 for a machine now on 27.2.1: reworded; (3) Specification §19's two items and M19's wording described the plan before the measurement: moved to the resolved ledger and reworded; (4) FR-44 and Specification §2, §9 say the default is the sweep's choice, which 0.4.3's is not: the owner chose on 2026-12-01 to leave the wording as it is. Two departures from the standard, both the owner's: the documents' `approved` status was set at the owner's instruction of 2026-12-01 (the standard makes status the owner's act), and the in-place absorption without a version bump follows 0.4.1's and 0.4.2's precedent with the owner's permission (G-17 asks for a bump). |

## 7. Open Questions

None open. Resolved: the hand-over thresholds and the pairing of adjacent operations (Specification §19), approved by the owner on 2026-12-01 (§6); FR-44's wording against the kept default, left as it is by the owner on 2026-12-01.
