# Emberly Oxygen — Implementation Plan for Release 0.5.0

Dec 1, 2026 · @Wattanit

**Target release:** 0.5.0\
**Owner:** Wattanit\
**Built against:** Emberly Oxygen — Requirements 0.13 (upstream; approved on 2026-12-01), Emberly Oxygen — Technical Specification 0.11 (upstream; approved on 2026-12-01)

This is a living working document, not part of the SFD suite: it has no document version or status and is edited in place as work proceeds. It expands the Technical Specification's milestones M23 to M26 into five phases with ordered tasks and exit checks. It owns sequencing and task breakdown only; WHAT stays in the Requirements and HOW stays in the Specification, and every task cites the IDs it satisfies.

Phases are numbered on from 0.4.4's (Phases 29 to 31), so their to-do files in `docs/todo/` keep unique names.

**What this release is.** One technique: int8 weights (FR-55 to FR-59). Every weight matrix, including the tied embedding table, is quantized at load to signed 8-bit integers in blocks of 32 input values with one f32 scale per block (the **default**, Specification §3; the first phase measures it, §7); the products read the integers and apply the scales in the kernel. Activations, norms and the KV cache stay f32. The 32-bit mode stays the default and its output is identical to 0.4.4's (FR-56). This is the first lossy release: the int8 mode is judged by measured deviation per category (S-12), not by S-1 to S-4.

## 1. Working rules

All of 0.4.4's rules hold. The ones this release leans on, and what it adds:

- **Phase order is fixed.** Phase 33 does not start until Phase 32's exit check passes; 34 not until 33's; 35 not until 34's; 36 not until 35's.
- **The 32-bit mode is not touched.** Every existing test passes unchanged, and the guard listing of 0.4.4 (task 32.3) is equal at 1 and at the default thread count after every phase that changes code. A difference is a defect, not a finding (FR-56).
- **One technique only.** No SIMD intrinsics, `unsafe`, 4-bit, quantized activations or quantized KV cache (Requirements §2.2). A blocked quantized prompt kernel is built only if the simple one measurably regresses the prompt against 0.4.4 (Specification §19), and as its own task.
- **Tests before code.** Each new unit is given tests first, seen to fail before the code exists. The quantization fault `WrongScale` is added with the thresholds in Phase 35 (Specification §17).
- **The thresholds of S-12 are the owner's.** The plan measures and reports; it sets none. Until the owner sets them (task 35.3) the int8 group judges nothing (S-12).
- **Block size 32 is the default, recorded as one.** Task 32.2 measures 32 against a whole row; the plan keeps 32 unless the owner decides otherwise on the measurement (§9).
- **One phase, one commit,** with a body paragraph and **no attribution line** (the owner's standing rule). Docs-only commits carry the `[docs]` prefix. Each phase ends with a passing `cargo test --no-fail-fast` whose whole summary is read.
- **Every test names the HC, FR or S item it verifies** (Specification §17).
- **No new Rust or Python dependency** (Specification §15). The oracle and the fixtures are not touched.
- **Throwaway scripts and profiles stay out of the repository;** their results go in §7 with how they were produced.
- **Approved documents are not edited without the owner's permission.** What the work finds goes in §8.
- **The SFD is settled before any merge** (task 36.5).
- **Work happens on `release/0.5.0`.** Nothing is pushed, tagged or merged to `develop` or `main` without the owner's explicit order at that moment.

## 2. Phase 32 — The opening profile, the block-size measurement and the guard (before M23)

**Proves:** where a decode step and a prompt spend their time on the 0.4.4 build, what block size 32 costs against a whole row in deviation and in speed, and that 0.4.4's exact output is recorded before anything changes. **Satisfies:** FR-59, FR-56, Specification §19.

| # | Task | Cites |
| --- | --- | --- |
| 32.1 | The opening profile on the 0.4.4 build (a scratchpad copy of the source with timers, not in the repository), at 1 and 12 threads: a decode step after 32 and 512 tokens and a prompt of 128 and 644 tokens, share by operation (the five product shapes and the unembedding, attention, the small operations, sampling). Each cell repeated until stable to a few percent. Recorded in §7. | FR-59 |
| 32.2 | The block-size measurement, in a scratchpad: quantize the model's weights with blocks of 32 and with a whole row, and measure for each the weights' error against the f32 values, the logit error and the top-1 match over the prompt set against the 64-bit fixtures, and a plain scalar quantized `matvec` at the model's shapes. Recorded in §7; 32 stays the default unless the owner decides otherwise (§9). | FR-55, Spec §3, §19 |
| 32.3 | On the unchanged 0.4.4 build, record the guard listing in the scratchpad (the program of plan 0.4.3 task 26.3: the ids of the 30 runs and a digest of the bits of the last logits, the all-position logits with the capture and every chat turn, at 1 and at the default thread count). It is the 0.4.4 reference for every later phase. | FR-56 |
| 32.4 | Record in §7 the baseline for the memory and the load time of the 0.4.4 build (peak memory, the weights' size in memory, the load time), the figures FR-59 compares against. | FR-59 |

**Exit check:** §7 holds the profile and the block-size measurement; the guard listing exists; the owner has seen the measurement and kept or changed the block size.

## 3. Phase 33 — The quantizer and the loader (M23)

**Proves:** the quantizer is right on hand-computed blocks, the model loads in the int8 format without keeping the 32-bit matrices, and the 32-bit mode is untouched. **Satisfies:** FR-55, FR-56, HC-1.

| # | Task | Cites |
| --- | --- | --- |
| 33.1 | Tests first: the quantizer on a block with `amax = 0`, a block whose largest value maps to ±127, a tie at 0.5, a negative value, one outlier among small values; every represented value within `scale / 2`; a tensor whose `in` is not a multiple of 32 is rejected naming it; two loads give identical bytes. | FR-55, Spec §4, §17 |
| 33.2 | `QTensor` and the quantizer in the library (Specification §3, §4). | FR-55, HC-1 |
| 33.3 | `WeightFormat` and `Model::load` with `Int8`: each matrix widened, quantized and its f32 copy dropped before the next is read; the weights hold all-`Tensor` or all-`QTensor` matrices. The embedding lookup dequantizes its row. Tests first on the tiny model. | FR-55, Spec §5 |
| 33.4 | Measure the weights' size in memory, the peak memory and the load time in the int8 format; record in §7. | FR-59 |
| 33.5 | Run the guard of 32.3: every id and digest equal at 1 and at the default count. `cargo test --no-fail-fast`, whole summary read. | FR-56 |

**Exit check:** the quantizer tests pass; the int8 model loads; the guard is identical to 0.4.4's; no existing test changed.

## 4. Phase 34 — The int8 products and the forward pass (M24)

**Proves:** the quantized products equal their scalar definition exactly at every shape and thread count, and the forward pass runs end to end in the int8 mode. **Satisfies:** FR-55, FR-57, FR-43, HC-1.

| # | Task | Cites |
| --- | --- | --- |
| 34.1 | Tests first: quantized `matvec` and `matmul` equal the plain scalar definition of Specification §4 exactly at the model's shapes, at shapes that divide nothing, at lengths 31 to 33 and 32, at thread counts 1, 2, 3, 4, 7 and 16, on both sides of the hand-over threshold. | FR-57, Spec §17 |
| 34.2 | The quantized `matvec` (decode, the unembedding at one position) with the fixed order of Specification §4, on the pool by output element. | FR-55, FR-57, FR-43 |
| 34.3 | The quantized `matmul` (weight row outermost, as 0.4.0's) for `prefill`, on the pool; the forward pass chooses by the weights' type. | FR-55, FR-57 |
| 34.4 | Measure the quantized `matvec` and `matmul` at the model's shapes against 0.4.4's f32 kernels, and set the hand-over thresholds by the rule of plan 0.4.4 §5; record in §7 and decide with the owner whether the prompt regressed enough to need a blocked quantized kernel (Specification §19). If so it is task 34.5, with its own tests first; if not, 34.5 is struck with the reason. | FR-59, Spec §19 |
| 34.5 | (Only if 34.4 says so.) A blocked quantized `matmul`, with the same element definition. | FR-57, Spec §19 |
| 34.6 | Run the guard of 32.3 (32-bit mode identical), then the thread-count test in the int8 mode with bound 0 and `cargo test --no-fail-fast`, whole summary read. | FR-56, FR-57 |

**Exit check:** every quantized product equals its definition exactly at every tested shape and count; the int8 mode generates; the guard is identical to 0.4.4's; no existing test changed.

## 5. Phase 35 — The deviation gate (M25)

**Proves:** the int8 mode is judged per category against the 64-bit reference with thresholds the owner set from measurement, and that its gate can fail. **Satisfies:** FR-58, S-12, S-5, HC-4.

| # | Task | Cites |
| --- | --- | --- |
| 35.1 | Tests first: the harness's int8 group reports, per prompt and category, the largest logit error, the top-1 match share and the first departure of the greedy continuation, with the 32-bit mode's values beside them. | FR-58, Spec §11 |
| 35.2 | The int8 group in the harness; run it over every category and record the table in §7. | FR-58, S-12 |
| 35.3 | **Stop.** The owner sets the thresholds of S-12 from the table (per category if they wish), by the rule used for S-1. They enter the Requirements by version bump only with the owner's permission (§8). | S-12, Requirements §13 |
| 35.4 | `Fault::WrongScale` (one block's scale in one layer doubled) and its test: the harness must fail on it with the thresholds set. | FR-58, Spec §17 |
| 35.5 | `cargo test --no-fail-fast`, whole summary read; all existing faults still fail the harness; the guard of 32.3 identical. | FR-56, HC-4 |

**Exit check:** the table is recorded; the owner has set the thresholds; every category passes S-12; `WrongScale` fails the harness; the guard is identical.

## 6. Phase 36 — The sweeps and the release (M26)

**Proves:** what 8-bit weights are worth against 0.4.4 and what they cost in deviation. **Satisfies:** FR-59, FR-8, FR-9, S-7, HC-4.

| # | Task | Cites |
| --- | --- | --- |
| 36.1 | Bump the workspace version to 0.5.0 and confirm a clean tree (its own commit, so the rows are recorded from a clean tree at a commit that names the version). | Spec §12, §16 |
| 36.2 | Run `cargo test --no-fail-fast`, then `cargo bench` for both modes, at the default log level, under `caffeinate`: the two workloads, the prefill sweep, the decode group and the thread sweep with the `weights` field, against 0.4.4's rows. A failing test run stops here. Rerun the guard. | FR-59, FR-9, S-7 |
| 36.3 | Record in §7: the rows against 0.4.4's, peak memory, the load time, the weights' size, and the profile of 32.1 repeated on the 0.5.0 build; say what the release is worth and what it cost in deviation; a negative result as one. | FR-59, S-7 |
| 36.4 | Release note `docs/releases/0.5.0.md` and the README (status, the weight option, speed and memory figures, the deviation, the equality rule of the 32-bit mode). | Requirements §12 |
| 36.5 | Settle the SFD before the merge question: this plan's §8 rows written into the documents as the owner permits, the sfd-standard compliance review over both, every pin checked here and in the release note, and the owner's approval of the statuses. | G-14, G-16, G-24, G-25 |
| 36.6 | Owner's review of the rows and the note. Then **stop and ask** before merging or tagging `v0.5.0`. | Spec §16 |

**Exit check:** §7 holds the rows and the profile; the note and README exist; the owner has reviewed them.

## 7. Measurements and decisions

Filled in as the phases land. Decisions so far:

- **Scope (owner, 2026-12-01):** int8 alone; quantized at load; every matrix including the tied embedding table; the 32-bit mode kept as the default.
- **Block size: default 32.** Recorded as a default, not a decision: task 32.2 measures it against a whole row and the owner may change it.
- **Thresholds of S-12: not set** (task 35.3).

## 8. Upstream feedback

Recorded here for the upstream owner; the approved documents are not edited from this plan without the owner's permission. This section is a permanent record.

| Raised | Upstream item | What and why |
| --- | --- | --- |
| None yet | | |

## 9. Open Questions

Open: the block size (task 32.2), the thresholds of S-12 (task 35.3), whether the prompt needs a blocked quantized kernel (task 34.4), the hand-over thresholds (task 34.4). All four are the owner's, from the plan's measurements.
