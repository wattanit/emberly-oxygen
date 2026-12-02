# Emberly Oxygen — Implementation Plan for Release 0.5.0

Dec 1, 2026 · @Wattanit

**Target release:** 0.5.0\
**Owner:** Wattanit\
**Built against:** Emberly Oxygen — Requirements 0.13 (upstream; approved on 2026-12-01; 0.14, approved on 2026-12-02, enters the S-12 thresholds), Emberly Oxygen — Technical Specification 0.11 (upstream; approved on 2026-12-01, edited in place three times with the owner's permission, §8)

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
| 34.6 | The `--weights <f32\|int8>` option on `generate` and `chat` (Specification §9, FR-55): it maps onto `WeightFormat`, defaults to `f32`, a bad value is rejected with exit code 1 naming the option and the value, and `--stats` names the format. Tests first in the CLI package. | FR-55, Spec §9 |
| 34.7 | Run the guard of 32.3 (32-bit mode identical), then the thread-count test in the int8 mode with bound 0 and `cargo test --no-fail-fast`, whole summary read. | FR-56, FR-57 |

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
| 36.0 | (Added; the plan had no task for it.) The benchmark program records `weights` on every row and runs the weight-dependent groups (workloads, prefill, thread sweep) with `--weights int8`, reporting the weights' size as `weight_bytes`; the kernel and sampling groups are recorded by the f32 run only. Test first: a row names its weight format. | FR-59, Spec §12 |
| 36.1 | Bump the workspace version to 0.5.0 and confirm a clean tree (its own commit, so the rows are recorded from a clean tree at a commit that names the version). | Spec §12, §16 |
| 36.2 | Run `cargo test --no-fail-fast`, then `cargo bench` for both modes, at the default log level, under `caffeinate`: the two workloads, the prefill sweep, the decode group and the thread sweep with the `weights` field, against 0.4.4's rows. A failing test run stops here. Rerun the guard. | FR-59, FR-9, S-7 |
| 36.3 | Record in §7: the rows against 0.4.4's, peak memory, the load time, the weights' size, and the profile of 32.1 repeated on the 0.5.0 build; say what the release is worth and what it cost in deviation; a negative result as one. | FR-59, S-7 |
| 36.4 | Release note `docs/releases/0.5.0.md` and the README (status, the weight option, speed and memory figures, the deviation, the equality rule of the 32-bit mode). | Requirements §12 |
| 36.5 | Settle the SFD before the merge question: this plan's §8 rows written into the documents as the owner permits, the sfd-standard compliance review over both, every pin checked here and in the release note, and the owner's approval of the statuses. | G-14, G-16, G-24, G-25 |
| 36.6 | Owner's review of the rows and the note. Then **stop and ask** before merging or tagging `v0.5.0`. | Spec §16 |

**Exit check:** §7 holds the rows and the profile; the note and README exist; the owner has reviewed them.

## 7. Measurements and decisions

Filled in as the phases land. All scratchpads are outside the repository (`/tmp/oxy-prof5`, `/tmp/oxy-fq`, `/tmp/oxy-qbench`, `/tmp/oxy-guard-05`); machine: Apple M4 Max (12 performance cores used), macOS, release builds, commit `5fe4344` (the 0.4.4 code, unchanged).

### Phase 32 (2026-12-01)

**The guard listing (task 32.3).** The program of plan 0.4.3 task 26.3 (`/tmp/oxy-guard-05`) on the 0.4.4 build: 54 lines (12 prompts × last-logits, all-logits with capture, greedy and seeded ids; chat turns greedy and seeded), at 1 and at 12 threads, saved as `out/ref044.t1.txt` and `out/ref044.t12.txt`. Both are equal, byte for byte, to the listings recorded at the end of release 0.4.4. They are the reference for every later phase.

**The opening profile (task 32.1)**, share of the step or prompt by operation, one run's median of the repeats (`/tmp/oxy-prof5`, timers in a copy of the source). The remainder is norms, RoPE, SiLU, residuals, cache append and embedding.

| | 1 thread | | | | 12 threads | | | |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| | decode @32 | decode @512 | prompt 128 | prompt 644 | decode @32 | decode @512 | prompt 128 | prompt 644 |
| Total (ms) | 8.18 | 11.97 | 338 | 2811 | 5.77 | 7.26 | 60.6 | 343 |
| key, value (192×576) | 4.7% | 3.3% | 5.2% | 3.6% | 7.1% | 5.4% | 10.1% | 6.1% |
| query, output (576×576) | 14.2% | 9.8% | 14.6% | 10.6% | 21.3% | 17.4% | 16.8% | 11.5% |
| gate, up (1536×576) | 37.7% | 26.0% | 43.7% | 29.1% | 36.9% | 29.3% | 29.8% | 25.2% |
| down (576×1536) | 18.2% | 12.6% | 19.5% | 13.2% | 18.5% | 14.6% | 16.9% | 14.5% |
| unembedding (49152×576) | 20.1% | 13.8% | 0.5% | 0.1% | 7.4% | 5.9% | 0.8% | 0.2% |
| attention | 3.4% | 33.1% | 12.8% | 41.1% | 4.6% | 23.4% | 9.5% | 32.3% |
| remainder | 1.7% | 1.3% | 3.8% | 2.3% | 4.2% | 4.0% | 16.1% | 10.3% |

The weight products (the five shapes and the unembedding) are 95% of a decode step after 32 tokens and 66% after 512 at one thread, and 91% and 73% at twelve; attention (f32, not touched by this release) is a third of a step at 512 tokens at one thread. Quantizing the weights can therefore change at most those shares of a step, and the unembedding, which the owner chose to quantize, is a fifth of a short step at one thread. At twelve threads the small products (key and value 0.41 ms, query and output 1.2 ms) are already near the hand-over's cost, so a smaller weight read gains less there. The one-thread decode step reads about 538 MB in 8.2 ms (66 GB/s, one core's ceiling), as in plan 0.4.1 §5.

**The block-size measurement (task 32.2)**, two parts.

*Deviation* (`/tmp/oxy-fq`: the weights quantized and dequantized back to f32 at load in a copy of the source, so the existing engine and the 64-bit fixtures judge them; every matrix including the embedding table; the rule of Specification §4: `scale = amax / 127`, round half away from zero). Over the 12 prompts, per category; the first-token position is shown separately because it dominates the largest error:

| Block | Largest logit error, all positions | Largest, positions after the first | Median per-position error | Top-1 match, outside near-ties | Greedy continuations departing before 32 tokens |
| --- | --- | --- | --- | --- | --- |
| 16 | 4.6 to 7.8 | 0.87 to 2.47 | 0.41 to 0.50 | 94.2% to 98.4% | 9 of 12 |
| **32 (default)** | 6.4 to 8.5 | 1.08 to 2.94 | 0.45 to 0.55 | 97.5% to 98.1% | 5 of 12 |
| 64 | 7.8 to 10.4 | 1.28 to 3.52 | 0.58 to 0.69 | 94.4% to 98.1% | 7 of 12 |
| whole row | 9.7 to 12.1 | 1.99 to 4.95 | 0.75 to 0.93 | 94.2% to 97.7% | 9 of 12 |

(Ranges are over the five categories; the unquantized engine gives 0 and 100% and no departures.) Quantizing the embedding table too adds about 0.09 to the median logit error (0.37 to 0.46 at block 32). The thresholds of S-1 (1e-3) are exceeded by three to four orders of magnitude at every block size, as expected for a lossy format. A whole row is twice as far from the reference as blocks of 32; 16 and 32 are close in error (16 is lower by about 0.05 in the median, but more continuations depart, 9 against 5, a count too small to rank them), and 16 costs 12.5% of extra scale bytes (1.25 bytes a value against 1.125).

*Speed* (`/tmp/oxy-qbench`: scalar kernels at the model's shapes, one thread, best of seven; f32 is 0.4.4's 16-lane unfused dot). The kernel of Specification §4 as written (16 lanes per block, the lanes added to one another in every block, the scale applied to the block's sum) is **4 to 5 times slower than f32** (0.19x to 0.24x), because the horizontal sum per 32 values defeats the vectorizer; a per-row scale with 16 lanes is 0.9x to 1.2x. Variants that keep the lanes across blocks and apply each block's scale lane-wise reach 0.71x to 0.91x of f32 (variant D: two multiplies and two adds per lane per block, unfused, on fixed-size arrays; 49152×576: 2.12 ms against 1.60). Converting an `i8` to `f32` costs about as many vector operations as the f32 read costs in time, so at one core int8 reads a quarter of the bytes but runs at about f32's speed or below; the gain is where memory is the limit, which is several cores: the 49152×576 product on 1, 2, 4, 8 and 12 scoped threads (thread creation included) took int8 0.82x, 0.79x, 1.25x, 1.53x and 1.56x of f32's speed.

**Decisions and expectations from 32.2.**
- Block size: **32 stays** as the default (§9): half the deviation of a whole row for 1/8 extra bytes, and 16 gains little.
- The summation order of Specification §4 must change before Phase 34 (variant D above), or the release is a 4× to 5× decode regression; this is raised in §8 for the owner's permission.
- Expect decode at one thread to be a negative result (about 0.7× to 0.9× of f32), a gain at 4 or more threads (the best seen 1.6× on the largest product), and the weights in memory about 3.6× smaller; the prompt is untested (the weight row is converted once per input in the simple `matmul`, so a conversion into an f32 row scratch, shared by all inputs, is the first thing 34.4 tries).
- The largest logit error is a poor judge: the first prompt position gives 6.4 to 8.5 while every later position gives under 3 (§8).

**The baseline for memory and load (task 32.4).** On the 0.4.4 build, `generate --stats`, three runs: model load 0.063 to 0.079 s, peak resident set 812.8 MB, peak memory footprint 563.7 MB (about 538 MB of f32 weights plus the engine's buffers).

### Phase 33 (2026-12-01)

**What was built.** `quant.rs`: `QTensor` (int8 values in the published order, one f32 scale per 32 input values, shared by `Arc` like `Tensor`) and `QTensor::quantize` by the rule of Specification §4 (rejects a vector, an input length that is not a multiple of 32, and a non-finite value, with an error). `weights.rs`: `Weights` and `LayerWeights` take a matrix type with the f32 `Tensor` as default, so every existing use is unchanged; `QWeights` is the same struct over `QTensor`, bound by `QWeights::bind_quantized`, which converts each matrix as it is read and drops its f32 copy before the next (a rejection names the tensor; the checks of FR-12 are shared). `model.rs`: `WeightFormat` (`F32` default, `Int8`), `Model::load_with_format`, `weight_format()` and `weight_bytes()`; the model holds `ModelWeights::F32` or `::Int8`, never both, and the load event names the format. An int8 model loads and measures but its `step` and `prefill` return an `Unsupported` error until Phase 34.

**Tests (task 33.1, 33.3).** 14 new tests: nine on the quantizer (a zero block, the largest value mapped to ±127, ties away from zero in both signs, an outlier costing only its own block, every value within half a scale, the layout, determinism, rejections, the embedding row), three on binding (shapes and scale counts on a tiny model whose lengths are multiples of 32, rejections naming the tensor in the int8 format, the real model bound twice with equal results), two on the model (about a quarter of the f32 bytes, the format named in the log). Honest note on the order: the quantizer's tests were written together with its code and not seen failing before it; to make up for it, two faults were put into the code afterwards (`floor` for `round`, then a scale of `amax / 128`) and the tests failed on both (four failures each), then the code was restored.

**Measured (task 33.4)**, release build, one thread, the 135M base model; `/tmp/oxy-load`.

| | f32 | int8 | Change |
| --- | --- | --- | --- |
| Weights in memory | 538.1 MB | 151.4 MB | −71.9% (0.281 of the f32's) |
| Load time | 0.04 to 0.06 s | 0.27 s (three runs: 0.268 to 0.270) | +0.21 s, the quantizing on one thread |
| Peak resident set | 811.9 MB | 544.8 MB | −33% |
| Peak memory footprint | 542.2 MB | 275.0 MB | −49% |

The resident set still holds the mapped file's pages (about 270 MB of bf16 read during the load), which the footprint does not count; the weights themselves are 3.6 times smaller. The transient above the quantized weights is one f32 tensor at a time (the largest, the embedding table, is 113 MB), as Specification §5 says.

**The gate (task 33.5).** The guard of 32.3 on the new tree: equal to the 0.4.4 reference, byte for byte, at 1 and at 12 threads. `cargo test --no-fail-fast`: **489 passed, 0 failed** (475 at 0.4.4; 14 tests new, none changed).

### Decisions so far

- **Scope (owner, 2026-12-01):** int8 alone; quantized at load; every matrix including the tied embedding table; the 32-bit mode kept as the default.
- **Block size: default 32.** Recorded as a default, not a decision: kept after the measurement of task 32.2 (above); the owner may change it.
- **Thresholds of S-12: not set** (task 35.3).

### Phase 34 — The int8 products and the forward pass

Commit of this phase; machine and builds as above (release, 12 performance cores). Time per run is the best of 5 through `generate --stats`; the 761-token prompt is a repeated English sentence, and the long-context decode is the second token after it.

**The kernel and the tests.** `crates/oxygen/src/qops.rs` holds `q_dot` (the order of Specification §4 as edited on 2026-12-01: 16 lane accumulators across the blocks, each block's scale applied lane-wise, unfused), `q_matvec`, `q_matmul` and their pooled forms. The scalar definition is written out in the tests and the quantized products equal it exactly (bit for bit) at the model's shapes and nine odd ones, at 1, 2, 3, 4, 7 and 16 threads, on both sides of the hand-over threshold, and at 1, 2, 7, 16 and 17 inputs. Test-first order held this time: the tests were written against `todo!()` stubs and seen failing (5 of 6) before the kernel. Changing the block accumulation to a fused multiply-add makes 3 of the 6 fail, so the tests do see the order. Lengths 31 and 33 cannot be built, since the quantizer only takes whole blocks of 32 and rejects other lengths (Spec §4); the tests cover 32, 64, 96, 192, 576 and 1536 instead. The forward pass is one generic function over a `Matrix` trait (the f32 `Tensor` and the int8 `QTensor`), so the two modes share every other line. In the int8 mode the real model's logits are identical at 1, 2, 3, 7 and 16 threads and the one-token and the batched paths agree exactly with each other (bound 0).

**Speed against f32, same build** (decode, tokens per second after the first):

| Threads | Short context, f32 | int8 | int8 / f32 | Long context, f32 | int8 | int8 / f32 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 117.31 | 91.92 | 0.78 | 70.09 | 60.38 | 0.86 |
| 4 | 167.16 | 164.32 | 0.98 | 115.50 | 118.34 | 1.02 |
| 8 | 172.70 | 165.82 | 0.96 | 122.56 | 124.06 | 1.01 |
| 12 | 163.20 | 154.34 | 0.95 | 121.56 | 117.44 | 0.97 |

Decode is at parity at 4 to 12 threads and 14 to 22% slower at one. The kernel-level 1.25 to 1.56× of §7's Phase 32 table does not show in a whole step: attention, the norms and the pool's hand-overs are the same in both modes and the 135M model's f32 weights are not far from what the memory system supplies to 4 or more cores.

**The prompt** (761 tokens, time to first token, seconds):

| Threads | f32 | int8, row-outermost loop | int8, groups of 4 inputs | int8 / f32 |
| --- | --- | --- | --- | --- |
| 1 | 3.74 | 7.80 | 6.08 | 1.63 |
| 4 | 1.11 | 2.39 | — | — |
| 12 | 0.44 | 1.08 | 0.85 | 1.92 |

The simple loop is 2.1 to 2.3× slower than f32's blocked kernel. The owner chose to build a blocked quantized kernel (task 34.5). What was built: a weight row against a group of 4 inputs, each block converted from int8 once and shared, every input keeping its own accumulators in the order of §4 (so every test above is unchanged). It brings the prompt to 1.6 to 1.9× of f32's. Tried and not kept: groups of 8 and 16 inputs (no gain, 6.3 and 6.4 s at one thread), two weight rows by four inputs per tile (6.3 s, slightly worse), and a fused multiply-add in the block sums (5.5 s, 9% faster, but a different order from §4 and not worth a second change). The remaining cost is the instruction count of the unfused order: about 20 vector operations per block of 32 products per input against the f32 blocked kernel's 8 fused ones. **The prompt in the int8 mode stays about 1.6 to 1.9× slower than f32 at the same thread count; this is a recorded result, to be reported in the release note (FR-59).** Hand-over thresholds: kept at the f32 value, 500,000 multiply-adds, not re-tuned (the end-to-end rows above show no thread-count at which int8 decode falls behind by more than the one-thread cost); re-tuning is left to the benchmark of Phase 36.

**The 1.7B model** (`smollm2-1.7b-instruct`, hidden 2048, 24 layers; measured on the owner's request on 2026-12-01 with the Phase 34 build, best of 3, `generate --stats`, 32 new tokens from an 11-token prompt, and a 761-token prompt for the time to first token; scratch script `/tmp/bench17.sh`). The 135M model's decode was at parity; here, where the weights are 6.9 GB in f32, the memory system is the limit and int8 wins at 8 and 12 threads.

| Threads | Decode f32 (tokens/s) | Decode int8 | int8 / f32 | Prompt f32 (s) | Prompt int8 (s) | int8 / f32 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 10.64 | 7.93 | 0.75 | 34.49 | 69.08 | 2.00× slower |
| 4 | 32.39 | 28.22 | 0.87 | 10.27 | 20.36 | 1.98× slower |
| 8 | 29.77 | 46.72 | 1.57 | 5.35 | 12.38 | 2.32× slower |
| 12 | 34.58 | 57.24 | 1.66 | 4.01 | 9.60 | 2.39× slower |

Memory and load: peak footprint 6.90 GB in f32 against 2.45 GB in int8 (−65%); load 0.52 s against 3.6 s. So on the larger model int8 is the faster decoder at 8 or more threads and a third of the memory, and the prompt is about 2 to 2.4× slower. Deviation on this model has not been measured (the oracle fixtures are for the 135M model); that is a gap to state in the release note.

**The option.** `--weights <f32|int8>` on `generate` and `chat`, default `f32`; a bad value (`fp16`, `INT8`, `4bit`, empty) is an error exit with code 1 naming the option and the value, before the model is loaded; `--stats` prints a `weights:` line naming the format.

**The guard.** The listing of task 32.3 is byte-identical to the 0.4.4 reference at 1 and 12 threads. `cargo test --no-fail-fast`: 500 passed, 0 failed (489 before, 11 new: 6 in `qops`, 2 in `model`, 3 in the CLI package); no existing test changed.

### Phase 35 — The deviation gate

Harness: `crates/oxygen/tests/int8_deviation.rs` and `common/deviation.rs` (13 unit tests, written first against stubs and seen failing, then the code). The group loads the 135M model in each weight format at 4 threads and measures every prompt against the 64-bit fixtures; the f32 mode is exactly the 0.4.4 engine, so its row is the rounding floor. "Median" is the median of the per-position largest logit error over all of a category's positions; "after 1st" is the largest error at any position but each prompt's first; top-1 is the share of positions the reference does not mark as near-ties; "first" is the earliest greedy departure in the category.

**The first measurement (task 35.2), int8 against the 64-bit reference, with real quantized weights** (it agrees with Phase 32's fake-quantized figures, 6.4 to 8.5 and 5 of 12 prompts departing):

| Category | Prompts | Largest error | After the first position | Median | Top-1 match | Prompts departed | Earliest departure (index) | f32 mode: largest error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| english | 2 | 7.205 | 1.077 | 0.460 | 97.8% | 1 of 2 | 27 | 0.000 |
| thai | 2 | 6.396 | 2.941 | 0.464 | 97.8% | 2 of 2 | 7 | 0.000 |
| code | 3 | 7.701 | 1.177 | 0.545 | 98.1% | 0 of 3 | none | 0.000 |
| utf8-split | 2 | 8.453 | 1.328 | 0.449 | 97.5% | 1 of 2 | 11 | 0.000 |
| long | 3 | 6.494 | 1.175 | 0.479 | 98.0% | 1 of 3 | 28 | 0.000 |

(The f32 mode's figures are below 5e-4 everywhere; they print as 0.000 and 100% top-1 with no departures.)

**What a scale fault looks like (probe, not kept).** Specification §17 defines `WrongScale` as one block's scale doubled in one layer. Measured on the middle layer's `down_proj`:

| Fault | Largest error | Median | Top-1 match | Earliest departure |
| --- | --- | --- | --- | --- |
| One quantization block (as §17 reads) | 6.4 to 8.5 (as without it) | 0.449 to 0.547 | 97.5 to 98.1% | as without it |
| One row's blocks (one output) | 6.4 to 8.5 | 0.451 to 0.558 | 97.5 to 98.6% | as without it |
| Every scale of the matrix doubled | 7.3 to 15.8 | 2.57 to 4.30 | 80.9 to 90.1% | 0 to 6 |

One doubled block changes the table by less than the quantization's own noise in every column, so no threshold the int8 mode itself passes can fail it. A matrix's worth of doubled scales is plain in the median and the top-1 share and clearly separated from the baseline there; the largest error alone would miss it in two categories.

**The owner's decisions of 2026-12-02 (task 35.3).** Thresholds of S-12, one set for every category, by the rule used for S-1 (about twice the worst measured): median error at most 1.1 (worst 0.545), top-1 match at least 95% (worst 97.5%), largest error after the first position at most 6 (worst 2.94), largest error at most 20 (worst 8.45); the greedy departure is reported and not judged. They are in `tests/int8_deviation.rs`; every category passes them. `WrongScale` is defined as every scale of the middle layer's `down_proj` doubled; Specification 0.11 §17 was edited in place on the owner's permission. With the thresholds, the faulted int8 mode fails all 5 categories on the median error and the top-1 share, and the unfaulted one passes (`a_wrong_scale_fails_every_category`).

**The gate.** `cargo test --no-fail-fast`: 515 passed, 0 failed (500 before, 15 new: 13 unit tests, the harness and the fault test); no existing test changed and every earlier fault still fails its control. The guard listing of 32.3 is byte-identical to 0.4.4's at 1 and 12 threads.

### Phase 36 — The sweeps and the release

Machine: Apple M4 Max, macOS 27.2.1. Commit `ab41497` (version 0.5.0, clean tree), straight after `cargo test --no-fail-fast` gave 516 passed, 0 failed. `cargo bench --bench benchmarks -- --dry-run` for the f32 mode and again with `--weights int8`, under `caffeinate`, rows appended afterwards from the saved output (the harness's own append would have made the tree dirty before the second mode's run; the commit and `dirty: false` on every row are those of the run). The guard listing of 32.3 is byte-identical to 0.4.4's at 1 and 12 threads. All figures are medians of 5 recorded runs after 1 warm-up (S-7).

**One measurement was disturbed and was repeated.** In the first int8 run the prefill group's 644-token batched row read 1,084.6 ms (min 1,073.7, max 1,178.9); the same prompt took 712 ms in that run's own thread sweep at 12 threads and 681 to 713 ms in three standalone runs of the prefill group, and the 512-token row was 8% high (562 against 519 to 535). I do not know the cause. The whole int8 run was taken again from the same clean commit: it agrees with the first on 35 of 36 rows to within 10%, and on the disturbed row it reads 712.1 ms. The second run's rows are the ones in the record; the first run's are not appended and this paragraph is their record.

**The f32 mode against 0.4.4** (the same code, so the figure is the session's swing): every thread-sweep row is between 5.7% faster and 1.6% slower than the 0.4.4 row (decode ms per token −5.0% to +1.5%, prompt −5.7% to +1.6%); the workloads 159.6 → 157.6 and 133.9 → 136.5 tokens/s of generation, 1,326 → 1,363 and 1,975 → 2,074 tokens/s of prompt; load 64.7 → 63.2 ms; peak memory 812.4 → 812.5 MB. Nothing in the f32 mode got slower.

**The workloads at the default 12 threads** (peak memory is the child's peak resident set):

| | 0.4.4 f32 | 0.5.0 f32 | 0.5.0 int8 | int8 against f32 |
| --- | --- | --- | --- | --- |
| Short: generation, tokens/s | 159.6 | 157.6 | 153.2 | −2.8% |
| Short: prompt, tokens/s | 1,326.4 | 1,363.3 | 1,044.6 | −23.4% |
| Short: time to first token, ms | 24.1 | 23.5 | 30.6 | +30% |
| Long (644-token prompt): generation, tokens/s | 133.9 | 136.5 | 130.8 | −4.2% |
| Long: prompt, tokens/s | 1,975.0 | 2,074.2 | 981.2 | −52.7% |
| Long: time to first token, ms | 259.2 | 246.8 | 521.8 | +111% |
| Peak resident memory, MB | 812.4 | 812.5 | 545.4 | −32.9% |
| Load time, ms | 64.7 | 63.2 | 310.2 | +247 ms |
| Weights in memory, MB | not recorded | 538.1 | 151.4 | −71.9% |

The peak footprint of Phase 33's CLI measurement was 542.2 MB in f32 and 275.0 MB in int8 (−49%); the resident-set figure above also counts the file's mapped pages.

**The thread sweep, decode** (ms per generated token; int8 against the same run's f32 in brackets):

| Threads | After 32: 0.4.4 f32 | 0.5.0 f32 | int8 | After 512: 0.4.4 f32 | 0.5.0 f32 | int8 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 8.70 | 8.57 | 10.82 (+26%) | 12.64 | 12.23 | 14.32 (+17%) |
| 2 | 6.60 | 6.49 | 7.83 (+21%) | 8.87 | 8.54 | 9.54 (+12%) |
| 4 | 6.14 | 5.97 | 6.06 (+1%) | 7.78 | 7.39 | 7.46 (+1%) |
| 8 | 6.13 | 6.22 | 6.33 (+2%) | 7.20 | 7.10 | 7.64 (+8%) |
| 12 | 6.29 | 6.34 | 6.51 (+3%) | 7.46 | 7.35 | 7.66 (+4%) |
| 16 | 6.84 | 6.84 | 7.18 (+5%) | 7.94 | 7.86 | 8.46 (+8%) |

**The thread sweep, prompt** (ms; int8 against f32 in brackets):

| Threads | 128 tokens: 0.4.4 f32 | 0.5.0 f32 | int8 | 644 tokens: 0.4.4 f32 | 0.5.0 f32 | int8 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 339.7 | 333.8 | 770.1 (+131%) | 2,831 | 2,790 | 4,869 (+75%) |
| 2 | 210.8 | 209.8 | 432.5 (+106%) | 1,497 | 1,520 | 2,640 (+74%) |
| 4 | 120.9 | 119.2 | 291.1 (+144%) | 856.6 | 866.3 | 1,478 (+71%) |
| 8 | 70.6 | 68.9 | 145.7 (+111%) | 455.0 | 460.7 | 880.4 (+91%) |
| 12 | 63.2 | 59.5 | 118.6 (+99%) | 378.4 | 364.7 | 717.1 (+97%) |
| 16 | 72.2 | 71.9 | 137.5 (+91%) | 424.3 | 410.0 | 790.8 (+93%) |

The prefill group at 12 threads (batched, ms) is 22.4 / 43.8 / 58.9 / 245.0 / 360.6 in f32 and 29.1 / 62.9 / 117.2 / 534.7 / 712.1 in int8 at 32, 67, 128, 512 and 644 tokens. The one-token path is within 6% of f32's at every length (it is the same decode step). The sweep's rule picks 8 threads for f32 and 4 for int8; the default stays 12 by the owner's standing decision.

**The profile of 32.1, repeated on the 0.5.0 build** (`/tmp/oxy-prof6`, timers in a copy of the source, ms per step or prompt at one thread and 12; the f32 totals reproduce the 0.4.4 profile of 32.1 to within 5%):

| | f32, 1 thread | int8, 1 thread | f32, 12 threads | int8, 12 threads |
| --- | --- | --- | --- | --- |
| Decode step after 32 tokens, total | 8.14 | 10.47 | 5.72 | 5.74 |
| of which gate and up (1536×576) | 3.07 | 4.01 | 2.11 | 2.01 |
| of which 576×576 (q, o) | 1.16 | 1.51 | 1.23 | 1.54 |
| of which 192×576 (k, v) | 0.39 | 0.50 | 0.42 | 0.49 |
| of which unembedding (49152×576) | 1.63 | 2.14 | 0.42 | 0.24 |
| Prompt of 644 tokens, total | 2,784 | 4,865 | 327 | 682 |
| of which gate and up | 811 | 1,887 | 82.4 | 299 |
| of which attention | 1,144 | 1,145 | 106.7 | 105.7 |

At one thread every int8 product costs 1.3× its f32 time in a decode step (the conversion and the extra operations of §4's order cost more than the bytes saved). At 12 threads the unembedding, the one product that is memory-bound, is 1.8× faster in int8 (0.24 against 0.42 ms), the gate and up products are 5% faster, and the products below the hand-over threshold (192×576 and 576×576, run whole on the calling thread) are the ones that lose, 0.4 ms between them, which brings the step to parity. The attention, the norms and the other small operations are the same in both modes. In the prompt, the products are the whole difference: each is 2.2 to 2.4× slower at one thread, and gate and up are 3.6× slower at 12 threads.

**Hand-over threshold, tested and kept.** Lowering the threshold so the 576×576 product is divided (300,000 multiply-adds) or the 192×576 one as well (100,000) made the 12-thread decode step slower (6.09 and 7.28 ms against 5.74 ms after 32 tokens): the cost of the hand-over is larger than the product's gain. It stays at 500,000 for both modes.

**What the release is worth.** On the 135M model, 8-bit weights are a memory saving and a speed loss. The weights are 3.6 times smaller (538 to 151 MB) and the process's peak resident set a third smaller (813 to 545 MB), and decode is at parity from 4 threads (1% to 8% slower, the session's swing is about 3%) and 12% to 26% slower at 1 and 2 threads. The prompt is 1.7 to 2.4 times slower at every thread count, because the quantized product converts every weight to f32 and its fixed order costs about 2.5 times the operations of the f32 blocked kernel; the blocked quantized kernel of task 34.5 made the prompt about 22% faster than the plain loop and no more. On the 1.7B model (Phase 34's measurement, 6.9 GB of weights in f32) the memory system is the limit and decode is 1.57 to 1.66 times faster at 8 and 12 threads and 0.75 to 0.87 times at 1 and 4 threads, with 2.45 GB of peak footprint against 6.90 GB. A negative result for speed on the small model, a positive one on the large model, and in both a memory saving of two thirds.

**What it cost in deviation** (Phase 35, against the 64-bit reference, 135M model): the median logit error 0.45 to 0.55 (the f32 mode: under 5e-4), the largest 6.4 to 8.5 (6.4 to 7.7 in the other four categories; 1.1 to 2.9 after each prompt's first position), the top token matching at 97.5% to 98.1% of positions, and 5 of the 12 greedy continuations departing from the reference, the earliest at the 7th token. The 1.7B model's deviation was not measured: the oracle's fixtures are for the 135M model only.

**The SFD settling (task 36.5, 2026-12-02).** With the owner's permission: Requirements 0.14 (approved by the owner on 2026-12-02) enters the S-12 thresholds and report, closes the thresholds and block-size questions, opens the larger-model and pre-quantized-file questions and absorbs §8's rows; the Specification (0.11, edited in place) names Requirements 0.14 as its upstream and records the thresholds in §11, the blocked quantized kernel and the kept hand-over threshold in §4 and the open items closed in §19. Pins checked by search: the plan, the release note and the Specification name Requirements 0.14 or 0.13 and Specification 0.11 as they stand. **The sfd-standard compliance review was not run:** no tool for it is available to this session, so the cross-references were checked by hand only (every statement about thresholds, the departure, the hand-over threshold and the blocked kernel was searched for in both documents and the stale ones rewritten). The owner approved Requirements 0.14 and confirmed the two items marked "for the owner" (block size 32 kept, the quantized hand-over threshold kept at 500,000) on 2026-12-02, and reviewed the release note and §7.

## 8. Upstream feedback

Recorded here for the upstream owner; the approved documents are not edited from this plan without the owner's permission. This section is a permanent record.

| Raised | Upstream item | What and why |
| --- | --- | --- |
| Task 32.2 (the kernel measurement, 2026-12-01) | Specification §4 (the quantized dot product), FR-57 | The order of additions as written (16 lanes per block, summed block by block, the scale on the block's sum) is 4× to 5× slower than f32 at one thread; keeping 16 lanes across the blocks and applying each block's scale lane-wise (variant D, §7) is 0.7× to 0.9× of f32 at one thread and 1.25× to 1.6× at 4 to 12 threads. Proposed: replace the definition by variant D's order before task 34.2. Needs the owner's permission to edit the approved Specification. **Approved by the owner on 2026-12-01 and edited in place in Specification 0.11 §4 (unfused, no FR-57 change); Phase 34 builds variant D.** |
| Task 32.2 | Requirements S-12, FR-58 | The largest logit error is set by the first prompt position (6.4 to 8.5; later positions under 3, median 0.5), so a threshold on the largest error alone would hide what the model does after position 0. Proposed: S-12's report and thresholds give the largest error with and without position 0, plus the median. Decision at task 35.3. |
| Task 35.3 (2026-12-02) | Requirements S-12 | The owner set the thresholds above. S-12 says they enter the Requirements by version bump; that bump (and the matching change of the S-12 report to the largest error with and without position 0 and the median) was written, with the owner's permission of 2026-12-02, as Requirements 0.14 (approved on 2026-12-02) in task 36.5. |

## 9. Open Questions

Open: the block size (task 32.2), the thresholds of S-12 (task 35.3), whether the prompt needs a blocked quantized kernel (task 34.4, settled: built, see §7), the hand-over thresholds (task 34.4, kept at 500,000, see §7). All four are the owner's, from the plan's measurements.
