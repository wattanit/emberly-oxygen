# Emberly Oxygen — Implementation Plan for Release 0.7.0

Dec 4, 2026 · @Wattanit

**Target release:** 0.7.0\
**Owner:** Wattanit\
**Built against:** Emberly Oxygen — Requirements 0.17 (upstream; approved on 2026-12-04, drafted on 0.16), Emberly Oxygen — Technical Specification 0.14 (upstream; approved on 2026-12-04, drafted on 0.13).

This is a living working document, not part of the SFD suite: it has no document version or status and is edited in place as work proceeds. It expands the Technical Specification's milestones M33 to M38 into six phases with ordered tasks and exit checks. It owns sequencing and task breakdown only; WHAT stays in the Requirements and HOW stays in the Specification, and every task cites the IDs it satisfies.

Phases are numbered on from 0.6.0's (Phases 37 to 43), so their to-do files in `docs/todo/` keep unique names: this release's are Phases 44 to 49.

**What this release is.** One idea: chain speculative decoding. SmolLM2-135M-Instruct drafts and SmolLM2-360M-Instruct is the target, the pair that carries the correctness checks against a 64-bit reference made for the 360M alone; SmolLM2-1.7B-Instruct is a second target, measured for speed and judged against no reference (FR-70 to FR-83, the owner's decisions of 2026-12-04). Greedy output is identical to the target's own, bit for bit (FR-72, FR-73, S-13, S-14); sampled output follows the target's distribution by accept/reject with the residual (FR-75, S-15). The release adds no kernel: the target's pass over the round's positions is the batched pass with a start position and the unblocked product the engine already had (Specification §7). Tree speculation, speculation in chat and other pairs are deferred with their doors (Requirements §2.2).

**What the release may find.** From weight sizes alone the 135M drafter costs about 37% of a 360M target step and about 8% of a 1.7B step (Specification §3), so the pair that carries correctness is the likelier negative result and the 1.7B the likelier gain. Either result is recorded as measured (Requirements §12, FR-83); the plan does not steer toward a gain.

## 1. Working rules

All of 0.6.0's rules hold. The ones this release leans on, and what it adds:

- **Requirements 0.17 and Specification 0.14 are approved (2026-12-04).** They are not edited in place; what a phase finds goes in §9 and is absorbed by a version bump at the release's last phase (below).
- **Phase order is fixed.** Phase 45 does not start until Phase 44's exit check passes; 46 not until 45's; and so on to 49. The verify pass (45) is what greedy speculation (46) rests on; the sampled step (47) reuses 46's round; the CLI (48) calls both.
- **Nothing that exists changes output.** Every existing test passes unchanged, and the guard listing of 0.6.0 (task 44.1) is equal, for both families, in the `f32` and in the `int8` mode, at 1 and at the default thread count, after every phase that changes engine code. It includes seeded sampled runs and every chat turn. A difference is a defect, not a finding (FR-79). `prefill`'s code path for a start of 0 is the one it has now (Specification §7).
- **One idea only.** No new kernel (the blocked product is not touched, its tile and chunk stay), no SIMD intrinsics, no `unsafe`, no tree or mask, no chat speculation, no 4-bit, no sampling control, no new family, no cache reuse across chat turns (Requirements §2.2, §2.3).
- **Tests before code.** Each new unit is given tests first, seen to fail against a stub before the code exists, and the plan says so in §8 when a test could not be written first. The negative controls (`NoRollback`, `VerifyPositionOffset`, `AcceptAll`, `ResidualFromTarget`) are added with the code they check, in the phase of the gate they test (Specification §17).
- **The thresholds are the owner's.** S-1 to S-4, S-9 and S-12 are applied to the 360M as they are; if a measurement exceeds one the plan stops and reports, and sets nothing (FR-82). S-13 and S-14 are exact and have no threshold. S-15's draws and pass line are S-10's, taken without measurement; the measured statistics go in §8 for the owner to set the standard from (Requirements §13).
- **The identity gate stops the phase.** If `verify` is not bit-equal to `step` at any tested row count, start, thread count, weight mode or family (task 45.1, S-13), the plan stops and reports the case; it does not weaken the test and does not switch to the blocked product (Requirements §13: the near-tie exception is the owner's to ask for).
- **One phase, one commit,** with a body paragraph and **no attribution line** (the owner's standing rule). Docs-only commits carry the `[docs]` prefix. Each phase ends with a passing `cargo test --no-fail-fast` whose whole summary is read.
- **Every test names the HC, FR or S item it verifies** (Specification §17).
- **No new Rust or Python dependency** (Specification §15). The oracle's lockfile does not change.
- **Throwaway scripts and profiles stay out of the repository;** their results go in §8 with how they were produced.
- **Approved documents are not edited without the owner's permission.** What the work finds goes in §9 and is absorbed by a version bump at task 49.6.
- **Benchmarks.** The speculation group runs from a clean tree at a commit that names the version (task 49.1), under `caffeinate`, after the full test run, with the shipping run's conditions (3 recorded runs after one warm-up). Before it runs, the dry run prices it, and the owner is asked if the whole is longer than 40 minutes. While it runs, progress is reported at short intervals, waits are short, and if the owner says stop, the run is killed at once by the one who started it.
- **The SFD is settled before any merge** (task 49.6), including the compliance review of the sfd-standard.
- **Work happens on `release/0.7.0`,** created from `develop` with the drafts (the default branch name; the owner may rename it). Nothing is pushed, tagged or merged to `develop` or `main` without the owner's explicit order at that moment.

## 2. Phase 44 — The 360M's reference and the guard (M33)

**Proves:** SmolLM2 and Qwen2.5's exact 0.6.0 output is recorded before anything changes, and the pair's target has a 64-bit reference judged like the other models. **Satisfies:** FR-82, FR-79, FR-65's manner, Specification §10, §11.

| # | Task | Cites |
| --- | --- | --- |
| 44.1 | On the unchanged 0.6.0 build (confirm `develop` is the 0.6.0 merge and the tree is clean), record the guard listing in a scratchpad (the program of plan 0.6.0 task 37.2, rebuilt if `/tmp` has been cleared: the ids of the runs, a digest of the bits of the last logits, the all-position logits with the capture, every chat turn and the seeded sampled runs), for both families, in the `f32` and in the `int8` mode, at 1 and at the default thread count. It is the 0.6.0 reference for every later phase and is read twice to be reproducible. | FR-79, FR-66 |
| 44.2 | Find the revisions of SmolLM2-360M-Instruct and SmolLM2-1.7B-Instruct whose files equal the ones in `models/` (compare each file's SHA-256 with the repository's at its latest commits, the only network step); record the commit and the files' sizes. If no commit matches, **stop and tell the owner**: a download at the latest commit would make the fixtures from other bytes than those on disk. | FR-82, FR-4, Spec §10, §19 |
| 44.3 | Tests first: `download.py`'s table lists both models with their files and `oracle_files`; a bad ID is rejected; the existing entries and revisions are unchanged. Then the two entries. | FR-82, Spec §10 |
| 44.4 | Validate the prompt set for the 360M (`validate_prompts.py --model`): its tokenizer equals the 135M's, so the categories hold; record the token counts and confirm that no model-tagged prompt is needed. | FR-3, FR-71, Spec §10 |
| 44.5 | Measure before generating: the free disk space, and the fixture size of one prompt in both precisions, scaled to the set; record the estimate against the owner's 3 GB. If the space is short, stop and ask. Then generate the fixtures, the sampling distributions and the chat fixtures for the 360M in `fixtures/smollm2-360m-instruct/`; the oracle's start-up checks pass; the existing folders are untouched. | FR-1, FR-2, FR-4, FR-31, FR-39, FR-82 |
| 44.6 | Run the harness on the 360M in `f32`: S-1 to S-4, S-9, S-10 and S-11 per category with the 32-bit distance beside them; record the table in §8. If any category exceeds a threshold, **stop** and report the measurement to the owner (FR-82); nothing is loosened here. Run the int8 group on the 360M and record its deviation per category beside `f32`'s, reported and not judged (Requirements §13). | FR-82, S-1 to S-5, S-9 to S-11, FR-58 |
| 44.7 | `cargo test --no-fail-fast` (no engine code has changed: the whole summary is read and the guard of 44.1 is run once to show it). | FR-79 |

**Exit check:** the guard listing exists and is reproducible; both models are pinned against their bytes; the 360M's fixtures exist and it passes S-1 to S-4 and S-9 to S-11 in every category (or the owner has decided); §8 holds the sizes, the table and the int8 deviation; existing fixtures and prompts are as before.

## 3. Phase 45 — The verify pass and the rollback (M34)

**Proves:** the pass the technique rests on is exact against one-token steps, the cache can be rolled back, and the gate for both can fail. **Satisfies:** FR-72, FR-74, FR-79, S-13.

| # | Task | Cites |
| --- | --- | --- |
| 45.1 | Tests first (Specification §17: the truncate tests and the verify pass tests), seen failing against stubs. The first test checks, before anything else is built, that the unblocked quantized product equals the quantized `matvec` bit for bit and that the retained 0.4.1 `matmul` equals `matvec` bit for bit, at the three SmolLM2 widths; if either is not exact, **stop** (working rules). | FR-72, S-13, Spec §4, §7, §17 |
| 45.2 | `KvCache::truncate` and the handle invalidation it needs. | FR-74, Spec §3 |
| 45.3 | The start position in the shared batched function: RoPE at `p + t`, attention over `p + t + 1`, the cache check against `p`; `prefill` calls it with 0 and the guard of 44.1 is run to show it is unchanged. | FR-72, FR-79, Spec §7 |
| 45.4 | Promote `matmul` from the test and benchmark build to the library and add `Model::verify` (the unblocked product for every product including the unembedding, all rows' logits, the rejections of Specification §7). The harness's `use_unblocked_prefill` hook keeps working. | FR-72, FR-43, Spec §4, §7 |
| 45.5 | `Fault::VerifyPositionOffset`, and the existing `UnmaskedAttention` through `verify`: the S-13 test (the tiny model and the real 135M, windows of 2, 5 and 9 rows) must fail on each. | S-13, Spec §17 |
| 45.6 | Measure, in a scratchpad, what the pass costs against the same number of steps: `verify` of 2, 3, 5, 9 and 17 rows against that many `step` calls, on the 135M, the 360M and the 1.7B, in both weight modes, at the default thread count, median of seven; record in §8. This is the first look at whether the technique can pay (Specification §7, §19) and decides nothing; a pass that costs nearly `m` steps is reported to the owner at once. | FR-83, Spec §7, §19 |
| 45.7 | The thread-count test for `verify` (1, 2, 3, 7, 16) in both modes with bound 0, the guard of 44.1 and `cargo test --no-fail-fast`, whole summary read. | FR-43, FR-79 |

**Exit check:** `verify` equals `step` bit for bit in every tested case; `truncate` passes; both faults fail S-13; the guard is identical to 0.6.0's; no existing test changed; §8 holds the cost of the pass by row count.

## 4. Phase 46 — Greedy chain speculation (M35)

**Proves:** speculation changes how many target passes a generation takes and no token. **Satisfies:** FR-70, FR-71, FR-73, FR-74, FR-78, S-14.

| # | Task | Cites |
| --- | --- | --- |
| 46.1 | Tests first (Specification §17: the pair-check tests and the speculation tests on the tiny models, with a drafter that agrees on every proposal, none and every other), seen failing against stubs. | FR-71, FR-73, FR-74, FR-78 |
| 46.2 | `speculate.rs`: `check_pair` over the files, before any weights are read. | FR-71, FR-12, Spec §8 |
| 46.3 | The round with greedy acceptance, the invariant and rollback of Specification §8, the stop and context rules, and `SpeculationStats`. | FR-70, FR-73, FR-74, FR-78, Spec §8 |
| 46.4 | Run S-14 on the 135M-and-360M pair over the whole prompt set at `k` of 1, 4 and 8, in both weight modes, at 1 thread and at the default: ids, stop position and both caches at every round boundary against the target alone; then the 1.7B subset (one prompt per category, `k` 4, `f32`). Record the acceptance rate and tokens per pass per category as a by-product in §8. | S-14, FR-73, FR-82 |
| 46.5 | `Fault::NoRollback`: S-14 must fail on it. | FR-74, S-14, Spec §17 |
| 46.6 | The guard of 44.1 and `cargo test --no-fail-fast`, whole summary read. | FR-79 |

**Exit check:** greedy speculation equals the target alone in every tested case; `NoRollback` fails S-14; the guard is identical; no existing test changed.

## 5. Phase 47 — Sampled chain speculation (M36)

**Proves:** the sampled output follows the target's distribution, and the test that says so can fail. **Satisfies:** FR-75, FR-76, S-15.

| # | Task | Cites |
| --- | --- | --- |
| 47.1 | Tests first (Specification §17: the accept/reject tests against hand-computed distributions, the draw-order trace, seeded replay at thread counts), seen failing against stubs. | FR-75, FR-76 |
| 47.2 | Expose the adjusted distribution of §8 to `speculate.rs` as the one function that builds `p` and `q`; the sampler's outputs do not change (the guard's seeded runs show it). | FR-26, FR-75, S-9, Spec §8 |
| 47.3 | The sampled round: proposal draws, accept uniforms, the residual and the token after all proposals, in the draw order of Specification §8. | FR-75, FR-76, Spec §8 |
| 47.4 | The two distribution tests of Specification §17 at 200,000 draws with a fixed seed. Record the chi-square statistic, its degrees of freedom and its pass line for each case in §8, so the owner can set S-15's standard from them as S-10's was set. | S-15 |
| 47.5 | `Fault::AcceptAll` and `Fault::ResidualFromTarget`: both forms of S-15 must fail on each; record the statistics under each fault in §8. If a fault is not caught by a test at these draws, **stop** and report the power shortfall. | S-15, Spec §17 |
| 47.6 | The guard of 44.1 and `cargo test --no-fail-fast`, whole summary read. | FR-79 |

**Exit check:** both forms pass at the stated standard; both faults fail both forms; a seeded run replays at every thread count; the guard is identical.

## 6. Phase 48 — The command line, statistics and logging (M37)

**Proves:** the surface works as specified and logging changes nothing. **Satisfies:** FR-77, FR-80, FR-81, S-8.

| # | Task | Cites |
| --- | --- | --- |
| 48.1 | Tests first (the CLI package's tests, run on the built binary): both options and their validation and exit codes, `--draft-length` alone, a pair that fails the check, the statistics line, standard output holding text only, output equal at every `-v` level. | FR-77, FR-80, FR-81, S-8, Spec §9 |
| 48.2 | `--draft-model` and `--draft-length` in the generate command. | FR-80, FR-77, Spec §9 |
| 48.3 | The statistics line and the round events (`round{n}` spans, the fields of Specification §14). | FR-81, FR-22, FR-23, Spec §14 |
| 48.4 | The guard of 44.1 and `cargo test --no-fail-fast`, whole summary read. | FR-79 |

**Exit check:** every validation behaves as Specification §9 says; output is identical at every verbosity level; the guard is identical.

## 7. Phase 49 — The measurements and the release (M38)

**Proves:** what chain speculation is worth against the same target without it. **Satisfies:** FR-83, FR-9, S-7, HC-4.

| # | Task | Cites |
| --- | --- | --- |
| 49.0 | The benchmark program gains the speculation group (`--speculation`, `--draft`), its rows and its `--dry-run`, tests first (Specification §12). The program's other groups and rows are unchanged. | FR-83, FR-9, Spec §12 |
| 49.1 | Bump the workspace version to 0.7.0 and confirm a clean tree (its own commit, so the rows are recorded from a clean tree at a commit that names the version). | Spec §12, §16 |
| 49.2 | Run `cargo test --no-fail-fast`, then the dry run, which prices the 48 cells; ask the owner if the whole is over 40 minutes. Then run the speculation group under `caffeinate` with progress reports at short intervals. Rows that were disturbed are recorded again whole, and only the repeat is kept. | FR-83, S-7, Spec §12 |
| 49.3 | Run the speculation report (acceptance and tokens per pass per category and `k`) for the 360M. | FR-83, FR-3 |
| 49.4 | Record in §8: the rows per target and mode (acceptance, tokens per pass, speed and first token against the same target alone, peak memory with both models, load times), the best `k` per target by the rule that the owner sets before the numbers are read (the plan proposes: the `k` with the highest generation speed on the long workload, ties within 2% to the smaller `k`, as the thread sweep's rule did), and what the pair did or did not pay. | FR-83, FR-77 |
| 49.5 | Release note `docs/releases/0.7.0.md` and the README (status, the pair, the options, the equality rule, speed and memory figures against the target alone, any negative result, the test count). | Requirements §12 |
| 49.6 | Settle the SFD before the merge question: this plan's §9 rows written into the documents as the owner permits, S-15's standard and the default `k` set from §8 by the owner, the sfd-standard compliance review over Requirements and Specification, every pin checked here and in the release note, and the owner's approval of the statuses. | SFD, Spec §19 |
| 49.7 | Owner's review of the rows and the note. Then **stop and ask** before merging or tagging `v0.7.0`. | Spec §16 |

**Exit check:** §8 holds the rows; the note and README exist; the owner has reviewed them.

## 8. Measurements and decisions

Filled in as the phases land. Scratchpads are outside the repository; machine: Apple M4 Max, macOS, release builds.

**Known when this plan was drafted (2026-12-04; read from files on disk, not run).** `models/` holds `smollm2-360m-instruct` and `smollm2-1.7b-instruct` beside the 135M's, with `config.json`, `model.safetensors`, `tokenizer.json` and `tokenizer_config.json`; `oracle/download.py` pins neither, so their revisions are unknown until task 44.2. Weight files 269,060,552 (135M), 723,674,912 (360M) and 3,422,777,952 bytes (1.7B), 16-bit. All three: `LlamaForCausalLM`, 49,152 tokens, context 8,192, `eos_token_id` 2, tied embeddings; the 360M's and the 1.7B's `tokenizer.json` equal the 135M's as parsed JSON. The matrix widths (576 and 1,536; 960 and 2,560; 2,048 and 8,192) are all multiples of 32. The 0.4.0 and 0.4.1 notes record an exactly 0 difference between the batched pass and the one-token pass (Specification §11), and the library's `matmul` is documented to equal `matvec` bit for bit; both are checked by task 45.1 and neither is yet shown on this build.

**Phase 44 (the 360M's reference and the guard, 2026-12-04).**

- **Task 44.1, the guard.** `/tmp/oxy-guard-06` (the scratch program of plan 0.6.0, rebuilt unchanged against the 0.6.0 code, which is the tree of `b185d00` plus documents): run twice in each of `f32` and `int8` at 1 and at 12 threads; the two runs are equal in all four and each of the four 54-line listings equals 0.5.0's `ref050` listing. It lists SmolLM2 only (the program of 0.5.0), as 0.6.0's guard did; Qwen2.5's equality to 0.6.0 is held by the test suite's fixtures and thread tests, not by this listing. It is the reference for Phases 45 to 48.
- **Task 44.2, the revisions.** Both models' files on disk match the repository's latest commits: SmolLM2-360M-Instruct `a10cc1512eabd3dde888204e902eca88bddb4951` (2025-09-22) and SmolLM2-1.7B-Instruct `31b70e2e869a7173562077fd711b654946d38674` (2025-04-21). The weights match by SHA-256 (360M `e6bffe74…`, 1.7B `f55217be…`, equal to the hub's LFS identifiers), and `config.json`, `tokenizer.json` and `tokenizer_config.json` match by git blob hash. The weights are the same across every commit of each repository; `config.json` and `tokenizer_config.json` changed in earlier commits, but the latest commit of each repository carries the files on disk, so the latest was pinned. No stop was needed.
- **Task 44.3.** Test first (`test_fr82_the_table_lists_the_two_larger_smollm2_models_at_pinned_revisions`, seen failing with a `KeyError`), then the two entries in `download.py`; the existing entries and revisions are unchanged (their test still passes). 4 tests in the download group pass. `chat_reference.py` gained the 360M's constants (the 135M instruct model's default system text and markers, which the script checks against the model's own template and token IDs).
- **Task 44.4.** The prompt set validates under the 360M's tokenizer without a model-tagged prompt: the token counts are the 135M's (it is the same tokenizer, equal as JSON): 30, 59, 72, 374, 105, 99, 225, 34, 87, 506, 499 and 506.
- **Task 44.5, the fixtures.** Free disk 344 GB. `fixtures/smollm2-360m-instruct/` is **2.5 GB** (42 files: both precisions, the sampling distributions, the manifest and `chat.json`), under the owner's 3 GB estimate and the draft's 1.8 times scaling; the existing folders are untouched. `generate.py` ran about 20 minutes with the guard running beside it; no prompt reached the end-of-sequence token in its 32 greedy tokens except as the chat fixtures show.
- **Task 44.6, the harness on the 360M** (no harness code changed: it discovers every `fixtures/*/manifest.json` and `chat.json`, so the model was judged by the tables as they are). All 12 prompts pass in every check. Largest logit error by category: english 1.455e-4, thai 8.73e-5, code 1.153e-4, utf8-split 3.557e-4, long 1.857e-4 (tolerance 1e-3; the worst, 3.557e-4, is 36% of it); largest relative intermediate error 2.424e-5 (tolerance 1e-4); distance to the 32-bit reference, reported only, at most 6.64e-4. One note: `thai-medium` greedy comparison stops at a near-tie at position 7 (S-4's rule). S-9: the worst sampling-distribution error is 3.94e-6 (limit 1e-5). S-11: all four conversations pass, text and token IDs; the reported-only chat table shows a largest logit error of 9.96e-5 and the greedy replies agreeing in full (8/8, 58/58, 7/7, 64/64).
- **Int8 on the 360M (reported, FR-82).** Against the 64-bit reference, with the 32-bit mode at 0 beside it: median error 0.329 to 0.426 (english, thai 0.359, code 0.426, utf8-split 0.355, long 0.381); largest error 3.30 to 3.86; largest error after the first position 0.559 to 1.195; **top-1 match** english 97.8%, thai 97.5%, code 98.6%, **utf8-split 95.0%**, long 98.5%; greedy departures 0 of 2, 1 of 2 (first at 27), 1 of 3 (12), 1 of 2 (2) and 1 of 3 (1). The 360M's errors are smaller than the 135M's (largest 6.4 to 8.5) and, like Qwen2.5's, its `utf8-split` is the thinnest share: it passes S-12's 95% by the harness's own rounding and is at the floor, so a later change could move it under.
- **Task 44.7.** `cargo test --no-fail-fast`: **610 passed, 0 failed, 2 ignored** (the same count as 0.6.0: the harness tests loop over the fixture folders, so the 360M adds a pass to the existing tests, not a test). Whole summary read.

**Phase 45 (the verify pass and the rollback, 2026-12-04).**

- **Task 45.1, the gate.** `s13_the_unblocked_products_equal_matvec_bit_for_bit_at_smollm2_widths` (library test) compares the pooled unblocked `matmul` with `matvec`, and the quantized `matmul` with the quantized `matvec`, bit for bit, at eight shapes (the three SmolLM2 models' widths: 576×576, 1536×576, 576×1536, 960×960, 2560×960, 960×2560, 2048×2048, 8192×2048), for 2, 5, 9 and 17 rows, at 1, 3 and 12 threads. It passes: the unblocked products are exact in `f32` and in `int8`, so the gate holds and no stop was needed. It tests code that already existed, so it could not be seen failing first; it was written and run before any code of this phase and is the only test of the phase that passed before its code. The truncate tests and the verify tests were written first against stubs (`truncate` and `verify` that panic with `unimplemented!`) and seen failing: 5 of 5 truncate tests, 5 of 5 verify tests.
- **Task 45.2.** `KvCache::truncate(len)` shortens every layer's keys and values (a `len` above the length panics, naming `truncate`); an outstanding worker handle keeps its old view (the vectors are copy-on-write). Marked `allow(dead_code)` until Phase 46 uses it, and removed there.
- **Task 45.3.** `prefill` and `verify` share one function, `batched`, whose start position is the cache's length: RoPE of row `t` at `start + t` (`rope_rows_pooled_from`), attention over `start + t + 1` positions (`attention_rows_pooled_from`). `prefill` still asserts an empty cache and calls it with a start of 0. The two old helper names stay as test-only wrappers over the new ones so that no existing test changed. The guard (below) is identical.
- **Task 45.4.** `Model`'s `Session::verify(tokens)` returns every row's logits, with the unblocked product everywhere (the unembedding included) and no capture. `matmul` and `matmul_pooled` are now compiled into the library (they were test and `bench-kernels` code); `use_unblocked_prefill` stays a `bench-kernels` hook. Rejections as specified: an empty list, a token outside the vocabulary, or too many positions, before anything is touched.
- **Task 45.5, S-13 and its controls.** `Fault::VerifyPositionOffset` (RoPE of the verify pass at the position after each row's own; acts only in `verify`). `tests/verify_pass.rs`: every prompt of every model that has fixtures (SmolLM2-135M, 135M-Instruct, 360M-Instruct, Qwen2.5-0.5B-Instruct), in `f32` and `int8`, for windows of 2, 5 and 9 rows (`k` of 1, 4 and 8) after the prompt's first 40 positions (the 135M's longest prompt whole, so the cache is long enough for threaded attention): every row's logits and the next step's logits (a proxy for the cache, which the integration tests cannot read) equal the one-token steps exactly, at the default thread count (and at 1 thread for the 135M). The cache itself is compared bit for bit in the library tests (tiny Llama model, the same with biases, and a model with widths of 32 in both weight formats at 1, 2, 3, 7 and 16 threads, for starts 1 and 7 and 1, 2, 5 and 9 rows). Both `VerifyPositionOffset` and `UnmaskedAttention` applied through `verify` make S-13 fail on the real 135M for every window, after the clean model is shown to pass. The first version of the integration test ran every prompt whole at 1 thread for every model and did not finish in 20 minutes; it was cut to the 40-position prefix (the whole group runs in 138 s) and its coverage of long caches kept by the 135M's whole longest prompt. Library tests: 309 passed.
- **Task 45.6, what a verify pass costs** (scratch program `/tmp/oxy07/vcost`, not in the repository: `verify` of `m` rows after a 64-token prompt against `m` calls of `step`, the median of 7 on a fresh session each time, 12 threads, release build, quiet machine; milliseconds, and the pass's cost in one-token steps of the same model and format):

| model | format | one step | 2 rows | 3 rows | 5 rows | 9 rows | 17 rows |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 135M | f32 | 6.3 | 8.3 (1.3) | 9.5 (1.5) | 12.0 (1.9) | 16.4 (2.6) | 26.4 (4.2) |
| 135M | int8 | 7.5 | 11.1 (1.4) | 12.5 (1.7) | 13.7 (1.8) | 17.5 (2.5) | 26.7 (4.0) |
| 360M | f32 | 14.0 | 16.9 (1.2) | 19.1 (1.4) | 23.3 (1.7) | 35.4 (2.7) | 61.3 (4.7) |
| 360M | int8 | 14.5 | 20.3 (1.5) | 24.2 (1.8) | 25.7 (1.9) | 37.8 (2.8) | 61.1 (4.8) |
| 1.7B | f32 | 41.3 | 52.3 (1.3) | 70.6 (1.8) | 104.8 (2.6) | 174.3 (4.3) | 389.4 (9.6) |
| 1.7B | int8 | 26.8 | 45.3 (1.7) | 63.4 (2.5) | 80.1 (3.1) | 135.5 (5.3) | 282.6 (11.1) |

  What it says: the pass is cheap for 2 or 3 rows (1.2 to 1.8 steps) and then grows with the rows, because the unblocked product does the arithmetic of every row (it saves weight reads, not multiply-adds), so past a few rows it is limited by arithmetic: 5 rows cost 1.7 to 3.1 steps and 9 rows 2.5 to 5.3, and the 1.7B pays the most. The drafter's step costs 6.3 ms (f32) against the 360M's 14.0 and the 1.7B's 41.3, i.e. 45% and 15% of a target step (the estimate of Specification §3, 37% and 8% by file size, was low: the 135M's step is not proportional to its bytes). A round with `k` proposals costs `k` drafter steps plus a pass of `k + 1` rows, so, in target steps: for the 360M in f32, `k` = 2 costs about 0.9 + 1.4 = 2.3 steps for at most 3 tokens, `k` = 4 about 1.8 + 1.7 = 3.5 steps for at most 5; for the 1.7B in f32, `k` = 2 about 0.3 + 1.8 = 2.1 steps for at most 3 tokens, `k` = 4 about 0.6 + 2.6 = 3.2 steps for at most 5. A round pays only if it commits more tokens than it costs steps, which for the 360M needs an acceptance of about 0.6 to 0.85 per token and for the 1.7B about 0.5 to 0.8. **This is an arithmetic estimate from the measured costs and an assumed acceptance; the release measures the acceptance (Phase 46 records it) and the speed (Phase 49).** It says the 135M-and-360M pair is the likelier negative result and the 1.7B the likelier modest gain, and that small `k` (2 to 4) is where either can pay. Reported to the lead and the owner here, as the plan asks (45.6); nothing is decided.
- **Task 45.7.** The thread-count equality of `verify` is in the library tests (1, 2, 3, 7, 16 threads, both formats, exactly 0) and the integration test (1 and the default). The guard of 44.1 is identical to 0.6.0's in `f32` and `int8` at 1 and 12 threads (the guard program was rebuilt against the new code). `cargo test --no-fail-fast`: **623 passed, 0 failed, 2 ignored** (610 before; 13 new: 5 truncate, 6 library verify tests and 2 integration tests; whole summary read, no warning).

**Phase 46 (greedy chain speculation, 2026-12-04).**

- **Task 46.1.** Tests first, against stubs that panic (`check_pair`, the round): 6 of 6 library tests failed (identity at every `k` from 1 to 8 with a drafter that agrees on every proposal, none and every other, over the byte-vocabulary bigram model; the statistics; the end-of-sequence token inside an accepted prefix; the maximum; the rejected requests; both caches at every round boundary on models with real attention, in both formats at 1 and 3 threads). The pair-check and speculation integration tests were written with the code and not run against stubs.
- **Tasks 46.2 and 46.3.** `speculate.rs`: `check_pair(target_dir, drafter_dir)` reads `config.json` and `tokenizer.json` of each (equal vocabulary size and end-of-sequence ID, tokenizer files equal as parsed JSON, so formatting is not a difference) and loads no weights; `generate_speculative` checks the request before any computation (pair, draft length 1 to 16, both contexts, the one that is hit named) and runs the round of Specification §8. At the start of a round the target's cache holds `n - 1` positions and the drafter's at most `n - 1`; the drafter catches up by steps, proposes `k_r = min(k, remaining - 1)` tokens, the target verifies the pending token and the proposals in one pass, `a` proposals are accepted and the target's own token is committed after them; both caches are then truncated to `n + a` (the drafter's to its own length if shorter). The drafter's prompt pass is counted in the time to first token. Sampling other than greedy is rejected until Phase 47. `SpeculationStats` has rounds, proposed, accepted, target passes and tokens committed after the first; `SpeculativeGeneration` carries the ids, the usual `Stats`, the seed and these, and is a new struct and not an extension of `Generation` (a deviation from the wording of Specification §8, recorded in §9).
- **Task 46.4, S-14.** `tests/speculation.rs` on the 135M-Instruct and 360M-Instruct pair over all 12 prompts of the 360M's fixtures: the target alone's greedy ids (32 and 128 tokens, 32 only at 1 thread) against speculation at `k` of 1, 4 and 8, in `f32` and `int8`, at the default thread count and at 1; ids and stop position equal, and at every round boundary the target's cache equal bit for bit to the target alone's first `n - 1` positions and the drafter's equal to a prefix of the drafter alone's (a `#[doc(hidden)]` read-only cache view and `speculate_observed` serve the test). **All equal, in every case.** The 1.7B subset (one prompt of each category, `k` 4, `f32`, 32 tokens, the 135M-Instruct drafting) is equal too. The group takes 1660 s.
- **Task 46.5.** `Fault::NoRollback` (the target's cache is not truncated): S-14 fails on the tiny models in the library and on the real pair (`english-medium`, `k` 4), after the clean pair is shown to pass.
- **Measured by the way (acceptance of proposals / committed tokens per target pass, 128 tokens summed over a category's prompts, default threads, the 360M):**

| format | category | k=1 | k=4 | k=8 |
| --- | --- | --- | --- | --- |
| f32 | code | 0.849 / 1.841 | 0.679 / 3.663 | 0.501 / 4.948 |
| f32 | english | 0.800 / 1.789 | 0.558 / 3.175 | 0.425 / 4.233 |
| f32 | long | 0.801 / 1.797 | 0.630 / 3.495 | 0.448 / 4.430 |
| f32 | thai | 0.902 / 1.896 | 0.773 / 4.032 | 0.677 / 6.350 |
| f32 | utf8-split | 0.902 / 1.896 | 0.773 / 4.032 | 0.626 / 5.907 |
| int8 | code | 0.832 / 1.832 | 0.639 / 3.528 | 0.456 / 4.536 |
| int8 | english | 0.800 / 1.789 | 0.558 / 3.175 | 0.425 / 4.233 |
| int8 | long | 0.788 / 1.780 | 0.551 / 3.175 | 0.400 / 4.053 |
| int8 | thai | 0.909 / 1.896 | 0.790 / 4.097 | 0.688 / 6.350 |
| int8 | utf8-split | 0.888 / 1.881 | 0.754 / 3.969 | 0.570 / 5.522 |

  The 1.7B subset (`f32`, `k` 4, 32 tokens, one prompt a category, so thin):

| category | acceptance | tokens per pass |
| --- | --- | --- |
| english | 0.242 | 1.938 |
| thai | 0.375 | 2.385 |
| code | 0.667 | 3.444 |
| utf8-split | 0.360 | 2.385 |
| long | 0.452 | 2.583 |

  Read against the costs of §8 Phase 45: for the 360M in f32 a round at `k` 4 costs about 3.5 target steps and commits 3.2 to 4.0 tokens on average (acceptance 0.56 to 0.77), so the pair is near break-even, ahead on Thai and UTF-8 text and behind on English and long prose; at `k` 1 it costs about 1.45 steps for 1.8 to 1.9 tokens, which is the likelier gain. For the 1.7B at `k` 4 a round costs about 3.2 steps and commits 1.9 to 3.4 tokens, so it is behind except on code: acceptance is lower (0.24 to 0.67) because the 135M agrees with the 1.7B less than with the 360M. These are estimates from per-pass counts and the Phase 45 costs; Phase 49 measures the speed. The `int8` figures differ from `f32` by at most a few hundredths.
- **Task 46.6.** The guard of 44.1 is identical to 0.6.0's in `f32` and `int8` at 1 and 12 threads. `cargo test --no-fail-fast`: **638 passed, 0 failed, 2 ignored** (623 before; 15 new: 7 library tests of speculation, 5 pair-check tests and 3 speculation integration tests; whole summary read, no warning). The guard's build caught one slip on the way: a helper inserted between `inject_fault` and its `negative-controls` attribute made the fault code compile in a normal build; moved, and a normal build is clean.

## 9. Upstream feedback

Recorded here for the upstream owner; Requirements 0.17 and Specification 0.14 are drafts written with this plan and carry these in their "Feedback absorbed in 0.17" and "in 0.14" sections. This section is a permanent record; rows from the work's phases are added below as they are found.

| Found in | Finding | Proposed wording |
| --- | --- | --- |
| Drafting (Specification §7, Requirements FR-72) | The batched pass asserts an empty cache and its blocked product sums in another order than the one-token step, so neither can be the target's pass of a round: it needs a start position and the unblocked product. | Absorbed into FR-72, FR-73 and Specification §7. |
| Drafting (Specification §10, Requirements FR-82) | The 360M and 1.7B are on disk and not pinned in `oracle/download.py`. | Plan task 44.2 and Specification §19; no change to the Requirements. |
| Drafting (Specification §3, FR-83) | By weight size the 135M drafter costs about 37% of a 360M step: the pair that carries correctness is the likelier negative result. | Stated in Specification §3 and this plan's opening; the release note reports whichever result is measured. |
| Task 44.6 (Specification §11, Requirements FR-82) | The harness's int8 group judges every fixture folder it discovers by S-12, so the 360M is judged, not reported: it passes (utf8-split's top-1 share is 95.0%, at the floor), but a miss would fail the run, which the owner's answer (report only) says it should not. | Specification §11: say that the 360M's int8 group is reported and that a miss is named as an exception like Qwen2.5's until the owner rules. Nothing to do while it passes. |
| Task 45.6 (Specification §3, §7) | §3 estimates the drafter's step at about 37% (the 360M) and 8% (the 1.7B) of a target step from file sizes; measured, a 135M step is 45% and 15% (6.3 ms against 14.0 and 41.3, f32). §7 expects the unblocked product's loss to "matter little at 2 to 17 rows"; measured, the pass costs 1.2 to 1.8 steps at 2 or 3 rows, 1.7 to 3.1 at 5 and 2.5 to 5.3 at 9, because the unblocked product saves weight reads and not arithmetic. | Specification §3 and §7: state the measured figures in place of the estimates (plan §8, Phase 45). No requirement changes: FR-72 promises exactness, not speed. |
| Task 46.3 (Specification §8) | §8 describes the result as `Generation` extended with the speculation statistics; implemented as a separate `SpeculativeGeneration` (ids, `Stats`, seed, `SpeculationStats`) so that `Generation`, which `generate`, chat and the benchmark construct, is unchanged (FR-79). | Specification §8: name `SpeculativeGeneration`. No requirement changes. |

## 10. Open Questions

Settled by the owner on 2026-12-04 (Requirements §13, resolved since 0.16): greedy identity is exact, with no near-tie exception; speculation runs in both weight modes; the 360M's int8 deviation is reported and not judged by S-12; chat speculation is release 0.7.1, not this one.

Open, each with its resolver in Requirements §13 or Specification §19, which are the places to read them:

- The default `k` and the list measured; S-15's draws and pass line (owner, from §8's measurements).
- The two models' revisions and the exactness of the unblocked quantized product (this plan, tasks 44.2 and 45.1; the owner only if the bytes differ or the product is not exact).
