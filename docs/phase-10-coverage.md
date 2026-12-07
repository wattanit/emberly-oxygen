# Phase 10, task 10.1: the 0.x tests, the requirements they verified, and what covers each restated ID

Written before any deletion (2026-12-06). Source of the lists: the test files and unit tests that the 1.0 fast tier does not run, and the requirement IDs in their headers and test names. The withdrawn IDs are those of Requirements §13; every other ID a 0.x test verified is *restated* and must stay covered.

## 1. Every 0.x test file and what it verified

| File | Tests | Lines | Verified | Status | Covered now by |
| --- | ---: | ---: | --- | --- | --- |
| `crates/oxygen/tests/batched.rs` | 8 | 183 | FR-40, FR-41, FR-47 | withdrawn (CPU batched pass, identical-output rule) | — |
| `crates/oxygen/tests/bench_support.rs` | 35 | 519 | FR-8, FR-9, FR-41 to FR-45 (0.x benchmark helpers) | FR-8, FR-9, S-7 restated; the rest withdrawn | `bench.rs` (20 tests: fr8_, fr9_, fr10_, s7_) |
| `crates/oxygen/tests/chat.rs` | 15 | 252 | FR-33 to FR-37 on SmolLM2 instruct | FR-33 to FR-37 restated; FR-29 withdrawn | `chat_template.rs` (fr33_, fr34_, fr35_, s11_), `engine.rs` (fr34_, fr35_, fr36_); FR-37: gap, see section 4 |
| `crates/oxygen/tests/chat_check.rs` | 6 | 131 | S-11 check (FR-39) | S-11 restated | `chat_template.rs` (s11_*), `quality_harness.rs` (S-11 on the stored conversations) |
| `crates/oxygen/tests/chat_controls.rs` | 4 | 145 | S-11 negative controls | S-11 restated | `chat_template.rs` (s11_*), `quality_harness.rs` |
| `crates/oxygen/tests/chat_report.rs` | 3 | 63 | FR-39 reported figures | withdrawn (FR-39) | — |
| `crates/oxygen/tests/chat_speculation.rs` | 2 | 139 | S-16, FR-84 to FR-87 | withdrawn (speculation) | — |
| `crates/oxygen/tests/comparison.rs` | 39 | 346 | S-1 to S-4, S-9, S-11 comparison functions | S-1 to S-4, S-9 withdrawn; S-11 restated | `chat_template.rs` s11_*; S-17 and S-18 measures: `quality_helper.rs`, `quality_harness.rs` |
| `crates/oxygen/tests/correctness.rs` | 5 | 225 | FR-5, FR-13 to FR-15, S-1 to S-5 (64-bit harness) | FR-5, S-1 to S-4 withdrawn; FR-13 to FR-15, S-5 restated | FR-13 to FR-15: `spm_tokenizer.rs`; S-5: `quality_harness.rs` (one row per category, never merged) |
| `crates/oxygen/tests/divergence.rs` | 6 | 106 | FR-6, S-2 (synthetic captures) | FR-6 restated; S-2 withdrawn | `quality_harness.rs` fr6_* (first position and layer; outlier and flat profile) |
| `crates/oxygen/tests/fixture_reader.rs` | 29 | 536 | FR-4, FR-7, FR-31, FR-39 (the 0.x f64 fixture reader) | FR-4, FR-7 restated; FR-31, FR-39 withdrawn | `quality_harness.rs` fr4_* (references open, manifest, tamper), fr7_*; `gemma.rs` fr7_* |
| `crates/oxygen/tests/instruct_model.rs` | 4 | 74 | FR-32, FR-33 (SmolLM2 instruct files) | FR-32 withdrawn; FR-33 restated | `chat_template.rs` (markers are single tokens, s11_*) |
| `crates/oxygen/tests/int8_deviation.rs` | 20 | 429 | FR-58, S-12, S-5 | FR-58, S-12 withdrawn; S-5 restated | `quality_harness.rs` (per category, never merged) |
| `crates/oxygen/tests/kernel.rs` | 18 | 369 | FR-25, FR-40, S-6 (CPU matvec and matmul) | FR-25, FR-40 withdrawn; S-6 restated | `kernels.rs` s6_* (bit-identical runs of matvec, attention, router, experts), `prompt_kernels.rs`, `engine.rs` s6_* |
| `crates/oxygen/tests/negative_controls.rs` | 11 | 238 | S-1, S-2, S-9, FR-40, FR-43, FR-46 faults | withdrawn (64-bit oracle faults) | negative controls of the new harness: `quality_harness.rs`, `kernels.rs` (wrong-scale controls) |
| `crates/oxygen/tests/pair_check.rs` | 5 | 85 | FR-71, FR-12 (drafter pairs) | FR-71 withdrawn; FR-12 restated | `model_config.rs` fr12_*, `gguf.rs` fr12_* |
| `crates/oxygen/tests/qwen_bias.rs` | 2 | 76 | FR-61, FR-65 | withdrawn (Qwen2.5) | — |
| `crates/oxygen/tests/qwen_chat.rs` | 4 | 94 | FR-63, FR-64, S-11 (Qwen2.5) | FR-63, FR-64 withdrawn; S-11 restated | `chat_template.rs` s11_* |
| `crates/oxygen/tests/qwen_sampling.rs` | 3 | 55 | S-9, FR-65 (Qwen2.5) | withdrawn | — |
| `crates/oxygen/tests/qwen_threads.rs` | 4 | 83 | FR-43, FR-61, FR-67, S-6 (Qwen2.5 threads) | FR-43, FR-61, FR-67 withdrawn; S-6 restated | S-6: `kernels.rs`, `engine.rs` s6_* (1.0 has no CPU threads) |
| `crates/oxygen/tests/qwen_workloads.rs` | 3 | 50 | FR-68, Spec §12 workload lengths | withdrawn (FR-68) | `bench.rs` fr8_* (chat workloads) |
| `crates/oxygen/tests/report.rs` | 16 | 282 | S-5, FR-5, FR-6, S-4, S-9, S-11, FR-39 (the pass/fail table) | S-5, FR-6, S-11 restated; the rest withdrawn | `quality_harness.rs` (report without verdict, per category), `chat_template.rs` |
| `crates/oxygen/tests/reproducibility.rs` | 1 | 61 | S-6 | S-6 restated | `kernels.rs` s6_*, `engine.rs` s6_*, `decode.rs`, `prompt.rs` (bit-identical runs) |
| `crates/oxygen/tests/sampled_generation.rs` | 12 | 174 | FR-26 to FR-30 on the real SmolLM2 | FR-26 to FR-28, FR-30 restated; FR-29 withdrawn | `sampling.rs` unit tests (fr26_, fr27_, fr30_), `engine.rs` fr28_*, `gemma.rs` fr28_*, fr30_* |
| `crates/oxygen/tests/sampling_check.rs` | 5 | 146 | S-9, FR-5, FR-27, FR-31 | S-9, FR-5, FR-31 withdrawn; FR-27 restated | `sampling.rs` fr27_* |
| `crates/oxygen/tests/speculation.rs` | 4 | 237 | S-14, FR-73, FR-74, FR-82 | withdrawn (speculation) | — |
| `crates/oxygen/tests/streaming.rs` | 4 | 96 | FR-15 (the streaming check) | FR-15 restated | `spm_tokenizer.rs` fr15_* (Thai, emoji, CJK into single bytes; a stream equals its one-shot decode) |
| `crates/oxygen/tests/threads.rs` | 3 | 85 | FR-43, S-6 | FR-43 withdrawn; S-6 restated | as `qwen_threads.rs` |
| `crates/oxygen/tests/verify_pass.rs` | 3 | 148 | FR-72, S-13 | withdrawn (speculation) | — |
| `crates/oxygen-cli/tests/chat.rs` | 18 | 223 | FR-33 to FR-38 through the 0.x binary | FR-33 to FR-38 restated | `gemma.rs` fr38_*, fr36_*, fr28_* chat, fr21_*; FR-37: gap, see section 4 |
| `crates/oxygen-cli/tests/chat_logging.rs` | 4 | 101 | FR-20, FR-23 for chat | restated | `gemma.rs` s8_* (verbosity, log file) |
| `crates/oxygen-cli/tests/chat_speculation.rs` | 10 | 238 | FR-84 to FR-87, FR-81, S-8, S-16 | withdrawn (speculation); S-8 restated | `gemma.rs` s8_* |
| `crates/oxygen-cli/tests/cli.rs` | 17 | 265 | FR-17 to FR-21, FR-24, S-6 (0.x commands) | restated | `gemma.rs` fr19_*, fr21_*, fr18_*, s8_* |
| `crates/oxygen-cli/tests/logging.rs` | 2 | 121 | FR-20, FR-22, FR-23, S-8 | restated | `gemma.rs` s8_*, fr19_* (empty standard error by default) |
| `crates/oxygen-cli/tests/qwen_chat.rs` | 6 | 100 | FR-37, FR-63, FR-64 (Qwen2.5 chat) | FR-63, FR-64 withdrawn; FR-37 restated | FR-37: gap, see section 4 |
| `crates/oxygen-cli/tests/sampling.rs` | 9 | 125 | FR-26 to FR-30 options through the 0.x binary | restated | `gemma.rs` fr28_*, fr30_*, `sampling.rs` unit tests |
| `crates/oxygen-cli/tests/speculation.rs` | 12 | 301 | FR-77, FR-80, FR-81, S-8 | withdrawn (speculation) | — |
| `crates/oxygen/src/legacy/*.rs` (the 0.x engine with its unit tests: CPU forward pass, thread pool, kernels, int8, speculation, SmolLM2 and Qwen2.5 model code) | 228 | 9039 | FR-11, FR-12, FR-18, FR-23, FR-25 to FR-28, FR-40 to FR-54, FR-70 to FR-81, S-6 on the 0.x engine | as the rows above | the tests named in section 2 |
| `crates/oxygen-cli/src/cli.rs` (the 0.x commands; its 3 unit tests are on the 0.x chat defaults of SmolLM2 and Qwen2.5; the log, standard-input and clock helpers stay) | 3 | 592 | FR-37, FR-64, FR-30 | FR-37 restated | FR-37: gap, see section 4 |

Total in these rows: **583 tests** in 16532 lines. Not tests but removed with them: the 0.x benchmark (`benches/benchmarks.rs` and `benches/support/`, 1,586 lines; FR-8 to FR-10 of 0.x, whose 1.0 counterpart is `src/bench/` and `tests/bench.rs`), the test helpers only these files use (`tests/common/`, 1,808 lines), and the `bench-kernels` and `negative-controls` features and the `matrixmultiply` dev-dependency they needed.

## 2. Each restated ID and the test that covers it now

| ID | What it says | Covered by (test functions or unit-test groups that stay) |
| --- | --- | --- |
| FR-4 | Expected outputs stored, not rerun | `quality_harness.rs`: fr4_the_tiny_references_open_…, fr4_a_recorded_manifest_detects_…, fr4_a_tampered_reference_is_reported_… |
| FR-6 | The first diverging position and layer | `quality_harness.rs`: fr6_the_first_diverging_position_and_layer_are_located_…, fr6_the_first_layer_that_stands_out_…, fr6_a_position_far_above_… |
| FR-7 | One command, offline | `quality_harness.rs` fr7_the_report_states_that_no_threshold_…; `gemma.rs` fr7_the_quality_command_prints_the_report_offline_…; `q6k_model.rs` fr7_… |
| FR-8, FR-9, FR-10, S-7 | Fixed measurements, cumulative record, optimized builds only, benchmark conditions | `bench.rs` fr8_*, fr9_*, fr10_*, s7_*; `gemma.rs` fr10_the_bench_command_refuses_a_build_with_debug_assertions_… |
| FR-11 | Published files, unconverted | `gguf.rs` fr11_every_metadata_value_type_is_read; `kernels.rs` fr11_*; `engine.rs` fr11_the_engine_runs_the_q6_k_model_… |
| FR-12 | Unsupported models fail loudly | `model_config.rs` fr12_* (field-by-field rejections), `gguf.rs` fr12_each_way_a_file_can_be_wrong_…, `gemma.rs` fr12_a_missing_model_is_an_error_naming_the_expected_files |
| FR-13, FR-14, FR-15 | Exact encoding, exact decoding, no broken characters | `spm_tokenizer.rs` fr13_* (encode corpus, decode corpus, each of the 262,144 tokens alone), fr14_*, fr15_* |
| FR-16 | Greedy generation | `engine.rs` fr16_greedy_generation_from_a_prompt_equals_the_references_continuation_on_every_prompt; `sampling.rs` fr29_* (temperature 0 is a point mass) |
| FR-17, FR-20 | Streamed output; clean output stream | `gemma.rs` fr19_generate_prints_the_generated_text_and_nothing_else_and_stderr_is_empty_by_default (its comment names FR-17 and FR-20); `spm_tokenizer.rs` fr15_*; `gemma.rs` fr38_chat_reads_…_streams_each_reply |
| FR-18 | Context limit enforced | `engine.rs` fr18_…; `gemma.rs` fr18_a_prompt_that_does_not_fit_the_context_…; `decode.rs` fr92_… |
| FR-19, FR-21 | Generate command; run statistics | `gemma.rs` fr19_* (argument and standard input), fr21_stats_go_to_standard_error_…, fr21_chat_stats_… |
| FR-22, FR-23, FR-24 | System log, verbosity levels, log to file | `gemma.rs` s8_the_output_is_identical_at_every_verbosity_with_statistics_and_with_a_log_file (`request finished` at -v, `token chosen` at -vv, `layer encoded` at -vvv; the file receives the log) |
| FR-26, FR-27, FR-30 | Sampling controls, repetition penalty, options | `sampling.rs` fr26_* (12), fr27_*, fr30_*; `gemma.rs` fr30_a_value_out_of_range_is_an_error_naming_the_option_and_the_value |
| FR-28 | Seeded generation | `engine.rs` fr28_*; `gemma.rs` fr28_a_sampled_run_prints_the_seed_…, fr28_a_sampled_chat_prints_its_seed_once_… |
| FR-33, FR-34, FR-35 | Chat template, a reply ends at the end-of-turn token, history is text | `chat_template.rs` fr33_*, fr34_* (three), fr35_*, s11_*; `engine.rs` fr34_*, fr35_* |
| FR-36 | The context limit holds across turns | `engine.rs` fr36_a_turn_that_does_not_fit_is_refused_…; `gemma.rs` fr36_a_rejected_turn_prints_its_error_… |
| FR-37 | Chat samples by the model's published defaults | **Gap** (the 1.0 chat command is greedy by default and reads no sampling defaults). Closed by new tests before any deletion: section 4. |
| FR-38 | Chat mode | `gemma.rs` fr38_chat_reads_one_message_per_line_streams_each_reply_and_ends_at_slash_exit, fr38_a_system_message_is_part_of_the_conversation |
| S-5 | Judged per category | `quality_harness.rs` ("one row per category, never merged (S-5)") and the per-category S-17 table of the report |
| S-6 | Reproducible output | `kernels.rs` s6_* (matvec, attention, router, experts: two runs bit-identical), `engine.rs` s6_the_same_seed_gives_the_same_tokens_…, `decode.rs`, `prompt.rs` |
| S-8 | Logging changes nothing | `gemma.rs` s8_the_output_is_identical_at_every_verbosity_… |
| S-10 | Draws follow the distribution | `sampling.rs` s10_* (chi-square), `engine.rs` s10_draws_at_the_real_vocabulary_size_… |
| S-11 | Chat template agreement | `chat_template.rs` s11_* (text character for character, token IDs, thinking flag); `quality_harness.rs` (S-11 section of the report) |
| HC-1 | Built in-house | `hc1_dependencies.rs` (the dependency tree has no inference or linear-algebra crate; the check catches a forbidden crate) |
| HC-2 | Test-only oracles and baselines | `hc1_dependencies.rs` (none is linked into the engine); the baselines run through other processes only (`src/bench/`) |
| HC-4 | Quality before performance | A rule about releases that no 0.x test verified (it is named in their headers only); the report's S-17 to S-19 sections and Phase 13's order apply it. |

## 3. Withdrawn IDs

The 0.x tests that verified only withdrawn IDs go with no replacement, as Requirements §13 says: FR-1, FR-2, FR-5, S-1 to S-4 (64-bit oracle thresholds); FR-25, FR-40 to FR-54 (CPU kernel series); FR-29, FR-47, FR-50, FR-53, FR-56, FR-66, FR-79 (output identical to an earlier release); FR-31, S-9 (oracle sampling distributions); FR-32, FR-39, FR-60 to FR-65, FR-67 to FR-69, FR-82 (SmolLM2 instruct, Qwen2.5, SmolLM2-360M); FR-55 to FR-59, S-12 (8-bit weights); FR-70 to FR-81, FR-83 to FR-88, S-13 to S-16 (speculation).

## 4. Gaps

One: **FR-37** (a chat samples with the model's published generation defaults unless the user overrides them; one seed serves the conversation). The 0.x tests (`oxygen-cli/tests/chat.rs`, `qwen_chat.rs`, the unit tests in `cli.rs`) verified it for SmolLM2 and Qwen2.5. The 1.0 `chat` command takes its sampling options with greedy defaults and reads nothing from `generation_config.json` but the stop IDs. It is closed by new tests first (the library reads `temperature`, `top_k` and `top_p` from the file; the command applies them as defaults, and `--temperature 0` makes the controls the user did not set neutral) and then the code. The tests (all FR-37): in `crates/oxygen/tests/chat_defaults.rs`, `fr37_the_defaults_are_read_from_the_published_generation_config`, `fr37_a_file_without_a_default_is_an_error_naming_the_key_and_the_file`, `fr37_with_nothing_given_a_chat_samples_with_the_published_defaults_and_no_seed_yet`, `fr30_fr37_an_option_the_user_gives_replaces_only_its_own_default`, `fr37_temperature_zero_makes_the_controls_the_user_did_not_set_neutral`; in `crates/oxygen-cli/tests/gemma.rs`, `fr37_a_chat_with_no_sampling_option_samples_with_the_published_defaults` (seen failing before the code: no seed line, because the chat was greedy) and `fr37_temperature_zero_alone_is_a_greedy_chat_with_no_seed_and_no_warning`. The code: `chat::GenerationDefaults` and `chat::ChatControls` (Gemma-specific, in `chat/`), and the command's four sampling options became optional so that a control not given takes the published default for `chat` and stays neutral for `generate` (FR-16).

## 5. What stays on disk (owner's limit: fixtures, models and the build cache are not deleted)

Nothing untracked or ignored was deleted. The kept tokenizer and safetensors unit tests (Spec §1.2 keeps the byte-level BPE tokenizer and the safetensors reader) still read some of the 0.x files, so those files are not 0.x-only. Sizes are the apparent sizes on this machine.

| Path (git-ignored) | Size | Used by what stays | 0.x-only part |
| --- | ---: | --- | ---: |
| `fixtures/smollm2-135m/` | 1.99 GiB | `tokenizer-corpus.json` (2 MiB), read by the tokenizer unit tests | 1.98 GiB (the 64-bit and 32-bit logits and layer outputs of 12 prompts, `manifest.json`) |
| `fixtures/qwen2.5-0.5b-instruct/` | 4.57 GiB | `tokenizer-corpus.json` and `manifest.json` (4 MiB), read by the tokenizer unit tests | 4.57 GiB (logits, sampling distributions, `chat.json`) |
| `fixtures/smollm2-135m-instruct/` | 101 MiB | nothing | 101 MiB (chat logits, `chat.json`) |
| `fixtures/smollm2-360m-instruct/` | 2.49 GiB | nothing | 2.49 GiB (logits, `chat.json`, `manifest.json`) |
| `models/smollm2-135m/` | 259 MiB | `tokenizer.json`, and `model.safetensors` (257 MiB) for the safetensors reader's real-file test | none |
| `models/qwen2.5-0.5b-instruct/` | 949 MiB | `tokenizer.json` (2 MiB) for the tokenizer tests | `model.safetensors`, 942 MiB |
| `models/smollm2-135m-instruct/` | 259 MiB | nothing | 259 MiB |
| `models/smollm2-360m-instruct/` | 692 MiB | nothing | 692 MiB |
| `models/smollm2-1.7b-instruct/` | 3.19 GiB | nothing | 3.19 GiB |

Together the 0.x-only parts are about 9.5 GiB of fixtures and 5.1 GiB of models. `fixtures/gemma-4-26b-a4b-it/` (5 MiB), `models/gemma-4-26b-a4b-it*` and `target/` are used by 1.0 and stay. The tracked `results/benchmarks.jsonl` keeps its 0.x rows (Requirements §12).
