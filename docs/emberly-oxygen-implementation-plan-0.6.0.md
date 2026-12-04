# Emberly Oxygen — Implementation Plan for Release 0.6.0

Dec 2, 2026 · @Wattanit

**Target release:** 0.6.0\
**Owner:** Wattanit\
**Built against:** Emberly Oxygen — Requirements 0.15 (upstream; approved on 2026-12-04), Emberly Oxygen — Technical Specification 0.12 (upstream; approved on 2026-12-04)

This is a living working document, not part of the SFD suite: it has no document version or status and is edited in place as work proceeds. It expands the Technical Specification's milestones M27 to M32 into seven phases with ordered tasks and exit checks. It owns sequencing and task breakdown only; WHAT stays in the Requirements and HOW stays in the Specification, and every task cites the IDs it satisfies.

Phases are numbered on from 0.5.0's (Phases 32 to 36), so their to-do files in `docs/todo/` keep unique names: this release's are Phases 37 to 43.

**What this release is.** One idea: a second model family. Qwen2.5-0.5B-Instruct (and no other Qwen model) runs through the engine, proved against the 64-bit reference like SmolLM2 (FR-60 to FR-69). The forward pass is generalized only where the two families differ: a bias on the query, key and value projections (FR-61), the tokenizer's own pre-tokenizer and NFC normalization (FR-62), the chat template and its default system message (FR-63) and the published chat sampling defaults (FR-64), selected by a closed `Family` enum (Specification §3). SmolLM2's output is identical to 0.5.0's in both weight modes (FR-66); int8 is judged on Qwen by S-12 (FR-67). The release is not a speed release: it records what a second family costs (FR-68).

## 1. Working rules

All of 0.5.0's rules hold. The ones this release leans on, and what it adds:

- **Phase order is fixed.** Phase 38 does not start until Phase 37's exit check passes; 39 not until 38's; and so on to 43. The tokenizer (39) needs the oracle's corpus and tables (38); the forward pass (40) needs the tokenizer to encode the fixtures' prompts.
- **SmolLM2 is not touched.** Every existing test passes unchanged, and the guard listing of 0.5.0 (task 37.2) is equal, in the `f32` and in the `int8` mode, at 1 and at the default thread count, after every phase that changes engine code. A difference is a defect, not a finding (FR-66). SmolLM2's fixtures, prompts and chat conversations are not regenerated or edited: a prompt a new model needs is added with a model tag, never changed in place (Specification §10).
- **One idea only.** No SIMD intrinsics, `unsafe`, 4-bit, quantized activations or KV cache, no Qwen3 and no hybrid attention, no sliding window, no other Qwen size, no trait for families (Requirements §2.2, Specification §3).
- **Changes to the kernels are output-neutral or they do not happen.** A hand-over threshold decides who does a sum, so it may change (task 40.6); the tile shape or the chunk of the blocked product changes the order of additions and so SmolLM2's output, which FR-66 forbids, so they stay as 0.4.2 set them.
- **Tests before code.** Each new unit is given tests first, seen to fail before the code exists. `Fault::DroppedBias` is added with the forward pass in Phase 40 (Specification §17).
- **The thresholds are the owner's.** S-1 to S-4, S-9 and S-12 are applied to Qwen2.5 as they are; if a measurement exceeds one the plan stops and reports, and sets nothing (FR-65, FR-67).
- **One phase, one commit,** with a body paragraph and **no attribution line** (the owner's standing rule). Docs-only commits carry the `[docs]` prefix. Each phase ends with a passing `cargo test --no-fail-fast` whose whole summary is read.
- **Every test names the HC, FR or S item it verifies** (Specification §17).
- **No new Rust or Python dependency** (Specification §15). The oracle's lockfile changes only if the pinned `transformers` cannot load Qwen2 (task 37.3), and then the owner is asked first. NFC is in this project (Specification §6, §19).
- **Throwaway scripts and profiles stay out of the repository;** their results go in §9 with how they were produced.
- **Approved documents are not edited without the owner's permission.** What the work finds goes in §10. Requirements 0.15 and Specification 0.12 were approved on 2026-12-04 after the compliance review, so they are not edited in place: what a phase finds is recorded in §10 and absorbed by a version bump at task 43.5.
- **The SFD is settled before any merge** (task 43.5), including the compliance review of the sfd-standard.
- **Work happens on `release/0.6.0`,** created from `develop` in task 37.1 (the default branch name, by the plan's author; the owner may rename it). Nothing is pushed, tagged or merged to `develop` or `main` without the owner's explicit order at that moment.

## 2. Phase 37 — The opening: the branch, the guard and the oracle's feasibility (before M27)

**Proves:** SmolLM2's exact 0.5.0 output is recorded before anything changes, and the oracle can run Qwen2.5 at all. **Satisfies:** FR-66, FR-65, Specification §10.

| # | Task | Cites |
| --- | --- | --- |
| 37.1 | Create `release/0.6.0` from `develop` (confirm `develop` is the 0.5.0 merge and the tree is clean); commit Requirements 0.15, Specification 0.12 and this plan with their to-do files as one `[docs]` commit. | Spec §16 |
| 37.2 | On the unchanged 0.5.0 build, record the guard listing in a scratchpad (the program of plan 0.4.3 task 26.3 as adapted in plan 0.5.0 task 32.3: the ids of the runs and a digest of the bits of the last logits, the all-position logits with the capture and every chat turn), in the `f32` and in the `int8` mode, at 1 and at the default thread count. It is the 0.5.0 reference for every later phase. | FR-66, Spec §11 |
| 37.3 | Oracle feasibility: download Qwen2.5-0.5B-Instruct at the pinned revision (the only network step; confirm the revision is still what Specification §3 lists and record the files' sizes), load it in the pinned `transformers` as `Qwen2ForCausalLM` in 64-bit with eager attention, run the 512-token `long` prompt once, and record peak memory, time and free disk. If the pinned library cannot load it, stop and ask the owner before changing the lockfile. | FR-65, Spec §10 |
| 37.4 | Read the benchmark harness and `benches/prompts.json` and record in §9 how the 32 and 512 token prompts are built, and what has to change for another tokenizer (Specification §12, §19). | FR-68, Spec §19 |

**Exit check:** the branch exists with the docs committed; the guard listing exists and is read twice to be reproducible; the oracle runs Qwen2.5; §9 holds the findings of 37.3 and 37.4.

## 3. Phase 38 — The Qwen oracle (M27)

**Proves:** the second reference exists, for every category, for sampling and for chat, with the tables the tokenizer needs. **Satisfies:** FR-65, FR-39, FR-31, FR-62, S-11.

| # | Task | Cites |
| --- | --- | --- |
| 38.1 | `download.py` gains the `qwen2.5-0.5b-instruct` entry (repository, revision, the three files and the two oracle-only files); the existing entries are untouched. Test first: the table lists the files and a bad model ID is rejected. | FR-65, Spec §10 |
| 38.2 | Prompt validation per model: `validate_prompts.py` takes a model, checks that the `utf8-split` prompts split a multi-byte character and that `long` is about 512 tokens under its tokenizer; a failing category gets model-tagged prompts, appended and never edited (SmolLM2's fixtures stay valid). | FR-3, Spec §10 |
| 38.3 | Generate the fixtures: both precisions, the greedy continuations, the intermediates and the manifest, in `fixtures/qwen2.5-0.5b-instruct/`; the oracle's own start-up checks pass. Record the fixtures' sizes in §9. | FR-1, FR-2, FR-4, FR-65 |
| 38.4 | The sampling reference for Qwen2.5 (the same settings) and the chat reference (the four conversations through its template, stopping on `<|im_end|>` only; the script asserts the engine's default system text and sampling constants equal the published files' and records whether any reply produced `<|endoftext|>`). | FR-31, FR-39, FR-63, FR-64 |
| 38.5 | The tokenizer corpus for Qwen2.5 (contractions, digits, white-space runs, emoji, Thai, all 256 bytes, the added tokens' spellings, composed and decomposed sequences), `oracle/unicode_norm.py` writing `tokenizer/nfc_tables.rs`, and the character classes extended if Qwen's pattern needs them. Record in §9: the byte coverage (Requirements §13), what the reference does with an ID that has no token and whether either model ever picks one, and the Unicode version of the tables. | FR-13, FR-62, Spec §6, §19 |
| 38.6 | `cargo test --no-fail-fast` (no engine code has changed: the whole summary is read and the guard of 37.2 is run once to show it). | FR-66 |

**Exit check:** the fixtures, the sampling and chat references, the corpus and the tables exist; §9 holds the sizes and the findings of 38.5; SmolLM2's fixtures and prompts are byte-for-byte as before (`git status` of the tracked files shows nothing changed in them).

## 4. Phase 39 — The Qwen tokenizer (M28)

**Proves:** the tokenizer reproduces the reference on Qwen2.5 and SmolLM2's is unchanged. **Satisfies:** FR-13, FR-14, FR-15, FR-62, FR-66.

| # | Task | Cites |
| --- | --- | --- |
| 39.1 | Tests first: a test pins the file's facts of Specification §6; the splitter against the corpus per piece; NFC against the reference on composed, decomposed, reordered, Hangul and ASCII text; the added tokens matched literally, the non-special ones included; no beginning-of-sequence token; an ID with no token decodes to nothing; an unknown component or pattern is rejected naming it. Seen to fail. | FR-62, FR-12, Spec §17 |
| 39.2 | NFC in `tokenizer/` from the generated tables, with the ASCII fast path. | FR-62, HC-1, Spec §6 |
| 39.3 | Qwen's splitter, selected by the exact pattern text, and the component dispatch; SmolLM2's splitter is not edited. | FR-62, HC-1, Spec §6 |
| 39.4 | Streaming and decoding on Qwen2.5 (Thai across tokens, the `utf8-split` prompts), through the existing streaming decoder. | FR-14, FR-15 |
| 39.5 | The guard of 37.2 and `cargo test --no-fail-fast`, whole summary read. | FR-66 |

**Exit check:** every corpus case equals the reference; the streaming checks pass; the guard is identical to 0.5.0's; no existing test changed.

## 5. Phase 40 — The family and the bias (M29)

**Proves:** the forward pass runs a second family to the same standard as the first, the harness fails when it should, and the first family did not move. **Satisfies:** FR-60, FR-61, FR-65, FR-66, S-1 to S-4.

| # | Task | Cites |
| --- | --- | --- |
| 40.1 | Tests first (Specification §17): the real `config.json` parses to §3's values; the rejections (sliding window on, untied, disagreeing `architectures`, several end-of-sequence IDs); a missing and an unexpected bias; `add_bias` by hand; the biased tiny model by hand and `prefill` against `step`; the biased product equal to `round(dot) + bias` at thread counts 1, 2, 3, 7 and 16, in both weight modes. | FR-60, FR-61, FR-43, FR-57 |
| 40.2 | `Family`, the configuration and the loader (Specification §3, §5): the biases read and widened, kept f32 in both weight modes, required for `Qwen2` and unexpected for `Llama`. | FR-60, FR-61, FR-12 |
| 40.3 | `add_bias` and its use in `step` and `prefill`, divided by row on the pool above the small operations' hand-over in the batched pass. | FR-61, FR-43, FR-49 |
| 40.4 | Run the harness on Qwen2.5: S-1 to S-4 per category, with the 32-bit distance beside them; record the table in §9. If any category fails a threshold, **stop**: report the measurement to the owner, who decides whether the model or the threshold is wrong (FR-65); nothing is loosened here. | FR-65, S-1 to S-5 |
| 40.5 | `Fault::DroppedBias` and its test: S-1 and S-3 fail on it on Qwen2.5 in every category. | FR-61, Spec §17 |
| 40.6 | Re-measure the hand-over thresholds at Qwen2.5's shapes (Specification §4) with the method of plan 0.4.4 §5, and record in §9; a change to a threshold is the owner's decision and changes no output. The tile and the chunk are not re-tuned (working rules). | FR-68, Spec §4, §19 |
| 40.7 | The guard of 37.2 (both weight modes, 1 and the default count), the thread-count test on Qwen2.5 at 1, 3 and the default, and `cargo test --no-fail-fast`, whole summary read. | FR-66, FR-43 |

**Exit check:** Qwen2.5 passes S-1 to S-4 in every category (or the owner has decided); `DroppedBias` fails the harness; the guard is identical to 0.5.0's; no existing test changed.

## 6. Phase 41 — Qwen chat and sampling (M30)

**Proves:** the per-model parts around the forward pass are right and checked. **Satisfies:** FR-63, FR-64, FR-65, FR-33, FR-37, S-9, S-10, S-11.

| # | Task | Cites |
| --- | --- | --- |
| 41.1 | Tests first: `render` for `Qwen2` against hand-written strings (its default system text, a system message first, several turns, the generation prompt); the markers as IDs 151,644 and 151,645; the family's chat defaults; the CLI's defaults for each model and a user's option replacing one; `--temperature 0` making the unset controls neutral; a faulty renderer using SmolLM2's default text that S-11 must fail. | FR-63, FR-64, Spec §17 |
| 41.2 | `render` by family and `Family::chat_sampling` (Specification §8), and the CLI's family defaults (Specification §9); the existing SmolLM2 tests unchanged. | FR-63, FR-64, FR-37 |
| 41.3 | Run S-11 (rendering and token ids), S-9 and S-10 on Qwen2.5 and print the reported-only chat table; record in §9, including whether a reference reply produced the second stop token (38.4). | S-9, S-10, S-11, FR-39 |
| 41.4 | The guard of 37.2 and `cargo test --no-fail-fast`, whole summary read. | FR-66 |

**Exit check:** S-11, S-9 and S-10 pass on Qwen2.5; the faulty renderer fails S-11; SmolLM2's chat is unchanged; the guard is identical.

## 7. Phase 42 — Int8 on Qwen2.5 (M31)

**Proves:** the lossy mode is judged on a model it was not designed on. **Satisfies:** FR-67, FR-58, S-12, S-5.

| # | Task | Cites |
| --- | --- | --- |
| 42.1 | Run the harness's int8 group on Qwen2.5 (`--weights int8`) and record the table beside `f32`'s in §9: the median, the largest with and without each prompt's first position, the top-1 share and the first departure, per category; report where the 151,936-token vocabulary or the biases move it. | FR-67, FR-58, S-12 |
| 42.2 | If a category is over a threshold of S-12, **stop** and report it: the owner decides, from the measurement, whether the model or the threshold is wrong, and any change enters by version bump (FR-67). If all pass, say so with the margins. | FR-67, S-12 |
| 42.3 | `WrongScale` on Qwen2.5: the harness must fail on it with the thresholds as they are; `DroppedBias` in the int8 mode also fails. | FR-58, FR-61, Spec §17 |
| 42.4 | The thread-count test in the int8 mode on Qwen2.5 with bound 0, the guard of 37.2 and `cargo test --no-fail-fast`, whole summary read. | FR-57, FR-66 |

**Exit check:** the table is recorded and every category passes S-12 (or the owner has decided); both faults fail the harness; the guard is identical.

## 8. Phase 43 — The sweeps and the release (M32)

**Proves:** what a second family costs, and that the first paid nothing. **Satisfies:** FR-68, FR-69, FR-8, FR-9, S-7, HC-4.

| # | Task | Cites |
| --- | --- | --- |
| 43.0 | The benchmark program records `model` on every row, builds the 32 and 512 token workloads per tokenizer (37.4), runs the kernel group at each model's shapes and the sampling group at each vocabulary's size, and reports the KV cache at the full context. Test first: a row names its model. | FR-68, FR-9, Spec §12 |
| 43.1 | Bump the workspace version to 0.6.0 and confirm a clean tree (its own commit, so the rows are recorded from a clean tree at a commit that names the version). | Spec §12, §16 |
| 43.2 | Run `cargo test --no-fail-fast`, then `cargo bench` for both models in both weight modes, at the default log level, under `caffeinate`: the two workloads, the prefill sweep, the decode group and the thread sweep. SmolLM2's rows are read against 0.5.0's; Qwen2.5's are its baseline. A failing test run stops here. Rerun the guard. | FR-68, FR-9, S-7 |
| 43.3 | Record in §9: the rows, peak memory, the load time and the weights' size for each model and mode, and the KV cache at 32,768 tokens; the Thai replies of both instruct models side by side with a plain account of the difference (FR-69); what the second family cost, and any negative result as one. | FR-68, FR-69, Req §12 |
| 43.4 | Release note `docs/releases/0.6.0.md` and the README (status, the models, the chat defaults per model, speed and memory figures, the equality rule for SmolLM2). | Requirements §12 |
| 43.5 | Settle the SFD before the merge question: this plan's §10 rows written into the documents as the owner permits, the sfd-standard compliance review over Requirements and Specification, every pin checked here and in the release note, and the owner's approval of the bumped documents' statuses. | G-14, G-16, G-24, G-25 |
| 43.6 | Owner's review of the rows and the note. Then **stop and ask** before merging or tagging `v0.6.0`. | Spec §16 |

**Exit check:** §9 holds the rows and the Thai comparison; the note and README exist; the owner has reviewed them.

## 9. Measurements and decisions

Filled in as the phases land. Scratchpads are outside the repository; machine: Apple M4 Max, macOS, release builds.

**Branch and docs (task 37.1, 2026-12-04).** `release/0.6.0` created from `develop` (`719f24d`, the 0.5.0 merge's parent line; tree clean apart from the documents); Requirements 0.15, Specification 0.12, this plan and the to-do files of Phases 37 to 43 are one `[docs]` commit.

**The guard listing (task 37.2).** `/tmp/oxy-guard-06` (a scratch program, not in the repository): the program of `/tmp/oxy-guard-05` with a weight-format argument (`f32` or `int8`, through `Model::load_with_format`), built against the unchanged 0.5.0 code (the working tree at `719f24d` plus documents only). 54 lines per listing (12 prompts: last logits, all-position logits with the capture, greedy and seeded ids; three-turn chat greedy and seeded), in the `f32` and the `int8` mode, at 1 and at 12 threads, each taken twice: the two takes are byte-identical in all four cases, so the listing is reproducible. The `f32` listings at 1 and 12 threads are equal to each other and to 0.4.4's reference (`/tmp/oxy-guard-05/out/ref044.t1.txt`), as FR-66 says; the `int8` listings at 1 and 12 threads are equal to each other and differ from the `f32` ones (as int8 should). Saved as `/tmp/oxy-guard-06/out/ref050.{f32,int8}.t{1,12}.{a,b}.txt`; the `a` files are the 0.5.0 reference for every later phase. Run as `guard <repo root> <threads> <f32|int8>`.

**The oracle runs Qwen2.5 (task 37.3).** Repository `Qwen/Qwen2.5-0.5B-Instruct`; the revision of Specification §3, `7ae557604adf67be50417f59c2c2f167def9a775`, is still the repository's latest commit and the one the hub resolves. Files downloaded (sizes match the hub's): `config.json` 659 bytes, `generation_config.json` 242, `model.safetensors` 988,097,824, `tokenizer.json` 7,031,645, `tokenizer_config.json` 7,305, in `models/qwen2.5-0.5b-instruct/` (git-ignored; `download.py` has no entry for it until task 38.1, which will find the files in place). The pinned `transformers` 5.21.0 with `torch` 2.14.1 (the lockfile, unchanged) loads it as `Qwen2ForCausalLM` in 64-bit with eager attention; the query projection has a bias and the output projection has none, as the Specification says. The lockfile does not change. One forward pass of each `long`-category prompt in 64-bit (scratch script `/tmp/oxy_feas_run.py`): `long-prose` 503 tokens 0.81 s, `long-code` 429 tokens 0.65 s, `long-go` 381 tokens 0.57 s, logits `[1, n, 151936]` in float64; load 0.9 s; the process's peak resident memory 5.7 GB (the three passes and the 64-bit weights, 4 GB of them); 353 GB of disk free. **Finding for task 38.2:** under Qwen's tokenizer the `long` prompts are 503, 429 and 381 tokens (SmolLM2's are about 512, and the plan's `long` is about 512 tokens), so `validate_prompts.py` may need a model-tagged `long` prompt; the benchmark's `long` workload is 514 tokens under Qwen's tokenizer (see below).

**The benchmark harness (task 37.4).** `crates/oxygen/benches/benchmarks.rs` reads `benches/prompts.json` (included at compile time) with two English workloads, `short` (158 characters) and `long` (2,376 characters), each with `prompt_tokens` 32 and 512 and `new_tokens` 128. The harness loads `models/smollm2-135m` (hard-coded in `model_dir()`) and refuses to run unless the engine's tokenizer gives exactly `prompt_tokens` for each text and generation runs the full 128 tokens without stopping at the end-of-sequence token. The prefill sweep and the thread sweep take the token IDs of the `long` workload and build the 128-token and 644-token prompts by repeating them from the start (`prefill::prompt_ids`, a cycle), so those lengths depend only on the IDs. The reference tokenizer (`transformers`, `add_special_tokens` default) gives 32 and 512 tokens under SmolLM2 and **33 and 514 under Qwen2.5**. So for Qwen the harness needs: (1) the model directory and the model ID to be an argument or option instead of the literal, with the `model` field in every row (Specification §12); (2) the token counts to be per model in `prompts.json` (the texts are not edited, because changing one starts a new series for SmolLM2: a model-tagged count or a model-tagged text is added); either Qwen's counts are 33 and 514 for the same texts, or a model-tagged text is written for exactly 32 and 512, which keeps the lengths comparable by token count between models; the owner's text of the Specification (§12, §19) names the lengths in tokens, so the second is the faithful choice, and it is decided in Phase 43's task; (3) the sweep's 128 and 644 token prompts need no change; (4) the end-of-sequence check must use the loaded model's one ID (151,645 for Qwen). Nothing in the harness is SmolLM2-specific beyond (1) to (4).

**Phase 38 (the Qwen oracle, 2026-12-04).** Oracle tests are new in `oracle/test_oracle.py` (stdlib `unittest`, no dependency; `cd oracle && uv run python -m unittest test_oracle`: 33 tests, about a minute), each written and seen to fail before its code.

- **Task 38.1.** `download.py` has the `qwen2.5-0.5b-instruct` entry (the revision of 37.3; the five files); `files_of(model_id)` rejects an unknown model; the SmolLM2 entries and revisions are tested unchanged.
- **Task 38.2, the call on the `long` prompts.** The rule is the existing one: a `long` prompt is 480 to 544 tokens under the model's tokenizer ("about 512"). Under Qwen's, `long-prose` is **503 tokens, which passes** (it is inside the band the validator has used since 0.1.0 and SmolLM2's own prompts are 499 to 506, so 503 is as close to 512 as they are); `long-code` (429) and `long-go` (381) fail, and `utf8-split-cjk` has only 2 partial-character tokens under Qwen (it passes: at least one). Two prompts were appended to `prompts.json` and nothing in it was edited (the first twelve entries are tested byte-identical by hash): `long-code-qwen` (533 tokens: `long-code` and the rest of its `report` function with two more methods) and `long-go-qwen` (525 tokens: `long-go` and the rest of `Put` and `Len`), tagged `"models": ["qwen2.5-0.5b-instruct"]` and `"replaces"` the prompt they stand in for. `oracle/prompt_set.py` gives each model its set: SmolLM2's is the original twelve, Qwen's is the ten that pass plus the two replacements. `validate_prompts.py` takes the model ID and passes for both. The guard program of 37.2 reads `prompts.json` and had to skip tagged prompts to stay equal to its reference (it is).
- **Task 38.3.** `generate.py --model qwen2.5-0.5b-instruct` wrote `fixtures/qwen2.5-0.5b-instruct/` in 3 min 8 s (both precisions, 12 prompts, 32 greedy tokens each, none reached `<|im_end|>`, the intermediates and the manifest; the library's own start-up checks passed, with the 64-bit replacement now covering `Qwen2RMSNorm` as well as `LlamaRMSNorm`; the script asserts the configuration's end-of-sequence ID is one number). Sizes: the folder is **4.6 GB** in all: 1.4 GB of 32-bit files, 3.1 GB of 64-bit files (the 12 prompts' 2,384 positions at 1.2 MB each, in 64-bit logits), 70 MB of sampling distributions, 0.2 MB manifest, 4.1 MB tokenizer corpus (SmolLM2's base folder is 2.0 GB: 2.3 times). The generalized `generate.py` was run again for SmolLM2 into a scratch folder: token IDs, continuations and the 64-bit tensor files are byte-identical to the stored ones.
- **Task 38.4.** `sampling_reference.py qwen2.5-0.5b-instruct` wrote the distributions for the same five settings (supports: top-k 40 gives 40, `combined` 2 to 24). `chat_reference.py --model qwen2.5-0.5b-instruct`: the four conversations through the published template (with no tools), greedy, stopping on `<|im_end|>` (151,645) only: three replies end on it after 8, 20 and 7 tokens (`The capital of France is Paris.`, a pirate-less egg, `Your name is Ploy.`), the Thai one runs the 64 tokens. **No reply produced `<|endoftext|>` (151,643)**. The script asserts, and tests pin, that the engine's default system text (`You are Qwen, created by Alibaba Cloud. You are a helpful assistant.`) is what the published template renders when a conversation has no system message, that the markers are IDs 151,644 and 151,645, and that the chat sampling constants (temperature 0.7, top-p 0.8, top-k 20, repetition penalty 1.1) equal `generation_config.json`'s and that the file sets no other control.
- **Task 38.5, the tokenizer corpus and the tables.** `tokenizer_corpus.py qwen2.5-0.5b-instruct`: **7,160 cases** (the shared set, the prompts, 4,000 random strings and the Qwen-only extras: composed and decomposed sequences, singletons, reordering, Hangul, Thai marks, the 22 added tokens alone and in text, every Latin-1 character, the byte-level alphabet; each case also stores the normalized text and the pieces of it), 151,665 single-token decodings and 4,000 random ID sequences; SmolLM2's corpus was regenerated and is byte-identical to the stored file. **Byte coverage (Requirements §13): Qwen2.5's vocabulary has an entry for all 256 byte-level characters; none is dropped** (SmolLM2's lacks 21). **IDs without a token:** the model's vocabulary is 151,936 and the tokenizer names 151,665, so 271 IDs (from 151,665) have no token; the reference's `decode` of each of them alone is the empty string and in a run between tokens they vanish (`[151665, 15, 151935]` decodes to `0`). Neither model's own references ever pick one: the 12 prompts' greedy continuations and the four chat replies contain none, and over all 2,384 positions of Qwen's 64-bit logits (prompts and chat prompts) the top-1 is never one, the best of those 271 logits at least 12.0 below the top logit at every position (SmolLM2: its vocabulary and tokenizer are both 49,152, so none). **Characters classes:** measured from Qwen's own pre-tokenizer: the letter class equals SmolLM2's (141,028 characters), the white-space class equals it (25, with `\r` and `\n`), the number class is **13 characters smaller** (U+11DE0 to U+11DE9 and U+16FF4 to U+16FF6, which the Digits stage of SmolLM2's pre-tokenizer counts and the regex engine's older Unicode does not): the generated file gains `QWEN_NUMBERS`; the other three tables are unchanged. **NFC tables:** `oracle/unicode_norm.py` writes `crates/oxygen/src/tokenizer/nfc_tables.rs` (combining classes: 334 ranges of 54 classes; 2,060 full decompositions; 940 primary compositions; Hangul by arithmetic) **measured from the reference's own NFC and NFD normalizers, not copied from a database**, because they are not equal to Python's: the reference's Unicode data is older than Python 3.12's 15.0.0 (it lacks 112 combining classes, among them U+16FF0 and U+1DFA, 1 decomposition and 1 composition that Python has, and has none that Python lacks; its data version is not stated by the library, so the Unicode version of the tables is "that of `tokenizers` 0.23.3's normalizer, as measured"). The check that the tables compose like the reference passed over every scalar value, every composing pair, every starter followed by every mark (the ones the tables name) and 200,000 seeded random strings (2 min). A Python NFC built from the tables (the algorithm task 39.2 writes in Rust) is the oracle's prototype and is tested against the reference. Rust tests read the two generated tables (`table_tests` in `tokenizer/mod.rs`); `nfc_tables` and `QWEN_NUMBERS` carry `allow(dead_code)` until tasks 39.2 and 39.3 read them.
- **Task 38.6, the gate and a conflict.** Generating the Qwen fixtures broke the existing suite: the harness discovers every `fixtures/*/manifest.json` and `chat.json` (Specification §11, as designed), tries to load `models/qwen2.5-0.5b-instruct` and cannot, because the engine does not read `qwen2` until Phase 40: **35 existing tests failed** (`batched`, `chat_controls`, `chat_report`, `correctness`, `int8_deviation` and others), none of them for a reason other than that. The plan's 38.6 assumed nothing would change. I parked the two discovery files by renaming them in the git-ignored folder (`manifest.json` to `manifest.parked.json`, `chat.json` to `chat.parked.json`); nothing else in the folder is touched, no test or code was changed for it, and **they are renamed back in task 40.7 when the engine loads Qwen2.5**, which is when the harness is meant to start judging it (the corpus, which Phases 39 reads by its own path, is not parked). `cargo test --no-fail-fast` then gives **520 passed, 0 failed, 2 ignored** (516 at 0.5.0 and four new Rust tests); the whole summary was read. The guard of 37.2, rerun on this tree, is byte-identical to the 0.5.0 reference in both modes at 1 and at 12 threads.

## 10. Upstream feedback

Recorded here for the upstream owner; the approved documents are not edited from this plan without the owner's permission. This section is a permanent record. No row yet: the two documents were drafted with this plan, and what reading Qwen2.5's published files found is already in Requirements 0.15 and Specification 0.12 (their feedback sections).

| Found in | Finding | Proposed wording |
| --- | --- | --- |
| Task 38.3, 38.6 (Specification §11, §19) | The harness discovers every fixtures folder with a manifest or a chat file, so the Qwen2.5 fixtures made in Phase 38 made 35 existing tests fail until the engine reads `qwen2`; the plan's Phase 38 gate had assumed no effect. | Specification §11: say that a fixtures folder whose model the engine cannot yet load is parked until its phase; or plan: generate the fixtures in the phase that can load them. Handled here by parking the two discovery files (task 40.7 restores them). |
| Task 38.5 (Specification §6, Requirements §13) | The reference's NFC data (the `tokenizers` 0.23.3 normalizer) is older than Python's Unicode 15.0.0, so the tables are measured from the reference and not taken from `unicodedata`; Requirements §13's byte coverage is closed: Qwen2.5's vocabulary has all 256 byte-level characters. Qwen's `\p{N}` is 13 characters smaller than SmolLM2's Digits class (U+11DE0 to U+11DE9, U+16FF4 to U+16FF6). | Specification §6 and §19: name the reference as the source of the NFC tables and the 13 characters; Requirements §13: byte coverage resolved, none dropped. |
| Task 38.2 (Specification §10) | Under Qwen's tokenizer two of the three `long` prompts are far from 512 tokens (429, 381); prompts were appended with `models` and `replaces` tags. | Specification §10: describe the two tags. |


## 11. Open Questions

Settled by the owner on 2026-12-04: NFC is built in this project, not taken from a crate (task 39.2, Specification §6). Open at the start: whether the hand-over thresholds hold at Qwen2.5's shapes (task 40.6); what the reference does with an ID that has no token (task 38.5); how the benchmark builds prompts for another tokenizer (task 37.4); whether the thresholds of S-1 to S-4 and S-12 hold for a 151,936-token vocabulary (tasks 40.4, 42.2). The first three are settled by measurement; the last two by the owner if a measurement exceeds a threshold.
