# Emberly Oxygen — Implementation Plan for Release 1.0.0-alpha.1

Dec 5, 2026 · @Wattanit

**Target release:** 1.0.0-alpha.1 (milestone M1, "it runs, correctly")\
**Status:** approved\
**Owner:** Wattanit\
**Built against:** Emberly Oxygen — Requirements 1.0 (upstream; approved 2026-12-05), Emberly Oxygen — Technical Specification 1.0 (upstream; approved 2026-12-05). Both as of `develop` at `e4a6cb0`, with Specification 1.0 amended in place before coding (§6, owner's rule).

This is a living working document, not part of the SFD suite: it has no document version and is edited in place as work proceeds, while its Status says whether the owner has approved it. It expands the Specification's milestone M1 (§18) into 13 phases with ordered tasks and exit checks. It owns sequencing and task breakdown only; WHAT stays in the Requirements and HOW in the Specification, and every task cites the IDs it satisfies.

Phases are numbered from 1 because 1.0 starts a new line; their to-do files are `docs/todo/phase-N-*.md`. The 0.x plans and to-dos are in `docs/archive/0.x/`.

**What this release is.** One idea: the engine computes Gemma 4 26B A4B correctly on the GPU. It loads the official QAT GGUF, runs the forward pass on Metal with straightforward kernels, tokenizes and applies the chat template, chats from the command line (greedy and sampled), prints its time, speed, power and energy, and is judged against two 32-bit references (the same weights, and the unquantized model). The first numbers of llama.cpp and MLX on this machine are recorded beside its own. The 0.x model code is removed.

**What the release does not do.** Cache reuse across turns (FR-93), thinking mode as a feature (FR-96; only its rendering is checked, task 8.4), the HTTP API, the download command and the configuration file (FR-103 to FR-106, C-1), idle unloading, the task check (S-20), presets and the governor (FR-94, FR-95, FR-97, S-21), kernel tuning, the sustained workload (Requirements §9), and thresholds set by anyone but the owner. The release note says so.

## 1. Working rules

- **The documents are approved before code.** Requirements 1.0 and Specification 1.0 are approved. Until coding starts, findings are folded into them at 1.0 without a version bump (owner, 2026-12-05); the drafting findings of §6 were folded in this way before Phase 1. From Phase 1 on, what the phases find goes to §6 and is absorbed by the next version bump.
- **Phase order is fixed,** except that Phase 3's full references run in sessions on the owner's go (decision 3) alongside whichever phase is current. A phase does not start until the previous exit check passes. The order puts the riskiest unknowns first: IOReport and zero-copy mapping (Phase 1), the real file's tensor types and the tokenizer's build (Phase 2), the oracle's feasibility and run time (Phase 3), the first correct Metal layers (Phase 4).
- **Test cadence (the owner's).** A phase gate is the **fast tier** only (`scripts/fast-tier.sh`): unit tests, the tokenizer corpus, the chat renderings, the tiny Gemma-4-shaped models through every kernel against their references, the harness on a tiny model, and one short real-model smoke (from Phase 7). About 5 minutes. Every slow real-model sweep is `#[ignore]`d and runs **once, in Phase 13**, or in a phase whose own exit check is a real-model gate (Phases 3 and 7, each a few minutes per check, priced in §4). The whole slow tier is not run otherwise.
- **The 0.x tests leave the gate at Phase 1.** The 0.x fast tier alone ran about 4 minutes, so keeping it in every gate would leave nothing for the new tests. Phase 1 runs it twice (before and after moving the code aside) and then drops it from the script; Phase 10 deletes it.
- **Quality is judged by agreement, not by parts per million,** and by no threshold until the owner sets one (Requirements §7, §11). The plan reports measures and never weakens a test to pass.
- **No one-technique-per-release and no per-part measurement.** Several things land together; nothing is benchmarked before Phase 13, and no sustained workload runs.
- **Gemma-specific code stays in `model/`, `chat/` and the kernels,** and out of `session/`, `governor/`, `meter/` and the server (Specification §1.1); the session takes a model through an interface, not its types. Review checks the imports.
- **Tests before code.** Each unit is given tests first, seen to fail against a stub, and §5 says so when it could not be.
- **`unsafe` is confined** to `gpu/`, `meter/` and the memory mapping, each block states its invariant, and a test enforces the confinement (task 1.5).
- **No new dependency** beyond Specification §15's table. The oracle's Python dependencies are pinned in `uv.lock` (HC-3).
- **Every test names the HC, FR, S or Spec item it verifies.**
- **One phase, one commit,** with a body paragraph and **no attribution line** (the owner's standing rule; the `emberly-oxygen-release-commits` skill). Docs-only commits carry `[docs]`.
- **Downloads, installs and the use of administrator rights wait for the owner** (§7, decisions 1 to 5 and 9). The plan never starts one unasked.
- **Throwaway scripts stay out of the repository;** their results go in §5.
- **Work happens on `release/1.0.0-alpha.1`,** cut from `develop` at `e4a6cb0`, in the worktree `/Users/wattanit/emberly-oxygen-wt-alpha1`. Nothing is pushed, tagged or merged, and no branch or tag is deleted, without the owner's explicit order at that moment.

## 2. Phases

| Phase | Name | Effort | Slow or real-model runs |
| --- | --- | --- | --- |
| 1 | [Meter and Metal bring-up (the first risk spikes)](todo/phase-1-meter-and-metal-bring-up.md) | 2 to 3 days | none |
| 2 | [The pin, the download and the GGUF reader](todo/phase-2-pin-and-gguf-reader.md) | 3 to 4 days | real-file loading checks only (seconds, warm) |
| 3 | [The oracle: feasibility, tiny models, prompt set, background references](todo/phase-3-oracle-feasibility-and-tiny-models.md) | 4 to 6 days, plus the reference sessions | see §4: one-prompt real runs 15 to 40 minutes each; full references 4 to 10 hours of CPU (estimate), capped, in sessions on the owner's go |
| 4 | [The first correct Metal layers on a tiny model](todo/phase-4-first-metal-layers.md) | 5 to 8 days | none |
| 5 | [The whole tiny model: decode step and key-value cache](todo/phase-5-tiny-model-decode-and-cache.md) | 3 to 4 days | none |
| 6 | [The prompt pass: batched kernels and chunking](todo/phase-6-prompt-pass.md) | 4 to 6 days | none |
| 7 | [The real model on the GPU (a real-model gate)](todo/phase-7-real-model-on-the-gpu.md) | 4 to 8 days (the least certain phase) | this phase's own real-model gate: 2 to 5 minutes per check |
| 8 | [Tokenizer and Gemma 4 chat template](todo/phase-8-tokenizer-and-chat-template.md) | 5 to 8 days (was 3 to 5: a new SentencePiece-style BPE with byte fallback, see §6) | none |
| 9 | [Generation, the command line and the statistics](todo/phase-9-generation-cli-and-statistics.md) | 4 to 5 days | the fast tier's smoke only |
| 10 | [Removal of the 0.x model code](todo/phase-10-remove-the-0x-code.md) | 2 to 3 days | none |
| 11 | [The quality harness](todo/phase-11-quality-harness.md) | 3 to 4 days | none run here (the slow test is written, ignored, and run in Phase 13) |
| 12 | [Benchmark harness, baselines installed, version bump (no measurement)](todo/phase-12-benchmark-harness-and-baselines.md) | 3 to 4 days | baseline downloads and one dry run per engine, 10 to 30 minutes |
| 13 | [Pre-release run, first measurement and release](todo/phase-13-pre-release-and-release.md) | 2 to 3 days of work, plus about 2 to 4 hours of unattended runs | see §4: sweep 20 to 45 minutes, benchmarks 1 to 2 hours |

Effort is focused working days with wide error bars, excluding waiting for downloads and background runs: about 44 to 66 days in all (Phase 8 re-priced after Phase 2's tokenizer finding). Phase 7 (the real model's first correct output) is the least certain: a kernel bug that only the 26B's value ranges expose can cost days, and the divergence tool of task 7.3 exists to bound that.

### Phase 1 — Meter and Metal bring-up (the first risk spikes) (M1, step 1)

**Proves:** IOReport gives energy readings on this machine without administrator rights, a Metal kernel compiled from our own source runs through a `gpu/` module whose `unsafe` is confined, mapped file spans can be wrapped as Metal buffers without a second copy, and the 0.x code has been moved aside without changing one test result. **Satisfies:** FR-99, A-1, HC-1, Spec §2, §3.1, §10, §15, §19 (item 2).

| # | Task | Cites |
| --- | --- | --- |
| 1.1 | On the unchanged branch run the 0.x fast tier and record its counts and time. Move the 0.x modules into `crates/oxygen/src/legacy/` as a pure move (`lib.rs` re-exports exactly what it does now, so no 0.x test changes), run the tier again: counts equal. Then change `scripts/fast-tier.sh` to run the new tests only plus a `cargo build` of the legacy tree: the 0.x tests were already run at this task and are deleted in Phase 10, so running them at every gate would spend the 5-minute budget on code that does not change. | Spec §1.2, §17 |
| 1.2 | Add `objc2`, `objc2-foundation`, `objc2-metal` and `objc2-core-foundation` at locked versions with only the features the engine uses. A test over `cargo metadata` fails if any MPS, MPSGraph, Core ML, Accelerate or other inference crate is in the library's dependency tree. | HC-1, Spec §15 |
| 1.3 | IOReport spike, as the ordinary user: declare the IOReport functions in `meter/ioreport.rs` (our own `extern` block), subscribe to the Energy Model group, sample around an idle second, a CPU burn and a GPU burn (a Metal loop). Record in §5 which channels appear (CPU, GPU, ANE, DRAM), their units and resolution, the call overhead, and whether any step needed rights. This is the answer to Spec §19 item 2. | FR-99, Spec §10, §19 |
| 1.4 | `meter/` proper: `start` and `stop` return joules per component, their sum as package energy and average power over the interval, plus the thermal state (`ProcessInfo.thermalState`) and the process's memory footprint. Any IOReport failure returns a typed `Unavailable` and the caller continues (Spec §10). Tests first on a fake counter source (sum, interval arithmetic, wrap, unavailable path); one real test that a GPU burn reads more energy than an idle interval of the same length. | FR-99, FR-98, Spec §10 |
| 1.5 | `gpu/` spike: device and queue, MSL compiled at run time from embedded source, a buffer, one trivial kernel (16-bit in, 32-bit accumulate), one command buffer, completion awaited by blocking, never by polling. The engine refuses any other platform with an error naming it (A-1). Every `unsafe` block states its invariant. A test scans the source tree and fails on `unsafe` outside `gpu/`, `meter/` and the memory-mapping module. | A-1, HC-1, Spec §2, §5.1, §14, §15 |
| 1.6 | Zero-copy spike: map a 2 GB scratch file, wrap page-aligned spans with `newBufferWithBytesNoCopy`, read it from a kernel, and show the process footprint does not double. Record Metal's maximum buffer length and the span size the real 15 GB file therefore needs. Read twice: the second read of the same data shows no new allocation. | FR-91, Spec §3.1 |
| 1.7 | Write the findings in §5, and in §6 if IOReport needs rights (the fallback of Spec §10: `powermetrics` in the benchmark harness only, power reported unavailable in live statistics). Gate: the new fast tier. | Spec §10, §19 |

**Exit check:** IOReport result recorded (works without rights, or the fallback stated); the Metal kernel and the zero-copy read pass; `unsafe` is confined (test); 0.x counts equal after the move; fast tier passes.

### Phase 2 — The pin, the download and the GGUF reader (M1, step 2)

**Proves:** The pinned files are known byte for byte, the exact tensor types of the GGUF are recorded (Spec §19 item 1), the loader reads the directory, rejects what it does not support and maps the weights without copying them. **Satisfies:** FR-89, FR-11, FR-12, FR-90, FR-91, Spec §1.1, §3.1, §4, §19 (item 1).

| # | Task | Cites |
| --- | --- | --- |
| 2.1 | Owner-approved download (decision 1): the official QAT GGUF and `config.json`, `tokenizer.json`, `generation_config.json` at one pinned revision, fetched with the oracle's `download.py` (Python is allowed in the oracle, HC-3; the Rust download is M2). Write `model-pin.toml` at the repository root: repository names, revision hashes, file sizes and SHA-256 of every pinned file, checked against the hashes the host publishes. Confirm that the JSON files of the instruction-tuned repository and of the QAT repository agree (the GGUF's metadata is checked against `config.json`, Spec §4). | FR-89, FR-11, Spec §4, §19 |
| 2.2 | `gguf/` reader, tests first against a hand-built GGUF in the test (header, every metadata value type, tensor directory, alignment, data offset, 3-dimensional expert tensors) and against truncated and corrupt inputs, each a typed error naming what failed. | FR-11, FR-12, Spec §1.1, §3.1 |
| 2.3 | Tensor inventory (an ignored test that prints): every tensor's name, shape and type, bytes and count per type, the expert tensors' layout, which tensors are vision tensors. Build the name map from the GGUF's names to the reference library's parameter names (the library's model built on the meta device in the oracle). Record the exact type list in §5: this resolves Spec §19 item 1. If a type other than Q4_0, F32 or F16 appears (for example a 6- or 8-bit embedding table), stop, record it in §6 and ask the owner before Phase 4 plans a kernel for it: it changes Spec §3.1. | Spec §3.1, §19 |
| 2.4 | The typed Gemma 4 text configuration from `config.json`, and its checks (FR-12): every field the file declares is implemented, shown to be off, or rejected naming the field and value; the GGUF metadata is compared field by field. Tests first with one mutated field per test, including `attention_k_eq_v`, the window, both RoPE settings, the expert count, top-k, the softcap and the tied embedding. | FR-12, FR-89, Spec §4 |
| 2.5 | Vision tensors are recognised by name and left unmapped (loading test: no span of them is wrapped, resident memory shows it); a request with an image is not yet reachable, so only the loader half of FR-90 is tested. Also read `tokenizer.json` and record how it is built (normalizer, pre-tokenizer, byte fallback tokens, special-token IDs including the end-of-turn ID 106, vocabulary size): Spec §6 assumes the 0.x byte-level BPE gains a Split and a Replace, and this is the cheap moment to find out if that is true. Differences go to §6. | FR-90, FR-13, Spec §6 |
| 2.6 | Weights as Metal buffers: map the real file, wrap it in spans (Phase 1's result), build the tensor table, no computation. Fast-tier real smoke: load, assert the mapped bytes, the buffer count and that resident memory stays near the file size; report the cold and warm load times. | FR-91, Spec §3.1 |
| 2.7 | Gate: fast tier. | Spec §17 |

**Exit check:** `model-pin.toml` committed with verified hashes; §19 item 1 answered in §5; the loader's rejection tests pass; the real file maps without a second copy; fast tier passes.

### Phase 3 — The oracle: feasibility, tiny models, prompt set, background references (M1, step 3)

**Proves:** The reference library's Gemma 4 layers run layer by layer in 32-bit and equal its whole-model result on a tiny model, the real model runs end to end on one prompt through that path, the run time of the full references is measured and priced (Spec §19 item 3), and the full references are started in capped sessions on the owner's go. **Satisfies:** FR-101, FR-3, FR-4, FR-6, S-5, HC-3, Spec §11, §19 (item 3).

| # | Task | Cites |
| --- | --- | --- |
| 3.1 | Oracle environment: Python 3.12 (as `oracle/.python-version`), the `transformers` release that contains Gemma 4's text model and a matching `torch`, `gguf` for reading and writing GGUF, all pinned in `uv.lock`; no new dependency of the engine (HC-1, HC-3). Run `uv sync`. Record the versions and the library's Gemma 4 class names in §5. | HC-3, FR-4, Spec §11 |
| 3.2 | Tiny Gemma-4-shaped models: random weights drawn on the Q4_0 grid so that the GGUF represents them exactly; a few layers of each kind (for example 5 sliding plus 1 global), 4 experts with top-2, head sizes and inner sizes that are multiples of 32 and keep the real ratios, a small vocabulary and tokenizer. The builder writes the safetensors, JSON files and the Q4_0 GGUF with the real file's tensor names (Phase 2's map) and stores the 32-bit references: logits at every position, every layer's output for all prompts, greedy continuations. Check the dequantized GGUF equals the source weights exactly. | FR-101, S-17, Spec §11, §17 |
| 3.3 | Layer-by-layer runner (`oracle/reference_layers.py`): one layer's weights at a time through the library's own decoder-layer module with its rotary and mask inputs, hidden states stored between layers, prompt attention in query chunks. On the tiny models its logits must equal the library's whole-model forward (within 1e-6 in 32-bit). That is the proof that §11's method is the reference and not a variation of it. | FR-101, Spec §11, §19 |
| 3.4 | Continuations: choose, by measurement on a tiny model, between a dequantized 32-bit weight cache on disk (about 100 GB for the real model, read once per step for all prompts together) and dequantizing every layer at every step, for the 64-token greedy continuations. Write the choice and the reason in §5. | FR-101, FR-4, Spec §11 |
| 3.5 | Real same-weights run on one 40-token prompt and an 8-token continuation, timed per layer (dequantize, load, compute), peak memory, logits finite, top token sane, layer norms in a plausible range. It is stored as the first real reference (prompt A) and is what Phase 7 compares against first. | FR-101, FR-6, Spec §19 |
| 3.6 | The same for the unquantized path, the original `gemma-4-26B-A4B-it` (decision 2; its download is approved after 3.5's timing is known, decision 1): load one layer's bf16 weights, then the one prompt end to end, timed. | FR-101, Spec §11, §19 |
| 3.7 | Finalize the prompt set and conversations (`prompts.json`, `conversations.json`): the 0.x categories kept, Thai and split-UTF-8 prompts checked against Gemma's vocabulary, one long prompt near 32,768 tokens built, conversations with and without a system message, several turns, Thai, thinking on, and a user text that spells a marker. Add the tokenizer corpus from the library's tokenizer. The set is fixed here so the full run need not be repeated for later edits. | FR-3, FR-13, S-5, S-11, Spec §11 |
| 3.8 | Price the full references from the measured per-layer times (prefill tokens in total, continuation steps, the long prompt's chunked attention, disk reads), write the table in §5, resolve Spec §19 item 3, and give the owner the figure before starting (decision 3). The references never run at full load: CPU only, at most 6 threads (several performance cores, of the M4 Max's 12), at low priority (`nice`), so the machine stays responsive. A session starts only on the owner's explicit go, given after the owner has set up cooling; the agent asks and waits. Each session runs detached and resumable (`nohup perl -MPOSIX -e 'setsid; exec @ARGV' ...`, a checkpoint per stage, a log), stops cleanly at a checkpoint when the thermal state reaches serious or the owner says stop, and the next session resumes from there on the next go. Each later phase starts with a one-line status read of the log. The one-prompt runs of 3.5 and 3.6 (under an hour each) use the same cap and priority. No benchmark runs while it does; the fast tier's timings are noisy in that window and the 5-minute figure is read with that in mind. | FR-101, FR-4, FR-6, Spec §11, §19 |
| 3.9 | Gate: fast tier, including the oracle's own Python tests (layer-by-layer equals whole-model on the tiny models). | Spec §17 |

**Exit check:** The tiny references and the layer-by-layer equality hold; prompt A's real reference is stored; the price of the full references is in §5 and Spec §19 item 3 is answered; the owner has the price and the first reference session has run on the owner's go (or the owner has chosen to wait); fast tier passes.

### Phase 4 — The first correct Metal layers on a tiny model (M1, step 4)

**Proves:** Every kind of layer (sliding attention, global attention with `attention_k_eq_v`, the dense GeGLU path and the routed experts) computes on Metal what the 32-bit reference computes, within tight bounds, and a deliberate fault is seen to fail. **Satisfies:** S-17 (tiny, tight), S-6, FR-101, Spec §5, §5.1, §14, §17.

| # | Task | Cites |
| --- | --- | --- |
| 4.1 | The comparison helper (`tests/common/quality.rs`): top-token share, largest and median logit error and the KL divergence between two next-token distributions, with tests on synthetic data (identical inputs give zero, a known shift gives a known KL). Phase 11's harness reuses it. | S-17, Spec §11 |
| 4.2 | `gpu/` infrastructure: the activation arena (16-bit storage), a command-encoding wrapper that carries each kernel's name for errors (Spec §14), the embedded MSL library, a test fixture that skips with a clear message when no Metal device exists (never silently passes). | HC-1, A-1, Spec §3.2, §5.1, §14 |
| 4.3 | Small kernels, each tests first against a straightforward Rust reference in the test and then against the oracle's intermediate values: embedding scaled by the square root of hidden, RMSNorm with and without scale, RoPE (sliding: θ = 10,000 over the whole head; global: θ = 1,000,000 over a quarter of the head), residual add with the layer scalar, tanh-GELU GeGLU, the softcap. | FR-101, Spec §5, §5.1 |
| 4.4 | Q4_0 matrix-vector kernel: blocks of 32 weights with a 16-bit scale, dequantized in registers, 32-bit accumulation, one SIMD group per output row in a fixed order, no float atomics. Tests: random blocks including scale 0, the extreme values 0 and 15, and subnormal scales, against an exact dequantize-then-sum in 64-bit; two runs bit-identical. | S-6, FR-89, Spec §3.1, §5.1 |
| 4.5 | Decode attention for both head shapes (256 with 8 KV heads; 512 with 2 KV heads and K = V from one projection), online softmax with fixed reduction order, scale 1.0, causal mask, sliding window. Tests at the window's edges (positions window−1, window, window+1) and with one position only. | S-17, Spec §3.2, §5, §5.1 |
| 4.6 | Router and experts: the router's RMSNorm, scale, projection, softmax, top-k with the lowest index winning ties, renormalization and per-expert scale on the GPU; one launch that computes the chosen experts' gate, up and down products from the index buffer; the dense GeGLU path in parallel and the layer's sum. Tests with ties and with a fault (a skipped expert). | FR-101, A-2, Spec §2, §5, §5.1 |
| 4.7 | One layer of each kind on the tiny model, a short sequence token by token, against the oracle's per-layer outputs; fix until within bounds. Negative controls through the `negative-controls` feature (a wrong RoPE base, a skipped expert) must fail these tests. | S-17, Spec §17 |
| 4.8 | Gate: fast tier. | Spec §17 |

**Exit check:** Each layer kind matches its reference within the bounds and the tests were seen to fail first; both controls fail as intended; fast tier passes.

### Phase 5 — The whole tiny model: decode step and key-value cache (M1, step 5)

**Proves:** A full decode step (all layers, final norm, tied output projection, softcap) runs as one command buffer and the tiny model's logits at every position match the 32-bit reference, the cache is right across the sliding ring's wrap-around, and the output is identical run to run. **Satisfies:** S-17, S-6, FR-91, FR-92, FR-101, Spec §2, §3.2, §14, §17.

| # | Task | Cites |
| --- | --- | --- |
| 5.1 | `kv/`: the sliding ring (window plus margin positions), the global cache for the context in use, K and V both stored for global layers; the cache size computed before allocation (FR-91). Tests first: ring indexing and wrap, the window at every position, the size formula against the allocation. | FR-91, FR-92, Spec §3.2 |
| 5.2 | The decode step: one command buffer for all layers, the routing result feeding the expert kernels without the host, the logits read back once (about 1 MB). A command buffer that ends in error stops the step with an error naming the step and the kernel and leaves the session as before. | A-2, Spec §2, §14 |
| 5.3 | Tiny model end to end, positions fed one at a time: logits at every position against the stored reference (top-token share, largest and median error, KL), greedy continuation equal to the reference's until its margin rule (S-18's rule, with the tiny model's own measured error). Bounds are tight and fixed in the test. | S-17, S-18, FR-101, Spec §11 |
| 5.4 | A tiny model with a small window and a continuation of many times the window, so the ring wraps repeatedly; and a context length setting too large for the budget is refused with both figures before anything is allocated. | FR-91, FR-92, Spec §3.2 |
| 5.5 | Reproducibility: the same input twice gives bit-identical logits, in one process and across two. | S-6, Spec §5.1 |
| 5.6 | Controls: a cache position off by one and an off-by-one ring wrap fail the tests (not added to a normal build). | Spec §17 |
| 5.7 | Gate: fast tier. | Spec §17 |

**Exit check:** Tiny logits and continuations match; the ring wraps correctly; two runs are bit-identical; controls fail; fast tier passes.

### Phase 6 — The prompt pass: batched kernels and chunking (M1, step 6)

**Proves:** A prompt runs as one pass over its positions in chunks, on the tiny models it matches the 32-bit reference as the token-by-token path does, and chunk boundaries change nothing beyond arithmetic order. **Satisfies:** S-17, S-6, FR-93 (premise only: a pass over a span), Spec §2, §5.1, §17.

| # | Task | Cites |
| --- | --- | --- |
| 6.1 | Q4_0 matrix-matrix kernel tiled through threadgroup memory, in the same block format and a fixed order of additions; tests against the 64-bit exact reference and against the matrix-vector kernel (equal within one rounding of the 16-bit output). | S-6, Spec §5.1 |
| 6.2 | Prompt attention for both head shapes, chunked in queries, online softmax, sliding window and causal mask across chunk boundaries; tests at chunk sizes of 1, 3, 7 and 512 and prompts shorter than, equal to and longer than the window. | S-17, Spec §2, §5.1 |
| 6.3 | Prompt MoE: tokens grouped by expert for the expert products and routed back in a fixed order. The straightforward correct version first; no tuning (Spec §5.1 leaves speed to alpha.3). | A-2, Spec §5.1 |
| 6.4 | The prompt pass writes the ring and the global cache so that decoding continues from it; the decode path of Phase 5 is unchanged. Tiny model: logits at every position from the prompt pass against the reference, and prompt-then-decode against token-by-token decode within the bounds of Phase 5. | S-17, Spec §2, §3.2 |
| 6.5 | The decode step defined over a span of positions (a span of one is the decode of Phase 5), so a later verify pass has its door (Requirements §2.2). The span is an internal parameter, not a feature. | Req §2.2, Spec §2 |
| 6.6 | Gate: fast tier. | Spec §17 |

**Exit check:** The prompt pass matches the reference at every chunk size; decode continues correctly from it; two runs are bit-identical; fast tier passes.

### Phase 7 — The real model on the GPU (a real-model gate) (M1, step 7)

**Proves:** The 26B model runs on Metal and agrees with the stored same-weights reference of prompt A (and with every prompt the background run has finished), and the first diverging position and layer can be named when it does not. **Satisfies:** FR-89, FR-91, FR-92, FR-6, S-17, S-18, Spec §3.1, §3.2, §4, §5, §17.

| # | Task | Cites |
| --- | --- | --- |
| 7.1 | Run the engine's real configuration: load the pinned GGUF through the tensor table, wire every tensor by Phase 2's name map, check the memory budget and the cache size before allocating (FR-91, FR-92). Report the loaded size and peak footprint. | FR-89, FR-91, FR-92, Spec §3.1, §4 |
| 7.2 | If Phase 2's inventory found types other than Q4_0, F32, F16, add the kernels the owner approved for them here, tests first against an exact reference; otherwise this task is empty and is marked so. | Spec §3.1, §5.1 |
| 7.3 | The first-divergence tool (FR-6): given a stored reference with intermediates, report the first position whose logits differ beyond a bound and, from the layer outputs, the first layer that differs. Tests on the tiny models with a fault injected in a chosen layer. | FR-6, Spec §11 |
| 7.4 | First real forward on prompt A: logits at every position against the stored reference, then 64 greedy tokens against its continuation. Debug with the tool above until the agreement is within what the tiny models achieved, allowing for the real model's wider values. Record every bug found and its layer in §5. | S-17, S-18, FR-6, Spec §5 |
| 7.5 | Run every prompt the background references have finished so far, once, as a check on the first measures (reported only; the sweep is Phase 13). | S-17, Spec §17 |
| 7.6 | The fast tier's real-model smoke: one short prompt, 16 greedy tokens, equal to the stored reference's, under the budget of about a minute warm. | Spec §17 |
| 7.7 | Gate: fast tier. | Spec §17 |

**Exit check:** Prompt A's logits and greedy continuation agree with the reference within the measures; the divergence tool names a fault in a test; the smoke is in the fast tier and passes; fast tier passes.

### Phase 8 — Tokenizer and Gemma 4 chat template (M1, step 8)

**Proves:** Text encodes and decodes exactly as the reference tokenizer does for the corpus, streaming never breaks a character, and conversations render, character for character and token for token, as the reference's template renders them. **Satisfies:** FR-13, FR-14, FR-15, FR-33, FR-34, FR-35, S-11, Spec §6.

| # | Task | Cites |
| --- | --- | --- |
| 8.1 | The oracle's tokenizer corpus from the library's tokenizer: English, Thai, code, prompts that split multi-byte characters, marker-like text, and the byte-fallback cases. Record in §5 how the reference treats bytes the vocabulary cannot represent (FR-13 asks the oracle to establish it). Compare the 0.x tokenizer's output first and size the work from the failures. | FR-13, Spec §6 |
| 8.2 | A new SentencePiece-style BPE beside the 0.x byte-level one (lead's decision, 2026-12-05, after Phase 2's finding): the `▁` normalizer, the whole text as one sequence with an efficient merge order (a priority queue over adjacent pairs, so a 30,000-token prompt is not quadratic), merges read as two-element lists, byte fallback to the 256 `<0xNN>` tokens, `fuse_unk`, special tokens matched in the text as single IDs, and the decoder (`▁` to space, byte fallback, fuse). Tests first against the corpus; any other component in `tokenizer.json` is rejected naming it (FR-12). Measure the load time of the 262,144-token vocabulary and report it. | FR-13, FR-14, FR-12, Spec §6 |
| 8.3 | The streaming decoder on the real vocabulary: Thai and other multi-byte text split across tokens never yields an incomplete UTF-8 sequence. | FR-15, Spec §6 |
| 8.4 | `chat/`: Gemma 4's template implemented in Rust (not interpreted from Jinja): roles, the generation prompt, markers encoded as the vocabulary's single tokens, user text that spells a marker encoded as the marker (the 2026-11-08 decision), the thinking flag's rendering. Tests first against the oracle's renderings of every stored conversation, text and token IDs equal (S-11). A control that encodes markers as characters must fail. | FR-33, S-11, Spec §6 |
| 8.5 | Reply end: the end-of-turn ID and any other stop IDs read from the pinned files, not hard-coded; the history records the turn closed as the template renders it whether or not the model produced the token (FR-34); a reply enters the history as the text the user saw (FR-35). | FR-34, FR-35, Spec §6 |
| 8.6 | Gate: fast tier. | Spec §17 |

**Exit check:** Every corpus entry and every stored conversation equals the reference; streaming never breaks a character; fast tier passes.

### Phase 9 — Generation, the command line and the statistics (M1, step 9)

**Proves:** `generate` and `chat` work on the real model, greedily and with sampling, with a clean output stream, the settings and limits enforced, and the statistics of FR-99 printed on request including power from the meter. **Satisfies:** FR-16 to FR-18, FR-19 to FR-24, FR-26 to FR-28, FR-30, FR-34 to FR-38, FR-91, FR-92, FR-98, FR-99, A-2, S-6, S-8, S-10, Spec §2, §3.3, §8.1, §14.

| # | Task | Cites |
| --- | --- | --- |
| 9.1 | The engine thread (Spec §2): it owns the weights, the cache and the queue; requests and tokens pass over channels; it blocks when idle. Tests: the idle engine's CPU time stays near zero over several seconds (FR-98), a request dropped at a token boundary, an error from the GPU leaves the session as it was. | A-2, FR-98, Spec §2, §14 |
| 9.2 | The session of one conversation: tokens, messages, seed, generator. The context limit checked before any computation and a rejected turn leaves the conversation as it was (FR-18, FR-36). Each turn is computed from an empty cache: reuse across turns is M2 (FR-93) and is not built here. | FR-18, FR-35, FR-36, Spec §3.3, §7 |
| 9.3 | Greedy (the lowest ID on an exact tie) and sampled generation with the kept 0.x sampler on the real vocabulary: the order of controls, repetition penalty, the seed reported, the same build and seed give the same tokens; S-10's draw test at the vocabulary size of 262,144. | FR-16, FR-26 to FR-28, S-6, S-10, Spec §2 |
| 9.4 | The command line: `generate` and `chat` with their options (prompt, maximum new tokens, the sampling options and seed, `--system`, `--context`, `--model-dir`, `-v` levels, `--log-file`, `--stats`), errors on a value out of range naming the option and value, standard output carrying text only, a rejected turn printing its error and the chat continuing. A missing model is an error naming the expected files (the download command is M2). `--thinking`, `--preset` and `serve` are not options yet. | FR-19 to FR-24, FR-30, FR-38, FR-20, Spec §8.1 |
| 9.5 | Statistics on request: tokens, time to first token, generation speed, average package power and energy per generated token from the meter, the thermal state at start and end, memory in use, and the binding limit stated as none (no governor before M3). Power unavailable is printed as unavailable (Phase 1's result). | FR-99, FR-21, Spec §9, §10 |
| 9.6 | Logging changes nothing: through the binary on a tiny model the output is identical at every verbosity level and with or without statistics. | S-8, FR-23, Spec §14 |
| 9.7 | Real-model smoke through the binary: one chat turn, greedy, equal to the stored reference's reply; and a transcript of a real greedy chat and a real sampled chat (English and Thai) saved in §5 for the owner to read, because matching logits does not show that a reply is good. | FR-38, FR-102 (premise), Spec §17 |
| 9.8 | Gate: fast tier. | Spec §17 |

**Exit check:** A real chat works end to end from the binary; the tiny-model tests for limits, seeds, verbosity and stdout pass; the smoke passes; fast tier passes.

### Phase 10 — Removal of the 0.x model code (M1, step 10)

**Proves:** The tree contains the new engine and what Spec §1.2 keeps, nothing of the 0.x forward pass, and every restated requirement that a 0.x test used to cover is covered by a surviving or new test. **Satisfies:** Spec §1.2, Requirements §2.3, §13, HC-1.

| # | Task | Cites |
| --- | --- | --- |
| 10.1 | Before deleting, list every 0.x test with the requirement ID it verified. For each restated ID (Requirements §13 says which) name the surviving or new test that covers it; for each withdrawn ID write the line that says so. Any gap is closed by a new test first, not by deleting the old one. | Req §13, Spec §1.2, §17 |
| 10.2 | Delete `src/legacy/` (CPU forward pass, thread pool, kernels, int8, speculation, SmolLM2 and Qwen2.5 model and configuration code), their tests, fixtures and the 0.x criterion-style benchmarks; keep the tokenizer, sampler and generator, error and logging structure, safetensors reader and the command-line skeleton. The 0.x rows of `results/benchmarks.jsonl` stay (negative results are kept, Requirements §12). | Spec §1.2, Req §2.3, §12 |
| 10.3 | Lift the new types to the crate root, tidy `lib.rs` and its documentation; remove the dependencies nothing uses (for example `matrixmultiply`); the HC-1 dependency test of Phase 1 still passes. | HC-1, Spec §15 |
| 10.4 | The oracle: remove the 64-bit parts-per-million scripts and the SmolLM2 and Qwen2.5 references; keep what Phases 3 and 8 use. | Req §13, HC-3 |
| 10.5 | `scripts/fast-tier.sh` and `scripts/slow-tests.sh` rewritten for the new tiers (Spec §17); the README states the new direction and the alpha.1 status; the count of deleted tests and the reason are written in §5. | Spec §17, Req §14 |
| 10.6 | Gate: fast tier, run on the tree after the deletion. | Spec §17 |

**Exit check:** No 0.x model code remains; the coverage list has no gap; dependency test passes; fast tier passes.

### Phase 11 — The quality harness (M1, step 11)

**Proves:** One offline command judges the engine against the two stored references per category and reports S-17, S-18, S-19 and S-11 and the first diverging position and layer, and the same code run on a tiny model fails when a fault is injected. **Satisfies:** FR-101, FR-3, FR-4, FR-6, FR-7, S-5, S-11, S-17, S-18, S-19, Spec §11, §17.

| # | Task | Cites |
| --- | --- | --- |
| 11.1 | Check the references: both finished (if a session is still owed, ask the owner for the next go; the harness is written against what exists meanwhile), every stored file present and finite, sizes and hashes recorded, total run time written in §5 against Phase 3's price. A stage that failed is re-run first (resumable). | FR-4, FR-101, Spec §11 |
| 11.2 | The harness in Rust, reading the stored outputs: the prompt token IDs equal the library tokenizer's for every prompt (FR-13); logits at every stored position per prompt; per category (never averaged, S-5) the top-token share, largest and median logit error and KL against the same-weights reference (S-17); greedy agreement up to the first position where the reference's top two logits are closer than twice the measured largest error (S-18); perplexity, top-token share and KL against the unquantized reference beside the same-weights reference's own (S-19); the rendered conversations (S-11). | S-5, S-11, S-17 to S-19, Spec §11 |
| 11.3 | Divergence report: first diverging position and, for the prompts with stored intermediates, the first diverging layer (Phase 7's tool). | FR-6, Spec §11 |
| 11.4 | The report prints every measure and states that no threshold is set (Requirements §11): it never prints a pass. One command, offline and without Python, wrapped in `scripts/quality.sh`, whose tiny-model form runs in the fast tier with tight bounds and whose real-model form is `#[ignore]`d. | FR-7, Req §11, Spec §17 |
| 11.5 | Negative controls at the harness level: a fault injected into the tiny model's engine (a wrong RoPE base, a skipped expert, a cache position off by one) is reported by category and layer; a reference tampered with is detected. | S-17, Spec §17 |
| 11.6 | Gate: fast tier. | Spec §17 |

**Exit check:** The report on the tiny model is complete and fails under every control; the stored real references are verified; the slow real-model test exists and is ignored; fast tier passes.

### Phase 12 — Benchmark harness, baselines installed, version bump (no measurement) (M1, step 12)

**Proves:** The harness drives three engines the same way and records rows with their conditions, on a tiny model and on dry runs only, and the tree is at 1.0.0-alpha.1 and clean, so that Phase 13's rows match a commit. **Satisfies:** FR-8, FR-9, FR-10, FR-100, FR-99, S-7, HC-2, HC-3, Spec §10, §12, §16.

| # | Task | Cites |
| --- | --- | --- |
| 12.1 | Owner-approved installs outside the repository (decision 4): llama.cpp and `mlx-lm` with their versions recorded, the llama.cpp server on the same GGUF file as ours, and the MLX 4-bit conversion chosen by the owner (decision 5). Confirm each runs the pinned model and answers a short chat. They are test-time baselines only and are never linked (HC-2). | FR-100, HC-2, Spec §12 |
| 12.2 | `bench/` and the `bench` command, in Rust, with no Python (HC-3): the same request sequence sent to each engine, time to first token and generation speed measured at the client, package energy and thermal state from the meter around each request, idle power measured just before, peak memory, three runs after a warm-up, median and spread (S-7). Our engine is driven in-process through the library with the same messages, because `serve` arrives in M2 (decision 8); the baselines are driven through their HTTP servers. | FR-8, FR-99, S-7, Spec §12 |
| 12.3 | Workloads: a short chat (a few turns, 32 to 512 prompt tokens each) and one long-prompt turn near the default context. There is no sustained workload in this release. | FR-8, Req §9, Spec §12 |
| 12.4 | Rows: release, commit, dirty flag, machine, power source, battery level, starting thermal state, build profile, engine versions and settings; a debug build is refused (FR-10); the existing record conventions are reused. A test on the row builder and the refusal. | FR-9, FR-10, S-7, Spec §12 |
| 12.5 | The `powermetrics` cross-check script: samples the same interval as the meter; it needs administrator rights, which the owner supplies (decision 9); the script is written and dry-run only on the parts that need none. | FR-99, Spec §10, §12 |
| 12.6 | Bump the workspace to 1.0.0-alpha.1 in this phase's commit, so that the tree Phase 13 measures is committed and clean. Gate: fast tier. | Spec §16, Req §12 |

**Exit check:** The dry runs of all three engines produce well-formed rows that are not recorded; the debug build is refused; the tree is committed at 1.0.0-alpha.1; fast tier passes.

### Phase 13 — Pre-release run, first measurement and release (M1, step 13)

**Proves:** The engine passes the real-model sweep as far as it can be judged (measures reported, thresholds proposed), and the first baseline numbers against llama.cpp and MLX exist, with the release note saying what was and was not shown. **Satisfies:** S-17, S-18, S-19, S-11, S-6, FR-28, FR-8, FR-100, HC-4, Req §11, §12, Spec §12, §17, §18.

| # | Task | Cites |
| --- | --- | --- |
| 13.1 | Fast tier on the final tree and a clean `git status`. | Spec §17 |
| 13.2 | The slow real-model sweep, once, detached and polled in this turn at growing intervals: the whole prompt set against both references (S-17 to S-19), the stored conversations (S-11), two runs of the same prompts for bit-identical logits (S-6) and a seeded chat twice (FR-28). | S-6, S-11, S-17 to S-19, FR-28, Spec §17 |
| 13.3 | A failure is investigated with the divergence report (FR-6); a test is not weakened. The measures per category go to §5. Propose thresholds by the 0.x rule (about twice the worst measured value) as a proposal for the owner only; the owner sets them (decision 7) before any benchmark row is written, so that no measurement comes from a build that has not passed (HC-4). | HC-4, Req §11, S-5 |
| 13.4 | Benchmarks, once, on a quiet machine, engines one at a time with cool-down between them: ours, llama.cpp, MLX; both workloads; rows appended from the clean tree of Phase 12. The `powermetrics` cross-check run once with the owner's rights; its agreement with IOReport is reported. | FR-8, FR-9, FR-100, S-7, Spec §10, §12 |
| 13.5 | Release note `docs/releases/1.0.0-alpha.1.md` and the README: what changed, what was measured and against what, what was learned, and plainly that alpha.1 has no cache reuse, API, presets or sustained run; the first bar against the baselines posed as the owner's open question (Requirements §15). | Req §12, FR-100 |
| 13.6 | Settle the SFD: this plan's §6 rows are the owner's to absorb by a bump (the owner decides the statuses); compliance review of the pins here and in the note. | SFD, Spec §19 |
| 13.7 | Owner's review. Then stop and ask before merging or tagging `v1.0.0-alpha.1`. | Spec §16 |

**Exit check:** The sweep ran once and its report is in §5; thresholds set by the owner; rows are recorded from a clean tree; note and README exist; the owner has reviewed.

## 3. Order and dependencies

```mermaid
flowchart LR
  P1[1 Meter + Metal] --> P2[2 Pin + GGUF]
  P2 --> P3[3 Oracle + tiny models]
  P3 --> P4[4 Metal layers]
  P4 --> P5[5 Tiny decode + cache]
  P5 --> P6[6 Prompt pass]
  P6 --> P7[7 Real model]
  P3 -. background references .-> P11
  P7 --> P8[8 Tokenizer + chat]
  P8 --> P9[9 Generation + CLI]
  P9 --> P10[10 Remove 0.x]
  P10 --> P11[11 Quality harness]
  P11 --> P12[12 Bench harness + baselines]
  P12 --> P13[13 Pre-release + release]
```

Phase 8 needs only Phase 2's files and could run beside Phases 4 to 7; it is placed after Phase 7 so that the riskiest work is not delayed by it, and can move up if Phase 7 is blocked.

## 4. Slow runs and the oracle's time

All figures are **estimates made before any measurement** on this M4 Max (128 GB); Phases 3 and 7 replace them with measured values, and the owner gets the oracle's figure before it starts (task 3.8).

| Run | When | Estimate | Basis and what can change it |
| --- | --- | --- | --- |
| Download: official GGUF and JSON files (about 15 GB) | Phase 2 | 3 to 25 minutes | 1 Gbit/s to 100 Mbit/s; the link is unknown |
| Download: unquantized weights (about 50 GB) | Phase 3 | 7 to 70 minutes | same |
| Download: MLX 4-bit conversion (about 14 GB) and baselines | Phase 12 | 3 to 25 minutes | same |
| Real same-weights run, one 40-token prompt, 8 tokens | Phase 3 | 15 to 40 minutes | per layer: dequantize about 0.5 GB of blocks to 3.3 GB of 32-bit, load, compute, 30 layers |
| Real unquantized run, same prompt | Phase 3 | 10 to 25 minutes | reading 50 GB of 16-bit weights and widening them |
| **Full same-weights reference** | Phase 3 on, capped sessions on the owner's go | 2 to 5 hours | prefill of the set (about 40,000 tokens with the long prompt) at about 8 GFLOP per token, 32-bit on the CPU at a few hundred GFLOP/s effective in mixed expert shapes; 64 continuation steps over all prompts together, each a pass over the weights, which is cheap only with the 100 GB 32-bit cache on disk (task 3.4) |
| **Full unquantized reference** | after the first, capped sessions on the owner's go | 2 to 5 hours | same, plus widening on every pass |
| Oracle total | | **4 to 10 hours of CPU at full speed (estimate); longer at the cap of 6 threads, split into sessions** | Run once; repeated if the prompt set, the pin or the library version changes. The set is fixed in task 3.7 for that reason |
| Phase 7 real-model checks | Phase 7 | 2 to 5 minutes each | cold load 15 to 60 seconds, a short prompt and 64 tokens at 5 to 30 tokens/s with straightforward kernels |
| Fast tier's real smoke | every gate from Phase 7 | 30 to 90 seconds | warm file |
| Real-model quality sweep | Phase 13, once | 20 to 45 minutes | about 40,000 prompt tokens at 100 to 500 tokens/s with untuned kernels, about 4,000 continuation tokens, two passes for S-6, comparison reading 10 to 20 GB of stored logits |
| Benchmarks, three engines | Phase 13, once | 1 to 2 hours | short chat and one long-prompt turn, one warm-up and three runs each, cool-down between engines; mostly waiting |
| `powermetrics` cross-check | Phase 13, once | about 10 minutes, with administrator rights | one short chat metered twice |

Disk: the GGUF 15 GB, the unquantized weights 50 GB, the optional 32-bit cache 100 GB, the stored references 20 to 30 GB, the MLX conversion 14 GB, Python and PyTorch 3 to 5 GB: about 200 GB of the 334 GB free.

## 5. Measurements and decisions

Filled in as the phases land. Scratchpads are outside the repository. Machine: Apple M4 Max, 128 GB, release builds. No benchmark runs before Phase 13. Spec §19 items 1 to 3 are answered here: tensor types (Phase 2), IOReport without rights (Phase 1), the oracle's layer-by-layer feasibility and run time (Phase 3).

**Phase 1 (meter and Metal bring-up, 2026-12-05).**

- **Setup.** The worktree needed the 0.x `fixtures/` and `models/` (gitignored in the main checkout); they were cloned (APFS copy-on-write) from the main checkout, which was not touched. 0.x fast tier before any change: **665 passed, 0 failed, 7 ignored, 235 s**.
- **Task 1.1.** The 0.x modules (chat, config, fault, forward, generate, kv_cache, model, ops, pool, qops, quant, speculate, tensor, test_models, weights) are in `crates/oxygen/src/legacy/`; `lib.rs` re-exports exactly what it did. Kept at the root: error, rng, sampling, safetensors, tokenizer, test_log. The 0.x tier after the move: **665 / 0 / 7, 235 s, identical**. `scripts/fast-tier.sh` now runs the new tests and the kept units (tokenizer, sampling, rng, safetensors, error) and `cargo check --workspace --all-targets` for the legacy tree: **31 s** (the 5-minute budget has room for Phases 4 to 9).
- **Task 1.2.** `objc2` 0.6.5, `objc2-foundation`, `objc2-metal`, `objc2-core-foundation` 0.3.2, default features (system bindings only). `tests/hc1_dependencies.rs` reads `cargo tree -e normal` and fails on any MPS, Accelerate, Core ML, BLAS, MLX, ggml, llama, candle, tokenizers or similar crate; a second test shows it catches `objc2-metal-performance-shaders` and `mlx-rs`.
- **Task 1.3 — the answer to Spec §19 item 2 (IOReport without administrator rights).** On the development machine (M4 Max, macOS 27.2.1) IOReport's "Energy Model" group subscribes and samples as the ordinary user, but **only the `GPU Energy` channel is live** (about 0.5 W idle, about 49 W under a GPU load: the GPU test). The `CPU Energy`, `EACC_*/PACC*_CPU`, `GPU`, `ANE`, `DRAM`, `DISP`, `AMCC` and PCIe channels read **frozen cumulative counters**: identical over an idle 3 s and over 8 busy threads, and identical across separate processes minutes apart (for example `CPU Energy` 735,267,960 mJ in every run). Tried and ruled out: sampling the dictionary returned by `IOReportCreateSubscription` (the code does), raw diffs of two samples instead of `IOReportCreateSamplesDelta`, merging the CPU Stats and GPU Stats groups into the subscription, subscribing to every channel. `powermetrics` refuses without root and `sudo` needs a password, so the counters could not be compared with it. Reading: package power (CPU, GPU, ANE, DRAM) is **not available without rights here**; macmon-style readers reportedly work on earlier macOS and may be broken by this OS release (unverified).
- **The second source (the lead's option 2, one spike).** The SMC through IOKit (`AppleSMC`, struct method 2, own declarations in `meter/smc.rs`) opens as the ordinary user and lists 3,495 keys. `PSTR` (system total power, watts, type `flt `) reads 11 to 23 W at rest and 38 to 52 W under an 8-thread CPU burn. **Its cadence: it changes about once a second and lags a load by about two seconds** (probe `spike_smc_cadence`: load started at 1.5 s, first change at 3.4 s). It is the whole machine (display, disk, fans included), not the package. Other power keys exist (`PDTR` adapter, `PPBR` battery, `PHPC`, `PMVC`, `PPMC`, `PPSC`, `PZC0`); only `PSTR` was used.
- **What the meter therefore reports (Spec §10 as amended in §6).** GPU energy and average GPU power from IOReport (live); system power from the SMC (mean of the readings taken at start and stop, and any the caller adds); **package power and energy per token as "unavailable"** until a source works (CPU missing means no package figure is printed, so a partial sum cannot pass for it). A CPU or DRAM figure of exactly zero over an interval of 0.25 s or more is treated as a counter that does not move and dropped. Two channels describe the GPU (`GPU`, `GPU Energy`); the larger is kept so the GPU is not counted twice. The benchmark harness takes package power from `powermetrics` at Phase 13 (decision 9) as Spec §10 says.
- **Task 1.4, order.** The meter code (IOReport, SMC, `Meter`) was written during the spike, before its unit tests: the tests-first rule was not kept for this module. The eight tests in `tests/meter.rs` were then seen failing under mutations, each reverted: the frozen-counter rule disabled, the two GPU channels summed, the package computed without a CPU reading (two tests fail). A fourth mutation (removing the explicit `GPU SRAM` exclusion) changed nothing because the name matches no component anyway, an equivalent mutant, so the redundant branch was deleted.
- **Task 1.5.** `gpu/`: device, queue, runtime-compiled MSL, buffers, one command buffer per `run` with a blocking wait, errors naming the kernel; the platform check of A-1 is a compile-time `cfg` plus a runtime error that names the platform (its failing branch cannot be run on this machine). A 16-bit-storage, 32-bit-arithmetic kernel matches an exact CPU model on 1,000 elements. `tests/gpu.rs` also holds the `unsafe` confinement test (gpu/, meter/, the memory mapping and, until Phase 10, `legacy/` and the 0.x `safetensors.rs`), seen failing when `unsafe` was added to `rng.rs`.
- **Task 1.6 — zero-copy.** Metal's `maxBufferLength` here is **82,575 MiB (about 80.6 GiB)**, so the whole 14.4 GB GGUF fits in **one** wrapped buffer; spans are needed only on a machine whose limit is lower (the Phase 2 loader splits at that limit). Wrapping and reading 1 GiB of a mapped file by a kernel cost 161 MiB of process footprint (a second copy would cost 1,024 MiB), and the kernel's sum matched the file's bytes. **Metal accepted a span 8 bytes past a page boundary**, so `buffer_no_copy` refuses spans that are not page-aligned (16 KiB) itself.
- **Gate.** `scripts/fast-tier.sh`: 114 kept unit tests and the 18 new tests pass, 31 s.

**Phase 2 (the pin, the download and the GGUF reader, 2026-12-05).** Stopped at task 2.3 for the owner's question on `Q6_K`, then continued by the lead's decision: the loader accepts `Q6_K` for `token_embd.weight` only, **pending the owner's answer to Open Question 11** (no `Q6_K` kernel work until then).

- **Task 2.1 (done).** The approved download ran detached with `curl -C -` (anonymous; both repositories are public and not gated). Pinned: `google/gemma-4-26B-A4B-it-qat-q4_0-gguf` at revision `d1c082be9cf3c8a514acf63b8761f4b41935842e`, file `gemma-4-26B_q4_0-it.gguf`, 14,439,363,584 bytes, SHA-256 `3eca3b8f6d7baf218a7dd6bba5fb59a56ee25fe2d567b6f5f589b4f697eca51d` (equals the host's published LFS hash). `config.json`, `tokenizer.json` (32,169,626 bytes, SHA-256 `cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f`, equal to the host's), `generation_config.json`, and for the oracle `tokenizer_config.json` and `chat_template.jinja`, from `google/gemma-4-26B-A4B-it` at revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`. The vision file `gemma-4-26B-it-mmproj.gguf` (1.19 GB) was not downloaded. `model-pin.toml` (repository root) lists the six files with revision, size and SHA-256; `scripts/verify-pin.sh` re-checks them (26 s). The small files' git blob IDs equal the host's.
- **Task 2.2 (done, tests first).** `gguf/` reads version 3, the 12 metadata value types and arrays (stored compactly), the tensor directory, the alignment (`general.alignment`, default 32) and the data offset; every malformed input is a typed error naming the key or tensor, truncation at every length is an error and never a panic, and an absurd count is refused before allocation. It knows the size of 15 ggml types and leaves rejecting a type to the loader (FR-12). `MappedFile` (the memory-mapping module, `unsafe` allowed there) maps read-only.
- **Task 2.3 — the answer to Spec §19 item 1 (the exact tensor types).** The pinned GGUF has 658 tensors and 52 metadata entries (architecture `gemma4`, version 3, `general.file_type` 2): **F32 × 392** (46,056,568 bytes), **Q4_0 × 265** (13,771,929,600 bytes) and **Q6_K × 1** (605,552,640 bytes). There is no F16. **The Q6_K tensor is `token_embd.weight`, shape [2816, 262144]: the tied embedding table, used both for the lookup and as the output projection.** This is a type other than Q4_0, F32 and F16, so the plan stopped here for the owner (Open Question 11, still open); meanwhile the loader accepts it for that tensor only. Q6_K is 256-value superblocks of 210 bytes (low 4 bits of the quants, high 2 bits, sixteen 8-bit scales and a 16-bit scale); its dequantization `d × scale × (q − 32)` is exact in 32 bits (11 + 7 + 6 significant bits), so the oracle's exactness argument (Spec §11) still holds. The output projection reads 605 MB per generated token.
- **Layout found** (names as in the file; dimensions in the file's order, row length first): `token_embd.weight` Q6_K; `output_norm.weight` [2816] F32; `rope_freqs.weight` [256] F32 (not in Spec §5: the proportional RoPE of the global layers); per layer `attn_norm`, `post_attention_norm`, `ffn_norm`, `post_ffw_norm`, `post_ffw_norm_1`, `post_ffw_norm_2`, `pre_ffw_norm_2` ([2816] F32), `layer_output_scale` [1] F32, `attn_q_norm` and `attn_k_norm` ([256] sliding, [512] global), `attn_q/k/output` Q4_0 (sliding: q 2816→4096, k 2816→2048, output 4096→2816; global: q →8192, k →1024, output 8192→2816), **`attn_v` only on the 25 sliding layers** (the 5 global layers have none: `attention_k_eq_v`), the dense MLP `ffn_gate`, `ffn_up` [2816, 2112] and `ffn_down` [2112, 2816] Q4_0, the router `ffn_gate_inp.weight` [2816, 128] **F32** and `ffn_gate_inp.scale` [2816] F32, the experts as **one fused tensor per layer for gate and up**, `ffn_gate_up_exps.weight` [2816, 1408, 128] Q4_0 (1408 = 2 × 704), and `ffn_down_exps.weight` [704, 2816, 128] Q4_0 with **`ffn_down_exps.scale` [128] F32**. The metadata agrees with `config.json` on every field read so far (30 layers, 16 heads, key/value length 512 global and 256 sliding, 8 and 2 KV heads, window 1024, 128 experts, top 8, expert size 704, softcap 30, RoPE bases 1,000,000 and 10,000, `shared_kv_layers` 0); the field-by-field check is task 2.4.
- **The tokenizer finding (task 2.5, read from `tokenizer.json`; Spec §6 assumed a small change).** Gemma 4's tokenizer is **not a byte-level BPE** like the 0.x one: it is a SentencePiece-style BPE. The normalizer is `Replace " " → "▁"`; the pre-tokenizer is a `Split` on `" "` (merged with previous), which after the normalizer has nothing to split, so each text is one BPE sequence with no pre-tokenization and no NFC normalizer; the model has **`byte_fallback: true` with 256 `<0xNN>` tokens**, `fuse_unk: true`, and 514,906 merges stored as **two-element lists** (the 0.x loader's format was one string per merge); the decoder is `Replace "▁" → " "`, `ByteFallback`, `Fuse`. The 0.x byte-to-character table (GPT-2 style) and its pre-tokenizer do not apply. Special tokens: `<bos>` 2, `<eos>` 1, `<pad>` 0, `<unk>` 3, `<|think|>` 98, `<|channel>` 100, `<channel|>` 101, `<|turn>` 105, `<turn|>` 106 (the end-of-turn ID, 106, as Spec §6 says), `<|tool_response>` 50 and 24 added tokens in all. `generation_config.json`: temperature 1.0, top-k 64, top-p 0.95, stop IDs [1, 106, 50]. The chat template uses `<|turn>role\n … <turn|>\n`, with the generation prompt `<|turn>model\n` followed, when thinking is off, by `<|channel>thought\n<channel|>`, and `<|think|>\n` at the head of the system turn when thinking is on. **Effect:** Phase 8's tokenizer work is a different BPE (whole-text merging with byte fallback, an efficient merge order for a long single sequence), not a Split and a Replace added to the old one; it is reported to the lead and recorded in §6.
- **Task 2.4 (tests first).** `model/` holds the typed `TextConfig` and its checks. Every field of `config.json`, at the top and in `text_config`, is read, shown to be off or inert, or the file is rejected naming the field and its value: `attention_k_eq_v`, `tie_word_embeddings`, `enable_moe_block`, `attention_bias`, `attention_dropout`, `hidden_size_per_layer_input`, `num_kv_shared_layers`, `use_double_wide_mlp`, `hidden_activation`, `use_bidirectional_attention` (only `vision`, which concerns image tokens), `model_type`, `architectures`, `audio_config`, both RoPE kinds (type and keys), the layer types and their count, the window and top-k. An unknown field is rejected by name. The GGUF's metadata is compared field by field (22 keys, the per-layer KV-head list, the sliding pattern, the vocabulary size) and the tensor directory must be exactly the 658 tensors the configuration implies, in the published types and shapes (a missing, extra, mis-shaped or mis-typed tensor names itself; an `attn_v` on a global layer is refused). 9 tests; four mutations (any type accepted, vision not skipped, unknown fields ignored, the layer pattern unchecked) each fail them.
- **Task 2.5.** Vision tensors (`v.*`, `mm.*`, `a.*` by llama.cpp's naming, **not verified against the mmproj file, which was not downloaded**) are recognised, counted and given no entry in the weights table; the official text GGUF has none. The tokenizer finding is above.
- **Task 2.6.** `Weights::load` reads `config.json`, maps the GGUF, checks both, and wraps the whole file as **one** Metal buffer (the file rounded up to 16 KiB pages is 13,770 MiB, under the device limit of 80.6 GiB; a device with a smaller limit gets an error that says spans are not implemented). Real model, warm file cache: **load 36 ms** (map and parse 29 ms, validate 0.15 ms, wrap 0.3 ms), **process footprint +32 MiB**, 658 tensors; a GPU kernel summing `output_norm.weight` at its offset equals the CPU sum of the file's bytes. A cold-cache load time was not measured (clearing the cache needs rights).

## 6. Upstream feedback

Recorded for the upstream owner, who absorbs it at the next bump; rows are added as they are found. This section is a permanent record. The first three drafting rows were folded into Specification 1.0 before coding started (owner's rule: no bump until coding starts); the last two wait for Phase 2.

| Found in | Finding | Proposed wording |
| --- | --- | --- |
| Drafting (Spec §12, §18) | §12 drives every engine through the HTTP API, but `serve` is M2, so alpha.1 cannot measure our engine that way. The plan drives ours in-process with the same messages and the baselines over HTTP (task 12.2). Time to first token is measured at the client in both cases. | Folded into Specification 1.0 §12 before coding. |
| Drafting (Spec §6, §18, Req FR-96, S-11) | S-11 includes thinking-on conversations, but thinking mode is M2. The plan renders the thinking flag and judges it under S-11 in M1 and builds nothing else of FR-96 (task 8.4). | Folded into Specification 1.0 §18 before coding. |
| Drafting (Req FR-38, §11) | FR-38 lists the comfort preset and thinking mode among chat's options; neither exists in alpha.1. | Folded into Specification 1.0 §8.1 before coding. |
| Drafting (Spec §3.1, §4) | The official GGUF is expected to hold Q4_0 matrices, but the exact types are unknown until Phase 2; the plan treats any other type as a change to §3.1 that the owner must see. | Fixed at the pin (Spec §19 item 1). |
| Drafting (Spec §6) | §6 assumes the kept byte-level BPE gains a Split and a Replace normalizer. Gemma's tokenizer may use byte-fallback tokens, which is a larger change. Phase 2 reads the file and Phase 8 sizes the work. | §6 to be amended by what task 2.5 records. |
| Phase 1 (Spec §10, §19 item 2) | IOReport's Energy Model gives no live CPU, DRAM or ANE energy to an ordinary user on this machine (only `GPU Energy` moves); package power and energy per generated token are therefore unavailable in live statistics. The SMC key `PSTR` gives whole-machine power without rights at about 1 Hz with a lag of about two seconds. | §10 can say: GPU energy from IOReport, system power from the SMC, package power from `powermetrics` in the harness; and that the statistics show package power as unavailable until a source gives it. The governor's power limit (alpha.3) can use `PSTR` averaged over seconds. FR-99's "package power" is then reported when available. |
| Phase 1 (Spec §15) | The SMC is read through IOKit (`IOServiceOpen` on `AppleSMC`); no new crate, own declarations, in `meter/`. | §10 can name IOKit's SMC beside IOReport as a system reporting interface (HC-1). |
| Phase 1 (Spec §3.1) | The device allows one buffer of about 80 GiB, so no span splitting is needed for the 14.4 GB file here; Metal accepts misaligned spans and the wrapper refuses them. | None. |
| Phase 2 (Spec §3.1, §5, §19 item 1) | The pinned GGUF is not all Q4_0 and F32: the tied embedding and output projection `token_embd.weight` is **Q6_K** (605,552,640 bytes, one tensor). Also: the router is F32, the experts' gate and up are one fused tensor `ffn_gate_up_exps`, `rope_freqs.weight` [256] F32 exists, `ffn_down_exps.scale` and `ffn_gate_inp.scale` exist, and `attn_v` is absent on the 5 global layers. | §3.1 can list the types as Q4_0, F32 and Q6_K, §5 can name the fused expert tensor, the two scale tensors and the rope factors, and §5.1 gains a Q6_K gather for the lookup and a Q6_K product for the output projection (decision pending). |
| Phase 2 (Spec §6) | Gemma 4's tokenizer is a SentencePiece-style BPE with byte fallback (no byte-level table, no pre-split, merges as pairs), not the 0.x byte-level BPE plus a Split and a Replace. | §6 can describe the tokenizer as a BPE over the whole text with byte fallback and `▁` for spaces, built new beside the 0.x one rather than extending it. |
| Phase 2 (Spec §6, lead's decision) | The tokenizer is built new: a SentencePiece-style BPE with byte fallback beside the 0.x byte-level one; Phase 8 is re-priced from 3 to 5 days to 5 to 8. | As in the previous row. |
| Phase 1 (Req FR-99, Spec §10, §20) | FR-99's "average package power and energy per generated token" cannot be reported on this machine without rights (Phase 1). Live statistics will show GPU energy (IOReport) and whole-machine system power (SMC `PSTR`, about 1 Hz with a lag), and "unavailable" for package power and energy per token; `powermetrics` gives package power in the harness at Phase 13. | For the owner at the next bump: FR-99 can name what is reported live (GPU power, system power) and what only the benchmark measures (package power, energy per token), and §20's definition of package power stands for the harness. |

## 7. Open Questions

Each names its resolver. None is decided by this plan.

1. **Downloads and disk (owner).** *Resolved, see below.* Options: (a) approve everything now (GGUF and JSON files, unquantized weights, Python packages, about 65 GB of models and 100 GB of scratch); (b) staged: the GGUF and Python packages at Phase 2, the unquantized weights at the start of Phase 3 after the one-prompt price is known, the MLX conversion at Phase 12; (c) GGUF only, with the second reference and S-19 moved to alpha.2. Recommendation: (b), then the unquantized download is approved at the start of Phase 3. (c) breaks Specification §18.
2. **Which weights are "unquantized" (owner).** *Resolved, see below.* Options: (a) the original instruction-tuned release `gemma-4-26B-A4B-it`; (b) the QAT checkpoint published before quantization (`...-qat-q4_0-unquantized`, named in a web search; both repository names are unverified until Phase 2). Recommendation: (a), the model a user would otherwise run, which is what Requirements FR-101 and Specification §4 name. (b) would isolate the rounding step only. Phase 2 checks that config and tokenizer files are the same in both.
3. **The oracle's run time (owner).** *Resolved, see below.* Estimated 4 to 10 hours unattended, resumable, run once (§4). Options: (a) full set as specified, in the background while Phases 4 to 10 proceed; (b) the same overnight with nothing else running, delaying Phase 4 onward until it ends; (c) a reduced set (long prompt cut to about 8,000 tokens, 32-token continuations), about a third of the time, which changes FR-3's long-prompt coverage. Also the 100 GB 32-bit weight cache on disk (task 3.4). Recommendation: (a), with the cache if Phase 3 shows it is faster. A figure measured at the end of Phase 3 replaces the estimate before the run starts.
4. **How to install the baselines (owner).** *Resolved, see below.* Options: (a) `brew install llama.cpp` and `uv tool install mlx-lm`, versions recorded; (b) build llama.cpp from a pinned commit in a directory outside the repository, and the same `uv` install; (c) a project virtual environment for MLX. Recommendation: (a), changing to (b) if the Homebrew build lacks Gemma 4 support or its version cannot be recorded. `uv tool` keeps MLX apart from the oracle's environment (HC-3). Homebrew writes under `/opt/homebrew`.
5. **Which MLX 4-bit conversion (owner).** *Resolved, see below.* Options: (a) the community conversion of the QAT weights (`lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit`, found by search, contents unverified); (b) the general 4-bit conversion of the original weights (`mlx-community/gemma-4-26b-a4b-it-4bit`); (c) convert from the QAT checkpoint ourselves with `mlx_lm.convert` (adds the 50 GB download if decision 2 chose (a)). Recommendation: (a), after checking its bits and group size, because FR-100 asks for the closest available form of the same weights; (c) if it does not check out.
6. **Does M1 split? (owner).** The effort is about 44 to 66 working days. Options: (a) one release with a checkpoint review after Phase 10; (b) split after Phase 10 into alpha.1 ("it runs") and a following release (harness, baselines); (c) drop the baselines to alpha.2. Recommendation: (a). The name of M1 is "correctly", and only the harness shows that. A split after Phase 10 would ship an engine whose correctness is unproven. If cut is needed, (c) costs least, since the baselines are independent of the engine. The owner can choose at the Phase 10 review.
7. **Thresholds and benchmarks (owner).** Requirements §11 says a release cannot be called passing until the owner sets S-17 to S-20, and HC-4 says no measurement is recorded from a failing release. Options: (a) the owner sets provisional thresholds from the Phase 13 sweep (about twice the worst measured value) before the benchmarks run, by a Requirements bump; (b) benchmark first and label the rows "quality reported, thresholds pending". Recommendation: (a).
8. **Benchmark asymmetry in alpha.1 (owner, with the lead).** *Resolved, see below.* Without `serve` (M2) our engine is driven in-process and the baselines over HTTP (§6). Options: (a) accept, with client-side time to first token for both; (b) pull a minimal `serve` forward from M2; (c) drive the baselines through the same in-process style where they offer a library (llama.cpp and MLX both do, but then each is a different harness). Recommendation: (a). Loopback HTTP costs well under a millisecond per token, and (b) breaks the milestone's boundary.
9. **Administrator rights for the `powermetrics` cross-check (owner).** The agent cannot enter a password. Options: (a) the owner runs one scripted command in Phase 13 (about 10 minutes); (b) skip the cross-check in alpha.1 and report IOReport uncrossed, which Specification §10 allows once per release only if rights exist; (c) set a narrow sudo rule for `powermetrics` only. Recommendation: (a).
10. **Thinking in M1 (owner).** *Resolved, see below.* The plan renders the thinking flag and checks it under S-11 and builds no thinking behaviour. Options: (a) as planned; (b) leave thinking-on conversations out of S-11 until M2. Recommendation: (a), a small cost now and no reference rerun later.
11. **A tensor type other than Q4_0, F32 or F16 in the GGUF (owner; Phase 2 found one).** The tied embedding and output table `token_embd.weight` is `Q6_K` (605,552,640 bytes, read on every token for the output projection). Options: (a) implement `Q6_K` as published: a row gather for the lookup and a matrix-vector and matrix-matrix product for the output projection, which keeps FR-11 (weights unconverted); (b) convert the table at load to Q4_0 or to 16-bit, which breaks FR-11 and the same-weights reference; (c) stop the release until a Q4_0 file exists (none is published). The loader accepts `Q6_K` for that one tensor only, pending the answer; no kernel work starts until the owner answers. Recommendation: (a).
12. **The bar against the baselines, the presets and the memory budget (owner, from Requirements §15).** Unchanged by this plan; the first baseline numbers are what the first of them waits for.

### Resolved since drafting

- **1. Downloads (owner, 2026-12-05): staged.** The GGUF, its JSON files and the oracle's Python packages at Phase 2; the unquantized weights at Phase 3 after task 3.5's timing is known; the MLX conversion and the baseline installs at Phase 12. Each stage is announced to the owner when it starts.
- **2. Unquantized reference (owner, 2026-12-05): the original `gemma-4-26B-A4B-it`.** Folded into Specification 1.0 §11.
- **3. Oracle run (owner, 2026-12-05): never at full load.** CPU only, at most 6 threads (several performance cores), low priority, the machine kept responsive; split into resumable sessions, each started only on the owner's explicit go after the owner has set up cooling. The measured price (task 3.8) comes before the first session. Folded into Specification 1.0 §11.
- **4. Baseline installs (lead, within decision 1): `brew install llama.cpp` and `uv tool install mlx-lm`,** versions recorded; a pinned llama.cpp build outside the repository if the Homebrew build lacks Gemma 4.
- **5. MLX conversion (lead): the community conversion of the QAT weights,** after its bits and group size are checked in Phase 12; self-convert with `mlx_lm.convert` if it does not check out (a new download, announced to the owner).
- **8. Benchmark asymmetry (lead): accepted.** Ours in-process, the baselines over loopback HTTP, time to first token measured at the client for all three, and the release note says so. Folded into Specification 1.0 §12.
- **10. Thinking in M1 (lead): as planned.** The thinking flag is rendered and judged under S-11; nothing else of FR-96. Folded into Specification 1.0 §18.
- **Still open:** 6 (split) at the review after Phase 10; 7 (thresholds) and 9 (`powermetrics` rights) at Phase 13; 11 only if Phase 2 finds another type; 12 unchanged.

## 8. Requirement coverage

| In M1 | IDs | Phase |
| --- | --- | --- |
| Model, files, loading | FR-89, FR-11, FR-12, FR-90, FR-91, FR-92 | 2, 5, 7 |
| Tokenizer, template, history | FR-13 to FR-15, FR-33 to FR-35, S-11 | 8 |
| Generation and sampling | FR-16 to FR-18, FR-26 to FR-28, FR-30, FR-36, FR-37, S-6, S-10 | 5, 9 |
| Interfaces | FR-19 to FR-24, FR-38, S-8 | 9 |
| Statistics and meter | FR-98, FR-99 | 1, 9 |
| Oracle and harness | FR-101, FR-3, FR-4, FR-6, FR-7, S-5, S-17 to S-19 | 3, 11, 13 |
| Measurement and baselines | FR-8 to FR-10, FR-100, S-7 | 12, 13 |
| Constraints and platform | HC-1 to HC-5, A-1, A-2 | 1, 4, 10 |
| Not in M1 | FR-93 to FR-97, FR-102 to FR-106, C-1, S-20 to S-22, HC-6's presets | M2, M3 |
