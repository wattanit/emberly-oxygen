# Emberly Oxygen — Requirements

Oct 27, 2026 · @Wattanit

**Version:** 1.0\
**Status:** draft\
**Date:** 2026-12-05\
**Owner:** Wattanit\
**Companion documents:** Emberly Oxygen — Technical Specification 0.18 (downstream; it is rewritten against this version as Specification 1.0, and until then it describes the frozen 0.x engine, not this document)

This document owns WHAT Emberly Oxygen must do and WHY it exists. It defers HOW it is built (architecture, kernels, data layouts, file formats beyond those named here, dependencies, defaults, testing strategy, milestones) to the Technical Specification. There is no Design Guideline: the human-facing surfaces are a command-line interface and a local HTTP API, so naming and output wording are decided here.

Version 1.0 is a major bump: the project changed purpose on 2026-12-05 (owner's decision). The 0.x line was a learning project and is frozen at release `v0.7.1`; its last approved text is Requirements 0.21, kept in `docs/archive/0.x/`. IDs that still mean what they meant keep their numbers and are restated below for 1.0. The rest are withdrawn in §13 with reasons, and new IDs continue the numbering (FR-89 onward, HC-5 onward, S-17 onward).

## 1. Purpose and Motivation

Emberly Oxygen is an LLM inference engine, written in Rust, for running one capable model comfortably on an ordinary laptop. It exists for these reasons, in priority order:

1. **Comfortable on a laptop.** A model good enough for everyday tasks runs locally, on battery, for as long as the user wants, without the machine running hot or draining fast. Engines tuned for peak speed run a laptop at full power. The owner's experience of a local model on such an engine (a hot machine, a battery losing about a percent every few seconds while plugged in) is the problem this project exists to fix. Where comfort and speed conflict, comfort wins: the user sets the limits (§6), and the engine stays inside them.
2. **Tuned for one model on one platform.** All of the engineering goes into one model (Gemma 4 26B A4B, FR-89) on one platform (Apple Silicon Macs, A-1). Generality is not a goal. Datacentre engines serve many models to many users; this one serves one user, one request at a time, and turns that into lower energy per token.
3. **Useful to the user and their software.** The engine offers chat in a terminal and a local HTTP API that other programs on the same machine can use (§8).
4. **Quality measured, not assumed.** 4-bit weights and speed techniques cost some accuracy. The cost is measured against a reference and bounded (§7), so a release cannot become cooler by becoming worse unnoticed.
5. **Built in-house.** The kernels, the forward pass, tokenization and generation are written in this project (HC-1). Tuning one model to one machine is the product, and that needs control of every kernel.

## 2. Scope

### 2.1 In scope

- **One model:** Gemma 4 26B A4B, instruction-tuned, text only, from Google's official 4-bit quantization-aware-trained (QAT) release (FR-89, FR-90). It is a mixture-of-experts model with 25.2B parameters of which 3.8B are active per token, so it reads few bytes per token for its quality, which is what a single-user, memory-bandwidth-limited laptop needs. Chosen by the owner on 2026-12-05 from a survey of Gemma 4 and Qwen 3.5 and later (the owner's shortlist of models in the tens of billions that work well). It was the only candidate that fits a 24 GB machine with official 4-bit weights, and it is the simplest of them to build: plain softmax attention, no recurrent layers.
- **One platform:** Apple Silicon Macs (A-1). The target machine is a fanless laptop with 24 GB of memory (MacBook Air class). Development starts on a larger Mac (an M4 Max with 128 GB). The engine is made to work there first and then shrunk to the target (owner, 2026-12-05).
- **Interactive chat** as the first workload, in the command line (FR-38) and through a local HTTP API (FR-103). Other workloads come later, one at a time (§2.2).
- **Comfort settings:** limits on speed, power and heat that the user sets and the engine keeps (§6).
- **Reuse across a conversation:** a turn computes only what is new since the previous turn (FR-93).
- **Measurement:** speed, power, energy per token, heat and memory, recorded the same way for every release, beside established engines on the same machine (§9).
- **A quality harness** that bounds the engine's deviation from a reference running the same weights, and reports the 4-bit weights' cost against the unquantized model (§7).

### 2.2 Explicitly deferred

- **Image input.** Gemma 4 26B A4B has a vision encoder of about 550M parameters. Door: the loader recognizes the vision weights and leaves them unread (FR-90), and the HTTP API's message format accepts the structured content that image parts use, rejecting image parts with a clear error (FR-103). Image input then enters by version bump, through those two points, without changing the text path.
- **Other Gemma 4 sizes.** Gemma 4 12B (about 7 GB at 4-bit) would serve 16 GB machines, and 31B larger ones. Door: the model's dimensions and layer pattern come from its configuration file, so a sibling of the same family enters by version bump as a new pinned model and its quality references (FR-89, FR-101), not as new architecture code. A sibling that adds an architecture feature brings its own requirement.
- **Speculative decoding with Google's official drafter.** Gemma 4 ships a small "assistant" drafter (0.42B) that shares the target's key-value cache. Google's documentation warns that at batch size 1 on this MoE model it may not speed things up, because checking a draft reads extra experts. 0.x measured chain speculation as slower on its CPU engine (Requirements 0.21, FR-83). Door: the decode step is defined over a span of positions, not a single one (Specification), so a verify pass can enter by version bump with its own requirements for equality with plain decoding. It enters only if it pays in energy per token, measured.
- **Other workloads.** Summarising documents, coding help, tool use and background jobs. Each brings different needs (long prompts, structured output, batch scheduling). Door: generation is a library call that the chat command and the HTTP API both use (FR-103), so a workload adds a front end and its own requirements.
- **Tool calling and structured output in the API.** Door: the API follows the OpenAI chat-completions shape (FR-103), whose request and response already have fields for them. Unsupported fields are rejected by name, not ignored.
- **16 GB Macs.** Door: the other Gemma 4 sizes, above.
- **Switching comfort settings automatically by power source** (one preset on battery, another plugged in). Door: presets are named and selectable while the engine runs (FR-95).
- **Long-context management** (summarising or dropping old turns to fit). Door: FR-36 rejects a turn that does not fit instead of truncating silently, so a later version can offer an explicit policy in its place.

### 2.3 Out of scope

- **Other model families.** Tuning one model is the product (§1, purpose 2). Supporting more would spread that work thin, and general engines already serve them. The 0.x families (SmolLM2, Qwen2.5) are dropped once Gemma 4 runs (owner, 2026-12-05); their code stays at tag `v0.7.1`.
- **Other platforms** (Windows, Linux, discrete GPUs, phones). Owner's decision, 2026-12-05: deep tuning for one platform first.
- **Serving many users or many requests at once.** Batching across requests, multi-GPU and distributed serving are what datacentre engines are for, and the owner is content to use them there. This engine's design point is one request at a time (A-2).
- **Serving beyond the local machine.** The API listens on the local machine only (HC-5). Authentication, multi-tenancy and rate limiting are therefore not needed.
- **Training or fine-tuning.** The engine runs published weights only.
- **Weight formats other than the official release's,** including converting or quantizing weights ourselves. The official QAT weights were trained for 4-bit, and another format would need its own quality case. A format may enter by version bump if a measurement shows a need.

## 3. Hard Constraints

A release that violates any of these is defective by definition.

- **HC-1 — Built in-house.** The engine's kernels, model loading, tokenization, transformer computation, generation and pacing are implemented in this project. No machine-learning framework, inference library, tokenizer library or linear-algebra library is a dependency of the engine. That excludes, for example, MLX, ggml/llama.cpp, Core ML, Metal Performance Shaders, MPSGraph and Accelerate's BLAS: each implements the computation this project exists to tune. The operating system's interfaces to the hardware are permitted, because they give access to the machine and do not compute the model: the Metal API to run our own GPU kernels, and the system's power, thermal and battery reporting. General application crates are permitted too (command-line parsing, error handling, serialization, memory mapping, logging, an HTTP server, an HTTP client for the explicit download of FR-106), because they are not inference. Revised in 1.0: 0.x had no GPU, so it had no rule for system frameworks (owner, 2026-12-05).
- **HC-2 — Test-only oracles and baselines.** A reference library, a linear-algebra library or another inference engine may be used by tests and benchmarks, as a quality reference (§7) or as a baseline (FR-100). None is ever linked into the engine binary. Comparing against mature implementations is how this engine proves itself, and shipping one would break HC-1.
- **HC-3 — Python only in the oracle.** The reference oracle is the only Python in the project. The engine and its quality and benchmark harnesses run without Python installed. Running a baseline engine (FR-100) is a measurement, not part of the engine.
- **HC-4 — Quality before performance.** A release whose output fails the quality harness (§7) is defective regardless of its speed or its power. A cooler or faster engine that degrades the model has not improved, so no measurement from a failing release is recorded as progress.
- **HC-5 — Local only.** At run time the engine makes no network connection except to serve the HTTP API on the local machine, and it sends no telemetry. The model is downloaded only by an explicit command (FR-106). A local engine exists so that conversations stay on the user's machine. A connection the user did not ask for breaks that, and a network listener reachable from other machines exposes the conversations without the authentication that §2.3 leaves out.
- **HC-6 — Settings change timing, never output.** The comfort settings (§6), the logging level and the statistics change how fast and at what power a reply is produced, and never which tokens it contains (S-21, S-8). A setting that silently changed answers would make the user trade quality for comfort without knowing it.

## 4. Model and loading

- **FR-89 — The model.** The engine runs Gemma 4 26B A4B, instruction-tuned, from Google's official QAT 4-bit release, at a revision pinned in the project. The model's dimensions, layer pattern (sliding-window and global attention layers) and expert configuration are read from its configuration file. The weights are used as published (FR-11). Only the pinned revision is promised to work: a later revision is a new pin, entered by version bump with its quality references (FR-101).
- **FR-11 — Published files, unconverted.** The engine loads the model's weights, configuration and tokenizer from the files they are published in, with no conversion step, so the engine and the oracle start from the same bytes. Restated for 1.0: the files are those of FR-89's release, which the Specification names.
- **FR-12 — Unsupported models fail loudly.** A model whose configuration the engine does not support is rejected with an error naming the unsupported value. The engine never runs a model it does not fully implement, because a partly supported model produces plausible but wrong output. The check names what the configuration declares, its architecture and every field that changes behaviour. A field the engine neither implements nor can show to be switched off is rejected.
- **FR-90 — Text only, vision weights unread.** The engine loads and runs the text model. It recognizes the vision encoder's weights in the published files and does not read them into memory, so they cost no memory. A request that contains an image is rejected with an error saying images are not supported (§2.2).
- **FR-91 — Memory budget.** On the target machine (24 GB), the engine's peak memory for a chat at the default context length stays within a budget that leaves the machine usable for other work: initially 16 GB, including the weights and the key-value cache (initial; tune on the target machine). The engine reports its memory in use (FR-99) and refuses, with an error naming both figures, a context length setting that would exceed the budget, before it allocates anything. Not guaranteed: that other programs leave enough memory free. The engine does not manage the rest of the machine.
- **FR-92 — Context length is a setting.** The context length the engine allocates for is a setting, with a default that fits FR-91's budget (at least 32,768 tokens, initial) and a maximum of the model's own context length. A model's full context is not allocated by default, because its key-value cache would not fit the budget.

## 5. Tokenization, generation and chat

- **FR-13 — Exact encoding.** Text encodes to exactly the token IDs the model's reference tokenizer produces, for every prompt in the prompt set (FR-3). The rules come from the model's published tokenizer file. A rule or normalization step the engine does not implement is rejected under FR-12. A byte the vocabulary cannot represent is handled exactly as the reference handles it, and the oracle establishes and records how that is.
- **FR-14 — Exact decoding.** Token IDs decode to exactly the text the reference tokenizer produces.
- **FR-15 — No broken characters while streaming.** Streamed output never contains an incomplete UTF-8 sequence. Bytes of a partly decoded character are held until the character completes, because Thai characters, among others, are routinely split across tokens.
- **FR-16 — Greedy generation.** With a temperature of 0, the engine always selects the highest-scoring token (the lowest ID on an exact tie), and stops at the maximum number of new tokens or at the model's end-of-turn token.
- **FR-17 — Streamed output.** Each generated token's text is emitted as soon as it is produced, subject to FR-15. In pacing (FR-94), "as soon as" means as soon as the pace releases the token.
- **FR-18 — Context limit enforced.** A request whose prompt plus maximum new tokens exceeds the context length in use (FR-92) is rejected with an error before anything is computed. Silent truncation would change the output without telling the user.
- **FR-26 — Sampling controls.** Generation accepts a temperature, top-k, top-p and a repetition penalty, applied to each step's logits in the reference library's order (repetition penalty, temperature, top-k, top-p), and the next token is drawn from the result. Temperature divides the logits. Top-k keeps the k highest-scoring tokens and every token tied with the k-th. Top-p keeps the smallest set of most likely tokens whose probabilities sum to at least p. Each control has a neutral value. A temperature of 0 is greedy selection (FR-16), and the other controls are then ignored with a warning if any is set. The order is fixed because the controls do not commute.
- **FR-27 — Repetition penalty.** For every token already in the context, a positive logit is divided by the penalty and a negative one multiplied by it, as the reference library does.
- **FR-28 — Seeded generation.** The same build, model, prompt, settings and seed produce the same tokens, on the same machine, whatever the comfort settings (HC-6). The seed in use is reported, so that a sampled run can be replayed. Reproduction across releases or across machines is not promised: it would bind every release to one random number generator and one order of GPU arithmetic.
- **FR-33 — Chat template.** A conversation is a list of messages, each with a role (system, user or assistant) and text. It is rendered exactly as the model's published chat template renders it, including the markers around each turn and what is added when the model is to reply. The markers encode as the single tokens the vocabulary has for them, never as the characters they are spelled with. The rendering must equal the reference library's (S-11). Text in a message that spells a marker encodes as the marker, as in the reference library (the owner's 0.x decision of 2026-11-08, kept). Revised in 1.0: the template is Gemma 4's, not the ChatML markers 0.x used.
- **FR-34 — A reply ends at the end-of-turn token.** A reply stops at the model's end-of-turn token or at the maximum number of new tokens. The end-of-turn token is neither shown nor streamed. The conversation records the turn closed as FR-33 renders it, whether or not the model produced the token, so the next turn's prompt is well formed after a reply cut short.
- **FR-35 — History is text.** A conversation is defined by the text of its messages. Each turn's prompt is the rendering of the whole conversation (FR-33), so a reply enters the history as the text the user saw, and the oracle can reproduce the prompt of every turn. Reusing computation across turns (FR-93) is an optimisation of this definition and never changes it.
- **FR-36 — The context limit holds across turns.** A turn whose rendered conversation plus maximum new tokens exceeds the context length in use is rejected with an error before anything is generated. The conversation is left as it was, so the user can continue with a shorter message. Old turns are not dropped: that would change what the model sees without telling the user (§2.2).
- **FR-37 — Chat samples by default.** A chat samples with the model's published generation defaults (its generation configuration file) unless the user overrides them. One seed serves a whole conversation and is reported once when it starts (FR-28).
- **FR-93 — A turn computes only what is new.** The engine keeps the conversation's key-value cache between turns. A new turn reuses the cached computation for the longest prefix of its rendered prompt's tokens (FR-35) that equals the tokens already in the cache, and computes only the rest. A turn's output with reuse equals its output computed from an empty cache: the same tokens greedily, the same tokens for the same seed, and logits within S-17's bound (S-22). Long chats are mostly old text, and recomputing it every turn (as 0.x did) spends the most energy on the least new work. Not guaranteed: reuse after the engine restarts, or across the HTTP API's unrelated conversations beyond what FR-104 says.
- **FR-96 — Thinking mode is opt-in.** Gemma 4 can reason in text before it answers (its "thinking" mode, switched on through the system message by its template). The engine leaves it off by default, because reasoning spends many more tokens, and so energy, on each reply. The user can switch it on per conversation (FR-38, FR-103). When it is on, the reasoning text is kept apart from the reply: in the command line it goes to standard error, and in the API to a separate field. Earlier turns' reasoning is carried in the history only as the model's template does (FR-33).

## 6. Comfort

These requirements are why the project exists (§1, purpose 1). Every limit here is a setting with an initial value, tuned with use (owner, 2026-12-05: "comfortable" is tunable, not fixed).

- **FR-94 — Speed cap (pacing).** The user can set a target generation speed in tokens per second. The engine produces tokens no faster than that, on average over a reply, and uses the time it saves to run at lower power, not to sit idle at full power and then race. With no cap, it generates as fast as the other limits allow. A cap at about reading speed is the intended use: tokens faster than the user reads are energy spent for nothing. Not guaranteed: that the cap is reached. It is a ceiling, and the other limits can hold the speed below it (FR-97).
- **FR-95 — Power and heat limits, in presets.** The user can set an average power limit for the machine's processor package during generation, and the highest thermal state (as the operating system reports it) at which the engine keeps its full pace. Above that state, it slows until the state falls. The speed cap, the power limit and the thermal limit are grouped in named presets, a small set of which ship with the engine, one of them the default. The user can choose a preset, change any value in it, and switch presets while the engine runs. The presets' names and values are the Specification's (initial; tune with use).
- **FR-97 — When limits conflict, comfort wins.** When the power or thermal limit cannot be kept at the speed cap, the engine keeps the power and thermal limits and lets the speed fall. Speed is never bought by exceeding a limit the user set (§1, purpose 1). The statistics say which limit was binding (FR-99), so a slow reply is explained.
- **FR-98 — Idle costs nothing.** When no request is being generated, the engine uses no measurable processor time: no thread spins and nothing polls. The server can unload the model after an idle period (a setting; off disables it), freeing its memory, and reloads it on the next request. The load time is then reported for that request. A local server may wait for hours between requests, and a waiting engine that costs power or holds 15 GB it does not need is not comfortable.
- **FR-99 — What it costs is visible.** On request (FR-21), the engine reports for each reply: tokens, time to first token, generation speed, average package power and energy per generated token during generation, the thermal state at the start and end, memory in use, and which limit was binding (FR-97). Power and energy come from the operating system's own reporting (HC-1), and the Specification states their source and their accuracy. Not guaranteed: an accuracy better than the operating system's own figures. The engine reports what the system reports.

## 7. Quality

The 0.x harness judged the engine against a 64-bit reference to a few parts per million. That standard is dropped (owner, 2026-12-05): the engine now runs 4-bit weights on a GPU, and the useful questions are whether it computes this model correctly and how much the 4-bit weights cost.

- **FR-101 — Two references.** The oracle produces two sets of expected outputs for the prompt set (FR-3) and a set of conversations, from the model's pinned revision (FR-89):
  1. **The same weights.** The reference library runs the QAT 4-bit weights, dequantized to a wider float exactly, so that it computes what the engine computes. This judges the engine's implementation (S-17, S-18).
  2. **The unquantized model.** The reference library runs the model's published unquantized weights. This measures what the 4-bit weights cost (S-19), which the engine cannot change but must report.
  Each set holds the prompts' token IDs, the logits at every position, and a greedy continuation. The precision the reference library computes in is the Specification's, and must be wider than the engine's.
- **FR-3 — Prompt coverage.** The prompt set includes English prose, Thai text, source code, prompts whose tokens split multi-byte UTF-8 characters, and at least one long prompt near the default context length (FR-92). Results are judged per category (S-5), so every category must be present.
- **FR-4 — Stored, not rerun.** Expected outputs are generated by running the oracle locally and kept out of version control, because full logits for a 262,144-token vocabulary are large. What regenerates them (the prompt set, the conversations, the oracle's pinned dependencies and the pinned model revision) is version-controlled. The harnesses never run the oracle.
- **FR-6 — Locates divergence.** When a check fails, the harness reports the first diverging position and, where the oracle stored intermediate values for that prompt, the first diverging layer. Intermediates are stored for a small subset of prompts, named in the Specification, because a 26B model's layer outputs for the whole set would be too large.
- **FR-7 — One command, offline.** The quality harness runs with one command, without network access and without Python.
- **FR-102 — A task check.** A fixed set of chat tasks with answers that can be checked automatically (for example arithmetic, facts, a Thai question answered in Thai, a short program that must run) is run by the engine and by the reference library on the same weights, with greedy replies. The share the engine answers correctly is judged by S-20. Matching logits is necessary but does not show that a reply is right, and the user cares about replies.

## 8. Interfaces

- **FR-19 — Generate command.** A command takes a prompt (as an argument or from standard input) and a maximum number of new tokens, and streams the generated text to standard output. It exists for testing and scripting.
- **FR-20 — Clean output stream.** Errors and diagnostics go to standard error only, so standard output carries generated text and nothing else.
- **FR-21 — Run statistics on request.** On request (`--stats`), the commands report FR-99's figures on standard error, after each reply.
- **FR-22 — System log.** The engine reports what it does as log events: loading, tokenization, generation steps, pacing decisions, timings and errors. The library never prints. The program using it decides where events go.
- **FR-23 — Verbosity levels.** By default only warnings and errors are logged. A verbose option raises the level step by step: a run summary with timings, then each decode step, then per-layer detail. The level never changes output (S-8).
- **FR-24 — Log to file.** On request, the log is written to a file instead of standard error.
- **FR-30 — Sampling options.** The commands accept an option for each control of FR-26 and for the seed (FR-28). A value outside a control's valid range is rejected with an error naming the option and the value: a clamped value would run a different distribution from the one requested.
- **FR-38 — Chat mode.** The command line has an interactive chat that reads one user message per line, streams each reply to standard output and keeps the conversation (FR-35, FR-93), until the input ends or the user types `/exit`. It takes an optional system message, the sampling options and seed (FR-30), the maximum new tokens per reply, the comfort preset and its values (FR-95), thinking mode (FR-96) and `--stats` (FR-21). Everything that is not a reply goes to standard error (FR-20), so a chat can be driven from a pipe. A rejected turn (FR-36) prints its error and the chat continues. Not guaranteed: a message spanning several lines.
- **FR-103 — Local HTTP API.** The engine can run as a server that offers an HTTP API on the local machine (HC-5), shaped like the OpenAI chat-completions API so that existing clients and tools can use it unchanged: a request carries the whole conversation as messages and the sampling settings, and the reply is returned whole or streamed as server-sent events. It also lists the one model it serves. A field the engine does not support is rejected with an error naming it, never silently ignored (FR-30's reason). Requests are served one at a time, in order of arrival: a request that arrives while another generates waits, and the wait is visible to its client as time to first token (A-2). If a client disconnects, its generation stops at once, because tokens no one reads are energy spent for nothing. The exact subset of the API is the Specification's. Not guaranteed: identical behaviour to OpenAI's service beyond the documented subset.
- **FR-104 — The API reuses computation across requests.** The API is stateless: each request sends the whole conversation. The server keeps the cache of the most recent request and reuses its longest matching prefix for the next request (FR-93's rule and guarantee), so a client continuing a conversation gets the same saving as the chat command. Not guaranteed: a saving when several conversations take turns, since one cache is kept (initial; a deeper cache is a later version's choice if use shows a need).
- **FR-105 — Settings for the server.** The server takes the comfort preset and values (FR-95), the idle unload period (FR-98), the context length (FR-92) and the listening port as settings (C-1). A request does not change the comfort settings: they are the machine owner's, not a client's.
- **FR-106 — Explicit model download.** A command downloads the pinned model files (FR-89) and checks them against their published sizes and hashes. It is the only part of the engine that connects to the network (HC-5). It never runs implicitly: a missing model is an error naming the command that fetches it.

## 9. Measurement

- **FR-8 — Fixed measurements.** For a fixed set of workloads, the benchmark harness measures prompt-processing speed, generation speed, time to first token, peak memory, and (new in 1.0) average package power, energy per generated token and the thermal state over the run. Revised in 1.0: the workloads are chat conversations, including one long conversation run for a sustained period, because heat builds up over minutes and a short run cannot show it.
- **FR-9 — Cumulative record.** Each run appends to a cumulative record: release version, commit, machine, build profile, comfort settings, and results. A result is comparable only if it carries its conditions.
- **FR-10 — Optimized builds only.** The harness refuses to record results from a non-optimized build.
- **FR-100 — Baselines on the same machine.** The same workloads, on the same model in its closest available form, are run in at least two established local engines (initially llama.cpp and MLX, HC-2), on the same machine and under the same conditions. Their results are recorded beside the engine's, with each engine's version and settings. This is how the project knows whether it is doing better at its purpose (§1) than what already exists. Revised from 0.x, where speed parity with other engines was out of scope: in 1.0 they are the bar. The bar a release must clear is an open question (§12).

## 10. Platform and configuration

- **A-1 — Apple Silicon Macs only.** The engine runs on Macs with Apple Silicon and a macOS version the Specification names, and uses their GPU (through Metal, HC-1) and unified memory. On any other platform it refuses to start with a clear error. Owner's decision, 2026-12-05 (§2.3).
- **A-2 — One request at a time.** The engine serves one model and generates for one request at a time, with no batching across requests. Its kernels, memory layout and scheduling are tuned for that case. A single user rarely sends two requests at once, and every design choice that serves many requests costs the single one (§1, purpose 2).
- **C-1 — Settings in one place.** Every setting (the comfort preset and its values, the context length, the idle unload period, the server's port, the model location) can be given in a configuration file and on the command line. The command line overrides the file, and the file overrides the built-in defaults. The settings in effect are logged at the run-summary level, so a measurement or a report can name them.

## 11. Stability and quality

The thresholds of S-17 to S-20 are set by the owner from the first measurement on the real model, by the rule used in 0.x: about twice the worst measured value, so that the worst case uses at most half. Until then, each measure is reported, and a release cannot be called passing (§12). Every change to a threshold is a version bump of this document.

- **S-5 — Judged per category.** A release passes only if every prompt category (FR-3) passes. Averages are never used, because an aggregate can stay flat while one category fails.
- **S-6 — Reproducible output.** For identical input, settings and seed, the same build on the same machine produces the same tokens and bit-identical logits from run to run. The engine's own kernels fix their order of additions so that this holds. Without it, a quality result or a measurement cannot be reproduced. Not guaranteed: identity across machines or across releases.
- **S-7 — Benchmark conditions.** Recorded benchmarks run on designated machines only: the development machine (an Apple M4 Max) and, once available, the target machine (FR-91). Each machine's results are kept apart. Each measurement is repeated and reported as the median with its spread. Power measurements also record whether the machine was on battery and its thermal state at the start, because both change what a run costs.
- **S-8 — Logging changes nothing.** Output is identical at every verbosity level and with or without statistics. Recorded benchmarks run at the default level.
- **S-10 — Draws follow the distribution.** Over a fixed number of draws with a fixed seed, the observed token frequencies are consistent with the engine's adjusted distribution (FR-26) under a stated statistical test. The seed is fixed so that the test is deterministic. Not guaranteed: finitely many draws catch a wrong distribution, not a slightly wrong one.
- **S-11 — Chat template agreement.** For every conversation in the stored set, the rendered text equals the reference's character for character and the token IDs equal the reference's exactly. This includes conversations with and without a system message, several turns, Thai, and thinking mode on (FR-96).
- **S-17 — Agreement with the same weights.** Against the same-weights reference (FR-101, 1), per prompt category: the share of positions whose top token matches is at least a threshold, the largest and the median logit errors are within thresholds, and the KL divergence (the difference between the two next-token distributions) at each position is within a threshold.
- **S-18 — Greedy agreement with the same weights.** Greedy continuations match the same-weights reference's token for token until the first position where the reference's two highest logits are closer than a stated margin. From there, the two may legitimately diverge, and the harness reports where. The margin is the Specification's, set from the measured logit error.
- **S-19 — The cost of 4-bit, reported.** Against the unquantized reference (FR-101, 2), per category: perplexity (how well the model predicts the stored text), the share of positions whose top token matches, and the KL divergence, beside the same-weights reference's own figures. These are reported and not judged: the quantization is Google's, and the engine cannot change it. A sudden change between releases is investigated as a defect of the engine.
- **S-20 — Task agreement.** On the task check (FR-102), the engine answers correctly at least as many tasks as the reference library on the same weights, less a stated margin (initially one task in twenty). A failure is investigated per task.
- **S-21 — Settings change timing, never output.** For every preset and for no cap, the greedy tokens and the seeded tokens of a fixed set of prompts are identical, and the logits are bit-identical (HC-6, S-6). Judged in every quality run.
- **S-22 — Reuse changes nothing.** For conversations of several turns, including turns whose rendering changes earlier tokens (for example a thinking turn whose reasoning the template drops), each turn's tokens with reuse equal its tokens computed from an empty cache, greedily and with a seed, and its logits are within S-17's logit bound (FR-93, FR-104).

## 12. Policies

- **Naming.** The project is Emberly Oxygen, part of the Emberly suite. Its package and binary are named `emberly-oxygen`.
- **Release versioning.** Releases follow semantic versioning. The 1.0 line is developed as pre-releases `1.0.0-alpha.N` until 1.0.0 (owner, 2026-12-05). A release may carry several techniques at once. 0.x's rule of one technique per release, each measured on its own, is withdrawn: it served learning, and it slows a product (owner, 2026-12-05).
- **Release notes.** Every release ships a note stating what changed, what was measured (§9, §11) and against what, and what was learned.
- **Negative results kept.** A technique that fails to help is recorded with the reason, and the record is never removed.
- **Original design.** Other engines and published techniques may be studied and used as ideas, and this engine's code is its own. No code is copied from another engine, both for HC-1's reason and because their licences differ from this project's.

## 13. Withdrawn in 1.0

These 0.x IDs are withdrawn and keep their numbers. Their last text is in Requirements 0.21 (`docs/archive/0.x/`), and their engine is at tag `v0.7.1`.

| IDs | What they were | Why withdrawn |
| --- | --- | --- |
| FR-1, FR-2, FR-5, S-1 to S-4 | The 64-bit oracle and its parts-per-million thresholds | Replaced by §7 (owner, 2026-12-05): 4-bit weights on a GPU are judged by agreement with the same weights (S-17, S-18), not by rounding-level identity. |
| FR-25, FR-40 to FR-54 | The CPU kernel series: faster matrix-vector product, batched prompt, threads, register tiling, divided operations | Mechanisms of the 0.x CPU engine. How 1.0 computes is the Specification's. Prompts are still processed in one batched pass there. |
| FR-29, FR-47, FR-50, FR-53, FR-56, FR-66, FR-79 | Output identical to an earlier release's | A rule for a learning series measured one step at a time. 1.0 is judged against its references (§7) and is reproducible within a release (S-6). |
| FR-31, S-9 | Expected sampling distributions from the oracle, within 1e-5 | Part of the 64-bit oracle. Sampling is still checked by its draws (S-10). |
| FR-32, FR-39, FR-60 to FR-65, FR-67 to FR-69, FR-82 | SmolLM2 instruct, Qwen2.5 and SmolLM2-360M support and their oracles | Model families dropped (§2.3). FR-101 is the one model's reference. |
| FR-55 to FR-59, S-12 | 8-bit weights quantized at load, and their deviation thresholds | The official QAT 4-bit weights replace in-house quantization (§2.3, FR-89). |
| FR-70 to FR-81, FR-83 to FR-88, S-13 to S-16 | Chain speculation with a separate drafter, in generate and chat | A negative result on the 0.x engine (slower in 45 of 48 cases). Speculation with Gemma's own drafter is deferred (§2.2) and will bring its own requirements. |

Hard constraints HC-1 and HC-4 are revised, not withdrawn (§3). FR-8, FR-11 and FR-33 are revised for 1.0 as their text says. The other restated IDs keep their 0.x meaning.

## 14. Deliverables and Document Plan

- **Requirements** (this document) and **Technical Specification** form the suite. There is no Design Guideline, because the surfaces are a command line and an HTTP API (charter). The Specification follows this document, and its 1.0 version is written against Requirements 1.0 once this document is approved.
- Each release has an Implementation Plan that pins the foundation versions it was built against, with per-phase to-do lists, and a release note.
- The engine's README states the current direction and points to these documents.

## 15. Open Questions

- **The bar against the baselines (FR-100).** What a release must show against llama.cpp and MLX before it is 1.0.0. For example, lower energy per token at the same speed, or a lower temperature over a long chat at the same speed. Resolver: owner, after the first baseline measurement.
- **The thresholds of S-17, S-18 and S-20.** Resolver: owner, from the first measurement on the real model (§11).
- **The presets' names and values, and the default preset (FR-95).** Resolver: Specification proposes initial values; owner tunes with use.
- **The memory budget of FR-91 (initially 16 GB) and the default context length of FR-92.** Resolver: owner, after measurement on the target machine.
- **When the target machine is available for measurement (S-7).** The development machine cannot show a fanless laptop's heat or a 24 GB machine's memory pressure. Resolver: owner.
- **Whether unreadable bytes should be warned about or rejected instead of handled as the reference does (FR-13).** Carried from 0.21. Resolver: owner, when a release changes tokenization behaviour.

### Resolved since 0.21

- **Whether the pre-quantized weight file is built.** Closed: the engine loads Google's official QAT 4-bit release (FR-89), and in-house quantization is withdrawn (§13).
- **Whether int8 is judged on a model larger than the 0.5B Qwen.** Closed: int8 and Qwen2.5 are withdrawn (§13).
- **The default k and the list of k measured.** Closed: chain speculation is withdrawn (§13). Speculation with Gemma's drafter is deferred (§2.2).
