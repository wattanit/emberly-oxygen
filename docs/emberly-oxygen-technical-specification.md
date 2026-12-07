# Emberly Oxygen — Technical Specification

Oct 27, 2026 · @Wattanit

**Version:** 1.0\
**Status:** approved\
**Date:** 2026-12-05\
**Owner:** Wattanit\
**Companion documents:** Emberly Oxygen — Requirements 1.0 (upstream)

This document owns HOW Emberly Oxygen is built: layout, execution model, data models, subsystems, configuration, error handling, dependencies, build, testing strategy and milestones. It defers WHAT and WHY to the Requirements, whose IDs it cites for every choice that satisfies one.

Version 1.0 is a major bump that replaces the 0.x CPU engine's specification (0.18, in `docs/archive/0.x/`) for the pivot of Requirements 1.0. Parts of the 0.x code that 1.0 keeps are named where they are used (§1.2).

## 1. System layout

### 1.1 Crates and modules

```
crates/oxygen/          library, package emberly-oxygen
  gguf/                 GGUF reader: header, metadata, tensor directory (FR-11, FR-89)
  model/                Gemma 4 configuration, its checks (FR-12, FR-90) and the forward pass
  gpu/                  Metal device, buffers, command encoding, kernels (MSL source)
  kv/                   key-value cache: sliding ring and global layers, prefix reuse (FR-93)
  tokenizer/            byte-level BPE from tokenizer.json (kept from 0.x, FR-13 to FR-15)
  chat/                 Gemma 4 chat template, thinking mode (FR-33, FR-34, FR-96)
  sampling, rng         sampler and generator (kept from 0.x, FR-26 to FR-28)
  session/              one conversation's state: tokens in the cache, reuse, limits (FR-35, FR-36, FR-93)
  governor/             presets, limits, pacing between tokens (FR-94, FR-95, FR-97)
  meter/                power, energy, thermal state and memory readings (FR-99)
  config                settings and their sources (C-1)
crates/oxygen-cli/      binary emberly-oxygen: generate, chat, serve, download, bench
  serve/                HTTP API (FR-103 to FR-105)
oracle/                 Python reference (HC-3): references, task check, tiny test models
bench/                  workload scripts and baseline runners (FR-8, FR-100)
```

The library never prints and never touches the network (FR-22, HC-5): the server and the download live in the binary crate.

### 1.2 What 0.x code is kept

- **Kept:** the BPE tokenizer and its streaming decoder (it reads `tokenizer.json`; Gemma 4's pre-tokenizer is a Split plus a Replace normalizer, which `tokenizer/components.rs` gains), the sampler and the random number generator, the error and logging structure, the safetensors reader (for oracle fixtures), and the command-line skeleton.
- **Removed in 1.0.0-alpha.1:** the CPU forward pass, the thread pool, the CPU kernels, int8 quantization, speculation, and the SmolLM2 and Qwen2.5 model code and fixtures' tests (Requirements §2.3, §13). The owner decided on 2026-12-05 to remove them once Gemma 4 runs, so they go in the release that makes it run. They stay at tag `v0.7.1`.

## 2. Execution model

- **One engine thread owns the model.** It holds the weights, the cache and the Metal command queue, and runs one generation at a time (A-2). The command line and the server send it requests over a channel and receive tokens back over another. Nothing else touches the GPU.
- **One command buffer per step.** A decode step encodes all 30 layers, the final norm, the output projection and the logit softcap into one Metal command buffer, committed once. The MoE routing (scores, top-8, weights) runs on the GPU and its result feeds the expert kernels directly, so no step waits for the CPU between layers. A datacentre engine schedules many sequences between layers; with one sequence, the fastest step has no host round trip at all (Requirements §1, purpose 2).
- **Sampling on the CPU.** The logits (262,144 values) are read back once per step, about 1 MB from unified memory without a copy, and the kept 0.x sampler runs on them (FR-26). A GPU sampler is a later option if a profile shows sampling matters.
- **Waiting blocks; nothing spins.** The engine thread blocks on the command buffer's completion, and the idle engine thread blocks on its request channel (FR-98). Neither polls.
- **Prompt processing is batched.** A prompt, or the new part of a turn (FR-93), runs as one pass over all its positions, in chunks of up to 512 positions (initial; tune with use), so that long prompts use matrix-matrix kernels and memory stays bounded.
- **The governor acts between tokens.** After each step the governor (§9) may hold the next step back by a delay it computes. It never changes a kernel's arithmetic, so the delay changes timing only (S-8 holds trivially for it).

## 3. Data models

### 3.1 Weights

- The weights file is memory-mapped and wrapped, without copying, as Metal buffers (`newBufferWithBytesNoCopy` over page-aligned spans of the mapping). Unified memory lets the GPU read the mapped file directly, so the weights cost their file size once and never twice (FR-91).
- Tensors are read in the types the pinned file stores. The quantized matrices are expected as Q4_0: blocks of 32 weights, one 16-bit float scale and 16 bytes of 4-bit values, each weight being `(q − 8) × scale`. Normalization weights and scalars are expected in 32-bit or 16-bit floats. The loader accepts exactly the types the pinned file contains and rejects any other under FR-12. The exact list is fixed when the revision is pinned (§16, open item).
- Vision-tower tensors are recognized by name and left unmapped (FR-90). In the official GGUF release they are a separate file, which the engine never opens.

### 3.2 Activations and cache

- Activations are stored as 16-bit floats between kernels, and every sum (dot products, norms, softmax) accumulates in 32-bit floats. Decode is limited by reading the weights, so 16-bit activations cost no speed and halve the cache. The oracle computes in 32-bit (§11), wider than this, as FR-101 requires.
- **Sliding layers (25 of 30):** a ring of `window + margin` positions per layer, the window being 1,024 (from the configuration) and the margin 1,024 (initial). The margin lets a turn that changes up to 1,024 of the last cached tokens reuse the cache without recomputation (§7).
- **Global layers (5 of 30):** a cache for the whole context length in use (FR-92), allocated at load. These layers have no value projection (`attention_k_eq_v`): K is the key projection after its norm and RoPE, and V is the same projection after a norm without scale and without RoPE. 1.0.0-alpha.1 stores K and V. Storing only the pre-norm projection and deriving both would halve the global cache, which is left for later (§15).
- At the default context of 32,768 positions the cache is about 0.5 to 0.85 GB (estimated from the configuration, to be measured). With about 14.4 GB of weights, that sits under FR-91's 16 GB budget. The engine computes the cache's size before allocating and refuses a context length over the budget (FR-91, FR-92).

### 3.3 Session

A session holds the token IDs whose keys and values are in the cache, the conversation's messages (FR-35), the seed and the generator (FR-28), and the thinking flag (FR-96). The command line has one session per chat. The server keeps one session: the most recent request's (FR-104).

## 4. Model loading

- The pinned files are the official QAT release's GGUF of `gemma-4-26B-A4B-it` and, from the `gemma-4-26B-A4B-it` repository at a pinned revision, `config.json`, `tokenizer.json` and `generation_config.json`. The tokenizer and the configuration are read from those JSON files, not from the GGUF metadata, because the reference tokenizer and the oracle read the JSON (FR-11, FR-13). The GGUF metadata is checked against `config.json` field by field, and a mismatch is an error (FR-12).
- Configuration checks (FR-12): the architecture name, every dimension, the layer pattern, the window, both RoPE settings, `attention_k_eq_v`, the expert count and top-k, the softcap, the norms present, tied embeddings, and every field that changes behaviour. A field the engine does not implement and cannot show to be off is rejected, naming the field and its value.
- The engine starts only on Apple Silicon with a Metal device. Anything else stops with an error saying so (A-1).

## 5. Forward pass (Gemma 4 26B A4B)

From the configuration and the reference library's model code. The oracle is the judge of every detail below (§11):

- Embedding lookup from the tied table, scaled by √hidden.
- Per layer: input RMSNorm → attention → post-attention RMSNorm → residual add. Then pre-FFN RMSNorm → the dense GeGLU MLP (tanh-approximate GELU) **in parallel with** the routed experts, each path with its own norms, summed → post-FFN RMSNorm → residual add, scaled by the layer's scalar.
- Attention: query and key RMSNorm, value norm without scale, RoPE (sliding layers: θ = 10,000 over the whole head; global layers: θ = 1,000,000 over a quarter of the head, "proportional" RoPE), grouped-query attention with scale 1.0, a causal mask, and on sliding layers a window of 1,024. Head size 256 on sliding layers with 8 KV heads, and 512 on global layers with 2 KV heads, so attention has two kernel shapes.
- Router: RMSNorm without scale, a learned scale times hidden^−½, a linear projection, softmax, top-8, renormalization, and a learned scale per expert. 128 experts with an inner size of 704.
- Final RMSNorm, output projection by the tied table, and a tanh softcap at 30.

### 5.1 Kernels

All kernels are this project's own Metal Shading Language source, compiled at run time from the source embedded in the binary and cached by the system (HC-1). That needs no Xcode at build time.

- **Quantized matrix-vector product (decode):** reads Q4_0 blocks, dequantizes them in registers and accumulates in 32-bit. Each output row is reduced by one SIMD group in a fixed order, which is what makes output bit-identical from run to run (S-6). No atomics are used on floats.
- **Expert products:** one kernel launch computes the 8 chosen experts' gate, up and down products, reading the expert indices from the router's output buffer (§2).
- **Matrix-matrix products (prompt):** the same block format, tiled through threadgroup memory.
- **Attention:** decode attention and prompt attention for each of the two head shapes, with online softmax (the running maximum and sum, so scores are never stored whole) and a fixed reduction order.
- **Small operations:** RMSNorm, RoPE, GeGLU, residual adds, the router's top-8, the softcap. Fusing them into neighbouring kernels is a tuning step (§14, alpha.3), not a precondition.

1.0.0-alpha.1 uses straightforward kernels that are correct by the quality harness. Speed is tuned in alpha.3 against the measurement of §12.

## 6. Tokenizer and chat

- **Tokenizer:** the 0.x BPE with Gemma's pre-tokenizer components. It is judged against a tokenizer corpus from the oracle, as in 0.x (FR-13, FR-14). Streaming holds incomplete UTF-8 as before (FR-15).
- **Chat template:** Gemma 4's published template, implemented in Rust and judged character for character and token for token against the reference library's rendering (FR-33, S-11). The template is not interpreted from its Jinja source: the engine implements the one template it has, and the oracle's renderings catch any drift.
- **Thinking mode (FR-96):** off by default. When on, the template's thinking marker is placed in the system turn, as the model card says. While the model is thinking, its text is routed to the reasoning stream, and the reply starts at the template's end-of-thinking marker. Earlier turns' reasoning is kept or dropped exactly as the template does, and S-11 includes such conversations.
- **End of turn:** a reply stops at the end-of-turn token (ID 106 in the pinned tokenizer, read from the files, not hard-coded) or at the maximum new tokens (FR-34). The generation configuration's other stop tokens are honoured too, if it lists any.
- **Sampling defaults:** read from the pinned `generation_config.json` (FR-37).

## 7. Session, cache reuse and limits

- **Reuse (FR-93, FR-104):** the new turn's rendered prompt is tokenized. Its longest common prefix `p` with the session's cached tokens is found, and computation restarts at position `p`. The global layers keep positions below `p` as they are. The sliding layers need positions `p − 1024` to `p − 1`, which the ring holds whenever `L − p ≤ margin`, `L` being the cached length (§3.2). For a longer rollback, the engine recomputes from position 0: a sliding layer's recompute of a position needs the keys and values of the 1,023 positions before it in the layers below, which the ring has overwritten, so no shorter pass is exact (measured on a tiny model in 1.0.0-alpha.2: a largest logit error of 16 to 26 for every shorter stretch, and 0 for the pass from 0). A longer rollback is therefore a cold pass. The result equals a cold start up to arithmetic order, and S-22 judges that.
- **Context limits:** a turn's rendered length plus its maximum new tokens is checked before anything is computed (FR-18, FR-36). A rejected turn leaves the session and the generator as they were.
- **Idle unload (FR-98):** after the idle period, the server drops the mapping and the cache. The next request maps the file again and recomputes its prompt, and the load time is reported in its statistics.

## 8. Interfaces

### 8.1 Command line

`emberly-oxygen generate | chat | serve | download | bench`. The options of FR-19, FR-21, FR-23, FR-24, FR-30 and FR-38 carry over from 0.x by meaning. New options: `--preset <name>` and the preset's values (FR-95), `--context <n>` (FR-92), `--thinking` (FR-96), and `--config <path>` (C-1). They arrive with their milestones (§18): `--context` in M1, `--thinking` and `--config` in M2, `--preset` in M3. Replies go to standard output and everything else to standard error, with thinking text on standard error as well (FR-20, FR-96).

### 8.2 HTTP API (FR-103 to FR-105)

- Listens on `127.0.0.1` only, port 8484 by default (initial). There is no setting that binds another address (HC-5). Remote serving is out of scope (Requirements §2.3).
- `GET /v1/models` lists the one model. `POST /v1/chat/completions` takes `model`, `messages` (string content, or an array of text parts; image parts are rejected naming the part type, FR-90), `temperature`, `top_p`, `max_tokens` or `max_completion_tokens`, `seed` and `stream`. As extensions it takes `top_k`, `repetition_penalty` and `thinking` (a boolean, FR-96). Reasoning text is returned in `reasoning_content`, the field local OpenAI-compatible servers commonly use. Any other field present with a non-default value is rejected with a 400 error naming it.
- Streaming uses server-sent events with OpenAI's chunk shape, ends with `data: [DONE]`, and reports usage in the last chunk. FR-99's figures are included under an `x_oxygen` key when the server's statistics setting is on.
- Requests queue in arrival order (A-2). A request whose client disconnects, queued or running, is dropped at the next token boundary (FR-103).
- The server is a small synchronous HTTP server on its own thread, separate from the engine thread (§2). One request at a time needs no async runtime.

## 9. Governor: speed and comfort (FR-94 to FR-97)

- **Signals:** the thermal state from the operating system (`ProcessInfo.thermalState`: nominal, fair, serious, critical), and power from the meter (§10), sampled every 250 ms (initial).
- **The one control:** macOS gives a program no control of CPU or GPU frequency. The engine can lower its power only by doing less work per token (efficiency, the main lever) or by spacing steps apart: a delay between tokens, which lets the chip idle down between them. The governor sets that delay. With no limit binding, the delay is zero.
- **Thermal limit:** at or above the preset's thermal limit, the governor lengthens the delay step by step until the state falls below the limit, then shortens it again. Its steps and hysteresis are initial values, tuned with use.
- **Power limit:** when set, the governor adjusts the delay so that the power averaged over the last few seconds stays at or below the limit.
- **Speed cap:** when set, the governor adds the delay that keeps a reply's average at or below the cap.
- **Binding limit:** each reply's statistics name the limit that held the most delay, and the speed lost to it, estimated as the speed with no delay minus the speed achieved (FR-97, FR-99).
- **Presets** (FR-95). All values are initial, the owner tunes them with use, and power limits are set from measurement rather than guessed:

| Preset | Thermal limit (slows at) | Power limit | Speed cap |
| --- | --- | --- | --- |
| `balanced` (default, FR-94) | serious | none | none |
| `cool` | fair | half of `balanced`'s measured average power on the short chat | none |
| `battery` | fair | a third of `balanced`'s measured average power on the short chat | none |
| `max` | critical | none | none |

`balanced` slows at "serious", the operating system's own sign of heavy thermal pressure. That is the fastest pace the machine can sustain without the heavy pressure that FR-94 excludes.

## 10. Meter (FR-99)

- **Power and energy:** read from the system's energy counters through IOReport (the "Energy Model" channels for CPU, GPU and ANE, and DRAM where reported). That needs no administrator rights. "Package power" in the statistics is their sum over the generation's interval. IOReport is an undocumented system interface: it is permitted by HC-1 as system reporting, it is used only for measurement, and if it fails the engine reports power as unavailable and keeps generating. The benchmark harness cross-checks it against `powermetrics` (which needs administrator rights) once per release (§12).
- **Thermal state:** `ProcessInfo.thermalState`, at the start and end of each reply.
- **Memory:** the process's resident footprint and the size of the mapped weights and the allocated cache.
- **Accuracy:** the figures are the operating system's. The Requirements promise no better (FR-99), and the release note states the cross-check's agreement.

## 11. Reference oracle and quality harness (FR-101, FR-102, S-17 to S-22)

- **Same-weights reference:** the oracle dequantizes the pinned GGUF's Q4_0 tensors to 32-bit floats exactly (each weight `(q − 8) × scale` is exact in 32-bit) and runs the reference library's Gemma 4 text model in 32-bit on the CPU. The 32-bit weights would take about 100 GB, so the oracle runs **layer by layer**: it holds one layer's weights at a time, passes every prompt's hidden states through it, stores them, and moves on. It uses the library's own layer modules, so the reference is the library's definition of the model. Prompt attention is computed in query chunks to bound memory on the long prompt.
- **Unquantized reference:** the same procedure on the published unquantized weights of the original `gemma-4-26B-A4B-it` (owner, 2026-12-05; not the QAT checkpoint before rounding), read at their published precision and computed in 32-bit.
- **Running the references (owner, 2026-12-05):** never at full load. CPU only, a capped number of threads (several performance cores; 6 initial) at low priority, so the machine stays responsive. The run is split into resumable sessions, and each session starts only on the owner's explicit go, given after the owner has set up cooling. A session stops cleanly at a checkpoint when the thermal state reaches serious.
- **Stored outputs (FR-4):** token IDs, greedy continuations of 64 tokens, and full logits at every position of short prompts. For the long prompt, logits are kept at the last 256 positions and every 64th position before them, because 1 MB per position would make the long prompt alone tens of gigabytes. Intermediate layer outputs are kept for two short prompts (FR-6).
- **Measures:** S-17's top-1 share, largest and median logit error and per-position KL divergence. S-18's greedy agreement up to the first position where the reference's top two logits are closer than twice the measured largest logit error (initial). S-19's perplexity, top-1 share and KL against the unquantized reference. The task check of S-20: about 40 tasks with exact-match answers, scored against the known answers with no reference run (owner, 2026-12-07) (arithmetic, facts, Thai answered in Thai, and "what does this code print" instead of running code, so the harness needs no interpreter, FR-7).
- **Thresholds:** reported only until the owner sets them from the first measurement (Requirements §11).
- **Tiny models for the fast tier:** the oracle builds tiny Gemma-4-shaped models (a few layers of each kind, a few experts, a small vocabulary) with random weights, writes them as Q4_0 GGUF, and stores their 32-bit references. They exercise every code path in seconds.

## 12. Benchmark harness and baselines (FR-8 to FR-10, FR-100)

- **One client for every engine.** The harness drives engines through the OpenAI-compatible HTTP API: ours (`serve`), llama.cpp's `llama-server` on the same official GGUF, and `mlx_lm.server` on the closest MLX 4-bit conversion. The same request sequence then measures all three under the same conditions. In M1, before `serve` exists (M2), our engine is driven in-process through the library with the same messages, and time to first token is measured at the client for all three; the release note says so. Each engine's version, model file and settings are recorded (FR-9, FR-100).
- **Workloads:** a short chat (a few turns, 32 to 512 tokens of prompt per turn), a long-prompt turn near the default context, and a **sustained chat of 30 minutes** (initial) with fixed messages, which shows heat building up and throttling (FR-8, FR-94). The sustained chat runs **once, before 1.0.0**, for each engine, and not in the pre-releases (owner, 2026-12-05): it takes hours across three engines and loads the machine heavily. It stops early, recording why, if the thermal state reaches critical.
- **Measured:** time to first token, prompt and generation speed, package power and energy per generated token (above the idle power measured just before, and gross), thermal state over time, and peak memory. Each is run three times after a warm-up, and the median and spread are reported (S-7).
- **Conditions recorded:** machine, power source, battery level, starting thermal state, preset, build profile and commit (FR-9, S-7). Debug builds are refused (FR-10).
- **Cross-check:** once per release, a run is metered by `powermetrics` and by IOReport together, and their agreement is reported (§10).

## 13. Configuration (C-1)

The configuration file is TOML, by default at `~/.config/emberly-oxygen/config.toml`, and is overridden by command-line options. It holds the preset and its values, the context length, the idle unload period (default 15 minutes, initial; 0 disables), the server port, and the model directory (default `~/.cache/emberly-oxygen/models`). The settings in effect are logged at the run-summary level.

## 14. Error handling and logging

- Errors are typed (as in 0.x) and name the option, the value, the file or the field (FR-12, FR-30).
- A Metal command buffer that ends in error stops the generation with an error naming the step and the kernel. The session is left as before the turn (FR-36's manner).
- A memory budget or context check fails before allocation (FR-91, FR-92).
- Log events follow FR-22 and FR-23. Per-step events carry the governor's delay and the binding limit.

## 15. Dependencies

The engine's dependencies are general application crates and the system's own interfaces only (HC-1). The locked initial set:

| Crate | Use |
| --- | --- |
| `thiserror`, `serde`, `serde_json`, `memmap2`, `tracing` | kept from 0.x: errors, JSON, mapping, log events |
| `clap`, `tracing-subscriber` | kept from 0.x: command line, log output |
| `objc2`, `objc2-foundation`, `objc2-metal` | the Metal API and `ProcessInfo` (HC-1, A-1) |
| `objc2-core-foundation` | the dictionaries IOReport returns (§10) |
| `tiny_http` | the local HTTP server (FR-103) |
| `ureq`, `sha2` | the explicit download and its check (FR-106) |
| `toml` | the configuration file (C-1) |

IOReport is linked from the system library with this project's own declarations. Test-only additions are the oracle's fixtures and the baseline engines, which run outside the engine (HC-2). A new dependency enters by a version bump of this document, with its reason.

`unsafe` code, which 0.x avoided, is needed in 1.0 to call Metal and IOReport. It is confined to `gpu/`, `meter/` and the memory mapping, and every block states the invariant that makes it sound.

## 16. Build and release

- `cargo build --release` on Apple Silicon macOS. The minimum macOS version is the development machine's until a release tests an older one (A-1).
- Releases are `1.0.0-alpha.N` (Requirements §12), tagged on `develop` and merged into `main`. Each has an Implementation Plan pinning Requirements 1.0 and this document's version, and a release note.

## 17. Testing strategy

- **Fast tier, every phase gate (about 5 minutes):** unit tests, the tokenizer corpus, the chat template renderings (S-11), the tiny models against their references through every kernel (S-17's measures with tight bounds, S-6 run to run, S-22 reuse, S-8 logging, S-10 draws), the governor against a simulated meter, the API's request validation, and one short real-model smoke: one chat turn on the 26B with its greedy reply compared with the stored reference.
- **Slow tier, `#[ignore]`d:** the whole prompt set on the 26B against both references (S-17 to S-20), the task check, every preset (S-21) and multi-turn reuse on the real model (S-22). It runs once at each release's pre-release phase, and at a phase whose own exit check is a real-model gate.
- **Negative controls:** deliberate faults (a wrong RoPE base, a skipped expert, a cache position off by one, a rollback not done) that the fast tier must be seen to fail, as in 0.x.
- **Benchmarks** are not tests. They run at the release phase (§12).

## 18. Milestones

Each milestone is one pre-release. Each proves one thing and is expanded by its Implementation Plan.

- **M1 — `1.0.0-alpha.1`: it runs, correctly.** GGUF loading, the forward pass on Metal, the tokenizer and chat template (including the rendering of the thinking flag, judged under S-11; thinking behaviour is M2), greedy and sampled chat in the command line, the oracle's two references and the quality harness (S-17 to S-19 and S-11 reported), the meter and its statistics, the first baseline measurement of llama.cpp and MLX, and the removal of the 0.x model code. *Proves the engine computes Gemma 4 correctly on the GPU, and gives the first numbers against the bar.*
- **M2 — `1.0.0-alpha.2`: a usable product.** Cache reuse across turns, thinking mode, the HTTP API, idle behaviour and unloading, the download command, the configuration file, and the task check (S-20). *Proves the engine is usable every day, by a person and by other programs.*
- **M3 — `1.0.0-alpha.3`: fast and comfortable for one user.** Single-sequence kernel tuning (fused dequantizing products, the expert kernel, attention for both head shapes, fused small operations, a profile-led order of work), and the governor with its presets, measured against the baselines on the short workloads. *Proves the single-user lever (faster and lower energy per token than at M1, and where the engine stands against llama.cpp and MLX) and that the presets keep their limits.*
- **Before 1.0.0: the sustained check.** Not a milestone of its own, but a one-time measurement at the end (owner, 2026-12-05): the sustained chat for all three engines (§12), and the target machine's measurements if one is available. Its findings may tune the presets. 1.0.0 is released when the owner's bar against the baselines (Requirements §15) is met.

## 19. Open Items

- **The exact tensor types in the pinned GGUF (§3.1).** Resolver: the alpha.1 plan, when the revision is pinned.
- **Whether IOReport gives package power on the development and target machines without administrator rights (§10).** The fallback is `powermetrics` in the benchmark harness only, with power marked unavailable in live statistics. Resolver: alpha.1's first phase.
- **Whether the reference library's Gemma 4 layers can be run layer by layer in 32-bit as §11 describes, and how long the references take.** Resolver: alpha.1's oracle phase.
- **The preset values and the governor's steps (§9).** Resolver: the owner, with use and the sustained check before 1.0.0 (Requirements §15).
- **Storing one global-layer vector instead of K and V (§3.2).** Resolver: measured in alpha.3 if memory or bandwidth calls for it.
- **The default port 8484 and the idle unload period of 15 minutes (§8.2, §13).** Initial values. Resolver: tune with use.

## 20. Feedback to the Requirements

- **FR-99 "package power"** is defined here as the sum of the CPU, GPU, ANE and (where reported) DRAM energy counters (§10). It refines FR-99, which did not say which parts of the chip count.
- **FR-102's code tasks** are checked by "what does this code print" rather than by running the program, so that the harness needs no interpreter (FR-7). FR-102's examples are illustrations, so this is a choice among them, not a change.
- **FR-103's extensions:** `top_k`, `repetition_penalty` and `thinking` in the request, and `reasoning_content` in the response, are named here (§8.2). This refines FR-103's "exact subset".
