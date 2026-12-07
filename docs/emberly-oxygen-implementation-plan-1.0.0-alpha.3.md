# Emberly Oxygen — Implementation Plan for Release 1.0.0-alpha.3

Dec 7, 2026 · @Wattanit

**Target release:** 1.0.0-alpha.3 (milestone M3, "fast and comfortable for one user")\
**Status:** draft (awaiting the owner's answers to §7)\
**Owner:** Wattanit\
**Built against:** Emberly Oxygen — Requirements 1.0 (upstream; the alpha.1 marks are in §11) and Emberly Oxygen — Technical Specification 1.0 (upstream), both as of `develop` at `7dfd476`, tagged `v1.0.0-alpha.2`.

This is a living working document, not part of the SFD suite: it has no document version and is edited in place as work proceeds, while its Status says whether the owner has approved it. It expands the Specification's milestone M3 (§18) into 7 phases with ordered tasks and exit checks, and takes in the work alpha.2 left (the task check, Phase 18; the full benchmark; the reuse finding). It owns sequencing and task breakdown only; WHAT stays in the Requirements and HOW in the Specification, and every task cites the IDs it satisfies. The alpha.2 plan holds the history this one builds on.

Phases continue the numbering: 20 to 25 are new and 18 (the task check) is the alpha.2 phase moved here, so every phase number, commit subject (`[phase-N]`) and to-do file (`docs/todo/phase-N-*.md`) stays unique. Effort is in **agent-hours**: focused work by the development agent with the tests running, not counting unattended runs (§4) or waiting for the owner. They are estimates made before any work, with wide error bars; the speed phases are the least certain.

**What this release is.** One idea: the same engine, much faster and kinder to the machine. The profile says where a token's time goes; the decode and prompt kernels are tuned lever by lever against it; a turn reuses its whole history; a governor with presets keeps the limits the user chose and says what they cost; the task check gets its first measurement; and the three engines are measured once, at the end, against the alpha.1 figures.

**What the release does not do.** The sustained 30-minute chat (once, before 1.0.0), new reference runs, speculative decoding, other models, image input, tool calling, authentication or remote serving, and automatic preset switching by power source.

## 1. Working rules

- **The alpha.1 and alpha.2 rules stand:** tests before code and seen to fail; one phase, one commit, `[phase-N]` subject with a body paragraph and no attribution line; Gemma-specific code only in `model/`, `chat/`, `kv/` and the kernels; `unsafe` only in `gpu/`, `meter/` and the memory mapping; no dependency beyond Specification §15 (no `cargo fmt` over the tree); every test names the item it verifies; throwaway scripts stay out of the repository; the main checkout is not touched; nothing is pushed, merged or tagged without the owner's order at that moment; no `sudo` (a script for the owner is written if one is needed).
- **The check rule (owner, 2026-12-07).** A phase gate is the **fast tier** only (`scripts/fast-tier.sh`, about 4 minutes). **One quality run per release**, against the stored references (Phase 25), and **no new reference run**. **The full benchmark runs once, at the end** (task 25.4). A lever's before and after in phases 20 to 22 is a short profile in-process (seconds to minutes) written to §5; it is a development measurement, appends nothing to `results/` and is not the benchmark.
- **A guard in the fast tier (task 20.4).** Kernel work changes numerics, and the one quality run comes at the end. So the fast tier gains a real-model check of a few seconds: the two shortest prompts' logits against the stored same-weights reference within the alpha.1 marks, and 32 greedy tokens against the stored continuation. It uses stored references only. It is a plan choice, listed in §6 for the owner to veto.
- **The marks stay.** Quality is judged by the alpha.1 marks (Requirements §11) and S-21, S-22. The plan reports measures and never weakens a test to pass. A lever that reaches its target only by moving a mark is reverted.
- **Each lever alone.** In phases 21 and 22 each lever is measured before the next starts and kept only if it reaches its stated target; a lever that does not pay is reverted and its figures stay in §5.
- **The model, fixtures and stored references stay on disk.** The worktree's `models/` is a symlink to `/Users/wattanit/emberly-oxygen-wt-alpha1/models` (git-ignored, not copied).
- **Work happens on `release/1.0.0-alpha.3`,** cut from `develop` at `7dfd476`, in the worktree `/Users/wattanit/emberly-oxygen-wt-alpha3`.

## 2. Phases

| Phase | Name | Effort (agent-hours) | Slow or real-model runs |
| --- | --- | --- | --- |
| 20 | [Profile, the 15.5 against 28 tokens/s question, and a kernel guard](todo/phase-20-profile-and-baseline.md) | 4 to 6 | a profile on the real model (minutes); three 400-token runs (about 30 s each) |
| 21 | [Decode speed: the kernels for one token](todo/phase-21-decode-speed.md) | 14 to 22 | the profile after each lever (seconds to minutes); no recorded benchmark |
| 22 | [Prompt-pass speed: many tokens at once](todo/phase-22-prompt-pass-speed.md) | 12 to 18 | the profile on 512- and 2,000-token prompts (minutes) |
| 23 | [Reuse the whole history: a batch prefill after each turn](todo/phase-23-reuse-whole-history.md) | 5 to 8 | the fast tier's smoke; S-22 on the real model is Phase 25's |
| 18 | [The task check (S-20): method 1a, moved from alpha.2](todo/phase-18-task-check.md) | 5 to 8 | the real-model run (a few minutes) is Phase 25's |
| 24 | [The governor and the presets](todo/phase-24-governor-and-presets.md) | 10 to 15 | three 30-second metered runs to set the preset values (no benchmark row) |
| 25 | [Pre-release run, the one full benchmark, and release](todo/phase-25-pre-release-benchmark-and-release.md) | 6 to 9, plus 3 to 4 hours unattended | quality run (about 40 minutes, less if the 32k prompt is now fast); S-6, FR-28, S-22, S-21, S-20 (about 15 minutes); the benchmark (1 to 2 hours); all detached with the thermal watcher |

Effort in all: about **56 to 86 agent-hours** plus about 3 to 4 hours unattended (Phase 25). Phases 21 and 22 are the largest and the least certain: they depend on what the profile of Phase 20 shows.

### Phase 20 — Profile, the 15.5 against 28 tokens/s question, and a kernel guard (M3)

**Proves:** Where one token's time goes is known per kernel, as bytes read and bandwidth reached, the gap between 15.5 and 28 tokens/s is explained, and every kernel change after this is checked on real weights inside the fast tier. **Satisfies:** FR-99, FR-8 (in part), S-6, S-8, S-17, Spec §5.1, §10, §14, §19. **Out of scope:** any kernel change; any benchmark row in `results/`; sudo.

| # | Task | Cites |
| --- | --- | --- |
| 20.1 | Tests first: a profile mode in `gpu/` that commits one command buffer per dispatch and reads the GPU start and end times, so time is summed per kernel name. On the tiny model: the dispatch count per name equals layers times the per-layer count, and the logits of a profiled step are bit-identical to an unprofiled step (profiling changes timing only). Seen to fail first. | S-6, S-8, FR-99 |
| 20.2 | `emberly-oxygen profile` (a development command; it appends nothing to `results/`): on the real model, a prompt of 32 and one of 512 tokens, then 64 decode steps at about position 32, 512 and 4,096. Per kernel name: calls, ms per token, bytes read (computed from the tensor types and shapes), bandwidth reached, and its share of the bandwidth a plain copy kernel reaches on this machine (the measured ceiling). Also per token: the CPU time to encode, the wall time not covered by GPU work, and the bytes of the logits read back. A few minutes. | Spec §5.1, §14 |
| 20.3 | Explain 15.5 against 28 tokens/s. The same 400-token greedy generation run (a) by `generate --stats`, (b) through the `power-check` path without `powermetrics`, (c) with the meter's sampling changed (off, 250 ms), recording thermal state, power source, context and the speed per 50 tokens, so a slowdown that grows with position (attention), one that grows with time (heat) and a constant one (a path difference, sampling cost) can be told apart. No sudo: the owner's earlier run is the only one that had `powermetrics` running. The cause, or the factors ruled out, goes to §5 and the release note. | FR-99, Spec §10 |
| 20.4 | The kernel guard (fast tier, seconds): on the real model, the logits of the two shortest prompts (`english-short`, `thai-short`) against the stored same-weights reference, within the alpha.1 marks, and 32 greedy tokens equal to the stored continuation. It uses the stored references only: no reference run and no quality run. It is what lets phases 21 and 22 change numerics one lever at a time and find a regression at once, not at Phase 25. | S-17, S-18, Spec §17 |
| 20.5 | Write the profile in §5: the time per token by kernel at each position, the ranked levers with a target each (replacing the initial table of §5), and the order of phases 21 and 22 if the profile says otherwise. Gate: fast tier. | Spec §14 |

**Exit check:** The profile and the 15.5 against 28 explanation are in §5; the kernel guard passes in the fast tier and fails on a deliberately wrong kernel; the fast tier passes.

### Phase 21 — Decode speed: the kernels for one token (M3)

**Proves:** Generation is faster at the same tokens: each lever lands alone, measured by the profile, kept only if it reaches its target, and checked by the kernel guard. **Satisfies:** FR-8 (the engine's speed side), FR-94, S-6, S-17, Spec §5.1, §14. **Out of scope:** prompt-pass kernels (Phase 22), the governor (Phase 24), speculation, any change to the weights as published (FR-11).

| # | Task | Cites |
| --- | --- | --- |
| 21.1 | Tests first: for every kernel that changes, a test on random data at the real model's dimensions against the current kernel kept in the test as a scalar reference: within a stated tolerance, bit-identical from run to run (S-6, no float atomics), and for attention both head shapes (256 with 8 KV heads and 512 with 2) at positions before, at and after the ring's wrap. Seen to fail against a deliberately wrong kernel. | S-6, S-17, Spec §17 |
| 21.2 | Q4_0 matrix-vector product (the dense layers): wide aligned loads of the 18-byte blocks, more rows or more bytes in flight per SIMD group, the activation vector kept in registers or threadgroup memory, a fixed reduction order. Target: at least 70% of the measured copy bandwidth on the dense layers. | Spec §5.1 |
| 21.3 | Q6_K output projection (tied table, 262,144 rows, about 0.6 GB read per token, the largest single read): the same treatment. Target: at least 70% of the measured bandwidth. The logits stay whole and in 32-bit (S-17 needs them); only how they are computed and read back changes. | Spec §5.1, FR-8 |
| 21.4 | Expert kernels (gate and up, then down, for the 8 chosen experts; one launch each): more threads per expert, the router's indices read once, GeGLU fused into the down product's input. Target: at least 60% of the measured bandwidth. | Spec §5.1, §14 |
| 21.5 | Decode attention, both shapes: split the positions across SIMD groups with online-softmax partials merged in a fixed order, so long context does not collapse the speed (the alpha.1 dry run went from 24 to 8 tokens/s between 32 and 512 prompt tokens). Target: speed at 4,096 positions within 20% of the speed at 32. | Spec §5.1, §14 |
| 21.6 | Fuse the small operations (RMSNorm with RoPE, the residual add with the next RMSNorm, the softcap with the readback), so a token has far fewer dispatches. Target: below 300 dispatches per token (the count is in the profile). Only if 20.2 shows the dispatch gaps matter. | Spec §14 |
| 21.7 | Per-token overhead, only what 20.2 shows: the command-buffer commit and wait gap, the CPU encoding (encode once and patch the token and position, if encoding is over 1 ms), the 1 MB readback. Skipped with its figure in §5 if the profile shows less than 1 ms. | Spec §14 |
| 21.8 | After each lever: the profile, the kernel guard and the fast tier; record the lever's before and after in §5, including a lever that did not pay (it is reverted). The levers are separate tasks inside the one phase commit, each measured before the next starts. Gate: fast tier. | Spec §17 |

**Exit check:** Decode reaches at least 60 tokens/s on a short chat and holds within 20% of that at 4,096 positions (the aim is 100); each lever has its figures in §5; the kernel guard and the fast tier pass.

### Phase 22 — Prompt-pass speed: many tokens at once (M3)

**Proves:** A prompt is read several times faster: each expert's weights are read once per chunk, not once per token, and attention over a prompt is tiled. **Satisfies:** FR-8 (time to first token), FR-93 (a cold turn is cheaper), S-6, S-17, Spec §5.1, §14. **Out of scope:** decode kernels (Phase 21), any change to the chunk rule (a chunk is at most the ring margin plus one position, alpha.2).

| # | Task | Cites |
| --- | --- | --- |
| 22.1 | Tests first: a prompt chunk through the new kernels equals the same tokens fed one by one through the decode path, within the alpha.1 marks on the tiny models and with the kernel guard on the real model; bit-identical from run to run; chunk edges, the ring's wrap and a chunk of one token covered. Seen to fail against a wrong kernel. | S-6, S-17, Spec §17 |
| 22.2 | Expert products by expert: for a chunk, list the (token, slot) pairs, group them by expert, and run a tiled matrix-matrix product per expert over its tokens, so each of the 128 experts is read once per chunk (a chunk of 512 tokens sends about 32 tokens to each expert). The weighted sum is done in a fixed order. Target: the largest share of the prompt speed gain; at least 500 tokens/s at a 512-token prompt (alpha.1: about 70). | Spec §5.1, §14 |
| 22.3 | Dense matrix-matrix products (Q4_0, tiled through threadgroup memory; Metal's `simdgroup_matrix` is allowed, being the language and not a library), and the output projection computed for the last position only unless every position's logits are asked for. | Spec §5.1 |
| 22.4 | Prompt attention, both shapes: tiled with online softmax, a sliding layer reading only its window, a global layer reading from the start. Target: the speed at a 4,096-token prompt at least 70% of the speed at 512 (the quadratic cost is controlled). | Spec §5.1, §14 |
| 22.5 | Tune the chunk size within the ring margin (at most 1,025), then write the prompt speed at 32, 128, 512, 2,000 and 4,096 tokens, and the estimated time of the 32k prompt, in §5. Gate: fast tier. | Spec §14 |

**Exit check:** A 512-token prompt runs at 500 tokens/s or more (the aim is 1,000); the kernel guard and the fast tier pass; the speeds are in §5.

### Phase 23 — Reuse the whole history: a batch prefill after each turn (M3)

**Proves:** A turn reuses everything before the new user message, not only what came before the last reply, and the work is done while the user reads and types. **Satisfies:** FR-93, FR-104, FR-98, FR-35, S-22, Spec §7. **Out of scope:** a second cache for the server; reuse beyond the ring margin (a reply longer than the margin is not pre-rendered and costs what it costs today).

| # | Task | Cites |
| --- | --- | --- |
| 23.1 | Tests first, on the tiny models: after a turn, with the batch prefill done, the next turn's reused tokens equal the whole previous history and it computes only the new message; its tokens equal the same turn from an empty cache, greedily and for the same seed (S-22), for a plain turn, a thinking turn whose reasoning the template drops, and a Thai turn; a request that arrives during the prefill cancels it and finds the cache consistent; a reply longer than the margin skips it; a failed or cancelled turn leaves nothing half-described. Seen to fail against the alpha.2 engine. | FR-93, S-22 |
| 23.2 | The engine: when a reply ends and it fits the rewind rule, rewind to the end of the prompt and batch-prefill the reply as the next prompt will render it (the text re-tokenized, without the empty thought channel, and the end-of-turn the template adds). The work runs on the engine's thread, cancels at once when a request arrives, and is bounded (one prefill of the reply's length, then the engine is idle, FR-98). A setting turns it off (default on). | FR-93, FR-98, Spec §7 |
| 23.3 | Statistics: tokens reused and computed per turn as now, and the milliseconds the engine spent on the prefill outside any request, so the saving is visible and not claimed as speed. `chat` and `serve` both gain it with no change of interface. | FR-99 |
| 23.4 | In the fast tier's smoke on the real model, a three-turn chat reuses the whole history from turn 2 and its greedy tokens equal the cold ones. Gate: fast tier. | S-22 |

**Exit check:** The next turn computes only the new message on the tiny models and in the smoke; S-22 holds on the tiny models for all three kinds of turn; the fast tier passes.

### Phase 18 — The task check (S-20): method 1a, moved from alpha.2 (M3)

**Proves:** A fixed set of about 40 chat tasks with known answers is run by the engine, scored and reported, and the owner has a measurement to set S-20's threshold from. **Satisfies:** FR-102, S-20, FR-7, FR-3, Spec §11. **Out of scope:** a reference run (owner, 1a, 2026-12-07: scored against known answers), the S-21 sweep over presets (Phase 24 and 25).

| # | Task | Cites |
| --- | --- | --- |
| 18.1 | Author the task set (`oracle/tasks.json`, about 40 tasks, fixed once): arithmetic, facts with one short answer, a Thai question answered in Thai, "what does this code print", a format instruction, a short list. Each task has the messages, an exact-match rule (a normalised string or a set of accepted strings) and at most 48 new tokens. A fast test checks the file is well formed, that every task has an answer, and that the matcher accepts and rejects what it should. | FR-102, FR-7, FR-3 |
| 18.2 | `emberly-oxygen quality --tasks FILE`: every task on the engine with the chat template and greedy decoding, thinking off; report per task and per kind what was answered and whether it matched, the share correct, and the tasks cut at the token limit. No threshold until the owner sets one. Tests on the tiny model with scripted answers. | S-20, FR-102 |
| 18.3 | The quality harness's scorecard text "not run in alpha.1" is hard-coded; make it say "not run in this release" (and name the release from the version), with a test. A small fix carried from alpha.2. | S-17 to S-19 (reporting) |
| 18.4 | The real run is part of Phase 25 (tasks 25.3). The share and each failed task go to §5 with a proposed threshold by the 0.x rule (about twice the worst measured value) for the owner. Gate: fast tier. | S-20 |

**Exit check:** The task file, matcher and scorecard tests pass; the harness reports the task check on the tiny model; the fast tier passes. The real-model run is Phase 25's.

### Phase 24 — The governor and the presets (M3)

**Proves:** The engine keeps a thermal limit, a power limit or a speed cap the user chose, says which one held and what it cost, and never changes a token (S-21). **Satisfies:** FR-94, FR-95, FR-97, FR-99, FR-105, FR-38, HC-6, S-21, C-1, Spec §9, §10, §13. **Out of scope:** automatic switching by power source (Requirements §2.2), the sustained check (before 1.0.0).

| # | Task | Cites |
| --- | --- | --- |
| 24.1 | Tests first: the governor as a pure state machine with a fake clock, thermal state and power readings: no delay with no limit; the delay lengthens step by step at or above the thermal limit and shortens with hysteresis below it; the power averaged over the last few seconds is held at or below the limit; a speed cap adds the delay that keeps a reply's average at or below it; the binding limit is the one that held the most delay, and the speed lost is the speed with no delay minus the speed achieved. | FR-94, FR-95, FR-97, Spec §9 |
| 24.2 | `governor/` in the library: sampled every 250 ms from the thermal state and the meter; the one control is a delay between tokens, taken as a timed wait (nothing spins and nothing polls, FR-98). With no limit binding the cost is zero. | Spec §9, FR-98 |
| 24.3 | The presets `balanced` (default), `cool`, `battery`, `max` of Spec §9; `--preset NAME` and the values `--thermal-limit`, `--power-limit`, `--speed-cap` in `generate`, `chat` and `serve`; the same keys in the configuration file (command line over file over defaults, logged with their source); an unknown preset is an error that lists the names; a request to the server cannot change them (FR-105). | FR-95, FR-105, FR-38, C-1, Spec §13 |
| 24.4 | Statistics: the preset, the binding limit and the speed it cost, in `--stats` and in `x_oxygen`. | FR-97, FR-99 |
| 24.5 | Set the values from measurement, after phases 21 and 22: `balanced`'s average package power on a short chat, three runs of about 30 seconds, then `cool` at half and `battery` at a third (Spec §9), in the meter's own units (its package figure ran 1.3 times `powermetrics`' CPU, GPU and ANE sum in alpha.1; the limits are about the meter's figure, so the ratio does not matter, and §5 says so). Written to §5 as a proposal for the owner to tune. | Spec §9, §19 |
| 24.6 | S-21 on the tiny model: every preset, and the ends of each setting's range, give the greedy tokens of `balanced` exactly (a preset that changes only timing changes no token); a speed cap binds and is honoured to a stated tolerance; the stats name it. The real-model check is Phase 25's. Gate: fast tier. | S-21, HC-6 |

**Exit check:** The governor tests pass; every preset gives `balanced`'s tokens on the tiny model; a cap binds and is reported; the values are proposed in §5; the fast tier passes.

### Phase 25 — Pre-release run, the one full benchmark, and release (M3)

**Proves:** alpha.3 passes the alpha.1 marks again with the faster kernels, reuse covers the whole history, every preset gives the same tokens, the task check has its first measurement, and the three engines are measured once, against alpha.1's figures. **Satisfies:** S-17 to S-22, S-11, S-6, FR-28, FR-8, FR-9, FR-10, FR-100, S-7, HC-4, Req §11, §12, Spec §12, §17. **Out of scope:** the sustained 30-minute chat (before 1.0.0), new reference runs, S-6 on the 32k prompt unless cheap.

| # | Task | Cites |
| --- | --- | --- |
| 25.1 | Fast tier on the final tree; a clean `git status`; the code frozen at one commit for the benchmark. | Spec §17 |
| 25.2 | One quality run against the stored references (`scripts/quality.sh real`, `--marks alpha1`), once, detached with the thermal watcher, and S-6 and FR-28 on the short prompts. A failure is investigated with the divergence report (FR-6); no mark is weakened and no rule is added. This is the check the new kernels have not had except through the kernel guard; if a figure moved, the kernel guard's history in §5 says where to look. | S-17 to S-19, S-11, S-6, FR-28, HC-4 |
| 25.3 | On the real model: S-22 (the alpha.2 `reuse_real` test, now reusing the whole history), S-21 (every preset gives `balanced`'s tokens on five prompts), and the task check (Phase 18). Shares and failures to §5. | S-22, S-21, S-20 |
| 25.4 | The one full benchmark, once, from a clean committed tree at the frozen commit: our engine through `serve` and the baselines through their servers, so one client measures all three (Spec §12; the in-process driver of alpha.1 goes); `llama-server` on the same GGUF and `mlx_lm.server` on the closest conversion; the short chat and the long-prompt turn; one warm-up and three runs each, the median and spread (S-7); cool-down between engines; the thermal watcher; power source and starting state recorded. The rows are appended once, after the checks of the benchmark-runs skill (no disturbed row; a disturbed run is repeated whole). Time to first token, prompt and generation speed, package power, energy per token, thermal state, peak memory. The result is stated against llama.cpp and MLX in the same units as alpha.1's quick figures. | FR-8, FR-9, FR-10, FR-100, S-7 |
| 25.5 | Release note `docs/releases/1.0.0-alpha.3.md`, README, version 1.0.0-alpha.3: what changed, what was measured and against what, what was learned (the 15.5 against 28 answer, the profile, each lever's result), and plainly what is not shown (no sustained chat; the presets' values are initial). | Req §12 |
| 25.6 | Settle the SFD: list the §6 rows for the owner's bump (Spec §7 long rollback is a pass from 0; S-21 and S-20 wording; the others of §6), check the pins (`scripts/verify-pin.sh`). Owner's review, then stop and ask before merging or tagging `v1.0.0-alpha.3`. | SFD, Spec §16, §19 |

**Exit check:** The marks pass; S-22, S-21 and the task check have results; the benchmark rows are in `results/benchmarks.jsonl` from a clean tree; the note and README exist; the owner has reviewed.

## 3. Order and dependencies

```mermaid
flowchart LR
  P20[20 Profile + guard] --> P21[21 Decode kernels]
  P20 --> P22[22 Prompt kernels]
  P22 --> P23[23 Reuse whole history]
  P21 --> P24[24 Governor + presets]
  P22 --> P24
  P18[18 Task check] --> P25[25 Pre-release + benchmark + release]
  P23 --> P25
  P24 --> P25
```

The order is 20, 21, 22, 23, 18, 24, 25. Phase 20 comes first: it decides the order and targets of 21 and 22 and installs the guard that makes them safe. Phase 23 waits for 22 because a batch prefill of every reply is only cheap once the prompt pass is fast. Phase 18 touches no kernel and is placed late on purpose: it is the first thing to leave if time is short (§7). Phase 24 follows the kernels because the presets' power values are measured on the final kernels.

## 4. Slow runs and their time

Every figure is an **estimate**, except where marked as measured.

| Run | When | Estimate | Basis |
| --- | --- | --- | --- |
| The fast tier (every gate) | each phase | 4 to 5 minutes | measured in alpha.2: 262 s, 432 Rust and 67 Python tests; the kernel guard adds seconds |
| The profile on the real model | phases 20 to 22, after each lever | 1 to 5 minutes | a few hundred decode steps and two prompts |
| The 15.5 against 28 tokens/s runs (three 400-token generations) | Phase 20 | about 2 minutes | alpha.1 power runs: 26 to 27 s each |
| Quality run against the stored references (S-17 to S-19, S-11, marks) | Phase 25, once | about 40 minutes, less if the 32k prompt is now fast | measured in alpha.2: 2,426 s, most of it the 32k prompt |
| S-6 and FR-28 (short prompts) | Phase 25, once | about 5 minutes | measured in alpha.2: 268 s and 15 s |
| S-22, S-21, task check on the real model | Phase 25, once | about 15 minutes | S-22 took 82 s in alpha.2; 5 prompts times 4 presets; about 40 tasks of up to 48 tokens |
| Benchmark, three engines | Phase 25, once | 1 to 2 hours | alpha.1 estimate: short chat and one long-prompt turn, warm-up and three runs each, cool-down between engines |
| Three 30-second metered runs for the preset values | Phase 24 | about 3 minutes | |

About 3 to 4 hours of unattended runs in all, all in Phase 25, each detached with the thermal watcher and stopped if the thermal state reaches serious.

## 5. Status and findings

Filled in as the phases land. Machine: Apple M4 Max, 128 GB, release builds. What is known at drafting (from alpha.1 and alpha.2, not re-measured):

- **The speed gap.** About 28 tokens/s generation on a 25-token chat prompt (context 512, through the binary); 24, 16 and 8 tokens/s at 32, 128 and 512 prompt tokens, with first token after 0.7, 1.8 and 7.4 s, which is about 46, 71 and 69 prompt tokens/s (alpha.1 Phase 12 dry run, in-process). llama.cpp about 117 tokens/s and 8,000 prompt tokens in 7.2 s (about 1,100 tokens/s); MLX about 95 (same dry run; the MLX model is a community conversion, not our GGUF).
- **Two things the figures already say.** (1) Generation falls from 24 to 8 tokens/s as the prompt grows from 32 to 512 tokens, so something grows with position much faster than it should: the decode attention is the first suspect. (2) The prompt pass is as slow per token as decode is, about 70 tokens/s: the expert products are probably run per token (each of the 8 experts a token picks is read again for every token), where a prompt should group tokens by expert.
- **How the engine works today.** One command buffer per token and one serial encoder; about 20 dispatch sites per layer and 30 layers; the output projection reads a 605,552,640-byte Q6_K table (alpha.1 §5, Phase 2) every token; 262,144 32-bit logits (1 MB) are read back each step. The pinned file is 13.77 GB of Q4_0 in all, but a token reads only the dense layers and 8 of 128 experts, which is of the order of 2 GB per token (an estimate; task 20.2 computes it). At 28 tokens/s that is of the order of 60 GB/s, well under what an M4 Max can read (the spec figure is 410 or 546 GB/s depending on the GPU configuration, unverified here; task 20.2 measures a copy kernel). So the kernels are far from the machine's limit, and this is the room.
- **The 15.5 against 28 tokens/s (alpha.1 power runs).** Unexplained. Candidates, each tested by task 20.3: (a) the longer generation (400 tokens) pays for attention growing with position; (b) heat; (c) the `power-check` path differs from `generate` (the meter sampling, the context allocated, the logits read back); (d) `powermetrics` running beside the engine takes CPU or memory bandwidth. The owner's run is the only one with `powermetrics`; no new `sudo` run is planned.
- **Initial levers, in the order of the expected gain (to be replaced by task 20.5; the targets are goals, not predictions).**

| Lever | Why | Target |
| --- | --- | --- |
| Expert products grouped by expert in the prompt pass (22.2) | each expert read once per chunk, not per token | prompt at least 500 tokens/s at 512 tokens (alpha.1: about 70) |
| Decode attention split across positions (21.5) | speed falls 24 to 8 tokens/s from 32 to 512 tokens | speed at 4,096 positions within 20% of that at 32 |
| Q4_0 matrix-vector bandwidth (21.2) | likely a large share of a token's time at a small share of the bandwidth | at least 70% of the measured copy bandwidth |
| Q6_K output projection (21.3) | the largest single read of a token | at least 70% of the measured bandwidth |
| Expert kernels for decode (21.4) | 8 experts per layer, 30 layers | at least 60% of the measured bandwidth |
| Fused small operations (21.6) | many short dispatches per token | below 300 dispatches per token |
| Per-token overhead (21.7) | commit and wait, encoding, readback | only if the profile shows 1 ms or more |
| Prompt attention tiled (22.4) | the quadratic cost | 4,096-token prompt at least 70% of the speed at 512 |

  Alpha.3's speed goal: decode at least 60 tokens/s (the aim is 100, near llama.cpp) and a 512-token prompt at 500 tokens/s or more (the aim is 1,000). The bar against the baselines is the owner's (Requirements §15); §7 asks for it.

## 6. Upstream feedback

Recorded for the upstream owner, who absorbs it at the next bump. The alpha.1 and alpha.2 plans' §6 rows stand until absorbed; the alpha.2 rows still to absorb are: Spec §7's long rollback (**a pass from position 0 is the only exact way; "recompute the last 1,024 positions" gave a largest logit error of 16 to 26**), FR-92's default context, `x_oxygen` and unknown keys in §13, S-22's bound (the owner's choice: S-17's marks), `download`'s pin, §8.2's gaps, and §15 dropping `tiny_http`. Rows found in drafting this release:

| Found in | Finding | Proposed wording |
| --- | --- | --- |
| Drafting (S-20, FR-102) | S-20 compares the engine with the reference library on the same task set, which needs a reference run. The owner chose method 1a (scored against known answers, no reference run). | S-20: "on the task check the engine answers correctly at least a stated share of the tasks (the owner sets it from the first measurement, by the 0.x rule); a failure is investigated per task". FR-102 drops "and by the reference library". |
| Drafting (S-21, HC-6) | S-21 asks S-17, S-18 and S-20 to pass under every preset. A preset that changes only timing changes no token (S-6), so equal tokens to `balanced` is a sufficient and cheap check; a quality run per preset (about 40 minutes each) would add nothing. | S-21: a preset that changes only timing must give `balanced`'s tokens exactly, and that suffices for it; the full harness runs for `balanced` and for any preset that changes computation. |
| Drafting (Spec §9) | The `cool` and `battery` power limits are "half" and "a third" of `balanced`'s measured power, but the figure changes with the kernels, so it can only be measured after the speed work; and the meter's package figure is not `powermetrics`' (alpha.1 ran 1.3 times higher). | §9 says the limits are in the meter's own units and are measured on the release's final kernels. |
| Drafting (Spec §10, FR-99) | The package figure counts DRAM where IOReport reports it, which `powermetrics`' CPU, GPU and ANE sum does not; a DRAM share of 2 to 3 W would explain the 1.3 ratio. Unconfirmed. | FR-99 can say "package power as the meter counts it (CPU, GPU, ANE and DRAM)"; the optional check of Phase 25 would confirm. |
| Drafting (Spec §12) | §12 drives every engine through the HTTP API; alpha.1's harness drove ours in-process because `serve` did not exist. It does now. | Task 25.4 moves the harness to `serve`; §12 stands. The alpha.1 figures are in-process and are labelled so. |
| Drafting (Spec §7) | A turn's reuse stops at the last reply because the template drops the empty thought channel (and earlier reasoning): the cache holds tokens the next prompt does not render. | §7 says a finished reply may be re-rendered into the cache (batch prefill) after the turn, so reuse covers the whole history (Phase 23). |
| Drafting (quality harness) | The scorecard's "not run in alpha.1" is hard-coded. | Fixed in task 18.3. |
| Drafting (MLX baseline) | The MLX baseline is a community 4-bit conversion, not Google's QAT weights (alpha.1; the owner has not confirmed it). | §7, decision 3. |

## 7. Open Questions

At most three, each with options and the recommendation. Everything else is decided in the plan as stated.

**1. The speed bar for alpha.3 (resolver: owner).**
- (a) **Recommended:** the plan's goal: decode at least 60 tokens/s and a 512-token prompt at 500 tokens/s or more, with 100 and 1,000 as the aim; phases 21 and 22 stop at the goal or when a lever stops paying, whichever comes first, and §5 says where the engine stands.
- (b) Match llama.cpp (about 117 tokens/s, about 1,100 prompt tokens/s) before the release: probably 30 to 40 more hours and open-ended, since the last factor needs the fastest kernels.
- (c) No number: tune for a fixed number of hours (say 30) and report. Cheapest to plan, hardest to judge.

**2. The scope of the release if it must be shorter (resolver: owner).** What is cut, first to last, is in the plan; the question is whether to cut now.
- (a) **Recommended:** keep all seven phases and cut only if a phase overruns; the order of cuts is: the optional checks, then Phase 18 (the task check moves to before 1.0.0, saving 5 to 8 hours), then the governor's power limit and speed cap with the `cool` and `battery` presets (keep the thermal limit and `balanced` and `max`, saving 3 to 5 hours), then Phase 23.
- (b) Cut Phase 18 now: the task check is not needed to measure speed, but S-20 is needed before 1.0.0, so it is only moved.
- (c) Speed only: phases 20 to 22 and 25 (about 35 to 55 hours); presets and the task check before 1.0.0.

**3. The MLX baseline (resolver: owner).** The benchmark compares with MLX on a community 4-bit conversion that may not hold the same weights as Google's QAT release.
- (a) **Recommended:** keep the community conversion and label it in the release note (an MLX figure on other weights says what MLX gives a user, not a like-for-like quality).
- (b) Convert the pinned unquantized model with MLX's own tool (about an hour of work plus the unquantized model's disk space, not measured here; still not the same 4-bit weights as the QAT file).
- (c) Drop MLX and compare with llama.cpp alone, which runs the identical GGUF.

**Optional, only if cheap (cut first):** the package-power DRAM check (an owner script that adds `powermetrics`' memory sampler to the alpha.1 script; the owner runs it; about 1 hour of work); S-6 on the 32k prompt in Phase 25 if the faster prompt pass makes it a matter of minutes.

## 8. Requirement coverage

| In M3 | IDs | Phase |
| --- | --- | --- |
| Where the time goes; the guard | FR-99, S-6, S-17, S-18 | 20 |
| Faster decode | FR-8, FR-94, S-6, S-17 | 21 |
| Faster prompt pass | FR-8, FR-93, S-6, S-17 | 22 |
| The whole history reused | FR-93, FR-104, FR-98, S-22 | 23 |
| The task check | FR-102, S-20 | 18, 25 |
| The governor and presets | FR-94, FR-95, FR-97, FR-99, FR-105, FR-38, HC-6, S-21 | 24 |
| Quality kept | S-17 to S-19, S-11, S-6, FR-28, HC-4 | 25 |
| The one full benchmark | FR-8, FR-9, FR-10, FR-100, S-7 | 25 |
| Not in alpha.3 | the sustained check (before 1.0.0), speculation, other models, image input | later |
