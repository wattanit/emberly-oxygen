# Emberly Oxygen — Implementation Plan for Release 1.0.0-alpha.3

Dec 7, 2026 · @Wattanit

**Target release:** 1.0.0-alpha.3 (milestone M3, "fast and comfortable for one user")\
**Status:** approved (the lead, as delegated document owner, 2026-12-07, with the owner's answers "1a 2a 3a" to the three decisions of §7)\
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
| 21 | [Decode speed: the kernels for one token](todo/phase-21-decode-speed.md) | 10 to 16 | the profile after each lever (seconds to minutes); no recorded benchmark |
| 22 | [Prompt-pass speed: many tokens at once](todo/phase-22-prompt-pass-speed.md) | 8 to 14 | the profile on 512- and 2,000-token prompts (minutes) |
| 23 | [Reuse the whole history: a batch prefill after each turn](todo/phase-23-reuse-whole-history.md) | 5 to 8 | the fast tier's smoke; S-22 on the real model is Phase 25's |
| 18 | [The task check (S-20): method 1a, moved from alpha.2](todo/phase-18-task-check.md) | 5 to 8 | the real-model run (a few minutes) is Phase 25's |
| 24 | [The governor and the presets](todo/phase-24-governor-and-presets.md) | 10 to 15 | three 30-second metered runs to set the preset values (no benchmark row) |
| 25 | [Pre-release run, the one full benchmark, and release](todo/phase-25-pre-release-benchmark-and-release.md) | 6 to 9, plus 3 to 4 hours unattended | quality run (about 40 minutes, less if the 32k prompt is now fast); S-6, FR-28, S-22, S-21, S-20 (about 15 minutes); the benchmark (1 to 2 hours); all detached with the thermal watcher |

Effort in all: about **48 to 76 agent-hours** (after the profile of Phase 20 cut phases 21 and 22) plus about 3 to 4 hours unattended (Phase 25). Phases 21 and 22 are the largest and the least certain: they depend on what the profile of Phase 20 shows.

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
| 21.2 | The router (profile of 20.2: 9.3 ms per token, 23% at position 32, 0.31 ms per layer): one threadgroup of 128 threads reads 128 rows of 2,816 32-bit weights one thread per row, uncoalesced. Several SIMD groups, each taking experts with lane-strided coalesced reads and `simd_sum`; the selection stays exact (the lowest index wins a tie). The same kernel is 63% of the 512-token prompt pass, so 22.2 batches it. Target: under 1 ms per token. | Spec §5.1, §14 |
| 21.3 | RMSNorm (301 dispatches, 11.7 ms per token, 28%: 39 microseconds each, one SIMD group per row of 2,816): a threadgroup per row with several SIMD groups and wide loads, the fixed reduction order kept. Target: under 2 ms per token. | Spec §5.1, §14 |
| 21.4 | Decode attention, both shapes (12.5 ms per token at position 32, 95 ms at 512, 331 ms at 4,096: one SIMD group per head runs the positions one after another, 16 of them on the whole GPU): split the positions across SIMD groups and threadgroups with online-softmax partials merged in a fixed order. Target: at most 3 ms per token at position 32 and at most 4 ms at 512 and at 4,096 (the cache read per token is 16, 124 and 294 MB). | Spec §5.1, §14 |
| 21.5 | The matrix-vector kernels (Q4_0 dense 59 to 63% of the measured 477 GB/s, Q6_K output projection 70%, expert gate-up 83% and down 65%): the profile leaves under 2 ms per token to gain. Taken only if, after 21.2 to 21.4, they are 15% or more of a token; then wider loads of the 18-byte blocks and more rows in flight. Target: at least 80% of the measured bandwidth. | Spec §5.1, §14 |
| 21.6 | Fuse the small operations (RMSNorm with RoPE, the residual add with the next RMSNorm, GeGLU into the down product's input), only if the profile after 21.2 to 21.4 shows the 809 dispatches and their gaps are 10% or more of a token. Target: fewer than 400 dispatches per token. | Spec §14 |
| 21.7 | Per-token overhead: the profile shows 0.4 ms outside the GPU (0.16 ms encoding, 0.05 ms read-back), so this is skipped unless the profile after the levers shows 5% or more of a token outside the GPU; the figure goes to §5 either way. | Spec §14 |
| 21.8 | After each lever: the profile, the kernel guard and the fast tier; record the lever's before and after in §5, including a lever that did not pay (it is reverted). The levers are separate tasks inside the one phase commit, each measured before the next starts. Gate: fast tier. | Spec §17 |

**Exit check:** Decode reaches at least 60 tokens/s on a short chat and holds within 20% of that at 4,096 positions (the aim is 100); each lever has its figures in §5; the kernel guard and the fast tier pass.

### Phase 22 — Prompt-pass speed: many tokens at once (M3)

**Proves:** A prompt is read several times faster: the router is batched over the chunk, each expert's weights are read once per chunk, and the dense products and attention are tiled. **Satisfies:** FR-8 (time to first token), FR-93 (a cold turn is cheaper), S-6, S-17, Spec §5.1, §14. **Out of scope:** decode kernels (Phase 21), any change to the chunk rule (a chunk is at most the ring margin plus one position, alpha.2).

| # | Task | Cites |
| --- | --- | --- |
| 22.1 | Tests first: a prompt chunk through the new kernels equals the same tokens fed one by one through the decode path, within the alpha.1 marks on the tiny models and with the kernel guard on the real model; bit-identical from run to run; chunk edges, the ring's wrap and a chunk of one token covered. Seen to fail against a wrong kernel. | S-6, S-17, Spec §17 |
| 22.2 | The router over a chunk (profile of 20.2: 15,360 launches, 4.7 s of the 7.5 s of a 512-token prompt, 63%): one dispatch over the whole chunk with the 21.2 kernel's coalesced reads, instead of one threadgroup per token. Target: under 0.2 s per 512 tokens. | Spec §5.1, §14 |
| 22.3 | Expert products by expert (15% now: 30,720 launches, 1.1 s): list the (token, slot) pairs, group them by expert, and run a tiled matrix-matrix product per expert over its tokens, so each of the 128 experts is read once per chunk (a chunk of 512 tokens sends about 32 tokens to each); the weighted sum in a fixed order. Target: under 0.3 s per 512 tokens. | Spec §5.1, §14 |
| 22.4 | Dense matrix-matrix products (16% now, 1.17 s: a scalar 8 by 8 tile): tiled through threadgroup memory with `simdgroup_matrix` (Metal's own language, not a library). The output projection only for the last position unless every position's logits are asked for. Target: under 0.3 s per 512 tokens. | Spec §5.1 |
| 22.5 | Prompt attention, both shapes (3% at 512 tokens, but quadratic: the 4,096-token prompt took 66.7 s in total), and RMSNorm (30,961 launches, 3%): tiled attention with online softmax, a sliding layer reading only its window; the 21.3 norm. Target: the speed at a 4,096-token prompt at least 70% of the speed at 512. | Spec §5.1, §14 |
| 22.6 | Tune the chunk size within the ring margin (at most 1,025), then write the prompt speed at 32, 128, 512, 2,000 and 4,096 tokens, and the estimated time of the 32k prompt, in §5. Gate: fast tier. | Spec §14 |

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
- **The initial levers** (guesses made before the profile: matrix-vector bandwidth first) were replaced by the profile's own ranking, in the Phase 20 results below.

**Phase 20 results (2026-12-07).** Machine: Apple M4 Max, on AC power, thermal state nominal. `emberly-oxygen profile` (a development command, nothing recorded); the GPU times are the command buffers' own start and end times, one command buffer per dispatch in profile mode (the per-kernel sum is a few ms more than the plain step because each dispatch is launched alone).
- **The ceiling.** A kernel that only reads, over 2 GiB of the weights file: **477 GB/s**, best of five (task 20.2).
- **Decode, per token, by kernel** (plain step at the position in the first column; "busy" is the one command buffer's GPU time, "outside" the CPU encoding and read-back, 0.4 to 0.8 ms and never above 1% of a token at 4,096):

| Position | ms/token (tokens/s) | attention | RMSNorm (301 launches) | router (30) | Q4_0 matvec (205) | Q6_K output (1) | experts gate-up, down |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 35.8 (28.0) | 12.5 ms, 30% | 11.7 ms, 28% | 9.3 ms, 23% | 3.1 ms, 298 GB/s | 1.8 ms, 334 GB/s | 1.4 and 0.9 ms, 395 and 312 GB/s |
| 512 | 118.9 (8.4) | 95.0 ms, 76% | 12.0 ms, 10% | 9.4 ms, 8% | 3.3 ms, 282 GB/s | 1.8 ms, 331 GB/s | 1.4 and 0.9 ms, 383 and 307 GB/s |
| 4,096 | 357.5 (2.8) | 330.6 ms, 92% | 12.0 ms, 3% | 9.4 ms, 3% | 3.3 ms, 280 GB/s | 1.8 ms, 335 GB/s | 1.4 and 0.9 ms, 376 and 309 GB/s |

  **Reading it.** The matrix-vector kernels, which the draft expected to be the first lever, already reach 59 to 83% of the measured bandwidth and together cost about 7 ms. **Three kernels are 81% of a token at position 32:** decode attention, RMSNorm and the router. Attention grows with position (12.5, 95 and 331 ms: one SIMD group per head, 16 on the whole GPU, running the positions one after another); the other two do not (RMSNorm is 301 launches of 39 microseconds each; the router is one threadgroup reading 128 uncoalesced rows of 32-bit weights, 0.31 ms per layer). The counted weight and cache bytes are 2.35 GB per token at position 32 (2.63 GB at 4,096): at 28 tokens/s that is 66 GB/s, 14% of the maximum. With the three fixed the arithmetic of a token is about 8 to 9 ms, so 100 tokens/s is in reach.
- **The prompt pass** (512 tokens, 7.53 s of kernel time in 93,300 dispatches; 7.4 s plain; 69 tokens/s; 32 tokens 66 tokens/s; 4,096 tokens 66.7 s, 61 tokens/s): the router 63% (15,360 launches, 4.7 s), the matrix-matrix kernel 16% (1.17 s), expert gate-up and down 9% and 6% (30,720 launches), prompt attention 3% (0.25 s), RMSNorm 3% (30,961 launches). So the draft's lever, expert products grouped by expert, is 15% of the prompt; the batched router is the first.
- **The 15.5 against 28 tokens/s is explained.** (a) 28 tokens/s is a token at a short position (35.8 ms at position 32, with a 17-token prompt). (b) The power runs generated 400 tokens, and decode slows with position (8.4 tokens/s at 512): the average over positions 17 to 417 is about 15 tokens/s. (c) The same command as the power script, `generate --max-new-tokens 400 --stats` on the lighthouse prompt, run twice here without `powermetrics`, on AC power, thermal state nominal at start and end: **15.3 and 15.3 tokens/s**. So `powermetrics` running beside the engine did not cause it, and heat did not (the thermal state stayed nominal). Candidates (c) and (d) of the draft are ruled out; (a) attention is the cause. One thing is not explained: in these runs the meter said "package power unavailable" (GPU power 11.3 W, system 29.7 and 42.7 W), as it did in alpha.1's first phase, whereas the owner's `sudo` run reported a package figure; the difference between the two runs (rights, or how IOReport was opened) is not examined here.
- **The kernel guard (task 20.4)** passes on the real model in 14 s: pooled by category it gives the english and thai figures of the alpha.2 quality run to the digit (english 217 positions, top token 0.9770, largest error 7.728, median 0.473; thai 214 positions, 1.0000, 9.039, 0.297) and the greedy tokens equal the stored ones; with a RoPE base of 500 in every layer it fails (top-token share 0.78 against 0.954). `thai-short` alone has a median error of 1.20 against the Thai mark of 0.595, which is why the guard pools the category as the marks are meant. The fast tier now sets `OXYGEN_REQUIRE_REFERENCES=1`.
- **Plan changes made from this profile (tasks 20.5):** phases 21 and 22 are re-ordered and their targets restated (the router, RMSNorm and attention first; the matrix-vector kernels only if they are still 15% of a token afterwards; the batched router first in the prompt pass), and their hours come down to 10 to 16 and 8 to 14. The speed goal of §7 is unchanged. Honest scope of the evidence: one machine, one run of each profile, a random-token prompt (timing hardly depends on the tokens; the experts picked do).

**Phase 21 results (2026-12-07).** Same machine and command. Every lever below was measured on the real model with `profile`; the kernel guard and the unit tests (against 64-bit references) ran after each. Where two numbers are given for one lever the second is the one kept.

| Lever | Before | After | Verdict |
| --- | --- | --- | --- |
| 21.2 router (30 launches) | 9.3 ms/token (one threadgroup, 128 threads, 0.31 ms a layer) | 3.3 ms: `router_input` 0.5 + `router_logits` 2.5 + `router_select` 0.4 | **Kept; target (under 1 ms) missed.** The dot product of each expert is added in index order by one thread so that the experts chosen are the ones of alpha.2 to the digit (below); the 128 experts are spread over 16 threadgroups, loads unrolled by 8. Spreading a dot over lanes (the draft's plan) changes the order and failed the guard. More groups (2 or 4 experts to a group) gave the same time. The selection runs in one SIMD group. |
| 21.3 RMSNorm (301 launches) | 11.7 ms/token | 3.4 ms | **Kept; target (under 2 ms) missed.** 256 threads load the row in one coalesced pass, the first SIMD group forms the sum of squares in the old lane-strided order (bit for bit the same), all 256 apply the scale. The remaining time is 11 microseconds a launch, a floor of the launch rather than of the arithmetic. |
| 21.4 decode attention | 12.5 / 95 / 331 ms at positions 32 / 512 / 4,096 | 2.2 / 5.0 / 6.9 ms (30 layers, plus 0.1 to 0.3 ms to merge) | **Kept.** Flash-decoding: a threadgroup of 128 threads per head and per stretch of 128 keys (`attention_splits`, at most 64), online softmax per stretch, and a merge in a fixed order; no atomics. Targets: 3 ms at 32 met; 4 ms at 512 and 4,096 missed (5.0 and 6.9 ms, 25 and 43 GB/s of the cache read). Stretches of 64 keys gave 1.9 and 3.5 ms for the kernel but no gain in the token (noise of about 1 ms between runs of the profile), so the figure stays at 128. |
| 21.5 matrix-vector kernels | 59 to 83% of 477 GB/s | not touched | **Skipped.** After the three levers the Q4_0 and Q6_K kernels are 3.1 and 1.8 ms, 19% and 11% of a token at position 32: above the 15% rule only for the Q4_0 kernel, which has 2 ms at most to gain (to 80% of the bandwidth); left to Phase 22, whose dense matmul is the same weights. |
| 21.6 fusions | 899 dispatches in 22.3 ms (kernels) of 15 ms busy | not done | **Skipped.** The profile gap between the kernels' own times and the busy time is under 3% of a token. |
| 21.7 per-token overhead | 0.4 ms outside the GPU | not done | **Skipped**: 2.6% of a token at position 32 (under the 5% rule). |

- **Decode now (plain steps, tokens/s): 65.5 at position 32 (was 28.0), 60.2 at 512 (was 8.4), 50.7 at 4,096 (was 2.8).** The goal of 60 on a short chat is met; the 4,096-position speed is 77% of it (the exit check asks for within 20%: 48; met). The aim of 100 is not reached: the three levers left 15.3 ms a token at position 32, in which the router (3.3 ms), RMSNorm (3.4 ms), the Q4_0 matvec (3.1 ms), the Q6_K output (1.8 ms) and attention (2.3 ms) are what remains. Each of those is now at or near its floor for the arithmetic order the guard demands, or needs the fusions that the profile does not justify.
- **The prompt pass gained from the batched router** (task 22.1's first lever, which fell out of 21.2): 512 tokens in 2.6 s, **196 tokens/s (was 69)**; 4,096 tokens in 30.9 s, 132 tokens/s (was 61). Phase 22 continues from these figures.
- **Numerics: why the router and RMSNorm keep the old order.** A first version (a router with lane-strided dot products and a reduction in the norm) was 3 to 4 times faster, and moved the english and thai figures of the kernel guard: thai's top-token share fell from 1.0000 to 0.9766 (mark 0.995) and the median from 0.30 to 0.73 to 0.91 (mark 0.595). The cause is router near-ties: a different order of the 2,816 additions moves a logit by one rounding step and an expert flips at a tie. The marks are not for loosening, so both kernels were rewritten to add in the old order, and the guard again gives english 0.9770 / 7.728 / 0.473 and thai 1.0000 / 9.039 / 0.297, the figures of the alpha.2 quality run, to the digit. One trap: Metal's fast math may re-associate `x * rs * scale * root` depending on the shape of the surrounding code; the router's input kernel only matched once its scale was computed by one thread and shared, as in the old kernel.
- **Numerics: decode attention is a different order and the tiny model notices.** The kernel guard does not run the decode attention in its logits (it compares the prompt pass), but the greedy continuation does, and passes. The tiny model (4 experts, 2 chosen, random weights) flips an expert at a few positions with any change of rounding: the old kernel with a jitter of 4e-4 relative on the attention output (about one f16 rounding step, at positions fixed by a hash) put one of the six prompts at a largest error of 11 to 18 in four of six seeds (control experiment; no jitter is in the tree). So `decode.rs`'s whole-model test now holds every prompt to the median bound and the six prompts pooled to share at least 0.93, median 0.65 and mean KL 0.03 (measured 0.994, 0.234, 0.011), and `prompt.rs`'s comparisons that include the decode path allow up to a fifth of a long sequence beyond the largest-error bound after a flip (prompt 3: 15 of 103), with the median and KL bounds unchanged. The strict negative controls still use the strict bounds. The real-model decode path is checked by the guard's 32 greedy tokens now and by the quality run of Phase 25 (S-6, FR-28).
- **Dispatches.** A step is now 29 dispatches a global layer and 30 a sliding layer (the router is three kernels instead of one: 3 more over 2 before; the attention is two); the prompt pass uses three router dispatches for the whole chunk instead of three per token.

**Phase 22 results (2026-12-07).** Same machine and command; a 512-token chunk through the whole model, kernel time in profile mode. Every lever was held to the kernel guard, which has to give the alpha.2 english and thai figures to the digit.

| Lever | Before | After | Verdict |
| --- | --- | --- | --- |
| 22.2 batched router (done in Phase 21) | 4.7 s of 7.5 s | 0.03 s | Kept. 69 to 196 prompt tok/s. |
| 22.4 dense matrix-matrix product, 32 by 32 tiles with 4 by 4 outputs per thread | 1,172 ms (8 by 8, one output per thread) | 345 ms (4.9 TFLOPS) | **Kept; target (under 0.3 s) missed by 15%.** Bit for bit the same as before (new test against a CPU fma chain). |
| 22.3 experts by expert (a list of each expert's token and slot pairs, each expert's rows read once per 4 or 2 of its tokens, a combine kernel for the slot-order sum) | 1,060 ms (gate-up 632, down 428), 30,720 launches | 640 ms (gate-up 400, down 242) | **Kept; target (under 0.3 s) missed.** Bit for bit the same as the decode kernels (new test). Batches of 8 and 16 tokens were slower than 4 and 2 (registers). |
| 22.5 k/v norm and RoPE a stretch of ring slots at a time (two stretches at most) instead of per token | 30,961 norm and 15,360 RoPE launches, 0.21 s | 1,440 dispatches in the whole pass, about 0.1 s saved | Kept. |
| 22.5 prompt attention | 251 ms at 512 tokens | not changed | **Not done.** The 4,096-token prompt is 45% of the 512-token speed (target 70%). |

- **Prompt speed now (tokens/s): 234 at 32 tokens, 423 at 128, 394 at 512 (was 66, 69 and 69 in the alpha.2 profile), 250 at 2,000, 178 at 4,096 (61 before).** The 32,000-token prompt would take about 5 to 6 minutes if the 4,096 speed fell no further, longer in fact because attention grows with the square. The goal of 500 at 512 is **missed (394)**.
- **Why it stops here (recommendation for the owner, recorded, not asked).** The three products left (experts gate-up 0.40 s, dense matmul 0.35 s, experts down 0.24 s, together 0.99 of the 1.30 s) are scalar 32-bit chains whose order is fixed by the alpha.1 quality marks: the kernel guard's thai category reaches a top-token share of 1.0000 only with the old order, and any other order moved it to 0.972 to 0.995 against a mark of 0.995 (this is the Phase 21 finding again). `simdgroup_matrix` products, which would reach 500 and more, add in a different order. Recommendation: keep the exact order for 1.0.0-alpha.3, report 394 tokens/s, and, if the owner wants 500 or more, decide separately whether to re-derive the thai marks with the new order (a quality-run decision, not a kernel one). Taken: the exact order.
- **How the exact order was kept.** Metal compiles `acc += a * x + b * y` to the sequential chain `fma(b, y, fma(a, x, acc))` and `sum += d * acc` to `fma(d, acc, sum)` (found by a probe against the old matvec on values of very different sizes; 4,000 of 4,000 and 3,000 of 3,000 rows matched, the paired reading matched 2,533). The new kernels write those fma chains out, so no compiler choice can change them, and loading the activations four at a time no longer changes a bit.

**Phase 23 results (2026-12-07).** The engine gained `Engine::warm` (a message on its own thread): after a reply, the conversation including that reply, as the next prompt will start (the template drops the last reply's reasoning once a user message follows, so the text is rendered with a placeholder user message and cut before it), is read into the cache a chunk at a time, stopping at the next chunk when a request arrives or the caller cancels, and skipped when more than the margin would be given up (a reply longer than the margin) or the tokens fill the context. `chat` and `serve` call it after each reply (setting `prefill_reply`, default on); the statistics gain `idle_prefill` (the engine's seconds outside any request, and the positions). Nothing is claimed as speed.
- **Tiny models (tests/engine_warm.rs, 6 tests):** after a warm-up the next request reuses all of the history, not all but the reply's last token (alpha.2: 59 of 60, now 60 of 60 on the stream test, and the read-ahead computes the one position); a long warm-up in chunks; a warm-up cancelled before its first chunk and a request queued behind a long one leave the cache consistent and reply as a cold engine; a rollback beyond the margin is skipped with the cache untouched; a four-turn conversation, plain and thinking, with a Thai second turn, replies the same with the read-ahead as without and computes fewer tokens on every later turn.
- **Real model (3-turn chat, English, greedy, margin 64):** with the read-ahead the turns have 17, 31 and 46 prompt tokens and compute 17, 15 and 16 of them (reused 0, 16 and 30): the new message and the template's start of the model's turn, as the exit check asks; the replies equal those of the same chat with the cache flushed before each turn.
- **What it does not do.** The read-ahead of the reply's tail is one or two positions on a short reply (the alpha.2 reuse already covered the rest), so the saving is the reply's re-rendered tail, not the history (its size on the real model was not measured separately; the tiny-model test shows fewer tokens computed on every later turn). It matters when the reply is long or when its rendering differs from the tokens generated, which is the case for a thinking reply whose reasoning the template drops: there the whole reply (and so the work of the next turn) moves into the idle time.
- **A new setting.** `prefill_reply` (file key, default true) is a configuration key beyond Spec §13's list; proposed for §13 at the next bump (§6 row below).

**Phase 18 results (2026-12-07).** `oracle/tasks.json` holds 40 tasks fixed once: 8 arithmetic, 10 facts, 6 Thai questions (4 with Thai answers), 6 "what does this code print", 5 format instructions and 5 short lists, each with at most 48 new tokens and its accepted answers; a reply is correct when it equals an accepted answer after normalising (lowercase unless the task is about case, white space collapsed, the space around commas dropped, quotes, asterisks and full stops trimmed from the ends; an unordered list is compared as a set). `emberly-oxygen quality --tasks FILE` runs each task in a fresh conversation (chat template, greedy, thinking off) after the harness and prints per task, per kind, the share correct and the number cut at the token limit, with no threshold (S-20). A task file that cannot be read stops the command before the long run. The scorecard now says "not run in this release (VERSION)" instead of "not run in alpha.1". Tests: `tests/task_check.rs` (5: the file, malformed files, the matcher, a scripted run, the scorecard text) and one through the binary on the tiny model (all 40 tasks, 0 correct and all cut at the limit, as a random model should). The real run is Phase 25's.

**Phase 24 — the governor and the presets (done).** `governor.rs` is a pure state machine (a fake clock drives it in `tests/governor.rs`, 8 tests). The one control is a delay before the next token, a timed wait that checks the cancel flag every 20 ms. A sample is taken every 250 ms. The thermal delay grows 20 ms per sample at or above the limit and, after 8 calm samples (2 s), shrinks 20 ms per sample. The power delay moves in proportion to the overshoot of the last 4 s average (up to 100 ms per sample up, half that down, with a 5% dead band). The speed cap adds `tokens/cap − elapsed`. The delay applied is the longest of the three, charged to that limit; the binding limit is the one that held the most delay, and the speed lost is the speed with no delay minus the speed achieved. With no limit binding the cost is a thermal-state read every 250 ms. Presets, `--preset`, `--thermal-limit`, `--power-limit`, `--speed-cap` and the file keys `preset`, `thermal_limit`, `power_limit_watts`, `speed_cap_tokens_per_second` are in; the command line wins over the file over the defaults, each logged with its source. An unknown preset or thermal state is an error that lists the names. A server request that carries `preset`, `speed_cap`, `thermal_limit` or `power_limit` is refused as an unsupported field (FR-105). `--stats` ends with `preset X; binding limit: …`, and `x_oxygen` has `preset`, `binding_limit`, `delay_s` and `tokens_per_second_lost`.

| Check | Result |
|---|---|
| S-21 on the tiny model (`tests/comfort.rs`) | all four presets, thermal Nominal and Critical, power 0.001 W and 1,000 W, cap 5 and 100,000 tokens/s, and every limit at its strictest give `balanced`'s 24 greedy tokens exactly |
| A cap of 25 tokens/s (tiny model, free speed far above) | honoured within 10%; bound by the speed cap; the stats name it |
| A cancel during a delay | ends the request within one slice |
| Real model, `balanced`, three replies of 1,800 tokens | 54.9 / 54.4 / 54.5 tokens/s (a long reply, so the later positions are slower than the 60 at position 512), GPU power 20.8 / 21.2 / 22.7 W (mean 21.5 W), no limit binding |
| Real model, `cool` (10.75 W), 600 tokens | 24.6 tokens/s, GPU power 9.8 W, bound by the power limit (cost 20.8 tokens/s) |
| Real model, `battery` (7.2 W), 600 tokens | 12.8 tokens/s, GPU power 5.3 W, bound by the power limit (cost 28.7 tokens/s) |

**Proposal for the owner (24.5).** The meter's package power is unavailable here without root (the CPU and DRAM counters read as frozen), so the governor's power is the package figure where it exists and the GPU's otherwise. `balanced` draws 21.5 W on that figure; `cool` holds half (10.75 W) and `battery` a third (7.2 W). Both hold the power at or below the limit and a little under it (9.8 and 5.3 W): the 4 s window reacts late, so the controller gives delay back slowly. The values are constants in `governor.rs` (`BALANCED_WATTS`, `Params`) for the owner to tune; the ratio of the meter to `powermetrics` does not matter because the limits are about the meter's own figure. The real-model S-21 check is Phase 25's.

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
| Phase 23 (Spec §13) | A configuration key `prefill_reply` (default true) turns the read-ahead of the last reply off. | §13 lists `prefill_reply`; §7 as above. |
| Drafting (quality harness) | The scorecard's "not run in alpha.1" is hard-coded. | Fixed in task 18.3. |
| Drafting (MLX baseline) | The MLX baseline is a community 4-bit conversion, not Google's QAT weights (alpha.1; the owner has not confirmed it). | §7, decision 3. |

## 7. Open Questions

**All three were resolved on 2026-12-07** (the owner answered "1a 2a 3a"), so the section is a record. The original options are in the draft, commit `58f3c8f`.

### Resolved

- **1. The speed bar (owner): option (a).** The goal is decode at least 60 tokens/s and a 512-token prompt at 500 tokens/s or more, with 100 and 1,000 as the aim. Phases 21 and 22 stop at the goal or when a lever stops paying, whichever comes first, and §5 says where the engine stands.
- **2. Scope (owner): option (a).** All seven phases are kept. Cuts are made only if a phase overruns its hours by more than half, in this order: the optional checks, then Phase 18 (moved to before 1.0.0), then the governor's power limit and speed cap with the `cool` and `battery` presets (the thermal limit, `balanced` and `max` are kept), then Phase 23. The report says what was cut.
- **3. The MLX baseline (owner): option (a).** The benchmark uses the community 4-bit conversion and the release note labels it as not the same weights as Google's QAT release.
- **Lead's acceptance of §6 (2026-12-07):** the Phase 20 fast-tier guard; S-21 checked as the same tokens as `balanced`; S-20 reworded for method 1a; Spec §7's long rollback as a pass from 0. The Spec §7 and S-20 wording was applied in place, with no version bump, in the approval commit.

**Optional, only if cheap (cut first):** the package-power DRAM check (an owner script; about 1 hour of work); S-6 on the 32k prompt in Phase 25 if the faster prompt pass makes it a matter of minutes.

**Still open:** nothing for the owner. Questions that come up in the build go to §6 and here with a recommendation, and the recommended option is taken.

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
