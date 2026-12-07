# Emberly Oxygen — Implementation Plan for Release 1.0.0-alpha.2

Dec 7, 2026 · @Wattanit

**Target release:** 1.0.0-alpha.2 (milestone M2, "a usable product")\
**Status:** approved (the lead, as delegated document owner, 2026-12-07, with the owner's answers to decisions 1 to 3 of the lead's list)\
**Owner:** Wattanit\
**Built against:** Emberly Oxygen — Requirements 1.0 (upstream; the alpha.1 marks were written into §11 in place on 2026-12-07) and Emberly Oxygen — Technical Specification 1.0 (upstream), both as of `develop` at `495c7da`, tagged `v1.0.0-alpha.1`.

This is a living working document, not part of the SFD suite: it has no document version and is edited in place as work proceeds, while its Status says whether the owner has approved it. It expands the Specification's milestone M2 (§18) into 6 phases with ordered tasks and exit checks. It owns sequencing and task breakdown only; WHAT stays in the Requirements and HOW in the Specification, and every task cites the IDs it satisfies. The alpha.1 plan (`docs/emberly-oxygen-implementation-plan-1.0.0-alpha.1.md`) holds the history this one builds on.

Phases continue the alpha.1 numbering (14 to 19) so that every phase number, commit subject (`[phase-N]`) and to-do file name (`docs/todo/phase-N-*.md`) in the repository is unique. The effort figures are **agent-hours**: hours of focused work by the development agent with the tests running, not counting unattended runs (those are in §4) or waiting for the owner. They are estimates made before any work, with wide error bars.

**What this release is.** One idea: the engine is usable every day, by a person and by other programs. A conversation reuses its cache between turns; the model can think when asked; a local OpenAI-compatible server (`serve`) offers the same engine to other programs and gives its memory back when idle; settings come from one configuration file; `download` fetches and checks the pinned model; (the task check, which asks whether it gets the answers right, moved to alpha.3).

**What the release does not do.** The task check (S-20, FR-102: moved to alpha.3 by the owner, 2026-12-07; Phase 18 below is kept for that release), presets and the governor (FR-94, FR-95, FR-97, S-21), any kernel or speed work, any benchmark (the full benchmark is alpha.3, owner 2026-12-07), the sustained workload, a second cache for the server (FR-104's initial choice), image input, tool calling, authentication or remote serving (Requirements §2.2, §2.3), and other models. The release note says so.

## 1. Working rules

- **The alpha.1 rules stand** (they are in the alpha.1 plan §1 and in the owner's standing instructions): tests before code and seen to fail; one phase, one commit, `[phase-N]` subject with a body paragraph and no attribution line; Gemma-specific code only in `model/`, `chat/`, `kv/` and the kernels; `unsafe` only in `gpu/`, `meter/` and the memory mapping; no dependency beyond Specification §15; every test names the item it verifies; throwaway scripts stay out of the repository; the main checkout is not touched; nothing is pushed, merged or tagged without the owner's order at that moment.
- **The check rule (owner, 2026-12-07).** A phase gate is the **fast tier** only (`scripts/fast-tier.sh`, about 3 to 4 minutes). **One quality run per release**, against the stored references (Phase 19), and **no new reference run**. **No benchmark in alpha.2.** A real-model check inside a phase is a few seconds in the fast tier's smoke; nothing longer runs between Phase 14 and Phase 19. The plan starts no job that the dev must wait on before Phase 19.
- **Phases 14 to 18 may start as soon as their inputs are met** (§3); a phase does not start until the previous one it depends on has passed its exit check.
- **Quality is judged by the alpha.1 marks** (Requirements §11) and S-22; S-20 is not in this release. The plan reports measures and never weakens a test to pass.
- **The model, fixtures and stored references stay on disk.** The new worktree has no `models/`: its tests link or point to `/Users/wattanit/emberly-oxygen-wt-alpha1/models` (git-ignored, not copied) until the owner says otherwise.
- **Work happens on `release/1.0.0-alpha.2`,** cut from `develop` at `495c7da`, in the worktree `/Users/wattanit/emberly-oxygen-wt-alpha2`.

## 2. Phases

| Phase | Name | Effort (agent-hours) | Slow or real-model runs |
| --- | --- | --- | --- |
| 14 | [Cache reuse across turns](todo/phase-14-reuse-across-turns.md) | 8 to 12 | the fast tier's smoke only (a two-turn chat, seconds) |
| 15 | [Thinking mode](todo/phase-15-thinking-mode.md) | 5 to 8 | none |
| 16 | [The configuration file and the download command](todo/phase-16-configuration-and-download.md) | 6 to 9 | none (no network in any test) |
| 17 | [The HTTP server and idle unloading](todo/phase-17-http-server-and-idle-unload.md) | 14 to 20 | the fast tier's smoke only |
| 18 | [The task check (S-20)](todo/phase-18-task-check.md): **moved to alpha.3 by the owner (2026-12-07)** | 0 (6 to 10 in alpha.3) | not in this release |
| 19 | [Pre-release run and release](todo/phase-19-pre-release-and-release.md) | 3 to 5, plus about 1 hour unattended | about 40 minutes quality run, about 10 minutes S-22, S-6, FR-28 and one `config.json` download; unattended |

Effort in all: about **36 to 54 agent-hours** (Phase 18 left out) plus about 1 hour unattended. Phase 17 (the server) is the largest and the least certain: it depends on the result of its first spike (task 17.1).

### Phase 14 — Cache reuse across turns (M2)

**Proves:** A turn computes only what is new, and its output equals the output from an empty cache (greedy, seeded, and logits within a stated bound), including after a rollback longer than the ring margin. **Satisfies:** FR-93, FR-104 (engine side), FR-35, FR-36, S-22, S-6, Spec §3.2, §3.3, §7. **Out of scope:** the HTTP server, thinking behaviour, the benchmark.

| # | Task | Cites |
| --- | --- | --- |
| 14.1 | Tests first, on the tiny models: for a conversation of several turns, each turn through the engine with reuse equals the same turn from an empty cache: the same greedy tokens, the same tokens for the same seed, and logits within S-17\'s per-category marks (decision 4: the owner chose the existing marks; no tighter bound is proposed; the tests also record the measured difference). Include a turn whose rendering changes earlier tokens (a re-tokenized reply, the template's end-of-turn) and a rollback longer than the ring margin. Seen to fail against the current engine, which resets the cache at every request. | FR-93, S-22 |
| 14.2 | Settle Spec §7's long rollback by experiment before building it. The Specification says the engine recomputes "the last 1,024 positions before p" when `L - p` is over the margin. A sliding layer's recompute of position `j` needs the keys and values of `j-1023 .. j-1` in its own earlier layers, and the ring has overwritten them, so the reach grows by one window per sliding layer (25 layers). On a tiny model with a small window, show whether recomputing only the last window is exact. If it is not (the expected result), the long rollback restarts the prompt pass from position 0, which is always exact; the shortcut is a §6 row for the next bump. | FR-93, Spec §7, §3.2 |
| 14.3 | `Decoder::rewind(p)` in `model/`: set the position to `p` when `len - p <= margin` (global entries below `p` and the ring both still valid); otherwise report that a cold pass is needed. The engine keeps the token IDs whose keys and values are in the cache; a request takes the longest common prefix `p` with them (always leaving at least the last prompt token to compute, so there are logits), rewinds, and runs the prompt pass from `p`. The engine\'s default margin becomes 1,024 and its default context 32,768 (decisions 2 and 3; the cap of 8,192 goes). A failed or cancelled request leaves the cache and its token list consistent (the tokens actually fed), never half-described. | FR-93, FR-36, Spec §7 |
| 14.4 | `Session` gives the engine the whole rendered prompt each turn (it already renders the whole history, FR-35) and no longer assumes an empty cache. `RunStats` gains the number of prompt tokens reused and computed, printed by `--stats` (FR-99) and recorded for S-22. The negative controls: a rollback not done, a position off by one, and the ring's margin not honoured are each seen to fail the S-22 tests. | FR-35, FR-99, S-22, Spec §17 |
| 14.5 | Measure the reuse noise on the real model in the fast tier's smoke only (one two-turn chat, seconds): the second turn computes fewer tokens than the first prompt and its greedy tokens equal the cold ones. Set S-22's logit bound from the tiny-model and smoke measurements as a proposal in §5 (decision 4). Gate: fast tier. | S-22, Spec §17 |

**Exit check:** The S-22 tests pass on the tiny models with and without a long rollback and the controls fail on a fault; the smoke shows a second turn computing fewer tokens with equal greedy output; the long-rollback result is in §5 and §6; fast tier passes.

### Phase 15 — Thinking mode (M2)

**Proves:** With `--thinking` the model reasons first, the reasoning goes to its own stream, the reply is the text after it, and the history carries the reasoning only as the template does. **Satisfies:** FR-96, FR-38, FR-33, FR-20, S-11, S-22, Spec §6, §8.1. **Out of scope:** the API's `reasoning_content` field (Phase 17), presets.

| # | Task | Cites |
| --- | --- | --- |
| 15.1 | Tests first: a streaming splitter that takes decoded text (and the special tokens for the thinking channel that the template names) and gives two streams, reasoning and reply, never splitting a marker or a character across a chunk, with no marker text in either stream. Cases: no thinking, thinking then reply, a reply cut at the token limit inside the thinking, a marker split across tokens, an empty thought. | FR-96, FR-15, Spec §6 |
| 15.2 | `Session` with `thinking` on routes the stream through the splitter, hands the reasoning to its own callback, and records the reply with its reasoning in the history as the template expects (`Message.reasoning`; earlier turns' reasoning dropped by the template's rule). A turn cut inside its thinking is recorded closed as FR-34 says. Tests on the tiny model with a scripted token sequence. | FR-96, FR-34, FR-35 |
| 15.3 | `--thinking` on `chat` and `generate`: reasoning to standard error, the reply to standard output, nothing else on standard output (FR-20); the seed is still reported once. The S-11 conversations with thinking on already pass (alpha.1); a test names them. | FR-38, FR-20, S-11 |
| 15.4 | S-22 with thinking: a multi-turn chat with thinking on, where the next turn's rendering drops the earlier reasoning, gives the same tokens with reuse as from an empty cache. This is the case where `L - p` is large (the reasoning is dropped) and the cache rolls back past the margin, so it uses the cold fallback of Phase 14. Gate: fast tier. | S-22, FR-93 |

**Exit check:** The splitter and session tests pass; a thinking chat from a pipe puts reasoning on standard error only; the thinking S-22 case passes; fast tier passes.

### Phase 16 — The configuration file and the download command (M2)

**Proves:** Every setting can come from a TOML file, the command line overrides it and it overrides the defaults, the settings in effect are logged, and `download` fetches the pinned files and checks them, and nothing else on the machine connects to the network. **Satisfies:** C-1, FR-105 (settings), FR-106, FR-89, HC-5, Spec §8.1, §13, §15. **Out of scope:** the presets' keys (alpha.3), the server (Phase 17).

| # | Task | Cites |
| --- | --- | --- |
| 16.1 | Add `toml`, `ureq` and `sha2` at locked versions (Spec §15 names them; no other dependency). The `unsafe` and HC-1 dependency tests still pass; a test fails if `ureq` is used anywhere but the download module (HC-5). | Spec §15, HC-1, HC-5 |
| 16.2 | Tests first for the configuration: the file at `~/.config/emberly-oxygen/config.toml` or `--config PATH`; keys for the context, the idle unload period, the port, the model directory, the statistics setting and the sampling defaults the commands already have; the precedence command line over file over defaults; an unknown key, a wrong type and a value out of range are errors naming the key and the file (FR-30's reason); a missing file named by `--config` is an error, a missing default file is not. The settings in effect are logged at the run-summary level (C-1). | C-1, FR-30, FR-12 |
| 16.3 | Wire the file into `generate`, `chat` (and, in Phase 17, `serve`) through one settings structure in the command-line crate, not in the library; `--model-dir` defaults to `~/.cache/emberly-oxygen/models/<name>`. | C-1, FR-105, Spec §13 |
| 16.4 | Tests first for `download`: the pin (`model-pin.toml`) is embedded in the binary; each file is fetched anonymously from the host with `ureq` to a `.part` file, resumed with a range request when a `.part` exists, checked against its pinned size and SHA-256, and renamed only when it matches; a mismatch deletes the `.part` and fails naming the file and both hashes; a present and matching file is skipped. The tests use a local test server on `127.0.0.1` that this phase writes (no network in any test), with a truncated body, a wrong hash and a resumed transfer. The command is never run implicitly: a missing model is an error naming `emberly-oxygen download` (FR-106). | FR-106, FR-89, HC-5 |
| 16.5 | `download --check` verifies the files already on disk against the pin without connecting (the same check as `scripts/verify-pin.sh`), and a real run of `download` against the real host is **not** made in this phase (the model is already on disk; a run would move 14.4 GB): it is the owner's to try (§7, decision 7). Gate: fast tier. | FR-106, HC-5 |

**Exit check:** Configuration precedence and error tests pass; download tests pass against the local test server; no network connection is made by any test (a test checks the only user of `ureq`); fast tier passes.

### Phase 17 — The HTTP server and idle unloading (M2)

**Proves:** An OpenAI-compatible client can chat with the local engine over `127.0.0.1`, streamed or whole, with the wait visible as time to first token, a disconnect stopping the generation, one cache reused across a conversation, and an idle engine that costs nothing and frees its memory after the idle period. **Satisfies:** FR-103, FR-104, FR-105, FR-98, FR-96, FR-90, FR-30, HC-5, A-2, S-8, Spec §2, §7, §8.2, §13. **Out of scope:** authentication, remote binding, tool calling, images, more than one cache (Requirements §2.2, §2.3).

| # | Task | Cites |
| --- | --- | --- |
| 17.1 | Spike first: can `tiny_http` see a client that disconnected while its request is queued or running (FR-103 asks for the next token boundary)? Write the smallest test with a real socket. If it cannot, use a small HTTP/1.1 server of our own on `std::net` (the bench client in `bench/` already speaks the protocol on `std::net`; no dependency is added): decide in §5 and record it in §6. | FR-103, Spec §8.2, §15 |
| 17.2 | Tests first for validation and shape, through a real socket on the tiny model: `GET /v1/models` lists the one model; `POST /v1/chat/completions` accepts `model`, `messages` (string content or text parts), `temperature`, `top_p`, `max_tokens`, `max_completion_tokens`, `seed`, `stream`, and the extensions `top_k`, `repetition_penalty`, `thinking`; an image part is rejected naming its type (FR-90); any other field with a non-default value is a 400 naming it; a wrong method, path, malformed JSON, a missing `messages`, a bad value (FR-30) and a conversation over the context (FR-18, FR-36) are JSON errors in OpenAI's error shape with the right status and name the field. | FR-103, FR-90, FR-30, FR-18 |
| 17.3 | The server on its own thread, the engine thread unchanged: requests go to the engine's existing queue in arrival order (A-2). Binds `127.0.0.1` only, with no setting for another address (HC-5; a test reads the bound address). Reply whole, or as server-sent events in OpenAI's chunk shape ending with `data: [DONE]` and usage in the last chunk; reasoning in `reasoning_content` (Phase 15's splitter); `x_oxygen` statistics (FR-99) when the statistics setting is on. The sampling seed is returned or logged so a run can be replayed (FR-28). | FR-103, FR-96, FR-99, FR-28, HC-5 |
| 17.4 | The server's one session (FR-104): the most recent request's cache is reused through Phase 14's prefix rule, so a client that continues a conversation computes only the new turn; two unrelated conversations in turn work (cold each time) and say so in the statistics. A test: two requests of one conversation compute fewer prompt tokens the second time and return the same text as a cold server for the same seed (S-22). | FR-104, FR-93, S-22 |
| 17.5 | Disconnects and queueing: a client that closes its connection during streaming, or while queued, is dropped at the next token boundary and the engine goes back to waiting (tests with a real socket and a slow tiny-model request); a second request that arrives during the first waits and is served after it (A-2). | FR-103, A-2 |
| 17.6 | Idle behaviour (FR-98): the engine thread already blocks on its queue without polling; add the idle period (default 15 minutes, 0 off, settable by the file and `--idle-unload`): after it, the engine drops the weights mapping and the cache, and the next request maps the file again, recomputes its prompt and reports the load time in its statistics. Tests on the tiny model with a short period: the footprint falls after the unload (the meter's memory figure), the next request is correct and reports a load time, an unload never happens mid-request, and the existing test that an idle engine uses no measurable CPU time still passes with the timer. | FR-98, FR-99, Spec §7 |
| 17.7 | `serve` command with the port, the context, the idle period and the statistics setting from the file and the command line (Phase 16) and the settings logged. S-8 for the server: the logging level and the statistics change no output byte. Gate: fast tier; a fast-tier smoke starts `serve` on the tiny model, sends one request with `curl`-style raw HTTP from the test, and shuts it down. | FR-105, C-1, S-8 |

**Exit check:** Validation, shape, streaming, disconnect, queue, reuse and idle tests pass over a real local socket; the server binds only `127.0.0.1`; S-8 holds; fast tier passes.

### Phase 18 — The task check (S-20): moved to alpha.3 by the owner (2026-12-07; not built in alpha.2)

**Proves:** A fixed set of about 40 chat tasks with exact answers is run by the engine, scored, and reported in the harness, and the owner has a measurement to set S-20's threshold from. **Satisfies:** FR-102, S-20, FR-7, FR-3, Spec §11. **Out of scope:** a new reference run (unless the owner chooses option (b) of decision 1), the S-21 preset sweep (alpha.3).

| # | Task | Cites |
| --- | --- | --- |
| 18.1 | Author the task set (`oracle/tasks.json`, about 40 tasks, fixed once): arithmetic, facts with one short answer, a Thai question answered in Thai, "what does this code print" instead of running code (the harness needs no interpreter, FR-7; Spec §11), a format instruction, a short list of items. Each task has the chat messages, an exact-match rule (a normalised string or a set of accepted strings) and a maximum of 48 new tokens. A fast test checks that the file is well formed, that every task has an answer and that the answer matcher accepts and rejects what it should. | FR-102, FR-7, Spec §11 |
| 18.2 | The harness part: `emberly-oxygen quality --tasks FILE` runs every task on the engine with the chat template and greedy decoding, thinking off, and reports per task and per kind what the engine answered and whether it matched, the share correct, and the tasks whose reply was cut at the token limit. No threshold is applied: S-20 has none until the owner sets it (decision 1). Tests on the tiny model with scripted answers. | S-20, FR-102 |
| 18.3 | Run it once on the real model (about 40 tasks of up to 48 tokens, a few minutes, in the pre-release phase) and write the share and each failed task in §5, with the proposal of decision 1. | S-20 |

**Exit check:** The task file and matcher tests pass; the harness reports the task check on the tiny model; fast tier passes. The real-model run is Phase 19's.

### Phase 19 — Pre-release run and release (M2)

**Proves:** alpha.2 passes the alpha.1 marks again on the real model with reuse switched on, a multi-turn chat with reuse equals the cold chat on the real model, the real `download` path has been shown on one small file, and the release note says what was and was not shown. **Satisfies:** S-17 to S-19, S-22, S-11, S-6, FR-28, FR-106, HC-4, Req §11, §12, Spec §17. **Out of scope:** any benchmark (moved to alpha.3), new reference runs, the 32k S-6 repeat unless the owner asks.

| # | Task | Cites |
| --- | --- | --- |
| 19.1 | Fast tier on the final tree and a clean `git status`. | Spec §17 |
| 19.2 | One quality run against the stored references, once, detached with the thermal watcher: `scripts/quality.sh real` with `--marks alpha1` (about 40 minutes), and the existing S-6 and FR-28 tests on the prompts of 590 tokens or fewer (about 5 minutes). Any failure is investigated with the divergence report (FR-6); a mark is not weakened and no rule is added. No new reference run is made. | S-17 to S-19, S-11, S-6, FR-28, HC-4 |
| 19.3 | The real-model reuse check (S-22) in the slow tier: three multi-turn conversations (English, Thai, one with thinking on) with reuse and from an empty cache, equal in greedy tokens and in logits within S-17\'s per-category marks (decision 4); and one real download of `config.json` into a scratch directory (decision 7, the lead's choice), checked against the pin. A few minutes. | S-22, S-20 |
| 19.4 | Release note `docs/releases/1.0.0-alpha.2.md` and the README: what changed, what was measured and against what, what was learned, and plainly that alpha.2 has no presets or governor, no speed work and no benchmark (the speed figures of alpha.1 stand and are not repeated); the reuse saving is reported as computed tokens, not as speed. A second `serve` check by hand is left to the owner. | Req §12, FR-100 |
| 19.5 | Settle the SFD: list the §6 rows for the owner's bump and check the pins (`scripts/verify-pin.sh`). Owner's review, then stop and ask before merging or tagging `v1.0.0-alpha.2`. | SFD, Spec §16, §19 |

**Exit check:** The marks pass with reuse on; S-22 holds on the real model; the `config.json` download matches the pin; the note and README exist; the owner has reviewed.

## 3. Order and dependencies

```mermaid
flowchart LR
  P14[14 Reuse] --> P15[15 Thinking]
  P14 --> P17[17 Server + idle]
  P15 --> P17
  P16[16 Config + download] --> P17
  P17 --> P19[19 Pre-release + release]
  P18[18 Task check] --> P19
```

The order is 14, 15, 16, 17, 18, 19. Phases 16 and 18 depend on nothing before them and may be taken at any point before 17 and 19; the plan keeps them in number order so that the server (the biggest and least certain phase) starts with reuse, thinking and the settings it needs already in place. Phase 14 goes first because its first task settles a doubt about the Specification (§5, finding 1) that Phases 15 and 17 depend on.

## 4. Slow runs and their time

Every figure is an **estimate**, except where it is marked as measured in alpha.1.

| Run | When | Estimate | Basis |
| --- | --- | --- | --- |
| The fast tier (every gate) | each phase | 3 to 4 minutes | measured in alpha.1: 181 to 213 seconds, 341 to 360 tests |
| A real-model smoke in the fast tier | phases 14 and 17 | a few seconds each | the alpha.1 smoke takes 1.2 s warm |
| Quality run against the stored references (S-17 to S-19, S-11, marks) | Phase 19, once | about 40 minutes | measured in alpha.1: 2,345 seconds, 36 minutes of it the 32k prompt |
| S-6 and FR-28 on the prompts of 590 tokens or fewer | Phase 19, once | about 5 minutes | measured in alpha.1: 268 seconds and 15 seconds |
| S-22 on the real model (three conversations, with reuse and cold) | Phase 19, once | 5 to 10 minutes | estimate: short conversations at 15 to 28 tokens/s |
| A real download of `config.json` (about 1 KB) | Phase 19, once | seconds | decision 7 |
| A reference run of the task set (only if decision 1 chooses (b)) | on the owner's go, CPU only, 6 threads | 35 to 45 minutes | the same-weights pass over 30 layers took 38 seconds per stage whatever the token count (alpha.1 §6); about 50 stages (a prompt stage and 48 decode steps) plus compute |
| Benchmarks | none in alpha.2 | | moved to alpha.3 (owner, 2026-12-07) |
| A real `download` of the 14.4 GB model | not planned (decision 7) | 3 to 25 minutes | link speed unknown |

About 1 hour of unattended runs in all, all in Phase 19, each detached with the thermal watcher and stopped if the thermal state reaches serious.

## 5. Status and findings

**Status (2026-12-07).** Draft. `develop` is at `495c7da` (tag `v1.0.0-alpha.1`), and nothing is pushed. This plan was written from the code and the documents; no code has been changed, and nothing has been measured for it. Where a figure below is computed, it says how.

**What the code already has for M2** (read, not run):
- **The engine thread** (`engine/mod.rs`) owns the model and one decoder, takes requests from a queue in arrival order, blocks without polling while idle, and stops a request at its next token when it is cancelled or its receiver is dropped. This is most of the server's engine side (A-2, FR-103, FR-98). It calls `decoder.reset()` at the start of every request, so **no cache is reused today**: each turn does a cold prompt pass.
- **The session** (`chat/session.rs`) renders the whole history each turn, checks the context before computing, and records a turn only when it succeeded. It has a `thinking` option that reaches the renderer, but nothing reads the reasoning out of the reply, and the command line has no `--thinking`.
- **The chat template** renders the thinking flag, a reply's reasoning after the last user message, and drops earlier reasoning as the template does; the 116 stored conversations (S-11) include thinking-on ones and pass.
- **Absent:** the configuration file, `download`, `serve` and the task check, and the dependencies `toml`, `ureq`, `sha2` and `tiny_http` (all named in Specification §15).
- **The cache** is sized by `kv/`: with the CLI's margin of 511 and the engine's cap of 8,192 positions it is about 0.59 GB; at 32,768 positions and margin 1,024 it is 1.091 GB (the alpha.1 figure). Computed here for other choices: 1.72 GB at 32,768 and margin 4,096, 2.56 GB at margin 8,192, 1.22 GB at 8,192 and margin 4,096 (25 sliding layers of 8 heads by 256, 5 global layers of 2 heads by 512, keys and values in 16 bits).

**Findings that shape the plan:**
1. **Specification §7's long rollback looks wrong** (my reading; task 14.2 tests it first). §7 says that when more than a margin has been generated past the new common prefix `p`, the engine recomputes "the last 1,024 positions before `p`" and the global layers' entries make that bounded. A sliding layer recomputing position `j` needs its own keys and values for `j-1023 .. j-1`, which the ring has overwritten, and so on layer by layer: the reach grows by one window for each of the 25 sliding layers. If so, the only exact long rollback is a prompt pass from position 0, and **reuse is exact and cheap only when `L - p` is within the ring margin** (L is the cached length).
2. **Thinking and reuse pull against each other.** The template drops earlier turns' reasoning, so after a thinking turn the next prompt differs from the cache at the start of the reply, and `L - p` is the whole reasoning plus answer, often over 511 or 1,024 tokens. Those turns fall back to the cold pass (correct, not cheap) until the margin is larger (decision 3). A plain (non-thinking) turn rewinds by a few tokens only.
3. **The default context differs from the Requirements:** FR-92 says a default of at least 32,768 tokens (initial); alpha.1's engine caps it at 8,192 (`DEFAULT_CONTEXT_CAP`), and the code records no reason. Decision 2.
4. **The server's hardest requirement is the disconnect:** FR-103 wants a queued or running request dropped when its client goes. `tiny_http` may not show that (task 17.1 decides); the fallback is a small server on `std::net`, which adds no dependency.
5. **S-20 as worded needs a reference run** (the reference library on the same weights answers the same tasks). Computed cost: one layer-major session of the tasks is about 35 to 45 minutes of CPU. Decision 1 offers a cheaper form with no new reference run.
6. **`download` needs no token:** the pinned repositories are public (alpha.1's `oracle/download.py` runs with `token=False`), so the Rust command downloads anonymously. It needs the pin at run time, so `model-pin.toml` is embedded in the binary.
7. **Nothing in M2 needs a benchmark or a new reference.** The marks of Requirements §11 are re-checked once, in Phase 19, with the shipping margin (alpha.1's run used 511; if decision 3 changes the default, that one run uses the new default).

**Phase 14 results (2026-12-07; tiny model `tiny-q40`: window 16, 5 sliding layers and 1 global, ring margin 8; real model for the smoke).**
- **Long-rollback experiment (task 14.2), measured before anything was built.** Cache of 130 tokens, new sequence sharing the first 100, 30 positions given up (more than the margin of 8). The Spec's shortcut (go back to `100 - k`, recompute the `k` positions before the prefix, continue) against a cold pass, largest logit error of the next 12 positions: k = 8: 26.0 (top-token share 0.92); k = 16: 21.6; k = 32: 16.4; k = 80 (five windows, the reach of the sliding layers): 21.6; k = 100 (from position 0): 0, bit-for-bit. So **finding 1 is confirmed**: the shortcut is not exact for any stretch short of the whole prompt. It is worse than it looks, because the recomputed positions read slots that now hold later positions and also overwrite the global layer's correct entries with wrong ones. The long rollback is therefore a prompt pass from position 0 (always exact), and the shortcut is not built (§6, first row). The test is `experiment_recomputing_a_stretch_*` in `crates/oxygen/tests/reuse.rs`; it uses `Decoder::rewind_unchecked` (hidden, for this experiment only).
- **What was built.** `Decoder::rewind(p)` goes back to `p` when no more than `margin` positions are given up (a longer or a forward rewind is refused and changes nothing). The engine keeps the tokens whose keys and values the decoder holds, takes the longest common prefix with each new prompt (at most all but the last prompt position, which has to be computed for the logits), rewinds when `L - p <= margin`, else resets and computes from 0. A request that fails after it began computing clears the cache list; a request refused before computing leaves it alone; a cancelled one keeps the tokens that were really fed. Finish and RunStats carry `reused_tokens`; `--stats` prints it when it is above 0. Defaults: context 32,768 (the cap of 8,192 is gone), margin 1,024.
- **S-22 on the tiny models.** Step by step, a rewind of 0, 1, 5 and 8 positions after the ring has wrapped gives logits bit-for-bit equal to a cold pass; a reused prompt pass is within the S-17 marks of the tiny model (tests/reuse.rs, which prints the figures); greedy and seeded conversations through `Session` reply the same with reuse as after a flush. Negative controls, each seen to change the logits: a cache whose early token differs, a rollback not done, a position off by one, the margin not honoured (the experiment).
- **S-22 on the real model (fast-tier smoke).** 39 positions reused and 3 computed, against a cold pass over all 42: largest logit difference **0.51**, same top token (the tightest alpha.1 mark for the largest error is 14.34, code). The difference is the chunking of the prompt pass (3 against 42 positions), not the reuse. The assertion in `real_model.rs` is the 14.34 mark, which is the owner's decision 2b (no tighter bound); I propose 2.0 for the next release, about four times the measure, if a tighter bound is wanted.
- **A property to know (for Phase 15 and 17).** Even without thinking, a turn gives up the template's empty thought channel (`<|channel>thought\n<channel|>`, about 4 tokens) and the reply as it was written when the history is rendered again. On the tiny test (margin 8) that was past the margin, so a test that wants reuse there uses margin 24. At the real margin of 1,024 a chat turn reuses the cache unless its reply was longer than about 1,020 tokens; after that, and after a thinking turn with a long reasoning, the next turn is a cold pass (correct, slower).

**Phase 15 results (2026-12-07).**
- **What was built.** `chat::Splitter` takes decoded text of any chunk size and gives reasoning and reply pieces (the template's `<|channel>thought\n` ... `<channel|>`), holding back only what could still become a marker; `Session::turn_with_reasoning` routes a thinking turn through it (reasoning to its own callback, the reply to the text callback, both kept in the history, reasoning trimmed as the template renders it); `Session::turn_on` takes the engine as a function, so tests give scripted token sequences. `chat --thinking` sends reasoning to standard error and the reply to standard output. A turn cut inside its thinking is recorded with its reasoning and an empty reply, which the template renders closed (FR-34).
- **`--thinking` is on `chat` only.** Task 15.3 said `chat` and `generate`; `generate` is a raw completion of the prompt text with no template (FR-17), so thinking, which the template switches on in the system turn, has no meaning there. FR-38 names chat. If `generate` should take the template's thinking, that is a new requirement; recommendation: leave it.
- **Thinking and reuse (task 15.4).** On the tiny model a thinking conversation replies the same with reuse as from an empty cache, at margin 8 (every turn a pass from 0: the dropped reasoning and the shortened rendering give up more than the margin) and at margin 64 (turns reuse 36 and 71 positions). The test cannot make the tiny model write a thought, so the scripted turns (tests/thinking.rs) prove the history and the rendering that follow a real reasoning.
- **Not covered:** the real model's thinking was not run (no reference run is allowed in alpha.2). The S-11 thinking conversations of alpha.1 are named by `s11_the_thinking_conversations_*`.

**Phase 16 results (2026-12-07).**
- **Dependencies.** `toml` 0.8, `ureq` 2 and `sha2` 0.10 (and `serde` and `tracing` for the command-line crate, both already in the library's tree), in the **command-line crate only**: the library's tree has no HTTP client (a test checks it). `ureq` brings its TLS and URL crates (about 700 lines of `Cargo.lock`); that is the cost of an HTTPS download with no system library. `ureq` is used in `download.rs` and nowhere else (a test scans the sources).
- **The configuration** (`settings.rs`): keys `model_dir`, `context`, `idle_unload_minutes`, `port`, `statistics`, `thinking` and a `[sampling]` table (`temperature`, `top_k`, `top_p`, `repetition_penalty`, `seed`); an unknown key, a wrong type or a value out of range is one error line with the file, the line number, the line itself and the reason; a missing file given with `--config` is an error and a missing default file is not. The command line overrides the file, the file overrides the defaults; `-v` logs every setting in effect with its source. `idle_unload_minutes` and `port` are read, checked and logged now and used by `serve` in Phase 17. `statistics` and `thinking` can be switched on by the file, and the command line cannot switch them back off (the flags have no negative form); recommendation: add `--no-stats` and `--no-thinking` only if the owner wants it. `max_new_tokens` is not a file key (`generate` requires it on the command line and `chat` has its own default).
- **`download`**: `--dir`, `--check`, `--host` (default `https://huggingface.co`; the files are `<host>/<repo>/resolve/<revision>/<file>`) and `--pin FILE` (default: `model-pin.toml` built into the binary). It fetches the files of the model's own directory (the `.gguf`, `config.json`, `tokenizer.json`, `tokenizer_config.json`, `generation_config.json` and the chat template, 14.4 GB), not the unquantized weights; anonymous (no token, no cookie), to `<file>.part`, resumed with a range request, checked against size and SHA-256, renamed only when it matches; a file that already matches is skipped; a mismatch deletes the `.part` and names the file and both hashes. Tests against a server on 127.0.0.1: a whole run, a second run that fetches nothing, a transfer cut after 1,000,000 bytes and resumed with `Range: bytes=1000000-`, a server that ignores the range, wrong bytes, a 404, `--check` with no connection. `download --check` replaces `scripts/verify-pin.sh` for users of the binary (the script stays).
- **Not tested: a real transfer.** Resuming a large file against the real host's CDN (redirects with a range header) is untested; Phase 19 downloads `config.json` only (decision), so a resume of the 14 GB file is the owner's to try.
- **A defect found and fixed in this phase:** `chat` held the standard-error lock for the whole conversation to write reasoning, and the engine thread's log lines (`-v`) wait for the same lock, so a verbose thinking chat could deadlock; it now writes to standard error without holding the lock. The config tests found it.
- **A missing model** (default path or `--model-dir`) is now an error that says `fetch the pinned model with \`emberly-oxygen download\`` (FR-106).

**Phase 17 results (2026-12-07).**
- **Spike (task 17.1), measured.** `tiny_http` 0.12 on a real socket: the server answers a request with a streaming body of five one-second chunks; the client goes away after 1.5 s. The server went on producing for 3.5 seconds more and `respond` returned `Ok`: there is no way to ask a `Request` whether its client is still there, and a failed write is not reported while it streams. So FR-103's "dropped at once" cannot be met with it, and the server is written on `std::net` (the lead's decision of §7: no new dependency). The spike program was a scratch project, not kept.
- **The server** (`crates/oxygen/src/server/`: `api.rs` the request checks and reply shapes, `http.rs` the little HTTP/1.1 this needs, `mod.rs` the connection handler): binds `127.0.0.1` only, with no setting for another address (a test reads the bound address); one thread per connection (at most 64, then 503); one request per connection, `Connection: close`; `GET /v1/models`; `POST /v1/chat/completions` whole or as server-sent events (a role chunk, deltas in `content` or `reasoning_content`, a last chunk with the finish reason and `usage`, `data: [DONE]`); every refusal is OpenAI's error shape with the field named; chunked request bodies and `Expect: 100-continue` are read. The wait in the queue is the client's time to first byte; a request is queued on the engine's channel at once, in arrival order (A-2).
- **Disconnects.** A handler waiting for its request checks the socket every 50 ms and at every token (a read that returns 0 bytes); when the client is gone it sets the request's cancel flag. The engine now skips a request whose flag is set before its turn (not computed, cache untouched; a test counts the computed requests) and stops a running one at its next token. Measured through the tests: six long requests queued, a client behind them leaves, and exactly the six were computed. A client that only half-closes its sending end while it waits is taken as gone too (curl, browsers and the OpenAI libraries do not do that). While a request waits, the handler wakes every 50 ms, and with no connection nothing runs: the accept thread blocks.
- **One session (FR-104).** The server has no session object: each request carries the whole conversation, the engine's cache is reused by Phase 14's prefix rule, and `x_oxygen.prompt_tokens_reused` says how much. A test: the second request of a conversation reuses part of the prompt and returns the same text, for a seeded sampled request, as after an unrelated request that emptied the match (S-22).
- **Idle unload (FR-98).** The engine thread waits with `recv_timeout(period)` while loaded, drops the decoder, the weights and the GPU objects when the period passes, then blocks on `recv()` with no timer; the next request loads the model again, is served at once and reports the load time (`Finish.load_time`, `--stats`, `x_oxygen.load_time_s`). Tests on the tiny model: unload after the period, the same reply after reload, no unload between requests closer than the period, no unload without a period, a request cancelled before its turn, and almost no CPU idle with the timer or after the unload (0.0001 s over two seconds). **On the real model** (fast-tier smoke): footprint 451 MiB loaded, 54 MiB after the unload, and the reload took 38 ms (the file was still in the system's cache; a cold reload reads the file again, which is not measured here).
- **`serve`**: `--port` (0 takes a free one), `--idle-unload MINUTES` (0 never), `--context`, `--stats`, `--thinking`, `--model-dir`, `--config`, `-v`; the settings in effect are logged with their sources; the line `listening on http://127.0.0.1:PORT` goes to standard error, standard output is empty. Binary tests: the reply equals `chat`'s text, the log level changes no byte and `--stats` only adds `x_oxygen` (S-8), the port and idle period and defaults come from the file and the command line wins, a port in use and a bad file value are errors.
- **A harness finding, not a defect of the server:** a server whose standard error is closed fails inside its logging when it next logs; the tests keep the pipe drained.

**Phase 19 results (2026-12-07).**
- **Quality run (task 19.2):** `quality --marks alpha1` on the real model with margin 1,024 (the harness margins in `quality_real.rs` and `sweep_real.rs` moved from 511 to the shipping 1,024): RESULT PASS, 57 passed, 0 failed, 1 not run (S-6 on the 32k prompt, as agreed); 2,426 seconds. Every table figure equals alpha.1's. Reports: `docs/references/alpha2-quality-report.txt`, `alpha2-sweep-s6-fr28.txt`, `alpha2-scorecard.txt`. The scorecard's "not run in alpha.1" wording is hard-coded and now stale.
- **S-22 on the real model (task 19.3, `tests/reuse_real.rs`, ignored):** nine replies equal with and without reuse; logits of reused against cold within the marks (English 105 positions, error 2.81 largest; Thai 192, 1.62; thinking 409, 5.35). The first run failed on a wrong expectation in the test (the first turn can reuse up to 4 tokens of the previous conversation); corrected, second run passed. Reuse saved 16/46, 42/113, 19/105, 101/182, 24/40 and 40/57 prompt tokens on turns 2 and 3; the previous reply and the empty thought channel are recomputed every turn (alpha.3: a batch prefill after each turn).
- **Download (task 19.3):** real `config.json` fetched, size and SHA-256 equal the pin; resume of the 14 GB file against the real host not tried.
- **Release note and README written; version 1.0.0-alpha.2.** Pins verified with `scripts/verify-pin.sh`. Not merged, not tagged: the owner reviews.

## 6. Upstream feedback

Recorded for the upstream owner, who absorbs it at the next bump; rows are added as they are found. This section is a permanent record. The alpha.1 plan's §6 holds the earlier rows, which stand until the owner absorbs them.

| Found in | Finding | Proposed wording |
| --- | --- | --- |
| Drafting (Spec §7, FR-93) | The long rollback ("recompute the last 1,024 positions before `p`") does not look exact for sliding layers (finding 1). **Confirmed** by the experiment of task 14.2 (§5, Phase 14): every stretch short of the whole prompt gave a largest logit error of 16 to 26 on the tiny model. | §7 says: a turn resumes at `p` when `L - p` is within the ring margin; otherwise the engine recomputes from position 0. Reuse is then exact and cheap for the common turn and a cold pass after a long rollback. |
| Drafting (FR-92, Spec §3.2) | The default context is at least 32,768 in FR-92 and 8,192 in the alpha.1 engine. | Per decision 2: either the engine default becomes 32,768 or FR-92's default is stated as the engine's measured choice. |
| Drafting (Spec §13, C-1, §8.2) | §8.2 turns `x_oxygen` statistics on by "the server's statistics setting", but C-1 and §13 do not list it, nor the sampling defaults, and nothing says what an unknown key or a preset key before M3 does. | §13 lists the statistics setting; an unknown key is an error naming it and the file (FR-30's reason); preset keys are accepted from M3. |
| Drafting (FR-102, Spec §11) | FR-102 gives "a short program that must run" as an example; §11 chooses "what does this code print" so the harness needs no interpreter (FR-7). The reference side of S-20 needs a reference run of the task set. | FR-102 can say the code tasks ask what a program prints; and S-20 can be worded as a share against known answers (decision 1). |
| Drafting (S-22, S-17) | S-22 says reuse's logits are "within S-17's logit bound", but S-17's bound is per prompt category and set as a mark for the engine against the same weights, far looser than the noise between a reused and a cold run of the same engine. | The owner chose S-17\'s per-category marks as S-22\'s bound (2026-12-07); S-22 can say "within the marks of S-17 for the category of the conversation". |
| Drafting (FR-106, Spec §4, §15) | `download` needs the pin at run time, the host's address, whether it resumes, and what "published sizes and hashes" means (the large files' SHA-256 from the host, the small files' git blob IDs: alpha.1's `model-pin.toml` records both). | §4 or §15 say the pin is built into the binary, the download is anonymous, resumes a partial file by a range request and renames it only when its size and hash match. |
| Drafting (Spec §8.2) | §8.2 does not give the error body, the status codes, what other paths return, a request size limit, whether `usage` appears in a non-streamed reply, or what a `thinking` field does to reuse (it changes the system turn, so the prefix, so a cold pass). | §8.2 can state OpenAI's error shape, 404 for other paths, a request limit (initial 1 MB), `usage` in every reply, and that a changed `thinking` is a new conversation. |
| Phase 17 (Spec §15, §8.2) | **`tiny_http` cannot see a client that disconnected** (task 17.1, measured: §5, Phase 17), so the server is written on `std::net` and `tiny_http` is not a dependency. | §15 drops `tiny_http` from the list; §8.2 says the server is the project's own, on the loopback address, one request per connection, `Connection: close`. |
| Phase 17 (Spec §8.2, §13) | Details the Specification leaves open and alpha.2 chose: `model` is accepted with any string and the reply names the served model; `usage` is in every reply and in the last streamed chunk; `stream_options.include_usage` is accepted; the seed of a sampled request that gave none is returned in the `X-Oxygen-Seed` header and in `x_oxygen.seed`; `reasoning_content` is present only with thinking on; a request body over 1 MiB is a 413; `/v1/models` and `/v1/chat/completions` are the only paths (404 otherwise, 405 for the wrong method); the file's `[sampling]` values are the defaults of requests that give none. | State these in §8.2 and §13. |

## 7. Open Questions

Each named its resolver. **All eight were resolved on 2026-12-07** (the owner answered "1a, 2b, 3b" to the lead's three questions; the lead decided the rest as the plan\'s recommendations, as delegated), so the section is a record. The original options and their reasons are in the draft, commit `8c819eb`.

### Resolved

- **1. How S-20 is measured (owner, 2026-12-07): option (a).** The engine is scored against known answers with no reference run. Because of decision 8 it is not built in alpha.2.
- **2. Default context (lead, 2026-12-07): option (b), 32,768** (FR-92). The engine\'s `DEFAULT_CONTEXT_CAP` of 8,192 is removed (task 14.3).
- **3. Ring margin (lead, 2026-12-07): option (b), 1,024** (Specification §3.2, §7), in the engine and the command line (today 511). The cache is 1.091 GB at 32,768 positions. The one quality run (Phase 19) therefore uses margin 1,024, not the 511 of alpha.1\'s run.
- **4. S-22\'s logit bound (owner, 2026-12-07): option (b), S-17\'s existing per-category marks.** No tighter bound is proposed; the tests record the measured difference in §5 for the record.
- **5. Setting defaults (lead): the Specification\'s:** port 8484, idle unload after 15 minutes, `x_oxygen` statistics off, thinking off.
- **6. A server of our own (lead): allowed** if task 17.1 shows `tiny_http` cannot see a disconnect; no new dependency.
- **7. The real `download` check (lead): `config.json` only,** into a scratch directory in Phase 19; the 14.4 GB model is not downloaded.
- **8. Scope (owner, 2026-12-07): option (b).** **Phase 18 (the task check, S-20, FR-102) moves to alpha.3** and alpha.2 has no task check. Phase 18 below and its to-do file stay as the alpha.3 starting point, marked as not built. Effort for alpha.2 becomes about 36 to 54 agent-hours.
- **Phase numbers (lead): 14 to 19 kept,** with 18 not built in this release.

**Still open:** nothing for the owner. Questions that come up in the build go to §6 and here with a recommendation, and the recommended option is taken.

## 8. Requirement coverage

| In M2 | IDs | Phase |
| --- | --- | --- |
| A turn computes only what is new | FR-93, FR-104, FR-35, FR-36, S-22 | 14, 17, 19 |
| Thinking mode | FR-96, FR-38 | 15, 17 |
| Settings and download | C-1, FR-105, FR-106, FR-89 | 16, 17 |
| The HTTP API | FR-103, FR-104, FR-105, FR-90, FR-30, A-2, HC-5 | 17 |
| Idle behaviour and unloading | FR-98 | 17 |
| The task check | FR-102, S-20 | moved to alpha.3 (owner, 2026-12-07) |
| Quality kept | S-17 to S-19, S-11, S-6, FR-28, S-8 | 17, 19 |
| Not in alpha.2 | FR-102, S-20 (alpha.3), FR-94, FR-95, FR-97, S-21, HC-6's presets, FR-100 and the benchmarks (alpha.3), the sustained check (before 1.0.0) | alpha.3 and later |
