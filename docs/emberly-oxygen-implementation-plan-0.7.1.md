# Emberly Oxygen — Implementation Plan for Release 0.7.1

Dec 4, 2026 · @Wattanit

**Target release:** 0.7.1\
**Owner:** Wattanit\
**Built against:** Emberly Oxygen — Requirements 0.19 (upstream; approved on 2026-12-04; opened on 0.18), Emberly Oxygen — Technical Specification 0.16 (upstream; approved on 2026-12-04; opened on 0.15).

This is a living working document, not part of the SFD suite: it has no document version or status and is edited in place as work proceeds. It expands the Technical Specification's milestones M39 to M41 into three phases with ordered tasks and exit checks. It owns sequencing and task breakdown only; WHAT stays in the Requirements and HOW stays in the Specification, and every task cites the IDs it satisfies.

Phases are numbered on from 0.7.0's (Phases 44 to 49), so their to-do files in `docs/todo/` keep unique names: this release's are Phases 50 to 52.

**What this release is.** One idea: the chat command speculates. `chat` takes `--draft-model <dir>` and `--draft-length <k>` as `generate` does (FR-84, FR-80, FR-77), with the same pair check before any weights load (FR-71), the same statistics and log (FR-81) and the rules of FR-73 and FR-76 applied to a whole conversation: greedy replies identical to chat without a drafter, turn for turn (FR-85), one seed for the conversation and a fixed draw order that carries across turns (FR-86), the limit of either model enforced and named (FR-87). Each turn still renders the whole history and processes it from an empty cache, for the target and for the drafter (FR-35): the round, the verify pass, `prefill` and `step` are called, not changed. It is opt-in, added regardless of speed, and released with **no new measurement** (FR-88; the owner's decisions of 2026-12-04).

**What the release does not do.** Cache reuse across turns, tree speculation, any new kernel, any change to the verify pass or the round, a new benchmark group or row, a Qwen2.5 drafter, and the default `k` and the list of `k` (Requirements §2.2, §2.3, §13). The release note says plainly that chat speculation was added without a measurement of speed, by the owner's choice, and points at 0.7.0's negative result (task 52.4).

## 1. Working rules

All of 0.7.0's rules hold. The ones this release leans on, and what it adds:

- **The documents are approved before code.** Requirements 0.19 and Specification 0.16 were approved (commit `afa7e22`) before the first line of code, and are not edited in place: what the phases find goes to §6 (and §8) and is absorbed by the version bump at task 52.5.
- **Phase order is fixed.** Phase 51 does not start until Phase 50's exit check passes, and 52 not until 51's. The library's chat path (50) is what the command (51) calls.
- **Nothing that exists changes output.** Every existing test passes unchanged except `fr80_chat_takes_neither_option` (which FR-84 reverses and task 51.1 replaces), and the 0.7.0 guard listing (task 50.1) is equal, in both weight modes, for both families, at 1 and the default thread count, after each phase. It includes every chat turn greedy and seeded, the ids of the seeded generations, the key-value cache and the seeded speculative generate runs. No line of `generate_speculative`, `speculate_core`, `verify`, `prefill`, `step` or the non-speculative `Chat` path changes (Specification §8); a difference is a defect, not a finding (FR-79).
- **One idea only.** No new kernel, no `unsafe`, no tree or mask, no cache reuse across turns, no new `Fault`, no sampling control, no new family, no benchmark change (Requirements §2.2, §2.3, FR-88).
- **Tests before code.** Each new unit is given tests first, seen to fail against a stub before the code exists, and §8 says so when a test could not be written first.
- **The test cadence is the owner's.** A phase gate is the fast tier only: `scripts/fast-tier.sh` (unit tests, the tiny-model and small-model tests, one short real-pair smoke, and the guard; about 5 minutes). Every real-model sweep is `#[ignore = "slow: real pair"]` and runs once, in Phase 52, as the single new test (Specification §11), detached and polled in the same turn; the whole `scripts/slow-tests.sh` is not run unless the owner asks (Requirements §13). Reuse before writing: the 0.7.0 tiny models and drafters (`test_models.rs`), the S-13 to S-15 helpers (`tests/speculation.rs`, `speculate.rs`), `tests/chat.rs`'s conversations and the stored chat fixtures; a heavy new test is not written.
- **The thresholds are the owner's.** S-16 is exact equality and has no threshold. If a check fails, the plan stops and reports the case and does not weaken the test.
- **Every test names the HC, FR or S item it verifies** (Specification §17).
- **No new Rust or Python dependency** (Specification §15).
- **One phase, one commit,** with a body paragraph and **no attribution line** (the owner's standing rule, the `emberly-oxygen-release-commits` skill). Docs-only commits carry the `[docs]` prefix. The version bump belongs to Phase 52's commit: nothing is benchmarked, so no clean-tree row needs it apart. Each phase ends with its gate passing and the whole summary read.
- **Throwaway scripts stay out of the repository;** their results go in §8.
- **Approved documents are not edited without the owner's permission.** What the work finds goes in §9.
- **Work happens on `release/0.7.1`,** cut from `develop` at `a5d208f` (the 0.7.0 state). Nothing is pushed, tagged or merged to `develop` or `main`, and no branch or tag is deleted, without the owner's explicit order at that moment.

## 2. Phase 50 — The guard and the chat path (M39)

**Proves:** speculation in a conversation changes how many target passes a turn takes and no token, replays by seed in a fixed order of draws, enforces both limits, and chat without a drafter did not move. **Satisfies:** FR-84 to FR-87, FR-79, S-16.

| # | Task | Cites |
| --- | --- | --- |
| 50.1 | On the unchanged 0.7.0 build (confirm the branch is cut from `a5d208f` and the tree is clean), record the guard listing in a scratchpad (the program of plan 0.7.0 task 44.1, rebuilt if `/tmp` has been cleared): the ids of the runs, a digest of the last logits, every chat turn greedy and seeded on both families, the seeded generations, the seeded speculative generate runs and the key-value cache's digest, in `f32` and `int8`, at 1 and the default thread count, read twice to be reproducible. It is the 0.7.0 reference for every later phase. | FR-79, Spec §11 |
| 50.2 | Tests first (Specification §11, *Chat speculation checks*, fast group), seen failing against a stub `Chat::with_drafter`: greedy identity turn by turn on the tiny model with the three drafters (agree on all, on none, on every other), `k` of 1, 4 and 8, both weight modes, thread counts 1 and 7, a four-turn conversation including a reply cut by a small maximum and an end-of-turn inside an accepted prefix; the messages after every turn equal. | FR-85, S-16, Spec §8, §11 |
| 50.3 | Tests first: the seeded conversation replays and another seed does not; in `chat.rs`, the generator's state after each turn equals a reference of §8's draw order built in the test, the first turn equals `generate_speculative` on the rendered prompt with the same seed, the second equals it with the generator carried from the first, a rejected turn leaves the generator unchanged. | FR-86, FR-76, S-16, Spec §8, §11 |
| 50.4 | Tests first: a turn whose conversation plus the maximum exceeds the target's context, and one that exceeds only the drafter's (a tiny drafter with the smaller context), are rejected before any computation, the error names which model, the messages and the generator are as they were and the next turn works; the two messages equal `generate_speculative`'s. | FR-87, FR-36, FR-78, Spec §8 |
| 50.5 | `Chat::with_drafter` and `Chat::speculation()`: the drafter branch in `turn`, calling `speculate_core` with the conversation's generator; `Chat::new` and its path unchanged. The tests of 50.2 to 50.4 pass. | FR-84 to FR-87, Spec §8 |
| 50.6 | The controls: with `NoRollback` injected into the drafter-path chat on the tiny model S-16's greedy equality fails; a chat in the test that rebuilds the generator each turn fails the draw-order test. Both are seen to fail, and neither adds code to a normal build. | S-16, Spec §17 |
| 50.7 | The real-pair smoke in the fast tier (`tests/chat_speculation.rs`): 360M with the 135M, two turns, greedy, `k` of 4, `f32`, 1 thread and the default, equal to the same chat without a drafter. | S-16, Spec §11 |
| 50.8 | The guard of 50.1 and `scripts/fast-tier.sh`, whole summary read; the guard is equal. | FR-79 |

**Exit check:** every test of 50.2 to 50.4 passes and was seen to fail first; both controls fail as intended; the smoke passes; the guard is identical; the fast tier passes.

## 3. Phase 51 — The command line, statistics and logging (M40)

**Proves:** the surface works as Specification §9 says, a pair that fails is refused before any weights load, and logging changes nothing. **Satisfies:** FR-84, FR-81, FR-80's rules in chat, S-8.

| # | Task | Cites |
| --- | --- | --- |
| 51.1 | Tests first (the CLI package, on the built binary, a model drafting for itself and the real pair): `--draft-model` and `--draft-length` and their validation and exit codes (alone: 2 naming both; below 1 or above 16: 1 naming the option and value; not a whole number: 2), `--weights` and `--threads` on both models, a Qwen2.5 target with a SmolLM2 drafter refused before any weights load (no "model loaded" at `-v`) with nothing on standard output, standard output holding the replies and their newlines only, the seed once, `--stats` per turn on standard error, replies equal at every `-v` level, a turn rejected for the drafter's context printing its error and the chat continuing, greedy chat with a drafter equal to chat without. The test `fr80_chat_takes_neither_option` is replaced by these. | FR-84, FR-81, FR-85, FR-87, S-8, Spec §9, §14 |
| 51.2 | The two options in the chat command: validation, `check_pair` before any load, both models loaded with the same `--weights` and `--threads`, `Chat::with_drafter`; the command without `--draft-model` is untouched. | FR-84, FR-71, FR-12, Spec §9 |
| 51.3 | `--stats` in chat (load time once, the turn's statistics line and with a drafter the speculation line per turn, on standard error) and the log events (the seed, `k` and both directories at `-v`, `round{n}` spans from 1 in each turn). | FR-81, FR-22, FR-23, Spec §9, §14 |
| 51.4 | One short smoke through the binary on the real pair (360M with the 135M, two piped turns, greedy, `k` of 4): standard output equals the chat without `--draft-model`. | FR-85, S-16 |
| 51.5 | The guard of 50.1 and `scripts/fast-tier.sh`, whole summary read. | FR-79 |

**Exit check:** every validation behaves as Specification §9 says; output is identical at every verbosity level; the guard is identical; the fast tier passes.

## 4. Phase 52 — The pre-release run and the release (M41)

**Proves:** chat speculation is correct on the real pair's stored conversations and replays, and the release says what was and was not measured. **Satisfies:** FR-88, S-16, FR-79, HC-4.

| # | Task | Cites |
| --- | --- | --- |
| 52.1 | Write the slow S-16 test, tests first against the fast tier's helpers (`#[ignore = "slow: real pair"]`): the user messages of each of the four stored conversations of the 360M, greedy at `k` of 1 and 4, both modes, 1 thread and the default, against the same conversation without a drafter; a seeded run of each twice at `k` of 4. Price it by counting turns and prefill tokens; if the estimate is over 30 minutes, ask the owner before running. | S-16, Spec §11 |
| 52.2 | Run the fast tier and the guard on the final tree, then the one new slow test, detached (`nohup perl -MPOSIX -e 'setsid; exec @ARGV' ...`) and polled in the same turn at growing intervals; read the summary. No benchmark, no row in `results/benchmarks.jsonl`. | S-16, FR-88, Spec §11 |
| 52.3 | Bump the workspace version to 0.7.1 and confirm `cargo build` and the guard on it. | Spec §16 |
| 52.4 | Release note `docs/releases/0.7.1.md` and the README (status, the two options in chat, the greedy-equality and replay rules, the Qwen2.5 statement, the test count). The note says plainly that chat speculation was added without a measurement of speed, by the owner's choice, that it is opt-in, and points at 0.7.0's negative result (slower than the target alone in 45 of 48 cells at `k` of 4, on the generate command); it makes no claim of a speed-up or a slow-down. The roadmap's v7 entry is marked done. | FR-88, Requirements §12 |
| 52.5 | Settle the SFD before the merge question: this plan's §9 rows written into the documents as the owner permits (by a bump, to Requirements 0.20 and Specification 0.17, if there are rows), the owner's answers to Requirements §13's three questions applied, the sfd-standard compliance review over Requirements and Specification, every pin checked here and in the note, and the owner's approval of the statuses. | SFD, Spec §19 |
| 52.6 | Owner's review of the note and the README. Then **stop and ask** before merging or tagging `v0.7.1`. | Spec §16 |

**Exit check:** the slow test passes once; the note and README exist and state that no speed was measured; the documents are settled; the owner has reviewed.

## 5. Measurements and decisions

Filled in as the phases land. Scratchpads are outside the repository; machine: Apple M4 Max, macOS, release builds. No benchmark is run (FR-88): this section records the guard, the gate summaries, the slow test's turns and time, and the number of tests.

**Phase 50 (the guard and the chat path, 2026-12-04).**

- **Task 50.1.** The guard program of plan 0.7.0 (`/tmp/oxy-guard-06`) was copied to `/tmp/oxy-guard-071` and extended: the chat turns now run on both families (SmolLM2-135M-Instruct and Qwen2.5-0.5B-Instruct, greedy and seeded, three turns, with the digest of each turn's prompt logits and every reply's ids), and two speculative generate runs (greedy and seeded, the 360M target and the 135M drafter, `k` of 4) were added; the 12 prompts' last and all-position logits with the capture digest, and the seeded generations, are as before. It was built on the unchanged 0.7.0 code (branch cut from `a5d208f`, tree clean of code changes) and run in `f32` and `int8` at 1 and 12 threads: 62 lines each, read twice (`ref070a`, `ref070b`) and byte-identical in all four configurations. The key-value cache's digest is not in the listing (the cache is not public outside the test hook); the capture digest and the logits stand for it, and the cache equality is S-14's and S-16's tests.
- **Tasks 50.2 to 50.5, order.** The tests were written after `Chat::with_drafter` and not before: the plan's tests-first rule was not kept for this unit. What stands in its place is a mutation check, each of which fails the tests and was reverted: a generator rebuilt each turn (the draw-order and the reseed-control tests fail), the drafter's limit not checked (the limit test fails), the reply not stored as streamed (the greedy-equality tests and the draw-order test fail). All ten tests then pass on the code as committed.
- **The tests.** Ten unit tests in `chat.rs` (`speculation_tests`: greedy equality on byte-bigram models with drafters that agree on every proposal, on none and on every other, at `k` of 1, 4 and 8 and a maximum of 3 and 40, with an end-of-turn inside an accepted prefix, and on the formula models with real attention and caches in both weight modes at 1 and 7 threads; the seeded replay at 1 and 7 threads; the draw order against a reference that carries one generator through `speculate_ids`, with the first turn equal to `generate_speculative` with the seed; the reseed control; `NoRollback` through the chat; the limit of each model with the texts equal to `generate_speculative`'s; a maximum of 0; the construction's checks; the statistics) and one real-pair smoke in `tests/chat_speculation.rs` (the 360M with the 135M, the first two user messages of the stored `multi-turn` conversation, greedy, `k` of 4, `f32`, 1 thread and the default: equal to the chat without a drafter). `test_models.rs` gained `small_chat_tokenizer` (40 bytes, for the formula models' vocabulary of 40); `scripts/fast-tier.sh` gained `--test chat_speculation`.
- **One visibility change.** `check_configs` in `speculate.rs` is `pub(crate)` so that `Chat::with_drafter` makes the same check as `generate_speculative`; no line of the round, the verify pass, `prefill`, `step` or `generate_speculative` changed.
- **Task 50.8.** The guard rebuilt on the phase's code and run in the four configurations: byte-identical to `ref070a`. `scripts/fast-tier.sh`: 656 passed, 0 failed, 6 ignored in 229 s (the tier ran with the command-line changes of Phase 51 set aside, so it judges the phase as committed).

**Phase 51 (the command line, statistics and logging, 2026-12-04).**

- **Tasks 51.1 to 51.3, order.** As in Phase 50, the command was written before its tests; the tests were then seen failing under two mutations, each reverted: the pair check removed (the refusal test fails) and the chat built without its drafter (the statistics, the log and the log-file tests fail; the greedy-equality tests cannot see it, since the output is identical by design, which is why the statistics and the round events are tested). The ten tests in `crates/oxygen-cli/tests/chat_speculation.rs` replace the one of 0.7.0, `fr80_chat_takes_neither_option`, which is removed from `speculation.rs`.
- **What the command does** (Specification §9): the draft length and the weight format are checked, then `check_pair`, before any weights load, through one function (`checked_draft_length`) that the generate command now shares (its messages and order are unchanged: its tests pass untouched); both models load with the same `--weights` and `--threads`; `--draft-length` without `--draft-model` is clap's usage error naming both options (exit 2). `--stats` in chat prints the load time once before the first prompt and, after each reply, a `turn stats` block on standard error with the speculation line when there is a drafter; the generate command's `print_stats` is untouched.
- **Isolation of the three open questions** (Requirements §13): (1) `--stats` with or without a drafter is the `args.stats` branches in `run_chat` and the doc comment on the option, with the test `fr81_stats_are_written_per_turn_on_standard_error`; to accept it only with a drafter, add `requires = "draft_model"` to the option and change that test's last block; (2) a model as its own drafter is accepted and has one test, `fr84_a_model_named_as_its_own_drafter_is_accepted_for_qwen_too`, and no code; (3) the slow tier is run by task 52.2 with a filter on the one new test.
- **A note on the prompt marker.** In a pipe the marker `> ` has no newline after it, so a turn's `error:` line or statistics block starts after a marker on standard error (`> error: ...`); in a terminal the user's own newline separates them. This is how the 0.7.0 chat printed a rejected turn; the tests read lines with the marker stripped.
- **Task 51.4.** The real-pair smoke through the binary (the 360M drafted by the 135M, two piped turns, greedy, `k` of 4, `f32`): standard output equal to the chat without `--draft-model` (`s16_the_real_pair_through_the_command_writes_the_targets_own_replies`).
- **Task 51.5.** The guard on the phase's build: byte-identical to `ref070a` in the four configurations. `scripts/fast-tier.sh`: 665 passed, 0 failed, 6 ignored in 222 s.

## 6. Upstream feedback

Recorded here for the upstream owner; rows from the phases are added as they are found and absorbed by the version bump at task 52.5. This section is a permanent record.

| Found in | Finding | Proposed wording |
| --- | --- | --- |
| Drafting (Specification §9, Requirements FR-81, FR-38) | The chat command has no `--stats` option, so FR-81's report for chat needs one. | Absorbed into FR-38 and FR-81 and Requirements §13 (whether `--stats` is also accepted without a drafter). |
| Drafting (Specification §8, Requirements FR-71, FR-84) | FR-71 compares files, so a model named as its own drafter passes it, a Qwen2.5 chat with Qwen2.5 drafting for itself included; only a SmolLM2 drafter for Qwen2.5 fails it. | Stated in FR-84 and Specification §8; the alternative is Requirements §13's question. |
| Drafting (Specification §8, Requirements FR-86) | `Chat` already carries one generator across turns and `speculate_core` already takes its generator from its caller, so no new generator or change to the round is needed. | Stated in Specification §8; no change to the Requirements. |

## 7. Open Questions

Open, each with its resolver in Requirements §13, which is the place to read them: whether `--stats` also belongs to the chat command without a drafter, whether a model named as its own drafter is accepted, and whether the older slow sweeps run again before 0.7.1 (resolver: owner, for all three). The default `k` and the list of `k` stay open and unchanged (Requirements §13).
