# Phase 30 — Pre-release run, the short three-engine table, and release: To-do

Working checklist for Phase 30 of the [alpha.4 implementation plan](../emberly-oxygen-implementation-plan-1.0.0-alpha.4.md) (M4). Tick items as they land; one phase is one commit, tests first.

Proves: alpha.4 meets the alpha.4 marks, reads well, repeats on the same build, and is measured once more against llama.cpp and MLX with the same harness.

Satisfies: S-6, S-17, S-18, S-20, S-21, S-22, S-11, FR-28, FR-8, FR-9, FR-10, FR-100, S-7, Req §11, §12.

Out of scope: The sustained 30-minute chat (once, before 1.0.0); new reference runs; S-6 on the 32k prompt unless the faster prompt pass makes it a matter of minutes.

Effort: 6 to 9, plus 2 to 3 unattended agent-hours. Gate: the fast tier only.

## 30.1

- [x] Fast tier on the final tree; a clean `git status`; the code frozen at one commit for the benchmark. Cites: Spec §17. Full text: the plan's task 30.1.

## 30.2

- [x] One quality run against the stored references under the alpha.4 marks (`scripts/quality.sh real`, `--marks alpha4`, with the task check), once, detached with the thermal watcher; S-6 and FR-28 on the short prompts (the 32k one only if the time is minutes); S-22 (`reuse_real`) and S-21 (`comfort_real`) on the real model. A failure is investigated with the divergence report; no mark is moved to make a release pass. Cites: S-17 to S-22, S-11, S-6, FR-28. Full text: the plan's task 30.2.

## 30.3

- [x] The spot-check chats on the real model (`scripts/spot-chats.sh`), speculation on and off if it shipped, written to `docs/references/alpha4-spot-chats.md`, for the lead and the owner to read, with the S-20 task check (40 tasks, 95%). Cites: Req §11. Full text: the plan's task 30.3.

## 30.4

- [x] The short three-engine table: the alpha.3 harness unchanged (ours through `serve` with `--no-reuse`, llama.cpp with `--no-cache-prompt`, MLX with the cache flushed before each request, the community 4-bit build), one warm-up and three recorded runs, the short chat and the 8,000-token prompt, from a clean committed tree, after a cool-down and with the thermal watcher; the rows appended once after the checks of the benchmark-runs skill. The baselines are measured again in the same session, not copied from alpha.3. Stated against alpha.3 and against both baselines in the same units. Cites: FR-8, FR-9, FR-10, FR-100, S-7. Full text: the plan's task 30.4.

## 30.5

- [x] Release note `docs/releases/1.0.0-alpha.4.md`, README, version 1.0.0-alpha.4: what changed, what was measured and against what, what was learned (each lever's result, the speculation result either way), and plainly what is not shown. Pins checked (`scripts/verify-pin.sh`). The §6 rows listed for the owner's bump. Stop for the owner's review; no merge or tag. Cites: Req §12. Full text: the plan's task 30.5.

Exit check: The marks pass; the spot-check chats and the table are written; the rows are in `results/benchmarks.jsonl` from a clean tree; the note and README exist; the lead has reviewed.
