# Phase 25 — Pre-release run, the one full benchmark, and release: To-do

Working checklist for Phase 25 of the [alpha.3 implementation plan](../emberly-oxygen-implementation-plan-1.0.0-alpha.3.md) (M3). Tick items as they land; one phase is one commit, tests first.

Proves: alpha.3 passes the alpha.1 marks again with the faster kernels, reuse covers the whole history, every preset gives the same tokens, the task check has its first measurement, and the three engines are measured once, against alpha.1's figures.

Satisfies: S-17 to S-22, S-11, S-6, FR-28, FR-8, FR-9, FR-10, FR-100, S-7, HC-4, Req §11, §12, Spec §12, §17.

Out of scope: the sustained 30-minute chat (before 1.0.0), new reference runs, S-6 on the 32k prompt unless cheap.

Effort: 6 to 9, plus 3 to 4 hours unattended agent-hours. Gate: the fast tier only.

## 25.1

- [x] Fast tier on the final tree; a clean `git status`; the code frozen at one commit for the benchmark. Cites: Spec §17. Full text: the plan's task 25.1.

## 25.2

- [x] One quality run against the stored references (`scripts/quality.sh real`, `--marks alpha1`), once, detached with the thermal watcher, and S-6 and FR-28 on the short prompts. A failure is investigated with the divergence report (FR-6); no mark is weakened and no rule is added. This is the check the new kernels have not had except through the kernel guard; if a figure moved, the kernel guard's history in §5 says where to look. Cites: S-17 to S-19, S-11, S-6, FR-28, HC-4. Full text: the plan's task 25.2.

## 25.3

- [x] On the real model: S-22 (the alpha.2 `reuse_real` test, now reusing the whole history), S-21 (every preset gives `balanced`'s tokens on five prompts), and the task check (Phase 18). Shares and failures to §5. Cites: S-22, S-21, S-20. Full text: the plan's task 25.3.

## 25.4

- [x] The one full benchmark, once, from a clean committed tree at the frozen commit: our engine through `serve` and the baselines through their servers, so one client measures all three (Spec §12; the in-process driver of alpha.1 goes); `llama-server` on the same GGUF and `mlx_lm.server` on the closest conversion; the short chat and the long-prompt turn; one warm-up and three runs each, the median and spread (S-7); cool-down between engines; the thermal watcher; power source and starting state recorded. The rows are appended once, after the checks of the benchmark-runs skill (no disturbed row; a disturbed run is repeated whole). Time to first token, prompt and generation speed, package power, energy per token, thermal state, peak memory. The result is stated against llama.cpp and MLX in the same units as alpha.1's quick figures. Cites: FR-8, FR-9, FR-10, FR-100, S-7. Full text: the plan's task 25.4.

## 25.5

- [x] Release note `docs/releases/1.0.0-alpha.3.md`, README, version 1.0.0-alpha.3: what changed, what was measured and against what, what was learned (the 15.5 against 28 answer, the profile, each lever's result), and plainly what is not shown (no sustained chat; the presets' values are initial). Cites: Req §12. Full text: the plan's task 25.5.

## 25.6

- [x] Settle the SFD: list the §6 rows for the owner's bump (Spec §7 long rollback is a pass from 0; S-21 and S-20 wording; the others of §6), check the pins (`scripts/verify-pin.sh`). Owner's review, then stop and ask before merging or tagging `v1.0.0-alpha.3`. Cites: SFD, Spec §16, §19. Full text: the plan's task 25.6.

Exit check: The marks pass; S-22, S-21 and the task check have results; the benchmark rows are in `results/benchmarks.jsonl` from a clean tree; the note and README exist; the owner has reviewed.
