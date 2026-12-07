# Phase 26 — Re-baseline: the quality bar for a speed release: To-do

Working checklist for Phase 26 of the [alpha.4 implementation plan](../emberly-oxygen-implementation-plan-1.0.0-alpha.4.md) (M4). Tick items as they land; one phase is one commit, tests first.

Proves: The quality bar says "readable and usable" instead of "the same to the digit": the task check stays at 95%, English and Thai top-token agreement have looser floors, spot-check chats can be read, and same-build repeatability (S-6, FR-28) is kept. The guard in the fast tier and the harness use the new marks, so the kernel phases can change the order of every sum.

Satisfies: S-17, S-18, S-20, S-6, FR-28, Req §11, Spec §11, §17.

Out of scope: Any kernel change (phases 27 and 28); new reference runs (none, ever, in this release).

Effort (wall-clock): see the plan's §2. Gate: the fast tier only.

## 26.1

- [x] Tests first: `Marks::alpha4()` holds the proposed floors of §7 (decision 1) and the unchanged non-share marks of alpha.1; scoring a stored report (`alpha3-quality-report.txt`) against it passes, and the same report with an English share of 0.92 or a Thai share of 0.94 fails; `quality --marks alpha4` and `score --marks alpha4` print the scorecard; `--marks alpha1` stays for the old reports. Seen to fail first. Cites: S-17, S-18. Full text: the plan's task 26.1.

## 26.2

- [x] The kernel guard (alpha.3 task 20.4) stops asserting the alpha.2 figures to the digit and holds the English and Thai figures within the `alpha4` marks instead; its 32 greedy tokens are held to S-18 (a difference is allowed only where the reference's top two logits are closer than the margin, which the harness prints) instead of to the stored continuation token for token. A deliberately wrong kernel (a scale off by 3%) still fails it. Cites: S-17, S-18, Spec §17. Full text: the plan's task 26.2.

## 26.3

- [x] Spot-check chats: `oracle/spot_chats.json` (3 English, 3 Thai, 3 code prompts, each one turn, the Thai and code sets also a second turn) and `scripts/spot-chats.sh`, which runs them greedy through `chat` on the real model and writes `docs/references/alpha4-spot-chats.md` for the lead and the owner to read. A fast-tier test runs the script on the tiny model and checks that the nine sections are there. The real run is Phase 30's, and a short one after each kernel phase to catch broken text early (about 2 minutes). Cites: Req §11. Full text: the plan's task 26.3.

## 26.4

- [x] Requirements §11, S-17 and S-18 reworded in place, no version bump (owner, 2026-12-07): the marks are the speed release's ("alpha.4 marks"), English and Thai floors loosened, the other marks as alpha.1 set them, S-18's margin unchanged, "readable and usable" and the spot-check chats named as part of the bar, and the sentence that a release equals the one before to the digit (if the text has it) removed. S-6 and FR-28 restated as same build, same settings, same seed. The wording goes to the lead for review. Cites: Req §11, S-6, FR-28. Full text: the plan's task 26.4.

## 26.5

- [x] Re-measure the starting point: the guard's figures on the alpha.3 kernels (already known: English 0.9770, Thai 1.0000) and, after each kernel lever of phases 27 and 28, in a table in §5; the figures from which the lead settles §7 decision 1. No new reference run, no quality run (the one is Phase 30). Cites: Spec §17. Full text: the plan's task 26.5.

## 26.6

- [x] Fast tier, §5 results, commit `[phase-26]`. Cites: Spec §17. Full text: the plan's task 26.6.

Exit check: The guard and the harness hold the alpha.4 marks; the spot-check script runs on the tiny model; the Requirements wording is in place and sent to the lead; the fast tier passes.
