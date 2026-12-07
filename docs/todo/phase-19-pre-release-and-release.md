# Phase 19 — Pre-release run and release: To-do

Working checklist for Phase 19 of the [alpha.2 implementation plan](../emberly-oxygen-implementation-plan-1.0.0-alpha.2.md) (M2). Tick items as they land; one phase is one commit, tests first.

Proves: alpha.2 passes the alpha.1 marks again on the real model with reuse switched on, a multi-turn chat with reuse equals the cold chat on the real model, the real `download` path has been shown on one small file, and the release note says what was and was not shown.

Satisfies: S-17 to S-20, S-22, S-11, S-6, FR-28, HC-4, Req §11, §12, Spec §17.

Out of scope: any benchmark (moved to alpha.3), new reference runs, the 32k S-6 repeat unless the owner asks.

Effort: 4 to 6, plus about 1 hour unattended agent-hours. Gate: the fast tier only.

## 19.1

- [ ] Fast tier on the final tree and a clean `git status`. Cites: Spec §17. Full text: the plan's task 19.1.

## 19.2

- [ ] One quality run against the stored references, once, detached with the thermal watcher: `scripts/quality.sh real` with `--marks alpha1` (about 40 minutes), and the existing S-6 and FR-28 tests on the prompts of 590 tokens or fewer (about 5 minutes). Any failure is investigated with the divergence report (FR-6); a mark is not weakened and no rule is added. No new reference run is made. Cites: S-17 to S-19, S-11, S-6, FR-28, HC-4. Full text: the plan's task 19.2.

## 19.3

- [ ] The real-model reuse check (S-22) in the slow tier: three multi-turn conversations (English, Thai, one with thinking on) with reuse and from an empty cache, equal in greedy tokens and in logits within S-17\'s per-category marks (decision 4); and one real download of `config.json` into a scratch directory (decision 7, the lead's choice), checked against the pin. A few minutes. Cites: S-22, S-20. Full text: the plan's task 19.3.

## 19.4

- [ ] Release note `docs/releases/1.0.0-alpha.2.md` and the README: what changed, what was measured and against what, what was learned, and plainly that alpha.2 has no presets or governor, no speed work and no benchmark (the speed figures of alpha.1 stand and are not repeated); the reuse saving is reported as computed tokens, not as speed. A second `serve` check by hand is left to the owner. Cites: Req §12, FR-100. Full text: the plan's task 19.4.

## 19.5

- [ ] Settle the SFD: list the §6 rows for the owner's bump and check the pins (`scripts/verify-pin.sh`). Owner's review, then stop and ask before merging or tagging `v1.0.0-alpha.2`. Cites: SFD, Spec §16, §19. Full text: the plan's task 19.5.

Exit check: The marks pass with reuse on; S-22 holds on the real model; the `config.json` download matches the pin; the note and README exist; the owner has reviewed.
