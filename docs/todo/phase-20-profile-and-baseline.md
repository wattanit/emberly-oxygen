# Phase 20 — Profile, the 15.5 against 28 tokens/s question, and a kernel guard: To-do

Working checklist for Phase 20 of the [alpha.3 implementation plan](../emberly-oxygen-implementation-plan-1.0.0-alpha.3.md) (M3). Tick items as they land; one phase is one commit, tests first.

Proves: Where one token's time goes is known per kernel, as bytes read and bandwidth reached, the gap between 15.5 and 28 tokens/s is explained, and every kernel change after this is checked on real weights inside the fast tier.

Satisfies: FR-99, FR-8 (in part), S-6, S-8, S-17, Spec §5.1, §10, §14, §19.

Out of scope: any kernel change; any benchmark row in `results/`; sudo.

Effort: 4 to 6 agent-hours. Gate: the fast tier only.

## 20.1

- [ ] Tests first: a profile mode in `gpu/` that commits one command buffer per dispatch and reads the GPU start and end times, so time is summed per kernel name. On the tiny model: the dispatch count per name equals layers times the per-layer count, and the logits of a profiled step are bit-identical to an unprofiled step (profiling changes timing only). Seen to fail first. Cites: S-6, S-8, FR-99. Full text: the plan's task 20.1.

## 20.2

- [ ] `emberly-oxygen profile` (a development command; it appends nothing to `results/`): on the real model, a prompt of 32 and one of 512 tokens, then 64 decode steps at about position 32, 512 and 4,096. Per kernel name: calls, ms per token, bytes read (computed from the tensor types and shapes), bandwidth reached, and its share of the bandwidth a plain copy kernel reaches on this machine (the measured ceiling). Also per token: the CPU time to encode, the wall time not covered by GPU work, and the bytes of the logits read back. A few minutes. Cites: Spec §5.1, §14. Full text: the plan's task 20.2.

## 20.3

- [ ] Explain 15.5 against 28 tokens/s. The same 400-token greedy generation run (a) by `generate --stats`, (b) through the `power-check` path without `powermetrics`, (c) with the meter's sampling changed (off, 250 ms), recording thermal state, power source, context and the speed per 50 tokens, so a slowdown that grows with position (attention), one that grows with time (heat) and a constant one (a path difference, sampling cost) can be told apart. No sudo: the owner's earlier run is the only one that had `powermetrics` running. The cause, or the factors ruled out, goes to §5 and the release note. Cites: FR-99, Spec §10. Full text: the plan's task 20.3.

## 20.4

- [ ] The kernel guard (fast tier, seconds): on the real model, the logits of the two shortest prompts (`english-short`, `thai-short`) against the stored same-weights reference, within the alpha.1 marks, and 32 greedy tokens equal to the stored continuation. It uses the stored references only: no reference run and no quality run. It is what lets phases 21 and 22 change numerics one lever at a time and find a regression at once, not at Phase 25. Cites: S-17, S-18, Spec §17. Full text: the plan's task 20.4.

## 20.5

- [ ] Write the profile in §5: the time per token by kernel at each position, the ranked levers with a target each (replacing the initial table of §5), and the order of phases 21 and 22 if the profile says otherwise. Gate: fast tier. Cites: Spec §14. Full text: the plan's task 20.5.

Exit check: The profile and the 15.5 against 28 explanation are in §5; the kernel guard passes in the fast tier and fails on a deliberately wrong kernel; the fast tier passes.
