# Phase 29 — Speculative decoding with Google's official Gemma 4 drafter: To-do

Working checklist for Phase 29 of the [alpha.4 implementation plan](../emberly-oxygen-implementation-plan-1.0.0-alpha.4.md) (M4). Tick items as they land; one phase is one commit, tests first.

Proves: Either that Google's MTP drafter (`google/gemma-4-26B-A4B-it-assistant`) makes a chat faster than the plain engine on this machine, with the output distribution unchanged, or that it does not, with the figures. It goes on by default only if it is faster.

Satisfies: FR-8, FR-99, S-6, FR-28, Spec §5, §7, §9 (new requirements proposed in §6).

Out of scope: Any other drafter; a drafter of our own; a tree of drafts (a chain only); speculation in the server with several clients.

Effort: 6 to 10 to find out, 12 to 18 more only if it pays agent-hours. Gate: the fast tier only. The real-model measurements are run detached with the thermal watcher.

## 29.1

- [x] Pin and download the drafter: `google/gemma-4-26B-A4B-it-assistant`, Apache 2.0, `model.safetensors` 839 MB (BF16, 0.4B parameters, 4 layers), 872 MB in the repository with its tokenizer; add it to `model-pin.toml` as an optional file with its revision, size and SHA-256 (read from the host once, then checked by `verify-pin.sh`); `download --drafter` fetches it. Tests: the pin parses, `download --check` names a missing optional file without failing. No other network use. Cites: FR-106, HC-5. Full text: the plan's task 29.1.

## 29.2

- [x] Read how the drafter works from the Transformers code already in `oracle/.venv` (version 5.21) and its `config.json`: its inputs (the target's last-layer activations concatenated with token embeddings and down-projected, per Google's page), where its embedding and output head come from (shared with the target, or its own at width 1,024 for this size), which target key-value layers it attends to, and what one draft step reads from memory. Write the forward pass into §5 in 20 lines. Nothing is built yet. Cites: Spec §5. Full text: the plan's task 29.2.

## 29.3

- [x] The gate, part one: the cost of verifying. With the alpha.4 kernels, time a chunk of 2 to 8 tokens at a mid-chat position on the real model through the prompt path (`profile --positions`), with the experts the tokens really choose, against one decode step. Record the experts touched per layer (the union over the chunk). Estimate at drafting (§5): verifying 4 tokens costs 1.5 to 1.9 decode steps, because the experts are about 35% of the bytes a token reads and 4 tokens touch 2.5 to 3.7 times as many. Cites: FR-8. Full text: the plan's task 29.3.

## 29.4

- [x] The gate, part two: the acceptance, measured against our own 4-bit engine and **without running the 26B anywhere else** (lead, 2026-12-07: no heavy CPU run of the unquantized target, no new reference run). The engine writes, for about 30 chat prompts (10 English, 10 Thai, 10 code, up to 128 new tokens, greedy), its tokens and what the drafter needs of the target (the last-layer activations of every position, and the target keys and values it attends to if 29.2 finds that it does) to a scratch file outside the repository; a dev command, `dump-drafter-inputs`. The 0.4B drafter (`google/gemma-4-26B-A4B-it-assistant`) then runs offline in `oracle/.venv` on those inputs, on the CPU with 6 threads or fewer and under `nice`, drafts k = 1 to 6 tokens from every position, and each proposal chain is scored against the tokens the engine actually produced next: the run of correct proposals is the acceptance of a greedy round. This is the acceptance of the engine we ship. It is greedy only; the sampled rate is taken from it, and said to be an approximation. If 29.2 shows the drafter cannot be run this way, §6 says why and the cheapest alternative that does not run the 26B on the CPU is taken (running the drafter in the engine itself, task 29.7's first half, on the same 30 prompts). About 1 hour, detached. Cites: FR-8. Full text: the plan's task 29.4.

## 29.5

- [x] The gate, part three: the decision. Expected speedup = tokens per round ÷ (cost of the round in decode steps), with the round = the verify cost of part one plus k draft steps (each at least the drafter's bytes over the bandwidth: 839 MB is 1.8 ms, 0.2 of a step at 8 ms), for each k. **Go** if the best k gives 1.25 times or more; **no-go** otherwise, and then this phase ends here: the figures go to §5 and the release note as a negative result, nothing else of the phase is built, and the drafter stays an optional file. At drafting, my estimate says a go needs an acceptance of about 0.8 a token (§5); Google's page warns that this model may not speed up at batch size 1. Cites: FR-8, Req §2.2. Full text: the plan's task 29.5.

## 29.6

- [-] (not started: no-go at 29.5) Only after a go. Tests first: the verification and acceptance algorithm on a scripted drafter and a scripted target with known distributions (no model): greedy equals plain greedy for the same logits; sampled, the tokens drawn over 200,000 rounds follow the target's distribution (chi-square, with the transform of temperature, top-k, top-p and repetition penalty applied to the target and to the drafter alike; a rejected draft is resampled from the normalised excess); a rewind of a rejected draft leaves the cache as if it had never been written (margin respected); same build, same seed, same settings gives the same text twice. Seen to fail against a wrong acceptance rule (accepting when `p ≥ q` only). Cites: S-6, FR-28. Full text: the plan's task 29.6.

## 29.7

- [-] (not started: no-go at 29.5) Only after a go. The drafter on the GPU (4 layers, BF16 or f16 weights; embedding and head as 29.2 found), the target's last-layer rows kept for the verified positions, the chain loop in the engine thread (draft k, verify k+1 through the batched path, accept, rewind), sampling per 29.6, k chosen by measurement on the 30 prompts through the engine (not fixed in advance; adaptive k only if it pays), cancel and idle-unload handled, the drafter loaded and unloaded with the model. `speculation` setting (default `auto`), `--speculation on|off` and `--draft-tokens N`; a request cannot change them (FR-105). Stats: tokens drafted, accepted, rounds, and the speed with and without. Cites: Spec §5, §7, §9. Full text: the plan's task 29.7.

## 29.8

- [-] (not started: no-go at 29.5) Only after a go. The default: speculation is on by default only if, on the short-chat set through `serve`, the median speed is at least 1.1 times the plain engine's and the GPU energy per token is not worse by more than 5%, on English, Thai and code alike; otherwise it ships off and opt-in with its figures. Spot-check chats with speculation on. Write §5, fast tier, commit `[phase-29]` (or `[phase-29] No-go: …` with the figures, if the gate says no). Cites: Req §2.2. Full text: the plan's task 29.8.

Exit check: The gate's figures and decision are in §5. If go: the sampling tests pass, a chat with speculation reads as well as without, the default follows the rule above, and the fast tier passes. If no-go: the negative result is recorded and the fast tier passes.
