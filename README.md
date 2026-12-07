# Emberly Oxygen

An LLM inference engine, written from scratch in Rust, for running one model family comfortably on an ordinary laptop: cool, quiet, light on the battery, fast enough to chat with. It serves one user and one request at a time, and it is not a datacentre or general-purpose engine.

## Status

**1.0.0-alpha.4 (ready for the owner's review, not tagged, code floors reset after the run: see Quality): speed to parity — a chat generates at the speed of llama.cpp (122 tokens/s) and a long prompt is read about 1.5 times slower than it, on the in-house Metal engine for Gemma 4 26B A4B on Apple Silicon.** The 0.x line was a learning project, a CPU engine built one technique at a time and checked against a 64-bit reference; it is finished and frozen at tag `v0.7.1`, and its code is gone from this tree. The 1.0 line is the new direction.

- **Target machine:** a fanless Apple Silicon laptop with 16 to 24 GB of memory (MacBook Air class). Development is on a larger Mac.
- **Model:** Gemma 4 26B A4B, the official quantization-aware 4-bit GGUF (Q4_0 matrices, Q6_K tied embedding), pinned in `model-pin.toml`. One model for now; other families come later.
- **What exists:** the model on the GPU through the engine's own Metal kernels (decode, batched prompt pass, ring and global key/value cache), the tokenizer and chat template, sampling, the `generate`, `chat` (with `--thinking`), `download` and `serve` commands, cache reuse across turns with a read-ahead of the last reply, the governor and presets, a configuration file, the quality harness (`quality`) against stored references from a 32-bit oracle with a task check, and the benchmark harness (`bench`).
- **What it optimizes:** energy per token and steady temperature first, speed second. Speed is now level with llama.cpp when generating; energy per token is still above both other engines' and a long prompt is read more slowly (below).
- **Quality (2026-12-07, `docs/references/alpha4-scorecard.txt`): 41 marks passed and 3 failed, all in the code category** (top-token share 0.9693 against 0.9708, mean KL 3.08e-2 against 1.44e-2, largest KL 5.47 against 0.72); the lead then reset the code floors to 0.94, 6.2e-2 and 11 (by the plan's old rule, after the run; the per-lever run was not done), and the stored report re-scored reads PASS. The owner's bar is now "readable and usable" (English top-token share at least 0.93, Thai at least 0.95, the other alpha.1 marks unchanged). S-6 is bit-identical on all 13 prompts including the 32k one, every preset gives `balanced`'s tokens (S-21), a reused turn agrees with a fresh run (S-22), and the task check answers 40 of 40 (S-20, mark: at least 95%). `scripts/quality.sh real` scores them; nine spot-check chats are in `docs/references/alpha4-spot-chats.md`.
- **Speed (the benchmark, one run, three engines through their servers in one session, commit `8d84ee1`):** a short chat generates at 123 tokens/s for ours, 121 for llama.cpp and 93 for MLX (the community 4-bit conversion, not Google's QAT weights); a 512-token prompt is read at 1,020, 1,125 and 1,434 tokens/s; an 8,000-token prompt takes 12.3 s for ours against 7.9 and 7.0 s, and is then generated at 99, 101 and 80 tokens/s. Alpha.3 was 62 tokens/s and 86 s. Speculative decoding with Google's drafter was measured and is not in (it would be slower on this engine). See the [release note](docs/releases/1.0.0-alpha.4.md).
- **Not in alpha.4:** the code floors as first set (reset after the run); speculative decoding; a sustained 30-minute chat; package power (needs root); a long-prompt speed and an energy per token at the level of llama.cpp and MLX. `cool` and `battery` keep a thermal limit of *fair* and power limits of 10.75 W and 7.2 W (the owner's choices), so on a loaded machine they run at about 9 to 14 tokens/s. The earlier notes are [alpha.3](docs/releases/1.0.0-alpha.3.md), [alpha.2](docs/releases/1.0.0-alpha.2.md) and [alpha.1](docs/releases/1.0.0-alpha.1.md).
- **Versions:** pre-releases are `1.0.0-alpha.N` until 1.0.0.

The foundation documents (Requirements, Technical Specification, the per-release plan and its to-dos) are in `docs/`; they are the source of truth, per the [SFD standard](https://github.com/wattanit/software-foundation-documents-standard). Requirement IDs cited in the code refer to them. The 0.x documents and their README are in [docs/archive/0.x](docs/archive/0.x/README.md).

```sh
cargo build --release
target/release/emberly-oxygen download                    # once: the pinned model files, into ~/.cache/emberly-oxygen/models
target/release/emberly-oxygen chat                        # or: chat --model-dir models/gemma-4-26b-a4b-it --thinking
target/release/emberly-oxygen serve                       # http://127.0.0.1:8484/v1/chat/completions, OpenAI-shaped
```

Settings come from `~/.config/emberly-oxygen/config.toml` (or `--config PATH`) and the command line overrides them; `-v` logs the settings in effect.

Tests: `scripts/fast-tier.sh` (the gate, about 4 minutes), `scripts/slow-tests.sh` (the real-model comparisons, detached, about 40 minutes; `cargo test --release --test reuse_real -- --ignored` is the S-22 check on the real model), `scripts/quality.sh tiny|real` (the quality report; `emberly-oxygen score REPORT` re-scores a stored one), `sudo scripts/powermetrics-check.sh` (the power cross-check, run by the owner). The model files and the stored references are not in git (`models/`, `~/emberly-oxygen-references`); `oracle/` regenerates them (`oracle/download.py`, `oracle/reference_session.py`).

## Repository layout

```
crates/oxygen/       the engine library (package emberly-oxygen)
crates/oxygen-cli/   the command-line tool (binary emberly-oxygen)
oracle/              the Python reference oracle: tiny models, 32-bit references, prompt set, tokenizer corpus
scripts/             the fast and slow test tiers, the quality command, the pin check
results/             the benchmark record (the 0.x rows stay; negative results are kept)
docs/                the 1.0 foundation documents and plan, release notes (docs/releases); docs/archive/0.x holds the 0.x ones
fixtures/, models/   git-ignored local data
```

## License

AGPL-3.0-or-later. See `LICENSE`.
