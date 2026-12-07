# Emberly Oxygen

An LLM inference engine, written from scratch in Rust, for running one model family comfortably on an ordinary laptop: cool, quiet, light on the battery, fast enough to chat with. It serves one user and one request at a time, and it is not a datacentre or general-purpose engine.

## Status

**1.0.0-alpha.1 (ready for the owner's review, not tagged): the in-house Metal inference engine for Gemma 4 26B A4B on Apple Silicon.** The 0.x line was a learning project, a CPU engine built one technique at a time and checked against a 64-bit reference; it is finished and frozen at tag `v0.7.1`, and its code is gone from this tree. The 1.0 line is the new direction.

- **Target machine:** a fanless Apple Silicon laptop with 16 to 24 GB of memory (MacBook Air class). Development is on a larger Mac.
- **Model:** Gemma 4 26B A4B, the official quantization-aware 4-bit GGUF (Q4_0 matrices, Q6_K tied embedding), pinned in `model-pin.toml`. One model for now; other families come later.
- **What exists:** the model on the GPU through the engine's own Metal kernels (decode, batched prompt pass, ring and global key/value cache), the tokenizer and chat template, sampling, the `generate` and `chat` commands, the quality harness (`quality`) against stored references from a 32-bit oracle, and the benchmark harness (`bench`).
- **What it optimizes:** energy per token and steady temperature first, speed second. Speed work is planned for alpha.3.
- **Quality:** the alpha.1 marks (Requirements §11) are met on the real model: per-category agreement with the same-weights reference, greedy agreement, 116 chat conversations, bit-identical reruns, and a seeded chat that replays. `scripts/quality.sh real` scores them.
- **Speed (quick check, not the full benchmark):** about 28 tokens/s for ours, about 117 for llama.cpp and about 95 for MLX, single cold passes from Phases 7 and 12. The full benchmark is planned for alpha.3.
- **Not in alpha.1:** cache reuse, the HTTP API, presets, a sustained run, the full benchmark and S-6 on the 32k prompt. The `powermetrics` cross-check was run once by the owner: the engine's GPU power agrees within 6%. See the [release note](docs/releases/1.0.0-alpha.1.md).
- **Versions:** pre-releases are `1.0.0-alpha.N` until 1.0.0.

The foundation documents (Requirements, Technical Specification, the per-release plan and its to-dos) are in `docs/`; they are the source of truth, per the [SFD standard](https://github.com/wattanit/software-foundation-documents-standard). Requirement IDs cited in the code refer to them. The 0.x documents and their README are in [docs/archive/0.x](docs/archive/0.x/README.md).

```sh
cargo build --release
target/release/emberly-oxygen chat --model-dir models/gemma-4-26b-a4b-it
```

Tests: `scripts/fast-tier.sh` (the gate, about 4 minutes), `scripts/slow-tests.sh` (the real-model comparisons, detached, about 40 minutes), `scripts/quality.sh tiny|real` (the quality report; `emberly-oxygen score REPORT` re-scores a stored one), `sudo scripts/powermetrics-check.sh` (the power cross-check, run by the owner). The model files and the stored references are not in git (`models/`, `~/emberly-oxygen-references`); `oracle/` regenerates them (`oracle/download.py`, `oracle/reference_session.py`).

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
