# Emberly Oxygen

An LLM inference engine, written from scratch in Rust, for running one model family comfortably on an ordinary laptop: cool, quiet, light on the battery, fast enough to chat with. It serves one user and one request at a time, and it is not a datacentre or general-purpose engine.

## Status

**1.0.0 (2026-12-10): the in-house Metal engine for Gemma 4 26B A4B on Apple Silicon, at the speed of llama.cpp when it generates, and running on a 24 GB Mac.** The 0.x line was a learning project, a CPU engine built one technique at a time and checked against a 64-bit reference; it is finished and frozen at tag `v0.7.1`, and its code is gone from this tree. The 1.0 line is the new direction. See the [release note](docs/releases/1.0.0.md).

- **Target machine:** a fanless Apple Silicon laptop with 16 to 24 GB of memory (MacBook Air class). Development is on a larger Mac.
- **Memory:** **24 GB is supported** (measured on an M5 with 24 GB; total memory use, other apps included, stayed under 16 GB). **16 GB may work but is tight** (the weights alone are 14.4 GB; not measured). When the weights file is larger than the GPU's largest single buffer, the engine maps it in two pieces with no copy.
- **Model:** Gemma 4 26B A4B, the official quantization-aware 4-bit GGUF (Q4_0 matrices, Q6_K tied embedding), pinned in `model-pin.toml`. One model for now; other families come later.
- **What exists:** the model on the GPU through the engine's own Metal kernels (decode, batched prompt pass, ring and global key/value cache), the tokenizer and chat template, sampling, the `generate`, `chat` (with `--thinking`), `download` and `serve` commands, cache reuse across turns with a read-ahead of the last reply, the governor and presets, a configuration file, the quality harness (`quality`) against stored references from a 32-bit oracle with a task check, and the benchmark harness (`bench`).
- **Speed, development Mac (M4 Max, one benchmark run, three engines through their servers):** a short chat generates at 123 tokens/s for ours, 121 for llama.cpp and 93 for MLX (the community 4-bit conversion, not Google's QAT weights); an 8,000-token prompt takes 12.3 s against 7.9 and 7.0 s. Over a sustained 30-minute chat all three throttle to thermal state *fair* within minutes and settle at 76.8, 76.5 and 69.1 tokens/s, with GPU power 12.1, 9.6 and 8.7 W.
- **Speed, 24 GB Mac (M5, on battery, short chat, `balanced`):** about 48 tokens/s (46 with a 512-token prompt), first token 0.26 to 1.41 s, GPU 11 to 13 W, thermal state *nominal* throughout. No llama.cpp comparison and no long chat on this Mac yet.
- **Quality:** the owner's bar is "readable and usable": the alpha.4 marks (`scripts/quality.sh real`), the task check (S-20, at least 95%), same-build repeatability (S-6), and nine spot-check chats (`docs/references/alpha4-spot-chats.md`). The 1.0.0 run is in the release note.
- **Not in 1.0.0:** energy per token at the level of llama.cpp and MLX (ours draws more); a long prompt read as fast as theirs (about 1.5 times slower at 8,000 tokens); speculative decoding (measured slower); package power on the development Mac (needs root); a 16 GB measurement; text only. `cool` and `battery` keep a thermal limit of *fair* and power limits of 10.75 W and 7.2 W (the owner's choices). The pre-release notes are [alpha.4](docs/releases/1.0.0-alpha.4.md), [alpha.3](docs/releases/1.0.0-alpha.3.md), [alpha.2](docs/releases/1.0.0-alpha.2.md) and [alpha.1](docs/releases/1.0.0-alpha.1.md).
- **Versions:** semantic versioning; the pre-releases were `1.0.0-alpha.1` to `alpha.4`.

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
