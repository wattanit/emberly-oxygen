# Emberly Oxygen

An LLM inference engine, written from scratch in Rust, for running one model family comfortably on an ordinary laptop: cool, quiet, light on the battery, fast enough to chat with. It serves one user and one request at a time, and it is not a datacentre or general-purpose engine.

## Status

**Between directions.** The 0.x line was a learning project: an engine built one technique at a time and checked against a float64 reference to a few parts per million. It is finished and frozen at tag `v0.7.1`. The 1.0 line is the new direction. Its foundation documents are being written, and nothing of it is built yet.

### 1.0 (in planning)

- **Target machine:** a fanless Apple Silicon laptop with 16–24 GB of memory (MacBook Air class). Development starts on a larger Mac and shrinks to the target later.
- **Model family:** one, chosen from Gemma 4 and Qwen 3.5 or later, in the tens of billions of parameters.
- **First workload:** interactive chat. Other workloads come later, one at a time.
- **What it optimizes:** energy per token and steady temperature first, speed second. The comfort limits (speed, power, heat) are settings the user can tune.
- **Versions:** pre-releases are `1.0.0-alpha.N` until 1.0.0.

The foundation documents (Requirements, Technical Specification, per-release plans) will live in `docs/`. They are the source of truth, per the [SFD standard](https://github.com/wattanit/software-foundation-documents-standard).

### 0.x (frozen at v0.7.1)

What 0.x built and kept for 1.0: a safetensors loader, byte-level BPE tokenizers (SmolLM2 and Qwen2.5), a sampler (temperature, top-k, top-p, repetition penalty, seeded), chat templates, a threaded CPU forward pass with 8-bit weights, and greedy and sampled speculative decoding. Each release's note records what it changed, what was measured, and what did not help.

The 0.x code is still the code in this tree until 1.0 work replaces it. It runs SmolLM2 (135M, 360M, 1.7B) and Qwen2.5-0.5B on the CPU. For its setup, oracle, tests, command-line tool and benchmarks, see the [0.7.1 README](docs/archive/0.x/README-0.7.1.md). Quick start:

```sh
cargo build --release
target/release/emberly-oxygen chat --model models/smollm2-135m-instruct
```

All 0.x documents (requirements, specification, plans, per-phase to-dos, release notes, roadmap) are in [docs/archive/0.x](docs/archive/0.x/README.md). Requirement and specification IDs cited in 0.x code and tests (for example `FR-31` or `S-12`) refer to those archived documents.

## Repository layout

```
crates/oxygen/       the engine library (package emberly-oxygen)
crates/oxygen-cli/   the command-line tool (binary emberly-oxygen)
oracle/              0.x Python reference oracle
scripts/             0.x fast and slow test tiers
results/             0.x benchmark record
docs/                1.0 foundation documents (to come); docs/archive/0.x holds the 0.x ones
fixtures/, models/   git-ignored local data
```

## License

AGPL-3.0-or-later. See `LICENSE`.
