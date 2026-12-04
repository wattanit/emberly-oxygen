# Emberly Oxygen

A decoder-only LLM inference engine written from scratch in Rust, to understand every part by building it. It starts naive and improves one version at a time; the first target is SmolLM2-135M on CPU. The foundation documents in `docs/` are the source of truth: [Requirements](docs/emberly-oxygen-requirements.md), [Technical Specification](docs/emberly-oxygen-technical-specification.md), and the [roadmap](docs/high-level-roadmap.md) for direction.

Status: release 0.7.1 is built on the branch `release/0.7.1`, awaiting the owner's review and the tag; the latest tagged release is 0.7.0 (`v0.7.0`). The engine loads SmolLM2-135M and its instruct variant, from 0.6.0 Qwen2.5-0.5B-Instruct, and from 0.7.0 SmolLM2-360M-Instruct and SmolLM2-1.7B-Instruct as targets of speculative decoding, from the published files and generates greedily or with sampling (temperature, top-k, top-p, repetition penalty, seeded), streams text, and chats with the instruct model through its chat template. Everything is written in this repository: the safetensors reader, the byte-level BPE tokenizer, the forward pass, the kernels, the sampler and the benchmark harness. Correctness is judged against a float64 reference produced by Hugging Face `transformers` (logits within 1e-3, relative intermediates within 1e-4, greedy tokens equal except at near-ties); the worst measured errors are 2.72e-4 and 7.98e-6, and the chat template is checked exactly.

Speed so far, on the benchmark machine (an Apple M4 Max): a prompt is processed in one batched pass (0.4.0), the matrix products and the attention run on a pool of worker threads (0.4.1, `--threads N`, default 12), the batched product is computed in register tiles with fused multiply-adds (0.4.2), the small operations of the prompt pass (normalization, RoPE, SiLU) are divided among the pool's threads when the prompt is long enough (0.4.3), and so is the copy of every product's results into place (0.4.4). At the default, the 32-token workload's prompt runs at about 1,330 tokens/s and generation at 157 tokens/s, and a chat turn at 644 tokens of history takes 0.38 s to its first token (4.9 s in 0.4.0). Against one thread, a 644-token prompt is 7.5× faster; generation gains at most 1.75× from threads and nothing from register blocking, and decode is the next limit. From 0.4.2 the output is no longer bit-identical to the previous release's: the float64 reference judges it, a bounded drift check against the retained 0.4.1 product guards it, and it does not depend on the thread count. 0.4.3 and 0.4.4 change no arithmetic: each one's output is identical to the previous release's, bit for bit, and a difference would be a defect. The kernels contain no `unsafe` and no SIMD intrinsics (the blocked kernel's speed comes from `f32::mul_add` and a tile shape the compiler vectorizes); the only `unsafe` in the engine is the memory-map call in the model loader. Release 0.5.0 adds 8-bit weights: `--weights int8` quantizes every matrix at load in blocks of 32 values with one scale each, so the weights take 151 MB instead of 538 MB and the process's peak resident set falls by a third. On this model it is not faster: decode is level from 4 threads and a prompt is 1.7 to 2.4 times slower; on the 1.7B model decode is 1.6 times faster at 8 and 12 threads. Its output differs from the f32 mode's by a measured amount (median logit error 0.45 to 0.55, top token matching at 97.5% to 98.1% of positions, judged per prompt category), while `--weights f32`, the default, is the unquantized engine and identical to 0.4.4's, bit for bit. Release 0.6.0 adds a second model family: Qwen2.5-0.5B-Instruct, judged against the 64-bit reference with the same thresholds (largest logit error 2.73e-4, largest relative intermediate error 3.6e-5), with its own tokenizer (Unicode NFC and split pattern, written in this repository), its chat template and its published chat defaults (temperature 0.7, top-p 0.8, top-k 20, repetition penalty 1.1; SmolLM2's stay 0.2 and 0.9). SmolLM2's output is identical to 0.5.0's, bit for bit, in both weight modes; a difference would be a defect. Qwen2.5 has 3.7 times the weights of SmolLM2 and, at 12 threads, generates 86.5 tokens/s in f32 (against 161.4) and 112.0 in int8 (556 MB of weights, peak resident set 2.12 GB against 2.97 GB), a 512-token prompt taking 674 ms to its first token in f32 and 1,405 ms in int8. **Int8 on Qwen2.5 misses S-12's top-1 floor in one category: `utf8-split` matches the reference's top token at 93.7% of compared positions (59 of 63) against the required 95%; the owner accepted this for 0.6.0, so it is a recorded miss and not a pass** (every other category and measure passes, top-1 between 96.6% and 99.4%). For 0.6.0 only the shipping configuration was benchmarked, with 3 recorded runs; the kernel, sampling, prefill and thread-sweep groups were not re-run. Thai is reported, not graded: Qwen2.5 takes 14 tokens for a Thai sentence SmolLM2 takes 72 for, and answers a Thai question in Thai where SmolLM2-135M does not.  Each release has a note with what changed, what was measured and what failed to help: [0.7.1](docs/releases/0.7.1.md), [0.7.0](docs/releases/0.7.0.md), [0.6.0](docs/releases/0.6.0.md), [0.5.0](docs/releases/0.5.0.md), [0.4.4](docs/releases/0.4.4.md), [0.4.3](docs/releases/0.4.3.md), [0.4.2](docs/releases/0.4.2.md), [0.4.1](docs/releases/0.4.1.md), [0.4.0](docs/releases/0.4.0.md), [0.3.0](docs/releases/0.3.0.md), [0.2.0](docs/releases/0.2.0.md), [0.1.2](docs/releases/0.1.2.md), [0.1.1](docs/releases/0.1.1.md) and [0.1.0](docs/releases/0.1.0.md). Release 0.7.0 adds chain speculative decoding (`generate --draft-model <dir> [--draft-length <k>]`): SmolLM2-135M-Instruct proposes `k` tokens (default 4) that a larger SmolLM2 checks in one pass, through an exact verify pass that equals one-token steps bit for bit. Greedy output is identical to the target alone's, bit for bit, and sampled output follows the target's distribution by accept/reject with the residual (a seeded run replays; S-15 is a sanity check, not an exact test). **It did not pay for speed in the measured configuration:** at `k` of 4 on six prompts, generation was slower than the target alone in 45 of 48 cases (SmolLM2-360M-Instruct: 1.21 times the time per token greedy in f32, 1.41 in int8; SmolLM2-1.7B-Instruct: 1.14 in f32, 1.88 in int8) and faster in three, all on one code prompt (the 1.7B in f32: 0.72 times the time, with 84% of proposals accepted). See [the 0.7.0 release note](docs/releases/0.7.0.md). Release 0.7.1 adds the same two options to the chat command (`chat --draft-model <dir> [--draft-length <k>] [--stats]`), as its one idea: greedy replies are identical to a chat without a drafter, turn for turn, in both weight modes and at every thread count, and a seeded conversation replays (one generator serves the whole conversation and carries on across turns). Every turn still processes the whole history from empty caches, for both models. **Chat speculation was added without a measurement of speed, by the owner's choice**: it is opt-in, so nothing changes unless `--draft-model` is given, and the only measurement there is is 0.7.0's negative result on the generate command (slower than the target alone in 45 of 48 cases at `k` of 4). A Qwen2.5 chat cannot use a SmolLM2 drafter (the pair check refuses it), and there is no smaller Qwen2.5. See [the 0.7.1 release note](docs/releases/0.7.1.md).

## Setup on a new machine

You need:

- **Rust**, stable, recent enough for edition 2024 (1.85 or later), via [rustup](https://rustup.rs).
- **[uv](https://docs.astral.sh/uv/)**, which installs the pinned Python (3.12) and the oracle's dependencies itself. No other Python setup is needed.
- **Network access**, for the model download only. Everything else runs offline.
- About **3 GB of free disk** for the SmolLM2-135M models: the two models are about 270 MB each, and the fixtures about 2 GB for the base model (each prompt is stored in float32 and float64) and 100 MB for the instruct model's chat conversations. Qwen2.5 adds about 1 GB of model and 4.6 GB of fixtures; speculative decoding (0.7.0) adds the 360M (724 MB, 2.5 GB of fixtures) and the 1.7B (3.4 GB, no fixtures).

```sh
git clone <repo-url> emberly-oxygen
cd emberly-oxygen

# 1. Oracle environment (one time; reproduces the pinned versions from uv.lock)
cd oracle
uv sync --frozen

# 2. Download the model into models/smollm2-135m/
uv run python download.py

# 3. Generate the expected outputs into fixtures/smollm2-135m/ (about 100 seconds: float32 and float64)
uv run python generate.py

# 4. Generate the sampling distributions into the same folder (about 1 second, 23 MB; reads step 3's float64 files)
uv run python sampling_reference.py

# 5. Check the prompt set against the model's tokenizer (optional)
uv run python validate_prompts.py

# 6. Generate the tokenizer's comparison corpus (about 1 MB, a few seconds)
uv run python tokenizer_corpus.py

# 7. Download the instruct model into models/smollm2-135m-instruct/ and generate its chat fixtures (about 15 seconds, 100 MB)
uv run python download.py smollm2-135m-instruct
uv run python chat_reference.py
# 8. Download Qwen2.5-0.5B-Instruct (about 1 GB) and generate its fixtures, sampling distributions, tokenizer corpus and chat fixtures (about 4.6 GB of fixtures; a few minutes, float64)
uv run python download.py qwen2.5-0.5b-instruct
uv run python generate.py --model qwen2.5-0.5b-instruct
uv run python sampling_reference.py qwen2.5-0.5b-instruct
uv run python tokenizer_corpus.py qwen2.5-0.5b-instruct
uv run python chat_reference.py --model qwen2.5-0.5b-instruct
# 9. Download the larger SmolLM2 targets of speculative decoding (0.7.0). The 360M gets fixtures (about 2.5 GB, about 20 minutes, float64);
#    the 1.7B is measured for speed only and has none. The 135M-Instruct of step 7 is the drafter.
uv run python download.py smollm2-360m-instruct
uv run python generate.py --model smollm2-360m-instruct
uv run python sampling_reference.py smollm2-360m-instruct
uv run python chat_reference.py --model smollm2-360m-instruct
uv run python download.py smollm2-1.7b-instruct
cd ..

# 10. Build and test the engine (the fast tier, about 4 minutes; see Engine)
scripts/fast-tier.sh
```

`models/` and `fixtures/` are git-ignored. The prompt set, the oracle's lockfile and the pinned model commit are committed, so steps 2 to 4 and 7 rebuild them on any machine.

## Oracle scripts

Run them from `oracle/` with `uv run python <script>`. They find the repository root themselves.

| Script | Arguments | What it does |
| --- | --- | --- |
| `download.py` | `smollm2-135m` (the default) or `smollm2-135m-instruct` | Fetches `config.json`, `model.safetensors` and `tokenizer.json` of the chosen model, `HuggingFaceTB/SmolLM2-135M` or `HuggingFaceTB/SmolLM2-135M-Instruct`, at its pinned commit into `models/<model-id>/` (the instruct model also gets `tokenizer_config.json`, which only the oracle reads, for the chat template). Checks the commit and file sizes. Safe to re-run: files already present are not downloaded again. The download is anonymous, so a stale Hugging Face token on the machine does not matter. |
| `generate.py` | `--out DIR` (optional) | Runs the model through Hugging Face `transformers` on CPU twice, in float64 (the reference the correctness checks judge by; RMSNorm and softmax are forced to float64, the rotary tables stay as the library makes them) and in float32 (the library's default, reported against), and writes two safetensors files per prompt (`<id>.safetensors`, `<id>.f64.safetensors`) plus `manifest.json`. Without `--out` it writes to `fixtures/smollm2-135m/`. Needs the model from `download.py`. |
| `sampling_reference.py` | none | Run after `generate.py`. Reads the stored float64 logits (it does not run the model again) and writes, per prompt, the distribution the reference library's repetition penalty, temperature, top-k and top-p processors give for each setting in `sampling_settings.json` (`<id>.sampling.safetensors`, about 23 MB in all, in about 1 s), and adds a `sampling` entry to the manifest. Used by the sampling checks (FR-31). |
| `chat_reference.py` | `--out DIR` (optional) | Needs the instruct model from `download.py smollm2-135m-instruct`. Renders each conversation in `conversations.json` with the reference library's chat template, encodes it, runs the instruct model in float64 (the same reference setup as `generate.py`, in `reference_common.py`), and writes `chat.json` and one `<id>.f64.safetensors` per conversation (the logits at every prompt position) to `fixtures/smollm2-135m-instruct/`, with a greedy reply of up to 64 tokens. That folder has no `manifest.json`, so the correctness checks S-1 to S-4 never judge the instruct model; its template is judged (S-11) and its logits and replies are reported only. |
| `validate_prompts.py` | none | Prints token counts per prompt and fails if `oracle/prompts.json` breaks a category rule. |
| `tokenizer_corpus.py` | none | Runs the reference tokenizer over about 4,000 strings (the prompts, edge cases and seeded random mixtures of Thai, white space, contractions, digits and emoji) and writes the expected pre-tokenizer pieces and token IDs, plus the oracle's decoded text for every string, every single token and 4,000 random ID sequences, to `fixtures/smollm2-135m/tokenizer-corpus.json`. The engine's tokenizer tests compare against it. Needs the model from `download.py`. |
| `unicode_classes.py` | none | Measures which characters the reference treats as letters, numbers and white space, by running every Unicode scalar value through its pre-tokenizer, and writes `crates/oxygen/src/tokenizer/unicode_classes.rs`. That file is committed; re-run the script only after changing the model revision. |
| `rope_reference.py` | none | Prints the reference's rotary-embedding cosines and sines for SmolLM2 (positions 1 and 5000) as Rust constants. They are pasted into the engine's RoPE test, so the script is only needed to regenerate them. Needs the model from `download.py`. |

`--out` is for comparing runs: for example, `uv run python generate.py --out /tmp/run2` writes a second set that you can diff against the first. The engine's tests only read `fixtures/smollm2-135m/`.

### Changing things

- **Prompts:** edit `oracle/prompts.json`, run `validate_prompts.py`, then re-run `generate.py`. Fixtures are not versioned, so regenerate them after any change.
- **Model revision:** each model's pinned commit is in `MODELS` in `oracle/download.py`. Changing one invalidates every stored fixture of that model.
- **Conversations:** edit `oracle/conversations.json` and re-run `chat_reference.py`.
- **Another machine's fixtures:** the float32 files can differ from yours by the library's own rounding, up to about 7e-4 in logits from the float64 result, which is why the checks judge by the float64 files; those differed by about 2e-6 between thread counts on one machine and have not been compared across machines. `manifest.json` records which machine and library versions produced them.

## Engine

```sh
cargo build                   # debug build
scripts/fast-tier.sh          # the phase gate (0.7.1): the library's tests, the integration tests on the tiny models and fixtures, the CLI package's tests and the real-pair smokes; 665 passed, 0 failed, 7 ignored, about 4.5 minutes
scripts/slow-tests.sh         # the slow tier, started detached (log: /tmp/oxygen-slow-tests.log): the real-pair sweeps marked `#[ignore = "slow: real pair"]` (S-14 over every prompt at k 1, 4 and 8 in both weight modes and at 1 and 12 threads, the 1.7B subset, S-13 over every model, and from 0.7.1 the chat sweep S-16 over the 360M's stored conversations, about 3 minutes; about 31 minutes) and then the whole-model sweeps `int8_deviation` and `qwen_threads`
cargo test                    # every test that is not ignored (optimized, debug assertions on); 610 tests at 0.6.0, 689 now (the fast tier's 665 and the 24 tests of `int8_deviation` and `qwen_threads`, counted and not run as one command), about 7 minutes of test time with both models' fixtures (SmolLM2 alone: about 2 minutes), of which the thread-count tests and the int8 deviation tests on Qwen2.5 take the most
cargo test --no-fail-fast     # same, but keeps running other test files after one fails
cargo build --release         # optimized build; the binary is target/release/emberly-oxygen
```

`cargo test --test correctness -- --nocapture` prints the harness's table for a passing run: each category's worst error against the float64 reference (what S-1 to S-4 judge) and, in separate columns labelled as reported only, against the float32 reference. `cargo test --test correctness chat_harness -- --nocapture` prints the chat template check (S-11) and the instruct model's reported-only figures.

The correctness harness never downloads files and never runs Python: if `models/` or `fixtures/` is missing, it fails and names the command that creates it.

## Command-line tool

```sh
emberly-oxygen generate --model <DIR> --max-new-tokens <N> [--temperature <T>] [--top-k <K>] [--top-p <P>] [--repetition-penalty <R>] [--seed <N>] [--threads <N>] [--weights <f32|int8>] [--draft-model <DIR> [--draft-length <K>]] [--stats] [-v|-vv|-vvv] [--log-file <PATH>] [PROMPT]
```

For example, after `cargo build --release`:

```sh
target/release/emberly-oxygen generate --model models/smollm2-135m --max-new-tokens 32 "The quick brown fox"
```

By default it generates greedily (always the highest-scoring token); with `--temperature` above 0 it samples. It streams the text to standard output as it is produced. Standard output carries the generated text and nothing else; everything else goes to standard error.

| Option | What it does |
| --- | --- |
| `--model <DIR>` | Model directory with `config.json`, `model.safetensors` and `tokenizer.json`. Required. |
| `--max-new-tokens <N>` | The most tokens to generate. Required. Generation also stops at the end-of-sequence token, which is not printed. `0` checks the prompt and prints nothing. |
| `--temperature <T>` | Divides the logits by `T`. `0`, the default, is greedy selection, and then the other sampling options are ignored with a warning. Above `0` the run is sampled and its seed is printed. |
| `--top-k <K>` | Sample only among the `K` highest-scoring tokens; tokens tied with the `K`-th stay. `0`, the default, is off. |
| `--top-p <P>` | Sample only among the smallest set of most likely tokens whose probabilities add up to at least `P`, `0 < P <= 1`. `1`, the default, is off. |
| `--repetition-penalty <R>` | For every token already in the prompt or the output, divide a positive score and multiply a negative one by `R`, as the reference library does; `R > 0`. `1`, the default, is off. |
| `--seed <N>` | Seed of the random number generator. The same seed, prompt, settings and build give the same text; the same seed across releases is not promised. When sampling without one, a seed is taken from the clock. Sampling always prints `seed: <N>` to standard error before any text, so a run can be replayed. |
| `PROMPT` | The prompt. Without it, all of standard input is read exactly as given, so `echo hello \| ...` sends `hello` with a trailing newline; use `printf` or `echo -n` to leave it out. Input that is not UTF-8 is an error. |
| `--threads <N>` | Threads for the matrix products and the attention, the calling thread included. Default 12 (fewer on a smaller machine), chosen by the release's sweep, which is the benchmark machine's number of performance cores: **keep the count at or below your machine's performance cores**, since efficiency cores slow every divided product to their pace (16 threads were slower than 12 on the benchmark machine's 12 performance and 4 efficiency cores) and the default only caps at the cores available. 1 runs everything on the calling thread; 0 is rejected. The output does not depend on the count. |
| `--weights <f32\|int8>` | How the matrices are held in memory: `f32` (the default, as published, identical to 0.4.4's output) or `int8` (quantized at load in blocks of 32 values with one f32 scale, about a quarter of the memory, a load 0.25 s slower, and output that differs slightly from `f32`'s by an amount the harness measures per prompt category; it does not depend on `--threads`). Any other value is an error (exit code 1) naming the option and the value. |
| `--draft-model <DIR>` | A smaller model that drafts for `--model` (0.7.0): it proposes tokens that `--model` checks in one pass. The two must be a pair (same vocabulary size, end-of-sequence token and tokenizer file), or the command exits with code 1 and a message naming what differs, before any weights are read. The text is `--model`'s own: greedy output is identical to running without it, and a seeded sampled run replays. `--weights` and `--threads` apply to both models. SmolLM2-135M-Instruct drafts for SmolLM2-360M-Instruct and 1.7B-Instruct. `chat` takes it too (0.7.1, see Chat). On this machine it was not faster than the target alone (see the release note). |
| `--draft-length <K>` | Tokens proposed per round, 1 to 16 (anything else exits with code 1 naming the option and the value); the default is 4 (an initial value, not tuned). Needs `--draft-model`: alone it is a usage error (exit code 2). |
| `--stats` | Prints to standard error: model load time (both models with `--draft-model`), prompt and generated token counts, time to first token and generation throughput; with `--draft-model` one more line, `speculation:`, gives the drafter, `k`, the rounds, the proposals made and accepted, the acceptance rate and the tokens committed per target pass. The first generated token counts as prompt work: time to first token runs from receiving the prompt to choosing the first token, and throughput is the tokens after the first per second after it. |
| `-v`, `-vv`, `-vvv` | Log to standard error: `-v` model summary (with the thread count), prompt token count and a run summary with timings; `-vv` adds one line for the prompt (its token count and time) and one per decode step (position, token, its text, the top 5 candidates, step time; `next` is the token chosen); `-vvv` adds one line per layer per step (residual-stream norms and the position each head attends to most). Each line shows where it happened, for example `generate:step{pos=3}:layer{idx=0}`. By default only warnings and errors are logged. With `--draft-model` (0.7.0), `-v` adds the draft length, the seed and the speculation statistics to the run summary (the two "model loaded" events name both model directories), and `-vv` gives one `round{n}` event per round (proposals, how many were accepted, the round's own token and whether it was a correction, and its time) in place of the per-step lines of the target alone. Output is identical at every level. |
| `--log-file <PATH>` | Writes the log to this file instead of standard error. The file is created before any work. `-vvv` writes 30 lines per token, so use it for long runs. |

Controls apply in the reference library's order: repetition penalty, temperature, top-k, top-p; then one token is drawn. An invalid value (a negative temperature, a top-p outside 0 to 1, a penalty of 0 or less) is an error that names the option and the value.

Exit codes: `0` on success; `1` on an error (missing or unsupported model files, an empty prompt, an invalid sampling value, a prompt plus `--max-new-tokens` longer than the model's context, input that is not UTF-8, a log file that cannot be created, or standard output closed early), with the message on standard error and any text already generated left printed; `2` on a usage error such as a missing option or an unknown flag.

### Chat

```sh
emberly-oxygen chat --model <DIR> [--system <TEXT>] [--max-new-tokens <N>] [--temperature <T>] [--top-k <K>] [--top-p <P>] [--repetition-penalty <R>] [--seed <N>] [--threads <N>] [--weights <f32|int8>] [--draft-model <DIR> [--draft-length <K>]] [--stats] [-v|-vv|-vvv] [--log-file <PATH>]
```

For example, after `cargo build --release` and the instruct model's download:

```sh
target/release/emberly-oxygen chat --model models/smollm2-135m-instruct
```

It reads one message per line from standard input and streams each reply to standard output, followed by a newline. It keeps the conversation: every turn renders the whole history again in the model's chat template. Standard output carries the replies and nothing else; the prompt marker `> `, errors and the seed go to standard error, so a chat can be driven from a pipe (`printf 'What is the capital of France?\n' | ...`). It ends at end of input or a line that is exactly `/exit`; blank lines send nothing.

| Option | What it does |
| --- | --- |
| `--model <DIR>` | Model directory of an instruct model. Required. |
| `--system <TEXT>` | A system message to start the conversation with, instead of the model's default (SmolLM2: "You are a helpful AI assistant named SmolLM, trained by Hugging Face"; Qwen2.5: "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."). |
| `--max-new-tokens <N>` | The most tokens in one reply; default 256. A reply also ends at the model's end-of-turn token, which is not printed. |
| `--temperature <T>` | Default is the loaded model's published one: **0.2** for SmolLM2, **0.7** for Qwen2.5. `0` gives greedy replies. |
| `--top-p <P>` | Default **0.9** for SmolLM2 and **0.8** for Qwen2.5, or `1` (off) when `--temperature 0` is given and this is not, so asking for greedy chat is not answered with a warning about a control you never set. |
| `--threads <N>` | As for `generate`: default 12 (capped at the cores available), best at or below the machine's performance cores; 1 is single-threaded, 0 is rejected. |
| `--weights <f32\|int8>` | As for `generate`. |
| `--top-k <K>`, `--repetition-penalty <R>`, `--seed <N>` | As for `generate`, except that the defaults of `--top-k` and `--repetition-penalty` are the loaded model's: off for SmolLM2, **20** and **1.1** for Qwen2.5 (with `--temperature 0` the ones you did not set are neutral). One generator, built from the seed, serves the whole conversation; when sampling without a seed, one is taken from the clock and `seed: <N>` is printed once to standard error before the first prompt, so the conversation can be replayed. |
| `--draft-model <DIR>`, `--draft-length <K>` | As for `generate` (0.7.1): with `--draft-model` every reply is generated by chain speculation with the loaded model as the target. The pair is checked before any weights load (exit code 1 naming what differs), `--draft-length` is 1 to 16 (default 4, not tuned; alone it is a usage error), and `--weights` and `--threads` apply to both models. Greedy replies equal those of a chat without it, turn for turn; a seeded conversation replays for the same drafter, `k`, seed and messages, and is not promised equal to a chat without a drafter. A turn whose conversation plus `--max-new-tokens` exceeds either model's context is rejected before anything is computed, naming the model. A Qwen2.5 target with a SmolLM2 drafter fails the pair check (the vocabulary sizes differ); a model named as its own drafter passes it and gains nothing. Opt-in, and not measured for speed (see the release note). |
| `--stats` | New in 0.7.1: the model load time once on standard error before the first prompt, and after each reply that turn's statistics (the whole conversation as the prompt token count, the reply's token count, time to first token, generation throughput) and, with `--draft-model`, the turn's `speculation:` line. Standard output is still the replies alone. |
| `-v`, `-vv`, `-vvv`, `--log-file <PATH>` | As for `generate`; each turn is logged like a generation, and the position restarts at 0 each turn because the whole conversation is processed again. |

A turn whose conversation plus `--max-new-tokens` would not fit the model's context (8192 positions) is rejected before anything is computed: the error goes to standard error and the chat continues with the conversation as it was. A message that spells a chat marker such as `<|im_end|>` is read by the tokenizer as the marker, as in the reference library, so it ends its own turn. The exit codes are those of `generate`: `0` at end of input or `/exit`, `1` on an error (a missing model, an invalid sampling value, input that is not UTF-8), `2` on a usage error.

## Benchmark

```sh
cargo bench                   # several minutes (the thread sweep is the longest group); appends to results/benchmarks.jsonl
cargo bench --bench benchmarks -- --weights int8   # the groups that depend on the weights, with int8 weights (rows carry "weights": "int8")
cargo bench --bench benchmarks -- --shipping --model qwen2.5-0.5b-instruct   # the shipping configuration only: the two workloads and the cache size, 3 recorded runs (about 10 to 25 seconds per model and mode); add --weights int8 for int8; --model defaults to smollm2-135m
cargo bench --bench benchmarks -- --speculation --model smollm2-360m-instruct --draft smollm2-135m-instruct   # the speculation group (0.7.0): six prompts, k of 4, greedy and sampled against the target alone, 3 recorded runs after one warm-up (about 3 minutes for the 360M, about 10 for the 1.7B); add --weights int8 for int8; --dry-run lists its cells
cargo bench --bench benchmarks -- --dry-run   # the same, printing the rows instead of appending them (the plain `cargo bench -- --dry-run` fails: the library's own test binary rejects the flag)
```

The harness runs two workloads, a 32-token and a 512-token prompt each followed by 128 generated tokens (texts in `crates/oxygen/benches/prompts.json`), every run in a fresh process: one warm-up and three recorded runs (five before 0.6.0; each row records the count), reported as median, minimum and maximum. It measures time to first token, prompt and generation throughput, model load time and peak memory, and then times the engine's matrix-vector product at each of the model's matrix shapes against `matrixmultiply`, the 0.1.0 index-order loop and partial-sum widths 4, 8, 16 and 32. Each row carries its conditions: version, commit, whether the tree was dirty, machine, build profile, time, (from 0.5.0) the weight format and (from 0.6.0) the model; a run with `--weights int8` records the workloads, the prefill group and the thread sweep, and the weights' size in memory. It refuses a build with debug assertions and needs neither network nor Python.

It also times, in its own process, the matrix-vector kernel at every shape in the model and, since 0.2.0, one sampling step on a vocabulary-sized logit vector for each control (`cargo bench --bench benchmarks -- --sampling-only --dry-run` runs just that group). The two workloads stay greedy, so their rows remain comparable with every earlier release's (from 0.4.0 their prompt time is the batched pass, so those figures rose). Since 0.4.0 a prefill group also times the prompt alone, up to the logits of its last position, at 32, 67, 128, 512 and 644 tokens, once as one step per token (how earlier releases processed a prompt) and once as one batched pass, in the same process (`cargo bench --bench benchmarks -- --prefill-only --dry-run` runs just that group); 67 and 644 tokens are the first and last turn of the ten-turn chat in the 0.3.0 release note. Since 0.4.2 the kernel group also times the batched matrix-matrix product (the 0.4.1 loop, the blocked kernel and `matrixmultiply`) at the three prompt shapes with 128 inputs on one thread. Since 0.4.1 a thread sweep times the prompt (128 and 644 tokens) and the generation of 128 tokens after 32 and after 512 tokens of context at 1, 2, 4, 8, 12 and 16 threads, after checking that every count gives exactly one thread's last logits, and prints the default count its rule picks (`cargo bench --bench benchmarks -- --threads-only --dry-run` runs just that group); every row of every group records its thread count, and the kernel and sampling groups are single-threaded. Chat has no benchmark group of its own, because a turn's cost is the prompt processing over the whole history.

Recorded results come from the benchmark machine only (an Apple M4 Max), after `cargo test` has passed; rows from anywhere else, or with `"dirty": true`, are not results.

## Repository layout

```
crates/oxygen/       the engine library (package emberly-oxygen)
crates/oxygen-cli/   the command-line tool (binary emberly-oxygen)
oracle/              Python reference oracle: the only Python in the project
fixtures/            expected outputs, git-ignored
models/              downloaded model files, git-ignored
results/             cumulative benchmark record
scripts/             the fast and slow test tiers
docs/                requirements, specification, plan, roadmap, per-phase to-dos, release notes
```

## License

AGPL-3.0-or-later. See `LICENSE`.
