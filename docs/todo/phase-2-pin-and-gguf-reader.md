# Phase 2 — The pin, the download and the GGUF reader: To-do

Working checklist for Phase 2 of the [implementation plan](../emberly-oxygen-implementation-plan-1.0.0-alpha.1.md) (M1, step 2). Tick items as they land; one phase is one commit, tests first.

Proves: The pinned files are known byte for byte, the exact tensor types of the GGUF are recorded (Spec §19 item 1), the loader reads the directory, rejects what it does not support and maps the weights without copying them.

Satisfies: FR-89, FR-11, FR-12, FR-90, FR-91, Spec §1.1, §3.1, §4, §19 (item 1).

Out of scope: cache reuse across turns, thinking behaviour, the HTTP API, presets and the governor, kernel tuning, any benchmark before Phase 13, a sustained workload, other models.

## 2.1

- [x] Owner-approved download (decision 1): the official QAT GGUF and `config.json`, `tokenizer.json`, `generation_config.json` at one pinned revision, fetched with the oracle's `download.py` (Python is allowed in the oracle, HC-3; the Rust download is M2). Cites: FR-89, FR-11, Spec §4, §19. Full text: the plan's task 2.1.

## 2.2

- [x] `gguf/` reader, tests first against a hand-built GGUF in the test (header, every metadata value type, tensor directory, alignment, data offset, 3-dimensional expert tensors) and against truncated and corrupt inputs, each a typed error naming what failed. Cites: FR-11, FR-12, Spec §1.1, §3.1. Full text: the plan's task 2.2.

## 2.3

- [x] Tensor inventory (an ignored test that prints): every tensor's name, shape and type, bytes and count per type, the expert tensors' layout, which tensors are vision tensors. Cites: Spec §3.1, §19. Full text: the plan's task 2.3.

## 2.4

- [x] The typed Gemma 4 text configuration from `config.json`, and its checks (FR-12): every field the file declares is implemented, shown to be off, or rejected naming the field and value; the GGUF metadata is compared field by field. Cites: FR-12, FR-89, Spec §4. Full text: the plan's task 2.4.

## 2.5

- [x] Vision tensors are recognised by name and left unmapped (loading test: no span of them is wrapped, resident memory shows it); a request with an image is not yet reachable, so only the loader half of FR-90 is tested. Cites: FR-90, FR-13, Spec §6. Full text: the plan's task 2.5.

## 2.6

- [x] Weights as Metal buffers: map the real file, wrap it in spans (Phase 1's result), build the tensor table, no computation. Cites: FR-91, Spec §3.1. Full text: the plan's task 2.6.

## 2.7

- [x] Gate: fast tier. Cites: Spec §17. Full text: the plan's task 2.7.

Exit check: `model-pin.toml` committed with verified hashes; §19 item 1 answered in §5; the loader's rejection tests pass; the real file maps without a second copy; fast tier passes.

Notes: slow or real-model runs in this phase: real-file loading checks only (seconds, warm). Nothing is pushed, tagged or merged.

Note: `Q6_K` is accepted for `token_embd.weight` only, pending the owner (plan §7, item 11).
