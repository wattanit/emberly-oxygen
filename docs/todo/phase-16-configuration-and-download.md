# Phase 16 — The configuration file and the download command: To-do

Working checklist for Phase 16 of the [alpha.2 implementation plan](../emberly-oxygen-implementation-plan-1.0.0-alpha.2.md) (M2). Tick items as they land; one phase is one commit, tests first.

Proves: Every setting can come from a TOML file, the command line overrides it and it overrides the defaults, the settings in effect are logged, and `download` fetches the pinned files and checks them, and nothing else on the machine connects to the network.

Satisfies: C-1, FR-105 (settings), FR-106, FR-89, HC-5, Spec §8.1, §13, §15.

Out of scope: the presets' keys (alpha.3), the server (Phase 17).

Effort: 6 to 9 agent-hours. Gate: the fast tier only.

## 16.1

- [ ] Add `toml`, `ureq` and `sha2` at locked versions (Spec §15 names them; no other dependency). The `unsafe` and HC-1 dependency tests still pass; a test fails if `ureq` is used anywhere but the download module (HC-5). Cites: Spec §15, HC-1, HC-5. Full text: the plan's task 16.1.

## 16.2

- [ ] Tests first for the configuration: the file at `~/.config/emberly-oxygen/config.toml` or `--config PATH`; keys for the context, the idle unload period, the port, the model directory, the statistics setting and the sampling defaults the commands already have; the precedence command line over file over defaults; an unknown key, a wrong type and a value out of range are errors naming the key and the file (FR-30's reason); a missing file named by `--config` is an error, a missing default file is not. The settings in effect are logged at the run-summary level (C-1). Cites: C-1, FR-30, FR-12. Full text: the plan's task 16.2.

## 16.3

- [ ] Wire the file into `generate`, `chat` (and, in Phase 17, `serve`) through one settings structure in the command-line crate, not in the library; `--model-dir` defaults to `~/.cache/emberly-oxygen/models/<name>`. Cites: C-1, FR-105, Spec §13. Full text: the plan's task 16.3.

## 16.4

- [ ] Tests first for `download`: the pin (`model-pin.toml`) is embedded in the binary; each file is fetched anonymously from the host with `ureq` to a `.part` file, resumed with a range request when a `.part` exists, checked against its pinned size and SHA-256, and renamed only when it matches; a mismatch deletes the `.part` and fails naming the file and both hashes; a present and matching file is skipped. The tests use a local test server on `127.0.0.1` that this phase writes (no network in any test), with a truncated body, a wrong hash and a resumed transfer. The command is never run implicitly: a missing model is an error naming `emberly-oxygen download` (FR-106). Cites: FR-106, FR-89, HC-5. Full text: the plan's task 16.4.

## 16.5

- [ ] `download --check` verifies the files already on disk against the pin without connecting (the same check as `scripts/verify-pin.sh`), and a real run of `download` against the real host is **not** made in this phase (the model is already on disk; a run would move 14.4 GB): it is the owner's to try (§7, decision 7). Gate: fast tier. Cites: FR-106, HC-5. Full text: the plan's task 16.5.

Exit check: Configuration precedence and error tests pass; download tests pass against the local test server; no network connection is made by any test (a test checks the only user of `ureq`); fast tier passes.
