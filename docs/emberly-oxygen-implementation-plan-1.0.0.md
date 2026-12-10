# Emberly Oxygen — Implementation Plan for Release 1.0.0

Dec 10, 2026 · @Wattanit

**Target release:** 1.0.0\
**Status:** approved (the lead, as delegated document owner, 2026-12-10, on the owner's "Let's finish up the 1.0.0")\
**Owner:** Wattanit\
**Built against:** Emberly Oxygen — Requirements 1.0 and Emberly Oxygen — Technical Specification 1.0, both as of `develop` at `d34ba5e` (this branch is cut from that commit).

A living working document, not part of the SFD suite. 1.0.0 is a closing release with no new phases: alpha.4's engine, the one-time sustained chat (FR-8), and the loading fix for a 24 GB Mac, all already on `develop`, plus the release work below.

## 1. Already on `develop` (since alpha.4)

| Work | Cites |
|---|---|
| The sustained 30-minute chat in the benchmark harness, run once for the three engines; package power of its rows marked unavailable | FR-8, FR-100 |
| The weights file mapped in two GPU buffers when it exceeds the device's largest buffer, split at a tensor boundary, with tests | FR-89, FR-91 |

## 2. Release tasks

| Task | Exit check |
|---|---|
| Version `1.0.0` in `Cargo.toml` | builds; fast tier passes |
| One quality run against the stored references with the alpha.4 marks and the task check (no new reference run) | scorecard in `docs/references/1.0.0-quality-report.txt` |
| Release note `docs/releases/1.0.0.md` with the M4 Max, sustained and 24 GB M5 figures; README: 24 GB supported, 16 GB tight | the lead's docs check |
| Requirements §15: the open questions that 1.0.0 answers or partly answers | the lead's docs check |
| Tag `v1.0.0` on `develop`, merge into `main` with a merge commit | on the owner's go; no push without the owner |

Estimate: about an hour of wall-clock time, most of it the unattended quality run.
