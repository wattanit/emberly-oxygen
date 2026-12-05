# Phase 1 — Meter and Metal bring-up (the first risk spikes): To-do

Working checklist for Phase 1 of the [implementation plan](../emberly-oxygen-implementation-plan-1.0.0-alpha.1.md) (M1, step 1). Tick items as they land; one phase is one commit, tests first.

Proves: IOReport gives energy readings on this machine without administrator rights, a Metal kernel compiled from our own source runs through a `gpu/` module whose `unsafe` is confined, mapped file spans can be wrapped as Metal buffers without a second copy, and the 0.x code has been moved aside without changing one test result.

Satisfies: FR-99, A-1, HC-1, Spec §2, §3.1, §10, §15, §19 (item 2).

Out of scope: cache reuse across turns, thinking behaviour, the HTTP API, presets and the governor, kernel tuning, any benchmark before Phase 13, a sustained workload, other models.

## 1.1

- [ ] On the unchanged branch run the 0.x fast tier and record its counts and time. Cites: Spec §1.2, §17. Full text: the plan's task 1.1.

## 1.2

- [ ] Add `objc2`, `objc2-foundation`, `objc2-metal` and `objc2-core-foundation` at locked versions with only the features the engine uses. Cites: HC-1, Spec §15. Full text: the plan's task 1.2.

## 1.3

- [ ] IOReport spike, as the ordinary user: declare the IOReport functions in `meter/ioreport.rs` (our own `extern` block), subscribe to the Energy Model group, sample around an idle second, a CPU burn and a GPU burn (a Metal loop). Cites: FR-99, Spec §10, §19. Full text: the plan's task 1.3.

## 1.4

- [ ] `meter/` proper: `start` and `stop` return joules per component, their sum as package energy and average power over the interval, plus the thermal state (`ProcessInfo.thermalState`) and the process's memory footprint. Cites: FR-99, FR-98, Spec §10. Full text: the plan's task 1.4.

## 1.5

- [ ] `gpu/` spike: device and queue, MSL compiled at run time from embedded source, a buffer, one trivial kernel (16-bit in, 32-bit accumulate), one command buffer, completion awaited by blocking, never by polling. Cites: A-1, HC-1, Spec §2, §5.1, §14, §15. Full text: the plan's task 1.5.

## 1.6

- [ ] Zero-copy spike: map a 2 GB scratch file, wrap page-aligned spans with `newBufferWithBytesNoCopy`, read it from a kernel, and show the process footprint does not double. Cites: FR-91, Spec §3.1. Full text: the plan's task 1.6.

## 1.7

- [ ] Write the findings in §5, and in §6 if IOReport needs rights (the fallback of Spec §10: `powermetrics` in the benchmark harness only, power reported unavailable in live statistics). Cites: Spec §10, §19. Full text: the plan's task 1.7.

Exit check: IOReport result recorded (works without rights, or the fallback stated); the Metal kernel and the zero-copy read pass; `unsafe` is confined (test); 0.x counts equal after the move; fast tier passes.

Notes: slow or real-model runs in this phase: none. Nothing is pushed, tagged or merged.
