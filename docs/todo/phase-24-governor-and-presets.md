# Phase 24 — The governor and the presets: To-do

Working checklist for Phase 24 of the [alpha.3 implementation plan](../emberly-oxygen-implementation-plan-1.0.0-alpha.3.md) (M3). Tick items as they land; one phase is one commit, tests first.

Proves: The engine keeps a thermal limit, a power limit or a speed cap the user chose, says which one held and what it cost, and never changes a token (S-21).

Satisfies: FR-94, FR-95, FR-97, FR-99, FR-105, FR-38, HC-6, S-21, C-1, Spec §9, §10, §13.

Out of scope: automatic switching by power source (Requirements §2.2), the sustained check (before 1.0.0).

Effort: 10 to 15 agent-hours. Gate: the fast tier only.

## 24.1

- [x] Tests first: the governor as a pure state machine with a fake clock, thermal state and power readings: no delay with no limit; the delay lengthens step by step at or above the thermal limit and shortens with hysteresis below it; the power averaged over the last few seconds is held at or below the limit; a speed cap adds the delay that keeps a reply's average at or below it; the binding limit is the one that held the most delay, and the speed lost is the speed with no delay minus the speed achieved. Cites: FR-94, FR-95, FR-97, Spec §9. Full text: the plan's task 24.1.

## 24.2

- [x] `governor/` in the library: sampled every 250 ms from the thermal state and the meter; the one control is a delay between tokens, taken as a timed wait (nothing spins and nothing polls, FR-98). With no limit binding the cost is zero. Cites: Spec §9, FR-98. Full text: the plan's task 24.2.

## 24.3

- [x] The presets `balanced` (default), `cool`, `battery`, `max` of Spec §9; `--preset NAME` and the values `--thermal-limit`, `--power-limit`, `--speed-cap` in `generate`, `chat` and `serve`; the same keys in the configuration file (command line over file over defaults, logged with their source); an unknown preset is an error that lists the names; a request to the server cannot change them (FR-105). Cites: FR-95, FR-105, FR-38, C-1, Spec §13. Full text: the plan's task 24.3.

## 24.4

- [x] Statistics: the preset, the binding limit and the speed it cost, in `--stats` and in `x_oxygen`. Cites: FR-97, FR-99. Full text: the plan's task 24.4.

## 24.5

- [x] Set the values from measurement, after phases 21 and 22: `balanced`'s average package power on a short chat, three runs of about 30 seconds, then `cool` at half and `battery` at a third (Spec §9), in the meter's own units (its package figure ran 1.3 times `powermetrics`' CPU, GPU and ANE sum in alpha.1; the limits are about the meter's figure, so the ratio does not matter, and §5 says so). Written to §5 as a proposal for the owner to tune. Cites: Spec §9, §19. Full text: the plan's task 24.5.

## 24.6

- [x] S-21 on the tiny model: every preset, and the ends of each setting's range, give the greedy tokens of `balanced` exactly (a preset that changes only timing changes no token); a speed cap binds and is honoured to a stated tolerance; the stats name it. The real-model check is Phase 25's. Gate: fast tier. Cites: S-21, HC-6. Full text: the plan's task 24.6.

Exit check: The governor tests pass; every preset gives `balanced`'s tokens on the tiny model; a cap binds and is reported; the values are proposed in §5; the fast tier passes.
