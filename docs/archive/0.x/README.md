# Emberly Oxygen 0.x archive

The documents of the 0.x line (0.1.0 to 0.7.1), the learning project. They are kept as a record, unchanged except for their location. They no longer govern new work: 1.0 has its own foundation documents in `docs/`.

| What | Where |
| --- | --- |
| Final Requirements (0.21, approved) | [emberly-oxygen-requirements.md](emberly-oxygen-requirements.md) |
| Final Technical Specification (0.18, approved) | [emberly-oxygen-technical-specification.md](emberly-oxygen-technical-specification.md) |
| Roadmap as of 0.7.1 | [high-level-roadmap.md](high-level-roadmap.md) |
| Implementation plans, one per release | `emberly-oxygen-implementation-plan-0.*.md` |
| Per-phase to-dos (phases 1 to 52) | [todo/](todo/) |
| Release notes | [releases/](releases/) |
| README as of 0.7.1 (setup, oracle, tests, CLI, benchmarks) | [README-0.7.1.md](README-0.7.1.md) |

The same files are at their original paths at tag `v0.7.1`. Requirement and specification IDs in the 0.x code and tests (`FR-…`, `S-…`, `M…`) refer to the documents here.

Headline results of 0.x, in short:

- Correctness against a float64 reference: worst logit error 2.73e-4 across both families.
- On an M4 Max CPU, SmolLM2-135M generates about 160 tokens/s and Qwen2.5-0.5B about 87 tokens/s (f32) or 112 (int8).
- 8-bit weights cut memory to about a quarter and sped decoding up only on the larger models.
- Chain speculative decoding was slower than the target alone in 45 of 48 measured cases (0.7.0).
