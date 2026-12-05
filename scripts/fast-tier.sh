#!/bin/sh
# The fast tier of a phase gate (owner's directive of 2026-12-04), about 5 minutes: the library's unit
# tests, the integration tests on the tiny models and fixtures (no #[ignore]d test runs), the one
# real-pair smoke, and nothing of the slow sweeps. Left out because they are whole-model sweeps of earlier
# phases that this tier does not touch: tests/int8_deviation.rs (226 s) and tests/qwen_threads.rs (119 s),
# which scripts/slow-tests.sh runs. Prints each test binary's summary and the total time.
# usage: scripts/fast-tier.sh
cd "$(dirname "$0")/.." || exit 1
start=$(date +%s)
cargo test --no-fail-fast -p emberly-oxygen --lib \
  --test batched --test bench_support --test chat --test chat_check --test chat_controls --test chat_report --test chat_speculation \
  --test comparison --test correctness --test divergence --test fixture_reader --test instruct_model \
  --test kernel --test negative_controls --test pair_check --test qwen_chat --test qwen_sampling \
  --test qwen_workloads --test report --test reproducibility --test sampled_generation \
  --test sampling_check --test speculation --test verify_pass --test streaming --test threads --test qwen_bias 2>&1
status=$?
cargo test --no-fail-fast -p emberly-oxygen-cli 2>&1 || status=1
echo "FAST TIER exit $status, $(( $(date +%s) - start )) s"
exit $status
