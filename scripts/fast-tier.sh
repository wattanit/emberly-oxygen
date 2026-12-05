#!/bin/sh
# The fast tier of a phase gate (owner's rule, about 5 minutes): unit tests, the tiny Gemma-4-shaped models
# through the kernels, the harness on a tiny model, and the one short real-model smoke (from Phase 7). The slow
# real-model sweeps are #[ignore]d and never run here.
#
# Phase 1 of 1.0.0-alpha.1 moved the 0.x engine to crates/oxygen/src/legacy/ and took its tests out of the
# gate: they ran 665 tests in 235 s before and after the move (identical), the code does not change, and
# Phase 10 deletes it. The gate still checks that the whole workspace, legacy and its tests included, compiles.
# New test targets are added to NEW_TESTS as the phases create them.
# usage: scripts/fast-tier.sh
cd "$(dirname "$0")/.." || exit 1
start=$(date +%s)
NEW_TESTS="--test meter --test gpu --test zero_copy --test hc1_dependencies --test gguf --test model_config --test weights_load --test tiny_models"
KEPT_UNITS="model:: gguf:: meter:: gpu:: tokenizer:: sampling:: rng:: safetensors:: error::"
status=0
cargo check --workspace --all-targets > /tmp/oxygen-check.log 2>&1 || status=1
tail -3 /tmp/oxygen-check.log
# shellcheck disable=SC2086
cargo test --no-fail-fast -p emberly-oxygen $NEW_TESTS 2>&1 || status=1
for f in $KEPT_UNITS; do filters="$filters $f"; done
# shellcheck disable=SC2086
cargo test --no-fail-fast -p emberly-oxygen --lib -- $filters 2>&1 || status=1
# the oracle's own tests: tiny models, layer-by-layer equals whole-model, the prompt set, and the 0.x helpers
(cd oracle && uv run --frozen python -m unittest test_tiny_models test_prompt_set test_oracle > /tmp/oxygen-oracle.log 2>&1; r=$?; tail -6 /tmp/oxygen-oracle.log; exit $r) || status=1
echo "FAST TIER exit $status, $(( $(date +%s) - start )) s"
exit $status
