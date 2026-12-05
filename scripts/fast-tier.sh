#!/bin/bash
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
# Every run keeps its whole output in target/fast-tier-<time>-<pid>.log (a name no other run shares), so a failure
# can be read afterwards; the newest 20 logs are kept.
mkdir -p target
stamp="$(date +%Y%m%d-%H%M%S)-$$"
LOG="target/fast-tier-$stamp.log"
exec > >(tee "$LOG") 2>&1
export OXYGEN_REQUIRE_METAL=1   # a missing Metal device fails the hardware tests instead of skipping them
start=$(date +%s)
NEW_TESTS="--test meter --test gpu --test zero_copy --test hc1_dependencies --test gguf --test model_config --test weights_load --test tiny_models --test quality_helper --test kernels --test layers --test kv --test decode --test prompt_kernels --test prompt --test spm_tokenizer --test chat_template --test engine --test quality_harness --test q6k_model --test real_model --test bench"
KEPT_UNITS="model:: gguf:: meter:: gpu:: tokenizer:: sampling:: rng:: safetensors:: error::"
status=0
cargo check --workspace --all-targets > target/fast-tier-$stamp.check.log 2>&1 || status=1
tail -3 target/fast-tier-$stamp.check.log
# shellcheck disable=SC2086
cargo test --no-fail-fast -p emberly-oxygen $NEW_TESTS 2>&1 || status=1
# the commands, through the built binary on the tiny model (Phase 9); the 0.x CLI tests stay out like the other 0.x tests
cargo test --no-fail-fast -p emberly-oxygen-cli --test gemma 2>&1 || status=1
for f in $KEPT_UNITS; do filters="$filters $f"; done
# shellcheck disable=SC2086
cargo test --no-fail-fast -p emberly-oxygen --lib -- $filters 2>&1 || status=1
# the quality harness's one command on the tiny model (task 11.4): offline, a report with no verdict; its text is kept
scripts/quality.sh tiny > "target/fast-tier-$stamp.quality.txt" 2> "target/fast-tier-$stamp.quality.err" || { status=1; cat "target/fast-tier-$stamp.quality.err"; }
grep -q "No threshold is set" "target/fast-tier-$stamp.quality.txt" || status=1
echo "quality report on the tiny model: $(wc -l < "target/fast-tier-$stamp.quality.txt") lines (target/fast-tier-$stamp.quality.txt)"
# the oracle's own tests: tiny models, layer-by-layer equals whole-model, the prompt set, and the 0.x helpers
olog="$PWD/target/fast-tier-$stamp.oracle.log"
(cd oracle && uv run --frozen python -m unittest test_tiny_models test_prompt_set test_oracle test_chat_template test_tiny_tokenizer test_real_reference test_reference_session > "$olog" 2>&1) || status=1
cat "$olog"
echo "FAST TIER exit $status, $(( $(date +%s) - start )) s (log: $LOG)"
ls -1t target/fast-tier-*.log 2>/dev/null | tail -n +61 | xargs rm -f 2>/dev/null
exit $status
