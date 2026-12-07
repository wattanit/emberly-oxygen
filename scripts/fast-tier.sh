#!/bin/bash
# The fast tier of a phase gate (owner's rule, about 5 minutes; Spec §17): the library's unit tests, the tiny
# Gemma-4-shaped models through the kernels, the chat template and tokenizer checks, the harness on a tiny model, the
# commands through the built binary, the oracle's own tests and the one short real-model smoke (task 7.6). The slow
# real-model sweeps are #[ignore]d and never run here (scripts/slow-tests.sh). Phase 10 deleted the 0.x engine and its
# tests (docs/phase-10-coverage.md says what covers each requirement they verified), so every test target of the
# workspace runs.
# usage: scripts/fast-tier.sh
cd "$(dirname "$0")/.." || exit 1
# Every run keeps its whole output in target/fast-tier-<time>-<pid>.log (a name no other run shares), so a failure
# can be read afterwards; the newest 20 logs are kept.
mkdir -p target
stamp="$(date +%Y%m%d-%H%M%S)-$$"
LOG="target/fast-tier-$stamp.log"
exec > >(tee "$LOG") 2>&1
export OXYGEN_REQUIRE_METAL=1   # a missing Metal device fails the hardware tests instead of skipping them
export OXYGEN_REQUIRE_REFERENCES=1   # the kernel guard (tests/kernel_guard.rs) needs the stored references: ~/emberly-oxygen-references or $OXYGEN_REFERENCES
start=$(date +%s)
status=0
cargo check --workspace --all-targets > target/fast-tier-$stamp.check.log 2>&1 || status=1
tail -3 target/fast-tier-$stamp.check.log
# every test target: the libraries' unit tests (the tokenizer's among them), the integration tests, and the commands
# through the built binary on the tiny model (Phase 9)
cargo test --no-fail-fast --workspace 2>&1 || status=1
# the quality harness's one command on the tiny model (task 11.4): offline, a report with no verdict; its text is kept
scripts/quality.sh tiny > "target/fast-tier-$stamp.quality.txt" 2> "target/fast-tier-$stamp.quality.err" || { status=1; cat "target/fast-tier-$stamp.quality.err"; }
grep -q "No threshold is set" "target/fast-tier-$stamp.quality.txt" || status=1
echo "quality report on the tiny model: $(wc -l < "target/fast-tier-$stamp.quality.txt") lines (target/fast-tier-$stamp.quality.txt)"
# the oracle's own tests: tiny models, layer-by-layer equals whole-model, the prompt set, the chat template and the tokenizer-table helpers
olog="$PWD/target/fast-tier-$stamp.oracle.log"
(cd oracle && uv run --frozen python -m unittest test_tiny_models test_prompt_set test_oracle test_chat_template test_tiny_tokenizer test_real_reference test_reference_session > "$olog" 2>&1) || status=1
cat "$olog"
echo "FAST TIER exit $status, $(( $(date +%s) - start )) s (log: $LOG)"
ls -1t target/fast-tier-*.log 2>/dev/null | tail -n +61 | xargs rm -f 2>/dev/null
exit $status
