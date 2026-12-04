#!/bin/sh
# The slow tier (owner's directive of 2026-12-04): the real-pair sweeps marked
# #[ignore = "slow: real pair"] (S-14 over 12 prompts x k 1/4/8 x f32/int8 x thread counts, the 1.7B
# subset, the NoRollback control on the real pair; about 28 minutes; and, from 0.7.1, the chat sweep S-16
# over the 360M's stored conversations; about 3 minutes), plus the two measurement tests
# that were already ignored, then the two whole-model sweeps of earlier phases that the fast tier leaves
# out (tests/int8_deviation.rs and tests/qwen_threads.rs). Never part of a phase gate.
#
# usage: scripts/slow-tests.sh [log-file]     (default /tmp/oxygen-slow-tests.log)
# It starts the run detached and returns at once; follow the log with `tail -f <log-file>` and read
# the last `test result:` lines for the summary.
log=${1:-/tmp/oxygen-slow-tests.log}
cd "$(dirname "$0")/.." || exit 1
nohup perl -MPOSIX -e 'setsid; exec @ARGV' sh -c 'cargo test --release -- --ignored --test-threads=1; cargo test --release --test int8_deviation --test qwen_threads -- --test-threads=1' > "$log" 2>&1 &
echo "slow tier started (pid $!), log: $log"
