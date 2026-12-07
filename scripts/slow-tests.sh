#!/bin/sh
# The slow tier (Spec §17): the real-model comparisons marked #[ignore], never part of a phase gate. Today that is the
# harness on the whole prompt set against both stored references (tests/quality_real.rs, which prints the report;
# about 40 minutes for the 32.7k prompt) and prompt A against its stored reference (tests/real_model.rs, seconds).
# They need models/gemma-4-26b-a4b-it and the references in $OXYGEN_REFERENCES (default ~/emberly-oxygen-references,
# made by oracle/reference_session.py). `scripts/quality.sh real` prints the same report without the test harness.
#
# usage: scripts/slow-tests.sh [log-file]     (default /tmp/oxygen-slow-tests.log)
# It starts the run detached and returns at once; follow the log with `tail -f <log-file>` and read the last
# `test result:` lines for the summary.
log=${1:-/tmp/oxygen-slow-tests.log}
cd "$(dirname "$0")/.." || exit 1
nohup perl -MPOSIX -e 'setsid; exec @ARGV' sh -c 'OXYGEN_REQUIRE_METAL=1 cargo test --release -p emberly-oxygen --test quality_real --test real_model -- --ignored --test-threads=1 --nocapture' > "$log" 2>&1 &
echo "slow tier started (pid $!), log: $log"
