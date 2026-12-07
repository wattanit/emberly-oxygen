#!/bin/bash
# The quality harness (Phase 11; FR-7: one command, offline, no Python). It judges the engine against the stored
# references and prints a report of measures, per category. The real model's run also holds them against the alpha.4 marks
# (Requirements §11) and ends with a scorecard; the tiny model's run has no marks and gives no verdict.
#
#   scripts/quality.sh tiny             the tiny model against its stored references (fast tier; about 10 s)
#   scripts/quality.sh real [DIR]       (with the S-20 task check, oracle/tasks.json) the 26B against the real references under DIR (default references/), which
#                                       holds same-weights/ and optionally unquantized/ and manifest.json (slow tier;
#                                       needs Phase 7 and the oracle's finished references)
#   scripts/quality.sh -- ARGS...       the command's own options, see `emberly-oxygen quality --help`
#
# The report is printed to standard output; the exit status is 0 when it was produced (and, for `real`, every mark is
# met) and 1 on an error or an unmet mark. Re-score a stored report with `emberly-oxygen score REPORT`.
cd "$(dirname "$0")/.." || exit 1
export OXYGEN_REQUIRE_METAL=1
profile=()   # the tiny model runs in the dev profile, already built by the tests; the real one needs --release
bin() { cargo run -q "${profile[@]}" -p emberly-oxygen-cli -- quality "$@"; }
case "${1:-tiny}" in
  tiny)
    t=crates/oxygen/tests/data/tiny/tiny-q40
    args=(--model-dir "$t" --reference "$t" --margin 8 --context 160 --conversations crates/oxygen/tests/data/chat/gemma-4-26b-a4b-it.json)
    # S-11's token IDs need the 26B's tokenizer files (a few MB, not the weights); without them only the text is judged
    [ -f models/gemma-4-26b-a4b-it/tokenizer.json ] && args+=(--conversation-tokenizer models/gemma-4-26b-a4b-it)
    bin "${args[@]}"
    ;;
  real)
    profile=(--release)
    r="${2:-references}"
    m=models/gemma-4-26b-a4b-it
    args=(--marks alpha4 --model-dir "$m" --reference "$r/same-weights" --conversations crates/oxygen/tests/data/chat/gemma-4-26b-a4b-it.json --conversation-tokenizer "$m" --tasks oracle/tasks.json)
    [ -d "$r/unquantized" ] && args+=(--unquantized "$r/unquantized")
    [ -f "$r/manifest.json" ] && args+=(--manifest "$r/manifest.json")
    bin "${args[@]}"
    ;;
  --) shift; bin "$@" ;;
  *) echo "usage: scripts/quality.sh tiny | real [DIR] | -- ARGS..." >&2; exit 2 ;;
esac
