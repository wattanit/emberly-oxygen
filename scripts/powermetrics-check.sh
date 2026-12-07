#!/bin/bash
# The power cross-check (plan task 13.4; FR-99, Spec §10, §12), for the owner to run with sudo. It compares the power
# the engine's meter reads without rights (IOReport and the SMC) with what macOS's own `powermetrics` reports, over
# the same few minutes, so that the two can be set side by side by `emberly-oxygen power-check`.
#
#   sudo scripts/powermetrics-check.sh [--yes] [--out DIR]
#   scripts/powermetrics-check.sh --dry-run          prints what it would do and does nothing (needs no rights)
#
# WHAT IT DOES, in this order (it prints this, with the real paths, before it does anything, and waits for Enter
# unless --yes is given):
#   1. checks that target/release/emberly-oxygen exists and has the power-check command (it never builds anything as
#      root: run `cargo build --release` yourself first);
#   2. starts, as root, in the background:   powermetrics --samplers cpu_power,gpu_power -i 1000
#      and writes its output to DIR/powermetrics.txt (the only command that needs root; nothing else is run as root);
#   3. waits 3 seconds, then runs three times, as the invoking user (SUDO_USER), one after the other, a fixed workload:
#        target/release/emberly-oxygen generate --model-dir models/gemma-4-26b-a4b-it --max-new-tokens 400 --stats PROMPT
#      (greedy, the same fixed PROMPT each time; each run takes roughly 15 to 40 seconds after the model loads, so the
#      whole script takes under 5 minutes and never more than 10: each run is stopped after 3 minutes);
#   4. records, for each run, the start and end times (seconds since the epoch) and the engine's own `stats:` lines
#      (its power by IOReport and the SMC) in DIR/engine-stats.txt;
#   5. waits 3 seconds, stops powermetrics, and hands both files back to the invoking user.
# It changes nothing else: no settings, no other files, no network. DIR defaults to results/powermetrics-<UTC time>
# in the repository. Afterwards, as any user:
#   target/release/emberly-oxygen power-check --powermetrics DIR/powermetrics.txt --engine-stats DIR/engine-stats.txt
cd "$(dirname "$0")/.." || exit 1
model=models/gemma-4-26b-a4b-it
prompt="Write a long story about a lighthouse keeper who finds a message in a bottle."
tokens=400
runs=3
stamp=$(date -u +%Y%m%dT%H%M%SZ)
out="results/powermetrics-$stamp"
yes=0 dry=0
while [ $# -gt 0 ]; do
  case "$1" in
    --yes) yes=1; shift ;;
    --dry-run) dry=1; shift ;;
    --out) out="$2"; shift 2 ;;
    -h|--help) sed -n '2,29p' "$0"; exit 0 ;;
    *) echo "error: unknown option $1 (see --help)" >&2; exit 1 ;;
  esac
done
bin=target/release/emberly-oxygen
user=${SUDO_USER:-$(id -un)}
sample=(powermetrics --samplers cpu_power,gpu_power -i 1000)
run=("$bin" generate --model-dir "$model" --max-new-tokens "$tokens" --stats "$prompt")

echo "This script will, in order:"
echo "  1. check that $bin exists (it builds nothing)"
echo "  2. as root, in the background: ${sample[*]}   > $out/powermetrics.txt"
echo "  3. after 3 s, as user $user, $runs times in a row (each stopped after 3 minutes at most, 9 in all):"
echo "       ${run[*]}"
echo "  4. write each run's start and end time and its 'stats:' lines to $out/engine-stats.txt"
echo "  5. after 3 s, stop powermetrics and give both files to $user"
echo "It changes nothing else. Compare afterwards with:"
echo "  $bin power-check --powermetrics $out/powermetrics.txt --engine-stats $out/engine-stats.txt"
[ "$dry" = 1 ] && { echo "(dry run: nothing was done)"; exit 0; }
if [ "$(id -u)" != 0 ]; then
  echo "error: powermetrics needs administrator rights; run: sudo $0 $*" >&2
  exit 2
fi
[ -x "$bin" ] || { echo "error: $bin is missing; build first, as yourself: cargo build --release" >&2; exit 1; }
# a binary built before the reader existed would run the workload and then not read it back
"$bin" power-check --help >/dev/null 2>&1 || { echo "error: $bin is out of date (it has no power-check command); rebuild, as yourself: cargo build --release" >&2; exit 1; }
[ -d "$model" ] || { echo "error: $model is missing" >&2; exit 1; }
if [ "$yes" != 1 ]; then
  printf 'Press Enter to run it, Ctrl-C to cancel: '
  read -r _ || exit 1
fi
mkdir -p "$out" && chown "$user" "$out"
"${sample[@]}" > "$out/powermetrics.txt" 2> "$out/powermetrics.err" &
pm=$!
sleep 3
kill -0 "$pm" 2>/dev/null || { echo "error: powermetrics did not start; see $out/powermetrics.err" >&2; exit 1; }
: > "$out/engine-stats.txt"
for i in $(seq 1 "$runs"); do
  start=$(date +%s)
  if [ "$(id -u)" = 0 ] && [ -n "$SUDO_USER" ]; then
    stats=$(sudo -u "$SUDO_USER" perl -e 'alarm 180; exec @ARGV' "${run[@]}" 2>&1 >/dev/null | grep '^stats:')
  else
    stats=$(perl -e 'alarm 180; exec @ARGV' "${run[@]}" 2>&1 >/dev/null | grep '^stats:')
  fi
  end=$(date +%s)
  { echo "window: $start $end"; echo "$stats"; } >> "$out/engine-stats.txt"
  echo "run $i: $((end - start)) s"
done
sleep 3
kill -INT "$pm" 2>/dev/null; wait "$pm" 2>/dev/null
chown "$user" "$out"/* 2>/dev/null
echo "done: $out/powermetrics.txt and $out/engine-stats.txt"
echo "next: $bin power-check --powermetrics $out/powermetrics.txt --engine-stats $out/engine-stats.txt"
