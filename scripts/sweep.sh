#!/bin/sh
# The Phase 13 sweep on the real model (plan task 13.2), run once, detached: the harness against both stored references
# (S-17 to S-19, S-11; tests/quality_real.rs), every stored prompt twice for bit-identical logits (S-6;
# tests/sweep_real.rs) and a seeded two-turn chat twice, with a third run on another seed as control (FR-28).
# A thermal state of 2 (serious) or more, read from the watcher's file, stops the sweep at once and it does not resume.
#
# usage: scripts/sweep.sh [out-dir]     (default /tmp/oxygen-sweep; needs $OXYGEN_REFERENCES, default ~/emberly-oxygen-references)
# Start the thermal watcher first: oracle/thermal_watch.sh <out-dir>/thermal <out-dir>/stop &
# It starts the run detached, writes <out-dir>/{quality,s6,fr28-*}.* and <out-dir>/done (or <out-dir>/stopped) when it ends.
out=${1:-/tmp/oxygen-sweep}
mkdir -p "$out"
cd "$(dirname "$0")/.." || exit 1
root=$(pwd)
export OXYGEN_REFERENCES=${OXYGEN_REFERENCES:-$HOME/emberly-oxygen-references}
export OXYGEN_REQUIRE_METAL=1
rm -f "$out/done" "$out/stopped"
cat > "$out/run.sh" <<RUN
#!/bin/sh
cd "$root" || exit 1
hot() { [ -f "$out/thermal" ] && [ "\$(cut -d' ' -f1 "$out/thermal")" -ge 2 ] 2>/dev/null; }
# run a step; kill it if the thermal state reaches serious
step() {
  name=\$1; shift
  date +%s > "$out/\$name.start"
  "\$@" > "$out/\$name.out" 2> "$out/\$name.err" &
  pid=\$!
  while kill -0 \$pid 2>/dev/null; do
    if hot || [ -f "$out/stop" ]; then kill \$pid; wait \$pid; echo "\$name" > "$out/stopped"; exit 3; fi
    sleep 5
  done
  wait \$pid; echo \$? > "$out/\$name.rc"; date +%s > "$out/\$name.end"
}
chat() { printf 'Name three rivers in Europe.\nNow tell me one fact about the second.\n' | target/release/emberly-oxygen chat --model-dir models/gemma-4-26b-a4b-it --seed \$1 --max-new-tokens 96; }
cargo test --release -p emberly-oxygen --test quality_real --test sweep_real --no-run > "$out/build.log" 2>&1
cargo build --release -p emberly-oxygen-cli >> "$out/build.log" 2>&1
step quality cargo test --release -p emberly-oxygen --test quality_real -- --ignored --test-threads=1 --nocapture
step s6 cargo test --release -p emberly-oxygen --test sweep_real -- --ignored --test-threads=1 --nocapture
step fr28-a chat 20261206
step fr28-b chat 20261206
step fr28-control chat 20261207
date +%s > "$out/done"
RUN
chmod +x "$out/run.sh"
nohup perl -MPOSIX -e 'setsid; exec @ARGV' "$out/run.sh" > "$out/run.log" 2>&1 &
echo "sweep started (pid $!), out: $out"
