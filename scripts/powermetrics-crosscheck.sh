#!/bin/bash
# The powermetrics cross-check (Phase 12, task 12.5; FR-99, Spec §10, §12). It samples `powermetrics` over the same
# interval as one run of the engine, so that the figures the meter gives an ordinary user (GPU power, system power)
# can be set beside the CPU, GPU and package power the operating system gives an administrator.
#
#   sudo scripts/powermetrics-crosscheck.sh --model-dir DIR [--tokens N] [--prompt TEXT]
#       runs one `generate --stats` in a release build as the invoking user while powermetrics samples once a second
#       as root, then prints the engine's own power line and the sampled means side by side
#   scripts/powermetrics-crosscheck.sh --dry-run --model-dir DIR
#       prints the two commands and runs neither (needs no rights)
#   scripts/powermetrics-crosscheck.sh --parse FILE
#       prints the means over the samples in a saved powermetrics output (needs no rights)
#
# powermetrics needs administrator rights, which the owner supplies (plan decision 9): without them the script says
# so and stops. Nothing here is a benchmark; it is a check that the meter and the operating system agree.
cd "$(dirname "$0")/.." || exit 1
args="$*"

parse() {
  awk '
    /^CPU Power:/ { cpu += $3; n_cpu++ }
    /^ANE Power:/ { ane += $3; n_ane++ }
    /^Combined Power/ { pkg += $(NF-1); n_pkg++ }
    # the GPU figure is printed in two sections; the processor section comes first in each sample
    /^GPU Power:/ { if (!seen_gpu) { gpu += $3; n_gpu++; seen_gpu = 1 } }
    /^\*\*\* Sampled system activity/ { seen_gpu = 0; samples++ }
    function mean(sum, n) { return n > 0 ? sprintf("%.2f W", sum / n / 1000) : "unavailable" }
    END {
      if (samples == 0) { print "no samples in the input" > "/dev/stderr"; exit 1 }
      printf "powermetrics: %d samples\n", samples
      printf "powermetrics: CPU %s, GPU %s, ANE %s, package (CPU + GPU + ANE) %s\n", mean(cpu, n_cpu), mean(gpu, n_gpu), mean(ane, n_ane), mean(pkg, n_pkg)
    }' "$1"
}

model="" tokens=64 prompt="Write a short story about a lighthouse keeper." dry=0
while [ $# -gt 0 ]; do
  case "$1" in
    --parse) [ -f "$2" ] || { echo "error: $2: no such file" >&2; exit 1; }; parse "$2"; exit $? ;;
    --model-dir) model="$2"; shift 2 ;;
    --tokens) tokens="$2"; shift 2 ;;
    --prompt) prompt="$2"; shift 2 ;;
    --dry-run) dry=1; shift ;;
    -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
    *) echo "error: unknown option $1 (see --help)" >&2; exit 1 ;;
  esac
done
[ -n "$model" ] || { echo "error: --model-dir is required" >&2; exit 1; }

out="${TMPDIR:-/tmp}/powermetrics-crosscheck.$$"
sample=(powermetrics --samplers cpu_power,gpu_power -i 1000)
run=(target/release/emberly-oxygen generate --model-dir "$model" --max-new-tokens "$tokens" --stats "$prompt")
if [ "$dry" = 1 ]; then
  echo "would run, as root, until the engine's run ends: ${sample[*]} > $out"
  echo "would run, as ${SUDO_USER:-the invoking user}: ${run[*]}"
  exit 0
fi
if [ "$(id -u)" != 0 ]; then
  echo "error: powermetrics needs administrator rights; run: sudo $0 $args" >&2
  exit 2
fi
[ -x target/release/emberly-oxygen ] || { echo "error: build first: cargo build --release" >&2; exit 1; }
"${sample[@]}" > "$out" 2>/dev/null &
pm=$!
sleep 2   # the first sample is the interval before the run
if [ -n "$SUDO_USER" ]; then
  stats="$(sudo -u "$SUDO_USER" "${run[@]}" 2>&1 >/dev/null | grep '^stats:')"
else
  stats="$("${run[@]}" 2>&1 >/dev/null | grep '^stats:')"
fi
sleep 1
kill -INT "$pm" 2>/dev/null; wait "$pm" 2>/dev/null
echo "$stats"
parse "$out"
rm -f "$out"
