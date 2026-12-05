#!/bin/bash
# Writes the operating system's thermal state (0 nominal, 1 fair, 2 serious, 3 critical) and its highest value so far
# to FILE every 15 s, and creates STOPFILE when it reaches 2 (serious). Used to watch a long run of real_reference.py.
#   oracle/thermal_watch.sh FILE STOPFILE
# One small Swift program, compiled on first use into the temp directory.
f="$1"; stop="$2"
bin="${TMPDIR:-/tmp}/oxygen-thermal"
[ -x "$bin" ] || { echo 'import Foundation; print(ProcessInfo.processInfo.thermalState.rawValue)' > "$bin.swift"; swiftc -O "$bin.swift" -o "$bin" || exit 1; }
max=0
while true; do
  s=$("$bin") || s=0
  [ "$s" -gt "$max" ] && max=$s
  echo "$s $max" > "$f.tmp" && mv "$f.tmp" "$f"
  [ "$s" -ge 2 ] && touch "$stop"
  sleep 15
done
