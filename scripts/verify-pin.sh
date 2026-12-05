#!/bin/sh
# Check every file listed in model-pin.toml against its size and SHA-256 (about 40 s: it reads the 14 GB file).
# usage: scripts/verify-pin.sh
cd "$(dirname "$0")/.." || exit 1
dir="models/$(sed -n 's/^directory = "\(.*\)"/\1/p' model-pin.toml)"
status=0
awk '/^path = /{gsub(/"/,"",$3); p=$3} /^bytes = /{b=$3} /^sha256 = /{gsub(/"/,"",$3); print p, b, $3}' model-pin.toml |
while read -r path bytes sha; do
  f="$dir/$path"
  [ -f "$f" ] || { echo "MISSING $path"; status=1; continue; }
  size=$(stat -f %z "$f")
  got=$(shasum -a 256 "$f" | cut -d' ' -f1)
  if [ "$size" = "$bytes" ] && [ "$got" = "$sha" ]; then echo "ok      $path"; else echo "DIFFERS $path (size $size, sha256 $got)"; status=1; fi
done
exit $status
