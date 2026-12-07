#!/bin/bash
# The spot-check chats (Phase 26): nine chats (three English, three Thai, three code; Thai and code with a second turn)
# run greedy through the release build, their text saved for the lead and the owner to read.
#
#   scripts/spot-chats.sh [OUT]     the 26B; OUT defaults to docs/references/alpha4-spot-chats.md (about 5 minutes)
#   scripts/spot-chats.sh --tiny    the tiny model, to check the machinery only (fast tier); writes target/spot-chats-tiny.md
cd "$(dirname "$0")/.." || exit 1
export OXYGEN_REQUIRE_METAL=1
if [ "${1:-}" = "--tiny" ]; then
  cargo build -q -p emberly-oxygen-cli || exit 1
  exec python3 -I scripts/spot-chats.py target/debug/emberly-oxygen crates/oxygen/tests/data/tiny/tiny-q40 target/spot-chats-tiny.md --max-new-tokens 8
fi
cargo build -q --release -p emberly-oxygen-cli || exit 1
exec python3 -I scripts/spot-chats.py target/release/emberly-oxygen models/gemma-4-26b-a4b-it "${1:-docs/references/alpha4-spot-chats.md}"
