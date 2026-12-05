#!/bin/zsh
# Regenerate the tiny Gemma-4-shaped test models (plan 1.0.0-alpha.1, task 3.2) and copy the engine's files to
# crates/oxygen/tests/data/tiny/. The 32-bit safetensors copy is for the oracle and is not kept in the repo.
# Deterministic: a second run gives byte-identical files (checked by oracle/test_tiny_models.py).
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
(cd oracle && uv run python tiny_models.py "$tmp")
for m in tiny-q6k tiny-q40; do
  mkdir -p crates/oxygen/tests/data/tiny/$m
  cp "$tmp/$m"/{config.json,model.gguf,reference.json,reference.safetensors} crates/oxygen/tests/data/tiny/$m/
done
(cd oracle && uv run python tiny_tokenizer.py)
rm -rf "$tmp"
du -sh crates/oxygen/tests/data/tiny
