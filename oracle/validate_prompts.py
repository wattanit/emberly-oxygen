"""Check the prompts that apply to a model against the category rules (FR-3, Spec §10).

Prints prompt and token counts per category, under that model's tokenizer. Exits
non-zero if a rule fails. The rules are properties of a tokenizer (two
vocabularies split the same text differently), so they are checked per model; a
prompt that fails for a model is replaced for it by an appended, model-tagged
prompt and never edited (prompt_set.py).

usage: uv run python validate_prompts.py [model-id]
"""

import sys
from collections import defaultdict

from transformers import AutoTokenizer

import download
from prompt_set import prompts_for

CATEGORIES = ["english", "thai", "code", "utf8-split", "long"]
LONG_TOKENS = (480, 544)  # about 512, the longest benchmark prompt
XLONG_TOKENS = (32_000, 32_700)  # the context-length prompt (Gemma 4 set only): near 32,768
SHORT_TOKENS = (24, 40)  # about 32, the shortest benchmark prompt


def check(prompts: list[dict], tok, report=lambda line: None) -> list[str]:
    """The rule violations of `prompts` under `tok`; `report` is given one line per prompt."""
    errors = []
    ids = [p["id"] for p in prompts]
    if len(set(ids)) != len(ids):
        errors.append("prompt IDs are not unique")

    by_cat = defaultdict(list)
    for p in prompts:
        tokens = tok(p["text"])["input_ids"]
        # A token that alone decodes to U+FFFD carries a partial multi-byte character.
        partial = sum("�" in tok.decode([t]) for t in tokens)
        by_cat[p["category"]].append(p["id"])
        report(f"{p['category']:<11} {p['id']:<18} tokens={len(tokens):>4} partial-char tokens={partial:>4}")
        if p["category"] == "utf8-split" and partial == 0:
            errors.append(f"{p['id']}: no token splits a multi-byte character")
        if p["category"] == "long" and not LONG_TOKENS[0] <= len(tokens) <= LONG_TOKENS[1]:
            errors.append(f"{p['id']}: {len(tokens)} tokens is not about 512")
        if p["category"] == "xlong" and not XLONG_TOKENS[0] <= len(tokens) <= XLONG_TOKENS[1]:
            errors.append(f"{p['id']}: {len(tokens)} tokens is not near 32,768")
        if p["id"] == "english-short" and not SHORT_TOKENS[0] <= len(tokens) <= SHORT_TOKENS[1]:
            errors.append(f"{p['id']}: {len(tokens)} tokens is not about 32")

    for c in CATEGORIES:
        if len(by_cat[c]) < 2:
            errors.append(f"category {c} has fewer than two prompts")
    for c in by_cat:
        if c not in CATEGORIES + ["xlong"]:
            errors.append(f"unknown category {c}")
    return errors


def main(argv: list[str]) -> int:
    model_id = argv[0] if argv else download.MODEL_ID
    files = download.files_of(model_id)  # rejects an unknown model
    model_dir = download.ROOT / "models" / model_id
    if not model_dir.joinpath("tokenizer.json").is_file():
        print(f"error: {model_dir} is missing; run `uv run python download.py {model_id}`", file=sys.stderr)
        return 1
    errors = check(prompts_for(model_id), AutoTokenizer.from_pretrained(model_dir), report=print)
    for e in errors:
        print("error:", e, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
