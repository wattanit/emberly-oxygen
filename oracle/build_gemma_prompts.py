"""Append the Gemma 4 prompts to prompts.json (task 3.7): prompts tagged `models: [gemma-4-26b-a4b-it]`, never
edits. Deterministic; running it again changes nothing. Run: uv run python build_gemma_prompts.py

 - utf8-split-*-gemma: Gemma's vocabulary (262,144 entries) has whole tokens for the 0.x set's emoji and CJK
   text, so no token splits a character; these use characters it lacks, which fall back to `<0xNN>` byte tokens.
 - long-go-gemma: the 0.x Go prompt is 476 Gemma tokens, outside the 480 to 544 rule; one more function is added.
 - long-32k-gemma: the context-length prompt of FR-3: the project's own Requirements, Specification and Plan
   (English prose and Markdown tables), cut at a character boundary so that it is 32,000 to 32,700 tokens.
"""

import json
from pathlib import Path

from transformers import AutoTokenizer

import download
from validate_prompts import LONG_TOKENS

ROOT = Path(__file__).resolve().parent.parent
PROMPTS = Path(__file__).parent / "prompts.json"
GEMMA = "gemma-4-26b-a4b-it"
TARGET = (32_000, 32_700)
SOURCES = [
    "docs/emberly-oxygen-requirements.md",
    "docs/emberly-oxygen-technical-specification.md",
    "docs/emberly-oxygen-implementation-plan-1.0.0-alpha.1.md",
]
EXTRA_GO = '''
// Len reports how many entries are cached.
func (c *Cache) Len() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.order.Len()
}
'''


def entries(tok) -> list[dict]:
    prompts = json.loads(PROMPTS.read_text())
    go = next(p for p in prompts if p["id"] == "long-go")["text"]
    n = len(tok(go + EXTRA_GO)["input_ids"])
    assert LONG_TOKENS[0] <= n <= LONG_TOKENS[1], n
    docs = "\n\n".join((ROOT / s).read_text() for s in SOURCES)
    lo, hi = 0, len(docs)
    while hi - lo > 1:  # the largest cut that fits the upper bound
        mid = (lo + hi) // 2
        if len(tok(docs[:mid])["input_ids"]) <= TARGET[1]:
            lo = mid
        else:
            hi = mid
    long32k = docs[:lo]
    n32 = len(tok(long32k)["input_ids"])
    assert TARGET[0] <= n32 <= TARGET[1], n32
    tag = {"models": [GEMMA]}
    return [
        {"id": "utf8-split-emoji-gemma", "category": "utf8-split", **tag, "replaces": "utf8-split-emoji",
         "text": "Release notes: 🪿 goose mode shipped, 𝕏 posts parsed, 🧑‍🚀 crew list updated, and the test suite stays green on 龘 and ꙮ inputs."},
        {"id": "utf8-split-cjk-gemma", "category": "utf8-split", **tag, "replaces": "utf8-split-cjk",
         "text": "稀な漢字「龘」「𠮷」「𪚥」「𰻞」は、語彙に無いときトークナイザによってバイトごとに分割される。"},
        {"id": "long-go-gemma", "category": "long", **tag, "replaces": "long-go", "text": go + EXTRA_GO},
        {"id": "long-32k-gemma", "category": "xlong", **tag, "text": long32k},
    ]


def main():
    tok = AutoTokenizer.from_pretrained(download.ROOT / "models" / GEMMA)
    prompts = json.loads(PROMPTS.read_text())
    have = {p["id"] for p in prompts}
    new = [e for e in entries(tok) if e["id"] not in have]
    if new:
        prompts += new
        PROMPTS.write_text(json.dumps(prompts, ensure_ascii=False, indent=2) + "\n")
    print("added", [e["id"] for e in new])


if __name__ == "__main__":
    main()
