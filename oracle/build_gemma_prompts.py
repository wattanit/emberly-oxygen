"""Append the Gemma 4 prompts to prompts.json (task 3.7): prompts tagged `models: [gemma-4-26b-a4b-it]`, never
edits. Deterministic; running it again changes nothing. Run: uv run python build_gemma_prompts.py

 - utf8-split-*-gemma: Gemma's vocabulary (262,144 entries) has whole tokens for the 0.x set's emoji and CJK
   text, so no token splits a character; these use characters it lacks, which fall back to `<0xNN>` byte tokens.
 - long-go-gemma: the 0.x Go prompt is 476 Gemma tokens, outside the 480 to 544 rule; one more function is added.
 - long-32k-gemma: the context-length prompt of FR-3, 32,700 tokens. It was cut once from the project's own
   Requirements, Specification and Plan texts (English prose and Markdown tables) as they stood in the working
   tree before commit 4e35e53. **The stored text in prompts.json is now the only source**: the builder never reads
   the repository's documents again (they change as work proceeds, and a changed prompt would invalidate every
   stored reference). The builder only checks the stored text against `LONG_32K_SHA256` and its token count.
"""

import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer

import download
from validate_prompts import LONG_TOKENS

ROOT = Path(__file__).resolve().parent.parent
PROMPTS = Path(__file__).parent / "prompts.json"
GEMMA = "gemma-4-26b-a4b-it"
TARGET = (32_000, 32_700)
# SHA-256 of the UTF-8 text of `long-32k-gemma`. Changing the prompt is a decision: it invalidates the references.
LONG_32K_SHA256 = "cd56932d218e8bcefe33bef25ddd88ab70b9119437f4c0f14cbd34af0d60b94d"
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
    tag = {"models": [GEMMA]}
    return [
        {"id": "utf8-split-emoji-gemma", "category": "utf8-split", **tag, "replaces": "utf8-split-emoji",
         "text": "Release notes: 🪿 goose mode shipped, 𝕏 posts parsed, 🧑‍🚀 crew list updated, and the test suite stays green on 龘 and ꙮ inputs."},
        {"id": "utf8-split-cjk-gemma", "category": "utf8-split", **tag, "replaces": "utf8-split-cjk",
         "text": "稀な漢字「龘」「𠮷」「𪚥」「𰻞」は、語彙に無いときトークナイザによってバイトごとに分割される。"},
        {"id": "long-go-gemma", "category": "long", **tag, "replaces": "long-go", "text": go + EXTRA_GO},
    ]


def check_long(tok, prompts: list[dict]) -> int:
    """Check the stored context-length prompt against its pinned hash and the token range; returns its length."""
    text = next(p for p in prompts if p["id"] == "long-32k-gemma")["text"]
    digest = hashlib.sha256(text.encode()).hexdigest()
    assert digest == LONG_32K_SHA256, f"long-32k-gemma changed: {digest}"
    n = len(tok(text)["input_ids"])
    assert TARGET[0] <= n <= TARGET[1], n
    return n


def main():
    tok = AutoTokenizer.from_pretrained(download.ROOT / "models" / GEMMA)
    prompts = json.loads(PROMPTS.read_text())
    have = {p["id"] for p in prompts}
    new = [e for e in entries(tok) if e["id"] not in have]
    if new:
        prompts += new
        PROMPTS.write_text(json.dumps(prompts, ensure_ascii=False, indent=2) + "\n")
    print("added", [e["id"] for e in new], "| long-32k-gemma tokens:", check_long(tok, json.loads(PROMPTS.read_text())))


if __name__ == "__main__":
    main()
