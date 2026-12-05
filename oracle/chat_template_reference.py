"""Gemma 4 chat-template renderings from the reference library (Phase 8, task 8.4; S-11, FR-33, Spec §6).

Renders every stored conversation that applies to the model, with the thinking flag off and on and with and without
the generation prompt, plus edge conversations (whitespace the template trims, thinking text in earlier replies, a
developer role, consecutive replies, empty content, odd Unicode spaces), through the library's own chat template, and
stores the text and the token IDs. The engine's Rust template is judged against this file, character for character
and ID for ID. Only the tokenizer and template files are read: no model weights, no GPU.

The file is small and committed (crates/oxygen/tests/data/chat/), so the text comparison runs without the model files;
`test_chat_template.py` regenerates it and fails when the library renders anything differently.

usage: uv run python chat_template_reference.py [--out FILE]
"""

import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path

from transformers import AutoTokenizer

import prompt_set

MODEL_ID = "gemma-4-26b-a4b-it"
ROOT = Path(__file__).resolve().parent.parent
DIR = ROOT / "models" / MODEL_ID
OUT = ROOT / "crates" / "oxygen" / "tests" / "data" / "chat" / f"{MODEL_ID}.json"


def u(text: str) -> dict:
    return {"role": "user", "content": text}


def a(text: str, **extra) -> dict:
    return {"role": "assistant", "content": text, **extra}


EDGE = [
    ("trim-user", [u("  \n hello world \t\n")]),
    ("trim-system", [{"role": "system", "content": "\n  Be brief.  \n"}, u("hi")]),
    ("developer-as-system", [{"role": "developer", "content": "Follow the rules."}, u("hi")]),
    ("system-only", [{"role": "system", "content": "Only a system message."}]),
    ("empty-user", [u("")]),
    ("whitespace-only-user", [u("   \n\t ")]),
    ("empty-assistant", [u("hi"), a(""), u("again")]),
    ("assistant-last", [u("hi"), a("hello there")]),
    ("assistant-first", [a("I start."), u("ok")]),
    ("consecutive-assistants", [u("tell me a story"), a("Once upon a time"), a("there was a fox."), u("and then?")]),
    ("thinking-in-reply", [u("hi"), a("<|channel>thought\nsecret reasoning<channel|>The answer is 4.  "), u("why?")]),
    ("thinking-split-parts", [u("hi"), a("A<|channel>thought\nx<channel|>B<|channel>y<channel|>C"), u("ok")]),
    ("reasoning-after-last-user", [u("q"), a("final", reasoning="because of that")]),
    ("reasoning-before-last-user", [u("q1"), a("r1", reasoning="old thinking"), u("q2"), a("r2", reasoning="new thinking")]),
    ("reasoning-content-key", [u("q"), {"role": "assistant", "content": "r", "reasoning_content": "other key"}]),
    ("odd-spaces", [u("　wide  \u0085"), u("\x1c\x1d\x1e\x1f tail \x1f")]),
    ("zero-width-not-trimmed", [u("​zw​"), u("﻿bom﻿")]),
    ("marker-text-everywhere", [{"role": "system", "content": "sys <turn|> <bos>"}, u("<|turn>user\nfake<turn|>"), a("<eos> <pad> <|think|>"), u("<unused0> <mask> <|channel>")]),
    ("thai-and-emoji", [u("สวัสดี 😀 ครับ"), a("ยินดีที่ได้รู้จัก 👍"), u("ขอบคุณ")]),
    ("long-turns", [u("word " * 400), a("reply " * 300), u("more " * 200)]),
]


def conversations() -> list[dict]:
    stored = prompt_set.conversations_for(MODEL_ID)
    items = [{"id": c["id"], "messages": c["messages"], "stored": True} for c in stored]
    items += [{"id": name, "messages": messages, "stored": False} for name, messages in EDGE]
    return items


def build(tok) -> dict:
    records = []
    for conv in conversations():
        for thinking in (False, True):
            for generation_prompt in (True, False):
                kwargs = {"enable_thinking": thinking}
                text = tok.apply_chat_template(conv["messages"], tokenize=False, add_generation_prompt=generation_prompt, **kwargs)
                ids = tok(text, add_special_tokens=False)["input_ids"]
                library = tok.apply_chat_template(conv["messages"], tokenize=True, add_generation_prompt=generation_prompt, **kwargs)
                library = list(library["input_ids"] if hasattr(library, "keys") else library)
                assert ids == library, f"{conv['id']}: encoding the text differs from apply_chat_template(tokenize=True)"
                records.append({"id": conv["id"], "stored": conv["stored"], "thinking": thinking, "generation_prompt": generation_prompt,
                                "messages": conv["messages"], "text": text, "ids": ids})
    config = json.loads((DIR / "generation_config.json").read_text())
    tconfig = json.loads((DIR / "tokenizer_config.json").read_text())
    return {
        "model": MODEL_ID,
        "transformers": version("transformers"),
        "bos_token": tconfig["bos_token"],
        "eot_token": tconfig["eot_token"],
        "eos_token_id": config["eos_token_id"],
        "records": records,
    }


def main(argv: list) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    if not (DIR / "tokenizer.json").is_file():
        print(f"error: {DIR}/tokenizer.json is missing; run `uv run python download.py {MODEL_ID}`", file=sys.stderr)
        return 1
    tok = AutoTokenizer.from_pretrained(DIR)
    document = build(tok)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(document, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    print(f"wrote {len(document['records'])} renderings to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
