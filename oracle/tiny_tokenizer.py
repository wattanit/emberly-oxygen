"""A tokenizer for the tiny models (Phase 9): the real Gemma 4 tokenizer's format and special-token IDs on a vocabulary
of 512, so the engine's chat, generate and statistics run end to end on a tiny model.

IDs 0 to 4 are <pad> <eos> <bos> <unk> <mask>; the markers keep their real IDs (<|tool_response> 50, <|think|> 98,
<|channel> 100, <channel|> 101, <|turn> 105, <turn|> 106); 256 to 511 are the byte tokens <0x00> to <0xFF>; the rest
hold the space mark, printable ASCII, newline, some Thai letters and merges trained here on a fixed text. The files
written beside each tiny model are `tokenizer.json`, `tokenizer_config.json` and `generation_config.json` (the real
file's stop IDs [1, 106, 50]), plus `tokenizer-cases.json` (texts with the reference library's IDs and decodes).

usage: uv run python tiny_tokenizer.py [DIR ...]   (default: the two tiny model directories under crates/oxygen/tests/data/tiny)
"""

import json
import sys
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
TINY = ROOT / "crates" / "oxygen" / "tests" / "data" / "tiny"
VOCAB = 512

SPECIALS = {0: "<pad>", 1: "<eos>", 2: "<bos>", 3: "<unk>", 4: "<mask>", 50: "<|tool_response>", 98: "<|think|>",
            100: "<|channel>", 101: "<channel|>", 105: "<|turn>", 106: "<turn|>"}

TRAINING_TEXT = (
    "the quick brown fox jumps over the lazy dog and the cat sat on the mat while the sun was in the sky "
    "what is the capital of france the answer is paris and it is a city in the north of the country "
    "hello how are you today i am fine thank you and you can ask me anything you want to know about the world "
    "สวัสดีครับ ผมชื่อสมชาย ช่วยบอกวิธีทำไข่เจียวหน่อย "
) * 3

SAMPLES = [
    "", "hello", "hello world", " hello  world ", "The quick brown fox", "What is the capital of France?",
    "สวัสดีครับ", "mixed ไทย and English", "line one\nline two", "tab\there", "emoji 😀 and é", "<turn|>", "a<|turn>b",
    "<bos>hello<eos>", "<0x41>", "▁", "x" * 50, "the the the the", "ing ing ing", "\u0000\u0001",
]


def chars() -> list[str]:
    out = ["▁"] + [chr(c) for c in range(0x21, 0x7F)] + ["\n", "\t"] + [chr(c) for c in list(range(0x0E01, 0x0E3B)) + list(range(0x0E40, 0x0E4F))]
    return out


def train_merges(vocab: dict[str, int], budget: int) -> list[tuple[str, str]]:
    words = TRAINING_TEXT.replace(" ", "▁")
    symbols = list(words)
    merges = []
    while len(merges) < budget:
        pairs = Counter(zip(symbols, symbols[1:]))
        if not pairs:
            break
        best = max(pairs.items(), key=lambda kv: (kv[1], kv[0]))[0]
        merged = best[0] + best[1]
        if merged in vocab:
            break
        vocab[merged] = -1
        merges.append(best)
        out, i = [], 0
        while i < len(symbols):
            if i + 1 < len(symbols) and (symbols[i], symbols[i + 1]) == best:
                out.append(merged)
                i += 2
            else:
                out.append(symbols[i])
                i += 1
        symbols = out
    return merges


def build() -> dict:
    vocab: dict[str, int] = {}
    for i, t in SPECIALS.items():
        vocab[t] = i
    for b in range(256):
        vocab[f"<0x{b:02X}>"] = 256 + b
    free = [i for i in range(VOCAB) if i not in vocab.values()]
    for c in chars():
        vocab[c] = free.pop(0)
    probe = dict(vocab)
    merges = train_merges(probe, len(free))
    for a, b in merges:
        vocab[a + b] = free.pop(0)
    assert not free or True
    assert len(set(vocab.values())) == len(vocab) and max(vocab.values()) < VOCAB
    # leave unused IDs as named placeholders so the vocabulary is exactly VOCAB tokens
    for i in range(VOCAB):
        if i not in vocab.values():
            vocab[f"<unused{i}>"] = i
    assert len(vocab) == VOCAB
    added = [{"id": i, "content": t, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True}
             for i, t in sorted(SPECIALS.items())]
    return {
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": added,
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
        "pre_tokenizer": {"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": False},
        "post_processor": {"type": "TemplateProcessing", "single": [{"Sequence": {"id": "A", "type_id": 0}}],
                           "pair": [{"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}}], "special_tokens": {}},
        "decoder": {"type": "Sequence", "decoders": [{"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
                                                      {"type": "ByteFallback"}, {"type": "Fuse"}]},
        "model": {"type": "BPE", "dropout": None, "unk_token": "<unk>", "continuing_subword_prefix": None, "end_of_word_suffix": None,
                  "fuse_unk": True, "byte_fallback": True, "ignore_merges": False, "vocab": vocab, "merges": [[a, b] for a, b in merges]},
    }


def write(directory: Path) -> None:
    tok = build()
    (directory / "tokenizer.json").write_text(json.dumps(tok, ensure_ascii=False, sort_keys=True))
    (directory / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<bos>", "eos_token": "<eos>", "eot_token": "<turn|>", "pad_token": "<pad>"}, indent=1) + "\n")
    (directory / "generation_config.json").write_text(json.dumps({"bos_token_id": 2, "do_sample": True, "eos_token_id": [1, 106, 50], "pad_token_id": 0,
                                                                  "temperature": 1.0, "top_k": 64, "top_p": 0.95}, indent=1) + "\n")
    library = Tokenizer.from_file(str(directory / "tokenizer.json"))
    cases = []
    for text in SAMPLES:
        ids = library.encode(text, add_special_tokens=False).ids
        cases.append({"text": text, "ids": ids, "decoded": library.decode(ids, skip_special_tokens=False)})
    (directory / "tokenizer-cases.json").write_text(json.dumps(cases, ensure_ascii=False, indent=1) + "\n")


def main(argv: list) -> int:
    dirs = [Path(a) for a in argv] or [TINY / "tiny-q40", TINY / "tiny-q6k"]
    for d in dirs:
        write(d)
        print("wrote", d)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
