"""Generate the tokenizer's differential corpus (Spec §6, §10).

For a few thousand strings, stores what the reference tokenizer does: the
pre-tokenizer's pieces (in the byte-level alphabet) and the encoded token IDs.
The strings are the prompt set, hand-picked edge cases (including special-token text), and seeded random
mixtures of character pools chosen to stress the splitting pattern: Thai
including combining marks, contractions, every kind of white space, digits,
other-script numerals, emoji sequences and punctuation.

It also stores what the oracle's decoder (transformers' AutoTokenizer, the one
the 0.x oracle used) returns: the decoded text of every case's IDs, of every single
token ID, and of seeded random ID sequences, which split characters across tokens
and produce invalid UTF-8.

Output: fixtures/<model-id>/tokenizer-corpus.json (git-ignored like the other
fixtures). The same seed always produces the same strings.

usage: uv run python tokenizer_corpus.py [model-id]
"""

import json
import random
import sys
from pathlib import Path

from tokenizers import Tokenizer
from transformers import AutoTokenizer

import download
from download import MODEL_ID
from prompt_set import prompts_for

ROOT = Path(__file__).resolve().parent.parent
SEED = 20261029
RANDOM_STRINGS = 4000
RANDOM_SEQUENCES = 4000

EDGE_CASES = [
    "", " ", "  ", "\n", "\n\n", " \n ", "\t\t x", "a", "a ", " a", "  a", "   a  ",
    "Hello world", "Hello  world", "Hello world  ", "Hello world \n",
    "it's", "IT'S", "I'm you're we've they'll he'd don't", "'s", "'", "''s", "'ss", "x'y",
    "it’s", "rock 'n' roll", "'re'll've",
    "a1", "1a", "123", "a123b", "12 34", "1,234.56", "x=1+2", "3.14",
    "١٢٣", "Ⅷ ² ½", "๑๒๓",
    "!!", "?!", " !!", "a!b", "a !b", "...", " ...", "(a)", "[b]", "a_b", "a-b", "a/b",
    " ", "a b", "　", "a　b", " ", "\u0085", "a​b",
    "ก", "ก็", "ได้", "สวัสดีครับ",
    "ผมชื่อสมชาย", "กำ", "ก์", "ะั",
    "你好世界", "こんにちは", "한국어",
    "café", "café", "ü", "ü", "مرحبا",
    "\U0001f600", "\U0001f468‍\U0001f469‍\U0001f467", "\U0001f1f9\U0001f1ed", "a\U0001f600b",
    "<|endoftext|>", "a<|im_start|>b", "<|im_start|>user\nhi<|im_end|>\n", "<|im_start|><|im_end|>",
    "<|endoftext", "<|im_start|", "<file_sep>x<filename>", "x <jupyter_code> y", "<issue_start>1<issue_comment>",
    "<reponame><repo_name>", "<|im_start|>\u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35<|im_end|>",
    "\x04", "a\x04b", "\x06\x13\x14\x16\x1d", "x\x1dy z", "\U00040000", "a\U00040001b", "\U0010ffff",
    "def f(x):\n    return x + 1\n", "fmt.Println(\"hi\")\n\n\tfoo()\n", "\r\n", "a\r\nb", "\x00", "a\x00b", "\x7f",
]

POOLS = [
    list("abcdefghijklmnopqrstuvwxyz"),
    list("ABCXYZ"),
    list("0123456789"),
    [" "] * 6 + ["  ", "   "],
    ["\n", "\n\n", "\t", "\r\n", "\r", "\x0b", "\x0c"],
    [" ", "　", " ", " ", "\u0085", "​", " "],
    list("!?.,;:-_()[]{}<>/\\|@#$%^&*+=~`\"") + ["'"] * 3,
    ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d", "'S", "’s"],
    [chr(c) for c in range(0x0E01, 0x0E2F)],       # Thai consonants
    [chr(c) for c in (0x0E30, 0x0E31, 0x0E32, 0x0E33, 0x0E34, 0x0E35, 0x0E36, 0x0E37,
                      0x0E38, 0x0E39, 0x0E3A, 0x0E40, 0x0E41, 0x0E42, 0x0E43, 0x0E44,
                      0x0E45, 0x0E46, 0x0E47, 0x0E48, 0x0E49, 0x0E4A, 0x0E4B, 0x0E4C,
                      0x0E4D, 0x0E4E)],             # Thai vowels, tone marks, signs
    [chr(c) for c in range(0x0E50, 0x0E5A)],       # Thai digits
    list("你好世界こんにちは한국어"),
    list("éüñß̣́̈"),
    list("١٢Ⅷ²½①"),
    ["\U0001f600", "\U0001f44d\U0001f3fd", "\U0001f468‍\U0001f469‍\U0001f467", "\U0001f1fa\U0001f1f8", "❤️", "©"],
    list("مرحباשלוםनमस्ते"),
]


# Qwen2.5 only (the second family's normalizer is NFC and its pre-tokenizer is its own): composed and
# decomposed sequences, singletons, reordering, Hangul, Thai, and the added tokens in text (FR-62).
NFC_CASES = [
    "e\u0301", "\u00e9", "E\u0301", "\u00c9", "\u212b", "\u00c5", "A\u030a", "\u2126", "\u03a9", "\u0344", "\u0308\u0301",
    "a\u0323\u0307", "a\u0307\u0323", "a\u0307\u0323\u0316", "\u1e9b\u0323", "\u1e69", "s\u0323\u0307", "s\u0307\u0323",
    "\u1112\u1161\u11ab", "\ud55c", "\u1100\u1161", "\uac00\u11a8", "\uac01\u11a8", "\u1100\u1100\u1161",
    "\u0e19\u0e4d\u0e32", "\u0e19\u0e33", "\u0e01\u0e48\u0e49", "\u0e01\u0e49\u0e48", "\u0e01\u0e38\u0e48", "\u0e01\u0e48\u0e38",
    "\u0958", "\u0915\u093c", "\u0b47\u0b3e", "\u0b4b", "\u09c7\u09be", "\u0f73", "\u0f71\u0f72", "\u0344a", "a\u0301\u0301", "\u0301a",
    "\uf900", "\u8c48", "\u2f800", "\U0002f800", "\ufb1d", "\u05d9\u05b4", "\ufb2a", "\u0627\u0653", "\u0622",
    "\u1d15e", "\U0001d15e", "\U0001d157\U0001d165", "\u00c4\u0304", "\u01de", "\u0041\u0308\u0304", "caf\u00e9 cafe\u0301",
    "\u1ea0\u0302", "\u1ec7", "e\u0323\u0302", "e\u0302\u0323", "\u0061\u0300\u0323", "\u3099", "\u304b\u3099", "\u304c",
    "\ufb4e", "\u1fef", "`", "\u0340", "\u0341", "\u0343", "\u037e", ";", "\u0387", "\u00b7", "\u2000", "\u2001", "\u2002",
]
# The splitter's own edge cases for Qwen2.5: characters whose class or case folding the pattern may treat unusually.
SPLIT_CASES = [
    "a\U00011de0b", "\U00011de0", "1\U00011de1", "\U00016ff4", "\U00016ff6x", "'\u017f", "'\u017fs", "'\u212a", "'S\u017f", "I'M", "x'\u0130",
    "\u00a0 x", " \u00a0x", "\u0085x", "x\u2028y", "x\u2029\u2028", "\u1680a", "\u180ea", "\u200bx", "\ufeffx", "\r", "\r\r\n", "\n\r", "a\r\n\r\nb",
    "  \n  \n", "x  \n", "x \n y", "\u3000\n\u3000", "a\u0301'", "'\u0301s", "\u0e01\u0e31\u0e01", "\u0e31", "\u0e31\u0e31", "9\u0e35",
]
NFC_POOLS = [
    ["e", "a", "o", "s", "A", "\u0e19", "\u0e01", "\u0915", "\u1100", "\u1112", "\uac00", "\uac01", "\ud55c", "\u0627", "\u304b"],
    ["\u0300", "\u0301", "\u0302", "\u0304", "\u0307", "\u0308", "\u030a", "\u0316", "\u0323", "\u0327", "\u0334", "\u0345", "\u093c"],
    ["\u0e31", "\u0e34", "\u0e38", "\u0e39", "\u0e47", "\u0e48", "\u0e49", "\u0e4a", "\u0e4b", "\u0e4c", "\u0e4d", "\u0e32", "\u0e33"],
    ["\u1161", "\u1162", "\u11a8", "\u11ab", "\u11c2", "\u3099", "\u309a", "\u0653", "\u05b4", "\u0b3e", "\u09be"],
    ["\u00e9", "\u00e8", "\u00fc", "\u1e69", "\u212b", "\u2126", "\u0344", "\u0958", "\u1e9b", "\u0340", "\u037e"],
    [" ", "\n", "'", "1", "!"],
]
NFC_RANDOM_STRINGS = 3000


def byte_level_alphabet() -> list:
    """The 256 characters of the byte-level alphabet, indexed by byte (GPT-2's map)."""
    printable = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\u00a1"), ord("\u00ac") + 1)) + list(range(ord("\u00ae"), ord("\u00ff") + 1))
    chars, moved = {b: chr(b) for b in printable}, 0
    for b in range(256):
        if b not in chars:
            chars[b] = chr(256 + moved)
            moved += 1
    return [chars[b] for b in range(256)]


def byte_coverage(vocab: dict) -> dict:
    """How many of the 256 byte-level characters have a vocabulary entry, and which bytes lack one."""
    alphabet = byte_level_alphabet()
    missing = [b for b, c in enumerate(alphabet) if c not in vocab]
    return {"entries": 256 - len(missing), "missing_bytes": missing}


def qwen_extras(added_tokens: list) -> list:
    """The cases only the second family's corpus has; deterministic and without duplicates."""
    cases = list(NFC_CASES) + list(SPLIT_CASES)
    for token in added_tokens:
        cases += [token, "x" + token + "y", " " + token, token + "\n", token + token]
    cases += [chr(cp) for cp in range(256)]
    cases.append("".join(byte_level_alphabet()))
    cases += ["".join(chr(cp) for cp in range(32, 127)), "".join(chr(cp) for cp in range(160, 256))]
    rng = random.Random(SEED + 1)
    for _ in range(NFC_RANDOM_STRINGS):
        chosen = rng.sample(NFC_POOLS, rng.randint(1, 4))
        cases.append("".join(rng.choice(rng.choice(chosen)) for _ in range(rng.randint(1, 12))))
    return list(dict.fromkeys(cases))


# Gemma 4: the added tokens (turn, channel, think, bos, ...) spelled in text, with and without neighbours, and the
# spacing the SentencePiece-style normaliser turns into the space marker (every space is one, runs included).
GEMMA_SPACING = ["a b", "a  b", "a   b", " a", "  a", "a ", "a  ", " ", "  ", "   ", "\n a", "a\n b", "▁", "▁a", "a▁b", "▁▁", "a\u00a0b"]


def gemma_extras(added_tokens: list) -> list:
    cases = list(GEMMA_SPACING) + ["<0x41>", "<0xE9>", "<0x0A>", "<0xGG>", "<0x1>", "<0x100>"]
    for token in added_tokens:
        t = token["content"]
        cases += [t, "x" + t + "y", " " + t, t + "\n", t + t, t + " ", "<" + t[1:-1] + ">" if len(t) > 2 else t]
    cases += ["<|turn>user\nhi<turn|>\n<|turn>model\n", "<bos>hello", "hello<eos>", "<start_of_turn>user\n"]
    cases += [chr(cp) for cp in range(32, 127)]
    return list(dict.fromkeys(cases))


def random_string(rng: random.Random) -> str:
    n = rng.randint(1, 24)
    # Each string draws from a few pools so that interesting neighbours are common.
    chosen = rng.sample(POOLS, rng.randint(1, 4))
    return "".join(rng.choice(rng.choice(chosen)) for _ in range(n))


def random_ids(rng: random.Random, vocab: int, byte_ids: list[int], thai_ids: list[int]) -> list[int]:
    """A token ID sequence: mixed pools make split and invalid UTF-8 common."""
    pools = [list(range(vocab)), list(range(17)), byte_ids, thai_ids]
    chosen = rng.sample(pools, rng.randint(1, 3))
    return [rng.choice(rng.choice(chosen)) for _ in range(rng.randint(1, 16))]


def unmapped_ids(model_dir: Path, tokenizer: Tokenizer, oracle_decoder) -> dict:
    """The model's vocabulary (its logits) can be larger than the tokenizer's: what the reference does
    with an ID that has no token, and whether its own greedy runs ever pick one (Spec §6, §19)."""
    cfg = json.loads((model_dir / "config.json").read_text())
    model_vocab = cfg.get("text_config", cfg)["vocab_size"]
    known = tokenizer.get_vocab_size(with_added_tokens=True)
    # IDs are not contiguous in general: an ID is known when the tokenizer can name it.
    unknown = [i for i in range(model_vocab) if tokenizer.id_to_token(i) is None]
    decoded = sorted({oracle_decoder.decode([i]) for i in unknown})
    return {
        "model_vocab": model_vocab,
        "tokenizer_ids": known,
        "ids_without_token": len(unknown),
        "first_without_token": unknown[0] if unknown else None,
        "decode_of_each_alone": decoded,
        "decode_of_a_run_between_tokens": oracle_decoder.decode([unknown[0], 15, unknown[-1]]) if unknown else None,
    }


def picked_ids(fixtures: Path, unknown: set) -> dict:
    """Whether any greedy continuation, chat reply or prompt position's top-1 is an ID without a token."""
    picks = {"checked": [], "ids_without_token_picked": []}
    for name in ("manifest.json", "chat.json"):
        path = fixtures / name
        if not path.is_file():
            continue
        doc = json.loads(path.read_text())
        picks["checked"].append(name)
        for rec in doc.get("prompts", []) + doc.get("conversations", []):
            for key in ("continuation_ids", "f64_continuation_ids", "reply_ids"):
                picks["ids_without_token_picked"] += [i for i in rec.get(key, []) if i in unknown]
    return picks


def main(argv: list) -> int:
    model_id = argv[0] if argv else MODEL_ID
    files = download.files_of(model_id)  # rejects an unknown model
    model_dir = ROOT / "models" / model_id
    out = ROOT / "fixtures" / model_id / "tokenizer-corpus.json"
    path = model_dir / "tokenizer.json"
    if not path.exists():
        print(f"error: {path} is missing; run `uv run python download.py {model_id}`", file=sys.stderr)
        return 1
    tokenizer = Tokenizer.from_file(str(path))
    prompts = [p["text"] for p in prompts_for(model_id)]

    rng = random.Random(SEED)
    texts = list(dict.fromkeys(EDGE_CASES + prompts + [random_string(rng) for _ in range(RANDOM_STRINGS)]))
    if model_id.startswith("gemma"):
        texts = list(dict.fromkeys(texts + gemma_extras(json.loads(path.read_text())["added_tokens"])))
    is_qwen = model_id.startswith("qwen")
    if is_qwen:
        added = [t["content"] for t in json.loads(path.read_text())["added_tokens"]]
        texts = list(dict.fromkeys(texts + qwen_extras(added)))

    oracle_decoder = AutoTokenizer.from_pretrained(model_dir)
    vocab = tokenizer.get_vocab_size()

    cases = []
    for text in texts:
        pieces = [p for p, _ in tokenizer.pre_tokenizer.pre_tokenize_str(text)]
        # Special-token text in a string is matched before splitting, as the engine must.
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        cases.append({"text": text, "pieces": pieces, "ids": ids, "decoded": oracle_decoder.decode(ids)})

    # Decoding on its own: every single token, then random sequences.
    single_tokens = [oracle_decoder.decode([i]) for i in range(vocab)]
    # Sorted, because the vocabulary dict's order varies between runs.
    byte_ids = sorted(i for p, i in tokenizer.get_vocab().items() if len(p) == 1 and ord(p) < 0x144)
    thai_ids = sorted(i for p, i in tokenizer.get_vocab().items() if p.startswith("\u00e0\u00b8") or p.startswith("\u00e0\u00b9"))
    is_gemma = model_id.startswith("gemma")
    if is_gemma:
        # SentencePiece-style vocabulary: the bytes are the 256 `<0xNN>` tokens, Thai is plain Thai text.
        byte_ids = sorted(i for p, i in tokenizer.get_vocab().items() if len(p) == 6 and p.startswith("<0x") and p.endswith(">"))
        thai_ids = sorted(i for p, i in tokenizer.get_vocab().items() if any("\u0e00" <= ch <= "\u0e7f" for ch in p))
    sequences = []
    for _ in range(RANDOM_SEQUENCES):
        ids = random_ids(rng, vocab, byte_ids, thai_ids)
        sequences.append({"ids": ids, "decoded": oracle_decoder.decode(ids)})

    # The oracle's decoder and the bare library should not disagree; say so if they do.
    differ = sum(tokenizer.decode(c["ids"], skip_special_tokens=False) != c["decoded"] for c in cases)
    differ += sum(tokenizer.decode(q["ids"], skip_special_tokens=False) != q["decoded"] for q in sequences)
    if differ:
        print(f"note: transformers and tokenizers decode {differ} strings differently")

    document = {"seed": SEED, "cases": cases, "single_tokens": single_tokens, "sequences": sequences}
    if is_gemma:
        document["report"] = {"byte_tokens": len(byte_ids), "thai_token_ids": len(thai_ids), "vocab": vocab,
                              "added_tokens": len(json.loads(path.read_text())["added_tokens"])}
        print(json.dumps(document["report"]))
    if is_qwen:
        # What the reference normalizer does is in each case's ids (the normalizer runs before the
        # pre-tokenizer; the pieces above are of the raw text and so are of the pre-normalization text).
        normalizer = tokenizer.normalizer
        for c in document["cases"]:
            c["normalized"] = normalizer.normalize_str(c["text"])
            c["pieces"] = [p for p, _ in tokenizer.pre_tokenizer.pre_tokenize_str(c["normalized"])]
        report = {
            "byte_coverage": byte_coverage(tokenizer.get_vocab()),
            "unmapped_ids": unmapped_ids(model_dir, tokenizer, oracle_decoder),
        }
        unknown = {i for i in range(report["unmapped_ids"]["model_vocab"]) if tokenizer.id_to_token(i) is None}
        report["picked"] = picked_ids(out.parent, unknown)
        document["report"] = report
        print(json.dumps(report, ensure_ascii=False, indent=2))

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(document, ensure_ascii=False))
    print(f"wrote {len(cases)} cases, {len(single_tokens)} single tokens and {len(sequences)} sequences to {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
