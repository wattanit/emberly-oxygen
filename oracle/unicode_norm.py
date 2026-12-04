"""Write the Unicode normalization (NFC) tables the Qwen2.5 tokenizer needs (Spec §6, §19).

Qwen2.5's `tokenizer.json` declares an `NFC` normalizer, which runs before the
pre-tokenizer (FR-62). NFC is built in this project, not taken from a crate
(owner's decision of 2026-12-04, Spec §6). The engine's code needs three tables:
the canonical combining class of every character that has one, the full canonical
decomposition of every character that has one, and the primary composites
(pairs that compose, with the composition exclusions left out). Hangul syllables
are algorithmic and are not in the tables.

Where the data come from. Python's `unicodedata` supplies them (its Unicode
version is written into the generated file). The tables are then *measured
against the reference*: the library's own NFC normalizer (`tokenizers`, the one
the pinned `transformers` runs) is run over every Unicode scalar value, over
every pair the tables compose, over every starter followed by every mark, and
over seeded random strings of those characters, and the script fails on the first
disagreement (a Unicode version that differs from the reference's would shift
characters silently, as for the character classes).

Output: crates/oxygen/src/tokenizer/nfc_tables.rs, a committed file.

usage: uv run python unicode_norm.py [--model MODEL-ID]
"""

import argparse
import random
import sys
import unicodedata
from importlib.metadata import version
from dataclasses import dataclass, field
from pathlib import Path

from tokenizers import Tokenizer, normalizers

from download import ROOT

OUT = ROOT / "crates" / "oxygen" / "src" / "tokenizer" / "nfc_tables.rs"
SEED = 20261204

S_BASE, L_BASE, V_BASE, T_BASE = 0xAC00, 0x1100, 0x1161, 0x11A7
L_COUNT, V_COUNT, T_COUNT = 19, 21, 28
N_COUNT = V_COUNT * T_COUNT
S_COUNT = L_COUNT * N_COUNT


def is_hangul_syllable(cp: int) -> bool:
    return S_BASE <= cp < S_BASE + S_COUNT


@dataclass
class Tables:
    ccc_ranges: list = field(default_factory=list)  # (first, last, class), classes above 0 only
    decompositions: dict = field(default_factory=dict)  # code point -> full canonical decomposition
    compositions: list = field(default_factory=list)  # (first, second, composite), sorted

    def ccc(self, cp: int) -> int:
        for a, b, c in self.ccc_ranges:
            if a <= cp <= b:
                return c
        return 0

    def decomposition(self, cp: int):
        return self.decompositions.get(cp)

    def composition(self, a: int, b: int):
        for x, y, c in self.compositions:
            if (x, y) == (a, b):
                return c
        return None


def tables() -> Tables:
    t = Tables()
    ccc_points = [(cp, unicodedata.combining(chr(cp))) for cp in range(0x110000) if not 0xD800 <= cp <= 0xDFFF]
    for cp, c in ccc_points:
        if c == 0:
            continue
        if t.ccc_ranges and t.ccc_ranges[-1][1] + 1 == cp and t.ccc_ranges[-1][2] == c:
            t.ccc_ranges[-1] = (t.ccc_ranges[-1][0], cp, c)
        else:
            t.ccc_ranges.append((cp, cp, c))

    step = {}  # one-step canonical decompositions
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF or is_hangul_syllable(cp):
            continue
        d = unicodedata.decomposition(chr(cp))
        if d and not d.startswith("<"):
            step[cp] = [int(x, 16) for x in d.split()]

    def full(cp: int) -> list:
        if cp not in step:
            return [cp]
        return [y for x in step[cp] for y in full(x)]

    t.decompositions = {cp: full(cp) for cp in step}
    # A pair composes unless the character is a composition exclusion, a singleton's target or
    # starts with a non-starter: NFC of the character alone then differs from the character.
    pairs = []
    for cp, d in step.items():
        if len(d) == 2 and unicodedata.normalize("NFC", chr(cp)) == chr(cp):
            pairs.append((d[0], d[1], cp))
    t.compositions = sorted(pairs)
    return t


def nfc(s: str, t: Tables) -> str:
    """NFC from the tables and the Hangul arithmetic: the algorithm the engine implements."""
    out = []
    for ch in s:
        cp = ord(ch)
        if is_hangul_syllable(cp):
            i = cp - S_BASE
            out += [L_BASE + i // N_COUNT, V_BASE + (i % N_COUNT) // T_COUNT]
            if i % T_COUNT:
                out.append(T_BASE + i % T_COUNT)
        else:
            out += t.decompositions.get(cp, [cp])
    # canonical ordering: a stable sort of every run of non-starters by class
    i = 0
    while i < len(out):
        if t.ccc(out[i]) == 0:
            i += 1
            continue
        j = i
        while j < len(out) and t.ccc(out[j]) != 0:
            j += 1
        out[i:j] = sorted(out[i:j], key=t.ccc)
        i = j
    # canonical composition: a character composes with the last starter unless something between
    # them has class 0 or a class not below its own (the list is sorted, so the last one decides)
    comp = {(a, b): c for a, b, c in t.compositions}
    result: list = []
    starter = None  # index in result of the last starter
    last_class = 0  # class of the last character kept after that starter
    for cp in out:
        c = t.ccc(cp)
        if starter is not None:
            prev = result[starter]
            adjacent = starter == len(result) - 1
            if adjacent or last_class < c:
                composite = None
                if L_BASE <= prev < L_BASE + L_COUNT and V_BASE <= cp < V_BASE + V_COUNT:
                    composite = S_BASE + ((prev - L_BASE) * V_COUNT + (cp - V_BASE)) * T_COUNT
                elif is_hangul_syllable(prev) and (prev - S_BASE) % T_COUNT == 0 and T_BASE < cp < T_BASE + T_COUNT:
                    composite = prev + (cp - T_BASE)
                else:
                    composite = comp.get((prev, cp))
                if composite is not None:
                    result[starter] = composite
                    continue
        if c == 0:
            starter = len(result)
        last_class = c
        result.append(cp)
    return "".join(map(chr, result))


def reference_normalizers(tokenizer_json: Path):
    """The reference's NFC normalizer (the file's own) and its NFD one, as `normalize_str` callables."""
    nfc_norm = Tokenizer.from_file(str(tokenizer_json)).normalizer
    assert isinstance(nfc_norm, normalizers.NFC), "the tokenizer does not declare an NFC normalizer"
    return nfc_norm.normalize_str, normalizers.NFD().normalize_str


def build_probes(nfc_str) -> dict:
    """One probe mark per combining class, chosen by how the reference behaves, not by a database.

    Python's `unicodedata` only lists the candidates of each class (a Unicode version newer than the
    reference's lists characters the reference does not know, which behave as starters). A candidate
    is taken as the probe of its class when it is moved behind every probe already taken (lower
    classes) and none of them is moved behind it; a class with no such candidate is one the
    reference does not have."""
    candidates: dict = {}
    for cp in range(0x110000):
        if not 0xD800 <= cp <= 0xDFFF:
            c = unicodedata.combining(chr(cp))
            if c:
                candidates.setdefault(c, []).append(cp)
    probes: dict = {}
    for k in sorted(candidates):
        for cp in candidates[k]:
            m = chr(cp)
            ok = all(
                nfc_str("\x00" + m + chr(p)) == "\x00" + chr(p) + m and nfc_str("\x00" + chr(p) + m) == "\x00" + chr(p) + m
                for p in probes.values()
            )
            if ok:
                probes[k] = cp
                break
    return probes


def measure_ccc(nfc_str, points, probes=None) -> dict:
    """Combining classes as the reference behaves, for the characters of `points` that are not starters.

    Order: after a base that composes with nothing (NUL), a mark followed by a probe of a known class
    is moved behind the probe exactly when its class is higher, so the highest probe it moves behind
    gives the class: the next class in use. Starters: a starter between "e" and U+0301 blocks the
    pair and a non-starter of a lower class does not (U+0345 does the same for the classes above
    230), and a starter never moves behind a probe. A character with none of the three behaviours
    is a starter and has no entry."""
    probes = build_probes(nfc_str) if probes is None else probes
    classes = sorted(probes)
    out = {}
    for cp in points:
        m = chr(cp)
        composes = nfc_str("e" + m + "\u0301") == "\u00e9" + m or nfc_str("\u03b1" + m + "\u0345") == "\u1fb3" + m
        highest = None
        for k in classes:
            probe = chr(probes[k])
            if m != probe and nfc_str("\x00" + m + probe) == "\x00" + probe + m:  # moved behind: its class is above k
                highest = k
        if highest is None and not composes:
            continue  # a starter
        out[cp] = classes[classes.index(highest) + 1] if highest is not None else classes[0]
    return out


def measure_decompositions(nfc_str, nfd_str, points):
    """Full canonical decompositions (the reference's NFD) and primary composites (a pair whose
    NFC is the character, found from the decomposition of every character not excluded)."""
    decompositions, compositions = {}, []
    for cp in points:
        if is_hangul_syllable(cp):
            continue
        d = nfd_str(chr(cp))
        if d == chr(cp):
            continue
        decompositions[cp] = [ord(x) for x in d]
        if len(d) >= 2 and nfc_str(chr(cp)) == chr(cp):
            first = nfc_str(d[:-1])
            if len(first) == 1 and nfc_str(first + d[-1]) == chr(cp):
                compositions.append((ord(first), ord(d[-1]), cp))
    return decompositions, sorted(compositions)


def measured_tables(tokenizer_json: Path) -> Tables:
    nfc_str, nfd_str = reference_normalizers(tokenizer_json)
    scalars = [cp for cp in range(0x110000) if not 0xD800 <= cp <= 0xDFFF]
    t = Tables()
    probes = build_probes(nfc_str)
    print(f"{len(probes)} combining classes are in the reference")
    for cp, c in sorted(measure_ccc(nfc_str, scalars, probes).items()):
        if t.ccc_ranges and t.ccc_ranges[-1][1] + 1 == cp and t.ccc_ranges[-1][2] == c:
            t.ccc_ranges[-1] = (t.ccc_ranges[-1][0], cp, c)
        else:
            t.ccc_ranges.append((cp, cp, c))
    t.decompositions, t.compositions = measure_decompositions(nfc_str, nfd_str, scalars)
    return t


def render(t: Tables) -> str:
    index, data = [], []
    for cp in sorted(t.decompositions):
        d = t.decompositions[cp]
        index.append((cp, len(data), len(d)))
        data.extend(d)
    lines = [
        "// Generated by oracle/unicode_norm.py: do not edit by hand.",
        f"// Measured from the reference's own NFC and NFD normalizers (tokenizers {version('tokenizers')}), not copied from a",
        "// Unicode database, and checked against the NFC normalizer over every scalar value, every composing pair, every",
        "// starter followed by every mark and seeded random strings. Hangul syllables are algorithmic.",
        "",
        "/// Characters with a canonical combining class above 0: inclusive ranges and the class, sorted.",
        "pub(super) const CCC: &[(u32, u32, u8)] = &[",
    ]
    lines += [f"    (0x{a:04X}, 0x{b:04X}, {c})," for a, b, c in t.ccc_ranges]
    lines += [
        "];",
        "",
        "/// Characters with a canonical decomposition: the character, where its full decomposition starts in",
        "/// `DECOMPOSITION_DATA` and its length, sorted by character.",
        "pub(super) const DECOMPOSITION_INDEX: &[(u32, u16, u8)] = &[",
    ]
    lines += [f"    (0x{cp:04X}, {start}, {n})," for cp, start, n in index]
    lines += ["];", "", "pub(super) const DECOMPOSITION_DATA: &[u32] = &["]
    lines += [f"    0x{cp:04X}," for cp in data]
    lines += [
        "];",
        "",
        "/// Primary composites: the first, the second and the composite, sorted by the first two.",
        "pub(super) const COMPOSITIONS: &[(u32, u32, u32)] = &[",
    ]
    lines += [f"    (0x{a:04X}, 0x{b:04X}, 0x{c:04X})," for a, b, c in t.compositions]
    lines += ["];", ""]
    return "\n".join(lines)


# Always checked, whatever the sampling: one of each kind of rule.
CANARIES = ["e\u0301", "a\u0323\u0307", "a\u0307\u0323", "\u212b", "\u1112\u1161\u11ab", "\u0e19\u0e4d\u0e32", "\u0958", "\u0344", "\u1e9b\u0323"]


def check_against_reference(tokenizer_json: Path, t: Tables, quick: bool = False) -> list:
    """Disagreements between the tables' NFC and the reference normalizer's (empty when equal)."""
    normalizer = Tokenizer.from_file(str(tokenizer_json)).normalizer
    bad = []

    def same(s: str, what: str) -> None:
        if len(bad) < 20 and normalizer.normalize_str(s) != nfc(s, t):
            bad.append(f"{what}: {[hex(ord(c)) for c in s]}")

    for s in CANARIES:
        same(s, "canary")
    scalars = [cp for cp in range(0x110000) if not 0xD800 <= cp <= 0xDFFF]
    for cp in scalars[:: 13 if quick else 1]:
        same(chr(cp), "scalar")
    for cp in list(t.decompositions)[:: 7 if quick else 1]:
        same(chr(cp), "decomposable scalar")
    for a, b, _ in t.compositions[:: 7 if quick else 1]:
        same(chr(a) + chr(b), "composing pair")
    firsts = sorted({a for a, _, _ in t.compositions} | {L_BASE, L_BASE + 5, S_BASE, S_BASE + 1, 0x41, 0x65, 0x0E01})
    marks = [r for a, b, _ in t.ccc_ranges for r in range(a, b + 1)] + list(range(V_BASE, V_BASE + V_COUNT)) + list(range(T_BASE + 1, T_BASE + T_COUNT))
    for a in firsts[:: 40 if quick else 1]:
        for m in marks[:: 9 if quick else 1]:
            same(chr(a) + chr(m), "starter and mark")
    rng = random.Random(SEED)
    pool = firsts[:: 3 if quick else 1] + marks + [0x0A, 0x20, 0x61, 0x1100 + 3, 0xAC00 + 28 * 3]
    for _ in range(2000 if quick else 200000):
        same("".join(chr(rng.choice(pool)) for _ in range(rng.randint(2, 6))), "random")
    return bad


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="qwen2.5-0.5b-instruct")
    model_id = parser.parse_args().model
    path = ROOT / "models" / model_id / "tokenizer.json"
    if not path.is_file():
        print(f"error: {path} is missing; run `uv run python download.py {model_id}`", file=sys.stderr)
        return 1
    t, expected = measured_tables(path), tables()
    class_diffs = [cp for cp in range(0x110000) if t.ccc(cp) != expected.ccc(cp)]
    print(f"measured from the reference; against Python's unicodedata {unicodedata.unidata_version} the reference lacks "
          f"{len(set(expected.decompositions) - set(t.decompositions))} decompositions, "
          f"{len(set(expected.compositions) - set(t.compositions))} compositions and "
          f"{len(class_diffs)} combining classes (first: {[hex(c) for c in class_diffs[:6]]}); "
          f"it has {len(set(t.decompositions) - set(expected.decompositions))} decompositions Python lacks")
    bad = check_against_reference(path, t)
    for b in bad:
        print("mismatch:", b, file=sys.stderr)
    if bad:
        return 1
    OUT.write_text(render(t))
    print(
        f"{len(t.ccc_ranges)} class ranges, {len(t.decompositions)} decompositions, "
        f"{len(t.compositions)} compositions; equal to the reference; wrote {OUT.relative_to(ROOT)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
