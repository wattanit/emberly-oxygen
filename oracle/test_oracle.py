"""Tests of the oracle's own helpers (plan 0.6.0, Phase 38). Run: uv run python -m unittest -v test_oracle

Stdlib `unittest` only: the oracle takes no new dependency (Spec §15).
"""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from transformers.models.llama import modeling_llama
from transformers.models.qwen2 import modeling_qwen2

import download
import chat_reference
import tokenizer_corpus
import unicode_norm
import reference_common
import sampling_reference
import prompt_set
import validate_prompts


class DownloadTable(unittest.TestCase):
    def test_fr65_the_table_lists_the_qwen_files_and_the_pinned_revision(self):
        spec = download.MODELS["qwen2.5-0.5b-instruct"]
        self.assertEqual(spec["repo"], "Qwen/Qwen2.5-0.5B-Instruct")
        self.assertEqual(spec["revision"], "7ae557604adf67be50417f59c2c2f167def9a775")
        self.assertEqual(
            download.files_of("qwen2.5-0.5b-instruct"),
            ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "generation_config.json"],
        )

    def test_fr66_the_smollm2_entries_are_as_before(self):
        self.assertEqual(download.files_of("smollm2-135m"), ["config.json", "model.safetensors", "tokenizer.json"])
        self.assertEqual(download.MODELS["smollm2-135m"]["revision"], "93efa2f097d58c2a74874c7e644dbc9b0cee75a2")
        self.assertEqual(download.MODELS["smollm2-135m-instruct"]["revision"], "12fd25f77366fa6b3b4b768ec3050bf629380bac")
        self.assertEqual(download.files_of("smollm2-135m-instruct")[-1], "tokenizer_config.json")

    def test_fr82_the_table_lists_the_two_larger_smollm2_models_at_pinned_revisions(self):
        small = download.MODELS["smollm2-360m-instruct"]
        self.assertEqual(small["repo"], "HuggingFaceTB/SmolLM2-360M-Instruct")
        self.assertEqual(small["revision"], "a10cc1512eabd3dde888204e902eca88bddb4951")
        large = download.MODELS["smollm2-1.7b-instruct"]
        self.assertEqual(large["repo"], "HuggingFaceTB/SmolLM2-1.7B-Instruct")
        self.assertEqual(large["revision"], "31b70e2e869a7173562077fd711b654946d38674")
        for model_id in ("smollm2-360m-instruct", "smollm2-1.7b-instruct"):
            self.assertEqual(
                download.files_of(model_id),
                ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"],
            )

    def test_fr65_a_bad_model_id_is_rejected(self):
        with self.assertRaises(ValueError) as e:
            download.files_of("qwen2.5-7b")
        self.assertIn("qwen2.5-7b", str(e.exception))
        with self.assertRaises(SystemExit):
            download.main_with(["no-such-model"])


QWEN = "qwen2.5-0.5b-instruct"
SMOL = "smollm2-135m"


class SamplingReference(unittest.TestCase):
    def test_fr31_the_fixtures_folder_follows_the_model_and_a_bad_model_is_rejected(self):
        self.assertTrue(str(sampling_reference.fixtures_for("qwen2.5-0.5b-instruct")).endswith("fixtures/qwen2.5-0.5b-instruct"))
        self.assertTrue(str(sampling_reference.fixtures_for("smollm2-135m")).endswith("fixtures/smollm2-135m"))
        with self.assertRaises(ValueError):
            sampling_reference.fixtures_for("nope")


class ChatConstants(unittest.TestCase):
    """FR-63, FR-64, S-11: the engine's chat constants are checked against what the model publishes."""

    class TemplateTok:
        def __init__(self, system):
            self.system = system

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            return f"<|im_start|>system\n{self.system}<|im_end|>\n<|im_start|>user\n{messages[0]['content']}<|im_end|>\n<|im_start|>assistant\n"

    def folder(self, config):
        d = tempfile.mkdtemp()
        Path(d, "generation_config.json").write_text(json.dumps(config))
        return Path(d)

    def test_fr63_the_default_system_text_must_equal_the_templates(self):
        chat_reference.check_default_system(self.TemplateTok("be nice"), "be nice")
        with self.assertRaises(AssertionError):
            chat_reference.check_default_system(self.TemplateTok("be nice."), "be nice")

    def test_fr64_the_sampling_constants_must_equal_generation_config(self):
        published = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "repetition_penalty": 1.1, "do_sample": True}
        expected = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "repetition_penalty": 1.1}
        chat_reference.check_sampling_constants(self.folder(published), expected)
        for key, value in (("top_k", 40), ("temperature", 0.8), ("repetition_penalty", 1.0), ("top_p", 0.9)):
            with self.assertRaises(AssertionError, msg=key):
                chat_reference.check_sampling_constants(self.folder({**published, key: value}), expected)

    def test_fr64_a_published_value_the_engine_lacks_is_a_failure(self):
        with self.assertRaises(AssertionError):
            chat_reference.check_sampling_constants(self.folder({"temperature": 0.7, "top_k": 20}), {"temperature": 0.7})

    def test_fr63_the_end_ids_are_read_from_the_second_stop_id_rule(self):
        # Generation stops on the configuration's one ID; the library's second ID is only recorded.
        self.assertEqual(chat_reference.second_stop_ids({"eos_token_id": [151645, 151643]}, 151645), [151643])
        self.assertEqual(chat_reference.second_stop_ids({"eos_token_id": 2}, 2), [])

    def test_s11_the_stored_constants_of_the_two_families(self):
        self.assertEqual(chat_reference.CHAT_CONSTANTS["qwen2.5-0.5b-instruct"]["system"], "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.")
        self.assertEqual(
            chat_reference.CHAT_CONSTANTS["smollm2-135m-instruct"]["system"],
            "You are a helpful AI assistant named SmolLM, trained by Hugging Face",
        )

    def test_fr64_the_real_published_files_agree_when_they_are_present(self):
        d = Path(__file__).resolve().parent.parent / "models" / "qwen2.5-0.5b-instruct"
        if not d.joinpath("generation_config.json").is_file():
            self.skipTest("models/qwen2.5-0.5b-instruct is not downloaded")
        chat_reference.check_sampling_constants(d, chat_reference.CHAT_CONSTANTS["qwen2.5-0.5b-instruct"]["sampling"])


class NfcTables(unittest.TestCase):
    """Spec §6, §19: NFC is built here, from tables written by the oracle and judged against the reference."""

    @classmethod
    def setUpClass(cls):
        cls.t = unicode_norm.tables()

    def test_fr62_the_tables_hold_known_entries(self):
        self.assertEqual(self.t.ccc(0x0301), 230)
        self.assertEqual(self.t.ccc(0x0323), 220)
        self.assertEqual(self.t.ccc(0x0E48), 107)  # Thai mai ek
        self.assertEqual(self.t.ccc(0x0041), 0)
        self.assertEqual(self.t.decomposition(0x00E9), [0x0065, 0x0301])
        self.assertEqual(self.t.decomposition(0x1E69), [0x0073, 0x0323, 0x0307])  # fully decomposed
        self.assertEqual(self.t.decomposition(0x212B), [0x0041, 0x030A])  # a singleton goes through
        self.assertIsNone(self.t.decomposition(0x0041))
        self.assertEqual(self.t.composition(0x0065, 0x0301), 0x00E9)
        self.assertIsNone(self.t.composition(0x0041, 0x0042))

    def test_fr62_composition_exclusions_are_not_in_the_pairs(self):
        # U+0958 decomposes to U+0915 U+093C and is excluded from composition.
        self.assertIsNone(self.t.composition(0x0915, 0x093C))
        self.assertEqual(self.t.composition(0x0B47, 0x0B3E), 0x0B4B)

    def test_fr62_hangul_is_algorithmic_and_not_tabulated(self):
        self.assertIsNone(self.t.decomposition(0xD55C))
        self.assertIsNone(self.t.composition(0x1112, 0x1161))

    def test_fr62_the_python_algorithm_equals_unicodedata_on_edge_strings(self):
        import unicodedata
        for s in ["e\u0301", "\u212b", "a\u0323\u0307", "a\u0307\u0323", "\u1e9b\u0323", "\u1112\u1161\u11ab", "\u0e19\u0e4d\u0e32",
                  "\u0e01\u0e48\u0e49", "\u0958", "\u0b47\u0b3e", "\u0344", "\u0f73", "ABC xyz", "\u0301a", "a\u0301\u0301", ""]:
            self.assertEqual(unicode_norm.nfc(s, self.t), unicodedata.normalize("NFC", s), repr(s))

    def test_fr62_the_rust_text_names_the_unicode_version_and_is_sorted(self):
        text = unicode_norm.render(self.t)
        self.assertIn("Measured", text)
        for name in ("CCC", "DECOMPOSITION_INDEX", "DECOMPOSITION_DATA", "COMPOSITIONS"):
            self.assertIn(f"pub(super) const {name}", text)
        keys = [c[:2] for c in self.t.compositions]
        self.assertEqual(keys, sorted(keys))

    def test_fr62_a_wrong_table_entry_makes_the_reference_check_fail(self):
        tok = Path(__file__).resolve().parent.parent / "models" / "qwen2.5-0.5b-instruct" / "tokenizer.json"
        if not tok.is_file():
            self.skipTest("models/qwen2.5-0.5b-instruct is not downloaded")
        measured = unicode_norm.measured_tables(tok)
        self.assertEqual(unicode_norm.check_against_reference(tok, measured, quick=True), [])
        broken = unicode_norm.measured_tables(tok)
        broken.compositions = [c for c in broken.compositions if c[:2] != (0x0065, 0x0301)]
        self.assertGreater(len(unicode_norm.check_against_reference(tok, broken, quick=True)), 0)


class NfcMeasured(unittest.TestCase):
    """The tables are read off the reference's own normalizers, not off a Unicode database (Spec §6)."""

    @classmethod
    def setUpClass(cls):
        cls.tok = Path(__file__).resolve().parent.parent / "models" / "qwen2.5-0.5b-instruct" / "tokenizer.json"
        if not cls.tok.is_file():
            raise unittest.SkipTest("models/qwen2.5-0.5b-instruct is not downloaded")
        cls.nfc, cls.nfd = unicode_norm.reference_normalizers(cls.tok)

    def test_fr62_combining_classes_are_read_from_how_the_reference_reorders_and_composes(self):
        got = unicode_norm.measure_ccc(self.nfc, [0x41, 0x0301, 0x0323, 0x0334, 0x0345, 0x0E48, 0xABED, 0x20D0, 0x0300, 0x3099])
        self.assertEqual(got, {0x0301: 230, 0x0323: 220, 0x0334: 1, 0x0345: 240, 0x0E48: 107, 0xABED: 9, 0x20D0: 230, 0x0300: 230, 0x3099: 8})

    def test_fr62_a_character_that_is_a_starter_in_the_reference_has_no_class(self):
        self.assertNotIn(0x0041, unicode_norm.measure_ccc(self.nfc, [0x41, 0x4E00, 0x0915, 0x1100]))

    def test_fr62_decompositions_and_compositions_come_from_the_reference(self):
        d, c = unicode_norm.measure_decompositions(self.nfc, self.nfd, [0x00E9, 0x1E69, 0x212B, 0x0958, 0x0041, 0xD55C, 0x0344])
        self.assertEqual(d, {0x00E9: [0x65, 0x301], 0x1E69: [0x73, 0x323, 0x307], 0x212B: [0x41, 0x30A], 0x0958: [0x915, 0x93C], 0x0344: [0x308, 0x301]})
        self.assertIn((0x65, 0x301, 0x00E9), c)
        self.assertIn((0x1E63, 0x307, 0x1E69), c)
        self.assertNotIn(0x0958, [x[2] for x in c])  # a composition exclusion
        self.assertNotIn(0x212B, [x[2] for x in c])  # a singleton


class CorpusExtras(unittest.TestCase):
    """FR-62, Spec §6, §19: what the Qwen2.5 corpus adds to the shared one."""

    def test_fr62_extras_hold_composed_and_decomposed_pairs_and_every_added_token(self):
        extras = tokenizer_corpus.qwen_extras(["<|endoftext|>", "<|im_start|>", "<tool_call>"])
        for s in ("e\u0301", "\u00e9", "\u212b", "\u00c5", "a\u0323\u0307", "a\u0307\u0323", "\u1112\u1161\u11ab", "\ud55c", "\u0e19\u0e4d\u0e32"):
            self.assertIn(s, extras)
        for token in ("<|endoftext|>", "<|im_start|>", "<tool_call>"):
            self.assertIn(token, extras)
            self.assertIn("x" + token + "y", extras)
        self.assertEqual(len(extras), len(set(extras)))

    def test_fr62_extras_name_every_latin_1_character_and_the_byte_level_alphabet(self):
        extras = tokenizer_corpus.qwen_extras([])
        for cp in range(256):
            self.assertIn(chr(cp), extras)
        alphabet = "".join(tokenizer_corpus.byte_level_alphabet())
        self.assertEqual(len(alphabet), 256)
        self.assertIn(alphabet, extras)

    def test_fr62_extras_are_deterministic(self):
        self.assertEqual(tokenizer_corpus.qwen_extras(["<a>"]), tokenizer_corpus.qwen_extras(["<a>"]))

    def test_fr13_byte_coverage_names_the_bytes_without_an_entry(self):
        alphabet = tokenizer_corpus.byte_level_alphabet()
        full = {c: i for i, c in enumerate(alphabet)}
        self.assertEqual(tokenizer_corpus.byte_coverage(full), {"entries": 256, "missing_bytes": []})
        partial = {c: i for b, (c, i) in enumerate(zip(alphabet, range(256))) if b not in (4, 255)}
        self.assertEqual(tokenizer_corpus.byte_coverage(partial), {"entries": 254, "missing_bytes": [4, 255]})

    def test_fr62_the_alphabet_matches_the_reference_byte_map(self):
        # GPT-2's byte-to-character map: printable bytes stand for themselves, the rest move up to U+0100.
        alphabet = tokenizer_corpus.byte_level_alphabet()
        self.assertEqual(alphabet[ord("A")], "A")
        self.assertEqual(alphabet[0x20], "\u0120")
        self.assertEqual(alphabet[0x0A], "\u010a")
        self.assertEqual(alphabet[0xAD], "\u0143")


class PromptSets(unittest.TestCase):
    def setUp(self):
        self.all = json.loads((Path(__file__).parent / "prompts.json").read_text())

    def test_fr66_smollm2_gets_exactly_the_twelve_untagged_prompts_in_file_order(self):
        got = prompt_set.prompts_for(SMOL)
        self.assertEqual([p["id"] for p in got], [p["id"] for p in self.all[:12]])
        self.assertEqual(got, self.all[:12])
        self.assertTrue(all("models" not in p for p in got))

    def test_fr66_the_first_twelve_prompts_are_byte_identical_to_release_0_5_0(self):
        import hashlib
        digest = hashlib.sha256(json.dumps(self.all[:12], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        self.assertEqual(digest, EXPECTED_FIRST_TWELVE_SHA256)

    def test_spec10_a_tagged_prompt_replaces_the_one_it_names_for_its_model_only(self):
        tagged = [p for p in self.all if QWEN in p.get("models", [])]
        self.assertTrue(tagged)
        # the Gemma 4 prompts (1.0.0-alpha.1) are tagged for their own model only; test_prompt_set.py covers them
        self.assertTrue(all(p["models"] == ["gemma-4-26b-a4b-it"] for p in self.all if "models" in p and QWEN not in p["models"]))
        for p in tagged:
            self.assertEqual(p["models"], [QWEN])
            self.assertIn(p["replaces"], [q["id"] for q in self.all[:12]])
            self.assertNotIn(p["replaces"], [q["id"] for q in prompt_set.prompts_for(QWEN)])
            self.assertIn(p["id"], [q["id"] for q in prompt_set.prompts_for(QWEN)])
            self.assertNotIn(p["id"], [q["id"] for q in prompt_set.prompts_for(SMOL)])

    def test_fr3_every_category_has_two_prompts_for_each_model(self):
        for m in (SMOL, QWEN):
            cats = [p["category"] for p in prompt_set.prompts_for(m)]
            for c in validate_prompts.CATEGORIES:
                self.assertGreaterEqual(cats.count(c), 2, (m, c))


class ValidateRules(unittest.TestCase):
    class FakeTok:
        """One token per character; a character above U+00FF 'splits' when it is in `split`."""

        def __init__(self, split=""):
            self.split = split

        def __call__(self, text):
            return {"input_ids": [ord(c) for c in text]}

        def decode(self, ids):
            return "".join("\ufffd" if chr(i) in self.split else chr(i) for i in ids)

    def prompts(self, long_len=500, split_text="a"):
        mk = lambda i, c, t: {"id": i, "category": c, "text": t}
        return [
            mk("english-short", "english", "x" * 30), mk("english-b", "english", "x"),
            mk("thai-a", "thai", "x"), mk("thai-b", "thai", "x"),
            mk("code-a", "code", "x"), mk("code-b", "code", "x"),
            mk("utf8-a", "utf8-split", split_text), mk("utf8-b", "utf8-split", split_text),
            mk("long-a", "long", "x" * long_len), mk("long-b", "long", "x" * long_len),
        ]

    def test_fr3_a_good_set_passes(self):
        self.assertEqual(validate_prompts.check(self.prompts(), self.FakeTok(split="a")), [])

    def test_fr3_a_long_prompt_outside_the_band_is_named_with_its_length(self):
        errors = validate_prompts.check(self.prompts(long_len=429), self.FakeTok(split="a"))
        self.assertTrue(any("long-a" in e and "429" in e for e in errors), errors)

    def test_fr3_a_utf8_split_prompt_that_splits_nothing_is_reported(self):
        errors = validate_prompts.check(self.prompts(), self.FakeTok(split=""))
        self.assertTrue(any("utf8-a" in e and "multi-byte" in e for e in errors), errors)


class Float64Reference(unittest.TestCase):
    def x(self):
        return torch.tensor([[1.0 + 1e-9, 2.0, 3.0, 4.0]], dtype=torch.float64)

    def norm_error(self, cls):
        x = self.x()
        norm = cls(4, eps=1e-5).double()
        expected = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)
        return (norm(x) - expected).abs().max().item()

    def test_fr65_the_float64_replacement_covers_qwen2_rms_norm_and_is_undone(self):
        for cls in (modeling_llama.LlamaRMSNorm, modeling_qwen2.Qwen2RMSNorm):
            self.assertGreater(self.norm_error(cls), 1e-14, f"{cls.__name__} already exact outside the context")
            with reference_common.float64_pure_ops():
                self.assertLess(self.norm_error(cls), 1e-14, cls.__name__)
            self.assertGreater(self.norm_error(cls), 1e-14, f"{cls.__name__} was not restored")

    def test_fr65_the_startup_check_names_the_class_it_checks(self):
        with reference_common.float64_pure_ops():
            reference_common.check_float64_pure_ops()
            reference_common.check_float64_pure_ops(modeling_qwen2.Qwen2RMSNorm)
        with self.assertRaises(AssertionError):
            reference_common.check_float64_pure_ops(modeling_qwen2.Qwen2RMSNorm)


EXPECTED_FIRST_TWELVE_SHA256 = "4ac7bf2abd5d3fb5d18febe25e06af44e0e82d50ccc0470f2e7581148db0759b"


if __name__ == "__main__":
    unittest.main()
