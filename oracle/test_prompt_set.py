"""Tests of the Gemma 4 prompt set and conversations (Phase 3, task 3.7). Run: uv run python -m unittest -v test_prompt_set

They need the pinned tokenizer files in models/gemma-4-26b-a4b-it (model-pin.toml); without them the tokenizer
tests are skipped, and the selection tests still run.
"""

import json
import unittest
from pathlib import Path

import build_gemma_prompts
import prompt_set
import validate_prompts

GEMMA = "gemma-4-26b-a4b-it"
DIR = Path(__file__).resolve().parent.parent / "models" / GEMMA
HAVE = (DIR / "tokenizer.json").is_file()


class Selection(unittest.TestCase):
    def test_fr3_the_gemma_prompts_are_tagged_and_other_models_do_not_see_them(self):
        for model in ("smollm2-135m", "qwen2.5-0.5b-instruct"):
            ids = {p["id"] for p in prompt_set.prompts_for(model)}
            self.assertFalse(any(i.endswith("-gemma") for i in ids), model)
        mine = {p["id"] for p in prompt_set.prompts_for(GEMMA)}
        self.assertIn("long-32k-gemma", mine)
        self.assertNotIn("utf8-split-emoji", mine)  # replaced for this model, not edited
        self.assertIn("utf8-split-emoji-gemma", mine)
        self.assertNotIn("long-go", mine)

    def test_fr13_the_conversations_cover_the_required_shapes(self):
        convs = {c["id"]: c for c in prompt_set.conversations_for(GEMMA)}
        roles = lambda c: [m["role"] for m in c["messages"]]
        self.assertNotIn("system", roles(convs["no-system"]))
        self.assertEqual(roles(convs["with-system"])[0], "system")
        self.assertGreaterEqual(roles(convs["gemma-five-turns"]).count("user"), 4)
        self.assertTrue(any(ord(ch) >= 0x0E00 for ch in convs["gemma-thai-multi-turn-system"]["messages"][1]["content"]))
        self.assertTrue(convs["gemma-thinking"].get("thinking") and convs["gemma-thinking-no-system"].get("thinking"))
        self.assertIn("<turn|>", convs["gemma-marker-in-user-text"]["messages"][0]["content"])

    def test_fr3_the_0x_models_keep_exactly_their_four_conversations(self):
        self.assertEqual([c["id"] for c in prompt_set.conversations_for("qwen2.5-0.5b-instruct")], ["no-system", "with-system", "multi-turn", "thai"])


@unittest.skipUnless(HAVE, "pinned Gemma tokenizer files are not in models/")
class WithTokenizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer

        cls.tok = AutoTokenizer.from_pretrained(DIR)

    def test_fr3_the_gemma_set_passes_the_category_rules_under_gemmas_tokenizer(self):
        self.assertEqual(validate_prompts.check(prompt_set.prompts_for(GEMMA), self.tok), [])

    def test_fr3_the_long_prompt_is_near_the_context_length_and_leaves_room_for_the_continuation(self):
        p = next(p for p in prompt_set.prompts_for(GEMMA) if p["category"] == "xlong")
        n = len(self.tok(p["text"])["input_ids"])
        self.assertTrue(32_000 <= n <= 32_700, n)
        self.assertLessEqual(n + 64, 32_768)

    def test_fr3_a_prompt_that_fails_the_rules_is_caught(self):
        bad = [dict(p) for p in prompt_set.prompts_for(GEMMA)]
        next(p for p in bad if p["id"] == "long-32k-gemma")["text"] = "short"
        self.assertTrue(any("32,768" in e for e in validate_prompts.check(bad, self.tok)))
        bad = [dict(p, text="plain ascii") if p["category"] == "utf8-split" else p for p in prompt_set.prompts_for(GEMMA)]
        self.assertTrue(any("no token splits" in e for e in validate_prompts.check(bad, self.tok)))

    def test_fr3_the_stored_gemma_prompts_are_what_the_builder_makes(self):
        stored = {p["id"]: p for p in json.loads(prompt_set.PROMPTS.read_text())}
        for e in build_gemma_prompts.entries(self.tok):
            self.assertEqual(stored[e["id"]], e, e["id"])

    def test_fr3_the_long_prompt_is_frozen_by_its_hash_and_the_builder_reads_no_repository_documents(self):
        n = build_gemma_prompts.check_long(self.tok, json.loads(prompt_set.PROMPTS.read_text()))
        self.assertEqual(n, 32_700)
        changed = [dict(p, text=p["text"] + " ") if p["id"] == "long-32k-gemma" else p for p in json.loads(prompt_set.PROMPTS.read_text())]
        with self.assertRaises(AssertionError):
            build_gemma_prompts.check_long(self.tok, changed)
        source = Path(build_gemma_prompts.__file__).read_text()
        self.assertNotIn("docs/", source.replace("docs/ ", ""), "the builder must not name repository documents as inputs")

    def test_fr13_every_conversation_renders_and_thinking_changes_only_the_system_turn(self):
        for c in prompt_set.conversations_for(GEMMA):
            off = self.tok.apply_chat_template(c["messages"], tokenize=False, add_generation_prompt=True)
            on = self.tok.apply_chat_template(c["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=True)
            self.assertTrue(off.startswith("<bos><|turn>") and off.endswith("<|turn>model\n<|channel>thought\n<channel|>"), c["id"])
            self.assertIn("<|think|>", on, c["id"])
            if c["id"] != "gemma-marker-in-user-text":  # that one spells the marker itself
                self.assertNotIn("<|think|>", off, c["id"])
            self.assertTrue(on.endswith("<|turn>model\n"), c["id"])

    def test_fr13_marker_text_in_a_user_message_is_not_escaped_by_the_template_and_encodes_as_special_tokens(self):
        c = next(c for c in prompt_set.conversations_for(GEMMA) if c["id"] == "gemma-marker-in-user-text")
        text = self.tok.apply_chat_template(c["messages"], tokenize=False, add_generation_prompt=True)
        ids = self.tok(text, add_special_tokens=False)["input_ids"]
        self.assertGreaterEqual(ids.count(106), 2)  # the user's `<turn|>` and the template's own
        self.assertGreaterEqual(ids.count(105), 3)  # the user's `<|turn>` and the template's two turns
        plain = self.tok.apply_chat_template([{"role": "user", "content": "hello"}], tokenize=False, add_generation_prompt=True)
        self.assertEqual(self.tok(plain, add_special_tokens=False)["input_ids"].count(105), 2)


if __name__ == "__main__":
    unittest.main()
