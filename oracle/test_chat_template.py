"""Tests of the Gemma 4 chat-template renderings (Phase 8, task 8.4). Run: uv run python -m unittest -v test_chat_template

They need the pinned tokenizer files in models/gemma-4-26b-a4b-it (model-pin.toml); without them the library tests are
skipped and the structure tests still run.
"""

import json
import tempfile
import unittest
from pathlib import Path

import chat_template_reference as ref

HAVE = (ref.DIR / "tokenizer.json").is_file()


class Committed(unittest.TestCase):
    def setUp(self):
        self.doc = json.loads(ref.OUT.read_text())

    def test_s11_the_committed_renderings_cover_every_stored_conversation_with_both_flags(self):
        stored = {c["id"] for c in ref.prompt_set.conversations_for(ref.MODEL_ID)}
        have = {(r["id"], r["thinking"], r["generation_prompt"]) for r in self.doc["records"] if r["stored"]}
        for cid in stored:
            for thinking in (False, True):
                for generation_prompt in (True, False):
                    self.assertIn((cid, thinking, generation_prompt), have, cid)
        self.assertEqual(len(self.doc["records"]), 4 * (len(stored) + len(ref.EDGE)))

    def test_s11_every_rendering_starts_with_bos_and_closes_its_turns(self):
        for r in self.doc["records"]:
            self.assertTrue(r["text"].startswith("<bos>"), r["id"])
            self.assertEqual(r["ids"][0], 2, r["id"])
            if not r["generation_prompt"] and r["messages"]:
                self.assertTrue(r["text"].endswith("<turn|>\n"), r["id"])

    def test_s11_the_stop_ids_recorded_are_the_pinned_generation_configuration(self):
        self.assertEqual(self.doc["eos_token_id"], [1, 106, 50])
        self.assertEqual(self.doc["eot_token"], "<turn|>")


@unittest.skipUnless(HAVE, "the pinned tokenizer files are not in models/")
class Library(unittest.TestCase):
    def test_s11_the_committed_renderings_are_what_the_library_renders_now(self):
        from transformers import AutoTokenizer

        fresh = ref.build(AutoTokenizer.from_pretrained(ref.DIR))
        committed = json.loads(ref.OUT.read_text())
        self.assertEqual(fresh["transformers"], committed["transformers"], "regenerate with chat_template_reference.py")
        self.assertEqual(fresh["records"], committed["records"], "the library renders differently: regenerate and look at the diff")


if __name__ == "__main__":
    unittest.main()
