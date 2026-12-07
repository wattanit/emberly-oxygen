"""The tiny models' tokenizer files are what tiny_tokenizer.py makes now (Phase 9). Run: uv run python -m unittest -v test_tiny_tokenizer"""

import json
import tempfile
import unittest
from pathlib import Path

from tokenizers import Tokenizer

import tiny_tokenizer as tt


class TinyTokenizer(unittest.TestCase):
    def test_fr13_the_committed_files_are_what_the_script_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tt.write(Path(tmp))
            for name in ("tokenizer.json", "tokenizer_config.json", "generation_config.json", "tokenizer-cases.json"):
                for model in ("tiny-q40", "tiny-q6k"):
                    self.assertEqual((Path(tmp) / name).read_text(), (tt.TINY / model / name).read_text(), f"{model}/{name}")

    def test_fr13_the_special_ids_are_the_real_models_and_the_vocabulary_is_512(self):
        tok = Tokenizer.from_file(str(tt.TINY / "tiny-q40" / "tokenizer.json"))
        self.assertEqual(tok.get_vocab_size(), 512)
        for text, i in [("<bos>", 2), ("<eos>", 1), ("<|turn>", 105), ("<turn|>", 106), ("<|channel>", 100), ("<channel|>", 101), ("<|think|>", 98)]:
            self.assertEqual(tok.token_to_id(text), i)
        self.assertEqual(json.loads((tt.TINY / "tiny-q40" / "generation_config.json").read_text())["eos_token_id"], [1, 106, 50])


if __name__ == "__main__":
    unittest.main()
