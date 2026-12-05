"""The real-model reference runner (plan tasks 3.5, 3.6) on the tiny model: its layer-by-layer pass over each weight
source (the GGUF and the safetensors) equals the library's whole-model forward, a pass resumes from the layers it
stored, a stop request stops it cleanly between layers, and the files it writes are the ones the Rust harness reads.

Run: uv run python -m unittest -v test_real_reference
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from gguf import GGMLQuantizationType as Q
from safetensors.torch import load_file

import real_reference as rr
import tiny_models

_DIR = tempfile.TemporaryDirectory()
ROOT = Path(_DIR.name)
TINY = ROOT / "q40"
IDS = [2, 17, 40, 5, 99, 3, 250, 12, 7, 61, 8, 8, 120, 33, 4, 200, 19, 77, 6, 1, 90, 45, 31, 2]


def setUpModule():
    tiny_models.make(TINY, Q.Q4_0)
    names = list(load_file(str(TINY / "model.safetensors")))
    (TINY / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {n: "model.safetensors" for n in names}}))


def source(kind):
    return rr.GgufSource(TINY / "model.gguf") if kind == "gguf" else rr.HfSource(TINY)


def run(src, work, stop=lambda tag, i: None):
    cfg = rr.config_from(TINY)
    model, embed = rr.prepare(cfg, src)
    log = rr.Log(work.parent, None, echo=False)
    return rr.run_pass(model, src, cfg, IDS, work, log, "t", embed, stop)


class RealReference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        model = tiny_models.build(Q.Q4_0)  # the weights the stored tiny GGUF holds (same seed, on the grid)
        with torch.no_grad():
            cls.whole = model(torch.tensor([IDS]), use_cache=False).logits[0]

    def work(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        return Path(d.name) / "work"

    def test_layer_by_layer_equals_the_whole_model_on_each_weight_source(self):
        for kind in ("gguf", "hf"):
            _, outputs, logits = run(source(kind), self.work())
            self.assertEqual(len(outputs), 6)
            err = float((logits - self.whole).abs().max())
            self.assertLess(err, 1e-4, f"{kind}: largest logit difference {err}")
            self.assertTrue((logits.argmax(-1) == self.whole.argmax(-1)).all())

    def test_a_finished_layer_is_not_computed_again_and_the_result_is_the_same(self):
        work = self.work()
        src = source("gguf")
        _, first, logits = run(src, work)
        events = (work.parent / "timing.jsonl").read_text().count('"stage": "layer"')
        _, again, logits2 = run(src, work)
        self.assertEqual((work.parent / "timing.jsonl").read_text().count('"stage": "layer"'), events, "no layer ran twice")
        self.assertTrue(torch.equal(logits, logits2) and all(torch.equal(a, b) for a, b in zip(first, again)))

    def test_a_stop_request_stops_between_layers_and_the_next_run_finishes_it(self):
        work = self.work()
        src = source("gguf")

        def stop(tag, i):
            if i == 3:
                raise rr.Stop

        with self.assertRaises(rr.Stop):
            run(src, work, stop)
        self.assertEqual(sorted(p.name for p in work.glob("layer*.safetensors")), ["layer000.safetensors", "layer001.safetensors", "layer002.safetensors"])
        _, _, logits = run(src, work)
        self.assertLess(float((logits - self.whole).abs().max()), 1e-4)

    def test_the_stored_reference_has_the_files_and_names_the_harness_reads(self):
        embedded, outputs, logits = run(source("gguf"), self.work())
        n = 20
        out = self.work().parent / "ref"
        out.mkdir()
        prompt = {"id": "p", "category": "english", "text": "t", "prompt": IDS[:n]}
        rr.save_final(out, prompt, IDS[:n], IDS[n : n + 3], 9, embedded, outputs, logits)
        t = load_file(str(out / "reference.safetensors"))
        self.assertEqual(tuple(t["p0.seq_logits"].shape), tuple(logits.shape))
        self.assertEqual(tuple(t["p0.embed"].shape), (n, 256))
        self.assertTrue(all(tuple(t[f"p0.layer{i}"].shape) == (n, 256) for i in range(6)))
        meta = json.loads((out / "reference.json").read_text())["prompts"][0]
        self.assertEqual((meta["continuation"], meta["prompt"], meta["category"]), (IDS[n : n + 3] + [9], IDS[:n], "english"))

    def test_a_forced_continuation_runs_one_pass_over_the_other_models_text_and_says_so(self):
        out = self.work().parent / "forced"
        out.mkdir()
        n = 20
        same = out.parent / "same"
        same.mkdir()
        (same / "reference.json").write_text(json.dumps({"prompts": [{"continuation": IDS[n : n + 4]}]}))
        prompt = out.parent / "prompt.json"
        prompt.write_text(json.dumps({"id": "p", "category": "english", "text": "t", "prompt": IDS[:n]}))
        argv = ["x", "--source", "gguf", "--gguf", str(TINY / "model.gguf"), "--config-dir", str(TINY), "--prompt", str(prompt), "--out", str(out), "--force-continuation", str(same / "reference.json")]
        with mock.patch.object(sys, "argv", argv):
            rr.main()
        meta = json.loads((out / "reference.json").read_text())
        self.assertEqual(meta["prompts"][0]["continuation"], IDS[n : n + 4])
        self.assertTrue(meta["continuation_forced"])
        self.assertEqual(len(list((out / "work").iterdir())), 1, "one pass only")
        t = load_file(str(out / "reference.safetensors"))
        self.assertEqual(t["p0.seq_logits"].shape[0], n + 3, "the prompt and all but the last token of the continuation")

    def test_more_than_six_threads_is_refused(self):
        with mock.patch.object(sys, "argv", ["x", "--source", "gguf", "--out", str(ROOT), "--threads", "7"]):
            with self.assertRaises(SystemExit) as e:
                rr.main()
        self.assertIn("at most 6", str(e.exception))


if __name__ == "__main__":
    unittest.main()
