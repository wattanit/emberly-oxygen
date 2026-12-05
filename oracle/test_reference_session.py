"""The session-ready reference runner (plan 1.0.0-alpha.1, task 3.8 code; Spec §11) on the tiny model.

- its layer-major pass over all prompts, with a key/value cache kept on disk for each prompt and layer, equals the
  existing runner (`real_reference.run_pass`, a whole recompute at every step): same continuation, same logits;
- a prompt longer than the sliding window runs in query chunks and gives the same answer;
- the stored position subsets are the ones Spec §11 names (the last positions and every Nth, then the continuation);
- a run stopped in the middle of a stage (between layers, or after some prompts of a layer) and started again gives
  the same files, bit for bit, as an uninterrupted run;
- the stop file and the thermal file stop it, and a forced continuation is followed.

Run: uv run python -m unittest -v test_reference_session
"""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from gguf import GGMLQuantizationType as Q
from safetensors.torch import load_file

import real_reference as rr
import reference_session as rs
import tiny_models

_DIR = tempfile.TemporaryDirectory()
ROOT = Path(_DIR.name)
TINY = ROOT / "q40"
CONT = 6
PROMPTS = [
    {"id": "short", "category": "english", "text": "s", "prompt": [2, 17, 40, 5, 99, 3, 250, 12, 7]},
    {"id": "mid", "category": "code", "text": "m", "prompt": [2, 17, 40, 5, 99, 3, 250, 12, 7, 61, 8, 8, 120, 33, 4, 200, 19, 77, 6, 1, 90, 45, 31, 2]},
    {"id": "long", "category": "long", "text": "l", "prompt": [(7 * i + 3) % 250 + 2 for i in range(41)]},
]
# a one-token step and a whole-sequence pass sum in a different order: 32-bit rounding, about 1e-5 of the logits' size
TOL = 1e-3
SUBSET = dict(subset_over=30, subset_last=8, subset_every=8)  # the "long" prompt only, as the real set's long prompt


def setUpModule():
    tiny_models.make(TINY, Q.Q4_0)


def tmp():
    d = tempfile.TemporaryDirectory()
    return d, Path(d.name)


def session(out, stop=None, fault=None, forced=None, chunk=7, layer_prompts=("short", "mid")):
    cfg = rr.config_from(TINY)
    src = rr.GgufSource(TINY / "model.gguf")
    log = rr.Log(out, None, echo=False)
    return rs.run_session(PROMPTS, cfg, src, out, log, stop=stop or (lambda *a: None), fault=fault, continuation=CONT,
                          chunk=chunk, forced=forced, layer_prompts=set(layer_prompts), **SUBSET)


class StopAt:
    """Stops the n-th time it is asked, as a thermal or stop-file request would."""

    def __init__(self, n):
        self.n, self.calls = n, 0

    def __call__(self, *args):
        self.calls += 1
        if self.calls == self.n:
            raise rr.Stop


def read(out):
    return json.loads((out / "reference.json").read_text()), load_file(str(out / "reference.safetensors"))


class Session(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # the existing runner: a whole recompute at every step, greedy
        cfg = rr.config_from(TINY)
        src = rr.GgufSource(TINY / "model.gguf")
        model, embed = rr.prepare(cfg, src)
        d, p = tmp()
        cls._d = d
        log = rr.Log(p, None, echo=False)
        cls.old = {}
        for k, pr in enumerate(PROMPTS):
            gen, n = [], len(pr["prompt"])
            for step in range(CONT):
                _, outs, logits = rr.run_pass(model, src, cfg, pr["prompt"] + gen, p / f"w{k}_{step}", log, "t", embed, lambda *a: None)
                nxt = int(logits[-1].argmax())
                if step == CONT - 1:
                    cls.old[pr["id"]] = (gen + [nxt], logits, outs)
                    break
                gen.append(nxt)
        cls.base_dir, cls.base = tmp()
        session(cls.base)
        cls.meta, cls.tensors = read(cls.base)

    @classmethod
    def tearDownClass(cls):
        cls._d.cleanup()
        cls.base_dir.cleanup()

    def entry(self, pid):
        return next((k, e) for k, e in enumerate(self.meta["prompts"]) if e["id"] == pid)

    def test_equals_the_existing_runner(self):
        for pid, (cont, logits, outs) in self.old.items():
            k, e = self.entry(pid)
            self.assertEqual(e["continuation"], cont, pid)
            self.assertEqual(len(e["continuation"]), CONT)
            rows = self.tensors[f"p{k}.seq_logits"]
            positions = e.get("logit_positions", list(range(logits.shape[0])))
            self.assertEqual(rows.shape[0], len(positions))
            self.assertLess(float((rows - logits[positions]).abs().max()), TOL, pid)

    def test_layer_outputs_of_the_named_prompts_equal_the_existing_runner(self):
        for pid in ("short", "mid"):
            k, e = self.entry(pid)
            n = len(e["prompt"])
            _, _, outs = self.old[pid]
            for i, h in enumerate(outs):
                self.assertLess(float((self.tensors[f"p{k}.layer{i}"] - h[:n]).abs().max()), TOL, (pid, i))
            self.assertEqual(self.tensors[f"p{k}.embed"].shape[0], n)
        k, _ = self.entry("long")
        self.assertNotIn(f"p{k}.layer0", self.tensors)

    def test_the_long_prompt_stores_the_last_positions_and_every_nth_then_the_continuation(self):
        k, e = self.entry("long")
        n = len(e["prompt"])
        want = sorted({p for p in range(n) if p >= n - 8 or p % 8 == 0}) + list(range(n, n + CONT - 1))
        self.assertEqual(e["logit_positions"], want)
        self.assertEqual(self.tensors[f"p{k}.seq_logits"].shape[0], len(want))
        for pid in ("short", "mid"):
            self.assertNotIn("logit_positions", self.entry(pid)[1])  # full logits for the short ones

    def test_a_chunk_larger_than_the_prompt_gives_the_same_answer(self):
        d, out = tmp()
        self.addCleanup(d.cleanup)
        session(out, chunk=1000)
        meta, tensors = read(out)
        self.assertEqual(meta["prompts"], self.meta["prompts"])
        for name, t in tensors.items():
            self.assertLess(float((t - self.tensors[name]).abs().max()), TOL, name)

    def test_resume_after_a_stop_in_the_middle_of_a_stage_equals_an_uninterrupted_run(self):
        # stops: inside the prefill (before layer 3 of step 0), inside a decode step, and again right after a resume
        for n in (4, 6 + 2 * 6 + 3, 6 + 4 * 6 + 1):
            d, out = tmp()
            self.addCleanup(d.cleanup)
            with self.assertRaises(rr.Stop):
                session(out, stop=StopAt(n))
            self.assertFalse((out / "reference.safetensors").exists())
            with self.assertRaises(rr.Stop):
                session(out, stop=StopAt(2))  # a resumed run is stopped again
            session(out)
            self.same_as_base(out)

    def test_resume_after_a_failure_in_the_middle_of_a_layer_equals_an_uninterrupted_run(self):
        for step, layer, prompt in ((0, 2, 1), (3, 4, 2), (CONT - 1, 0, 0)):
            d, out = tmp()
            self.addCleanup(d.cleanup)

            def fault(s, l, p):
                if (s, l, p) == (step, layer, prompt):
                    raise RuntimeError("killed")

            with self.assertRaises(RuntimeError):
                session(out, fault=fault)
            session(out)
            self.same_as_base(out)

    def test_finished_session_is_not_run_again(self):
        d, out = tmp()
        self.addCleanup(d.cleanup)
        session(out)
        calls = []
        session(out, stop=lambda *a: calls.append(a))
        self.assertEqual(calls, [])
        self.same_as_base(out)

    def test_a_forced_continuation_is_followed_and_its_logits_stored(self):
        forced = {p["id"]: [(3 * i + 5) % 250 + 2 for i in range(CONT)] for p in PROMPTS}
        d, out = tmp()
        self.addCleanup(d.cleanup)
        session(out, forced=forced)
        meta, tensors = read(out)
        self.assertTrue(meta["continuation_forced"])
        for k, e in enumerate(meta["prompts"]):
            self.assertEqual(e["continuation"], forced[e["id"]])
            seq = e["prompt"] + e["continuation"][:-1]
            cfg = rr.config_from(TINY)
            src = rr.GgufSource(TINY / "model.gguf")
            model, embed = rr.prepare(cfg, src)
            _, _, logits = rr.run_pass(model, src, cfg, seq, out / f"whole{k}", rr.Log(out, None, echo=False), "t", embed, lambda *a: None)
            positions = e.get("logit_positions", list(range(len(seq))))
            self.assertLess(float((tensors[f"p{k}.seq_logits"] - logits[positions]).abs().max()), TOL, e["id"])

    def test_the_stop_file_and_the_thermal_file_stop_between_layers(self):
        d, p = tmp()
        self.addCleanup(d.cleanup)
        log = rr.Log(p, p / "thermal", echo=False)
        stop = rs.make_stop(log, p / "stop")
        stop("prefill", 0, 0)  # nothing asked
        (p / "stop").write_text("")
        with self.assertRaises(rr.Stop):
            stop("prefill", 0, 1)
        (p / "stop").unlink()
        (p / "thermal").write_text("1 1")
        stop("prefill", 0, 2)
        (p / "thermal").write_text("2 2")
        with self.assertRaises(rr.Stop):
            stop("prefill", 0, 3)

    def same_as_base(self, out):
        meta, tensors = read(out)
        self.assertEqual(meta, self.meta)
        self.assertEqual(set(tensors), set(self.tensors))
        for name, t in tensors.items():
            self.assertTrue(torch.equal(t, self.tensors[name]), name)


if __name__ == "__main__":
    unittest.main()
