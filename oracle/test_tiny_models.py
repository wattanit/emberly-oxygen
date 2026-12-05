"""Tests of the tiny models and the layer-by-layer runner (Phase 3). Run: uv run python -m unittest -v test_tiny_models"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from gguf import GGMLQuantizationType as Q
from gguf import GGUFReader
from gguf.quants import dequantize
from safetensors.torch import load_file

import reference_layers
import tiny_models

_DIR = tempfile.TemporaryDirectory()
ROOT = Path(_DIR.name)


def setUpModule():
    tiny_models.make(ROOT / "q6k", Q.Q6_K)
    tiny_models.make(ROOT / "q40", Q.Q4_0)


class TinyModels(unittest.TestCase):
    def test_spec6_the_gguf_dequantises_to_exactly_the_safetensors_weights(self):
        for name in ("q6k", "q40"):
            src = load_file(str(ROOT / name / "model.safetensors"))
            by_gguf = {tiny_models.gguf_name(k): v for k, v in src.items()}
            by_gguf.pop("lm_head.weight", None)
            r = GGUFReader(str(ROOT / name / "model.gguf"))
            seen = set()
            for t in r.tensors:
                seen.add(t.name)
                if t.name == "rope_freqs.weight":
                    np.testing.assert_array_equal(np.array(t.data), tiny_models.rope_freqs())
                    continue
                kind = t.tensor_type
                data = np.array(t.data)
                got = data.astype(np.float32) if kind == Q.F32 else dequantize(data, kind)
                want = by_gguf[t.name].numpy()
                self.assertEqual(got.reshape(want.shape).tolist(), want.tolist(), f"{name}: {t.name}")
            self.assertEqual(seen - {"rope_freqs.weight"}, set(by_gguf), name)

    def test_spec6_the_two_models_differ_only_in_the_embedding_type(self):
        types = {}
        for name in ("q6k", "q40"):
            r = GGUFReader(str(ROOT / name / "model.gguf"))
            types[name] = {t.name: t.tensor_type for t in r.tensors}
        self.assertEqual(types["q6k"].pop("token_embd.weight"), Q.Q6_K)
        self.assertEqual(types["q40"].pop("token_embd.weight"), Q.Q4_0)
        self.assertEqual(types["q6k"], types["q40"])
        self.assertTrue(any(v == Q.Q4_0 for v in types["q6k"].values()) and any(v == Q.F32 for v in types["q6k"].values()))

    def test_spec6_global_layers_have_no_value_projection_and_the_names_follow_the_pinned_layout(self):
        r = GGUFReader(str(ROOT / "q6k" / "model.gguf"))
        names = {t.name for t in r.tensors}
        self.assertIn("blk.4.attn_v.weight", names)
        self.assertNotIn("blk.5.attn_v.weight", names)
        for n in ("blk.0.ffn_gate_up_exps.weight", "blk.0.ffn_down_exps.scale", "blk.0.ffn_gate_inp.scale", "blk.5.layer_output_scale.weight"):
            self.assertIn(n, names)
        shapes = {t.name: list(t.shape) for t in r.tensors}  # GGUF order: row length first
        self.assertEqual(shapes["blk.0.ffn_gate_up_exps.weight"], [256, 128, 4])
        self.assertEqual(shapes["blk.0.ffn_down_exps.weight"], [64, 256, 4])

    def test_spec10_the_model_is_deterministic(self):
        again = tempfile.TemporaryDirectory()
        tiny_models.make(Path(again.name) / "q6k", Q.Q6_K)
        for f in ("model.gguf", "reference.safetensors", "reference.json"):
            self.assertEqual((ROOT / "q6k" / f).read_bytes(), (Path(again.name) / "q6k" / f).read_bytes(), f)

    def test_fr3_the_rope_freqs_tensor_matches_the_librarys_global_frequencies(self):
        model = tiny_models.build(Q.Q4_0)
        inv = model.model.rotary_emb.full_attention_inv_freq
        f = torch.from_numpy(tiny_models.rope_freqs())
        base = 1e6 ** (-(torch.arange(0, inv.numel() * 2, 2).float() / (inv.numel() * 2)))
        self.assertTrue(torch.allclose(base / f, inv, atol=1e-30))

    def test_fr3_the_references_have_every_layer_and_a_64_token_continuation(self):
        meta = json.loads((ROOT / "q6k" / "reference.json").read_text())
        ref = load_file(str(ROOT / "q6k" / "reference.safetensors"))
        for k, p in enumerate(meta["prompts"]):
            self.assertEqual(len(p["continuation"]), 64)
            self.assertEqual(ref[f"p{k}.logits"].shape, (len(p["prompt"]), tiny_models.VOCAB))
            self.assertEqual([ref[f"p{k}.layer{i}"].shape for i in range(6)], [(len(p["prompt"]), 256)] * 6)
        self.assertTrue(any(len(p["prompt"]) > tiny_models.TINY["sliding_window"] for p in meta["prompts"]))


class LayerByLayer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = tiny_models.build(Q.Q6_K)
        cls.meta = json.loads((ROOT / "q6k" / "reference.json").read_text())
        cls.ref = load_file(str(ROOT / "q6k" / "reference.safetensors"))

    def check(self, chunk, save_dir=None):
        """Worst error relative to the largest value of the tensor it is measured on."""
        worst = 0.0
        for k, p in enumerate(self.meta["prompts"]):
            outs, logits = reference_layers.run(self.model, p["prompt"], chunk=chunk, save_dir=save_dir and Path(save_dir) / f"p{k}")
            for i, o in enumerate(outs):
                r = self.ref[f"p{k}.layer{i}"]
                worst = max(worst, float((o - r).abs().max() / r.abs().max()))
            r = self.ref[f"p{k}.logits"]
            worst = max(worst, float((logits - r).abs().max() / r.abs().max()))
        return worst

    def test_fr3_layer_by_layer_equals_the_whole_model_forward(self):
        self.assertLess(self.check(None), 1e-6)

    def test_fr3_chunking_changes_nothing_but_32_bit_rounding(self):
        # In 64 bits matrix rounding is gone (the library still computes norms and softmax in 32 bits, which
        # leaves about 1e-8): chunked and unchunked agree to 1e-5, and the next test shows that a window
        # off by one moves the result by far more than that.
        m = tiny_models.build(Q.Q6_K).double()
        for k in (3, 4):
            p = self.meta["prompts"][k]["prompt"]
            whole, lw = reference_layers.run(m, p)
            for chunk in (1, 7, 16):
                outs, lc = reference_layers.run(m, p, chunk=chunk)
                for a, b in zip(whole + [lw], outs + [lc]):
                    self.assertLess(float((a - b).abs().max() / a.abs().max()), 1e-5, f"prompt {k} chunk {chunk}")

    def test_fr3_query_chunked_attention_equals_the_whole_forward_including_across_the_sliding_window(self):
        for chunk in (1, 7, 16, 33):
            self.assertLess(self.check(chunk), 1e-4, f"chunk {chunk}")

    def test_fr3_a_window_off_by_one_is_far_larger_than_the_tolerance(self):
        m = tiny_models.build(Q.Q6_K).double()
        p = self.meta["prompts"][4]["prompt"]
        a, _ = reference_layers.run(m, p, chunk=7)
        m.config.sliding_window -= 1
        try:
            b, _ = reference_layers.run(m, p, chunk=7)
        finally:
            m.config.sliding_window += 1
        self.assertGreater(float((a[0] - b[0]).abs().max() / a[0].abs().max()), 1e-3)

    def test_fr3_a_wrong_layer_is_detected(self):
        # negative control: a model with one changed weight must not match the stored reference
        other = tiny_models.build(Q.Q6_K)
        with torch.no_grad():
            other.model.layers[3].mlp.down_proj.weight[0, 0] += 0.5
        p = self.meta["prompts"][2]["prompt"]
        outs, _ = reference_layers.run(other, p)
        self.assertGreater(float((outs[3] - self.ref["p2.layer3"]).abs().max()), 1e-3)
        self.assertLess(float((outs[2] - self.ref["p2.layer2"]).abs().max()), 1e-5)

    def test_fr3_a_resumed_run_reads_finished_layers_and_gives_the_same_answer(self):
        with tempfile.TemporaryDirectory() as d:
            first = self.check(8, d)
            (Path(d) / "p2" / "layer004.safetensors").unlink()
            (Path(d) / "p2" / "layer005.safetensors").unlink()
            second = self.check(8, d)
            self.assertLess(max(first, second), 1e-4)
            self.assertEqual(len(list((Path(d) / "p2").glob("layer*.safetensors"))), 6)


if __name__ == "__main__":
    unittest.main()
