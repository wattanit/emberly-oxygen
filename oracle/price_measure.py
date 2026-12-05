"""Measurements behind the price of the full references (plan task 3.8): the prompt set's token counts, and the
compute time of one real layer (sliding and global) at several sequence lengths, on the same weights, at the 6-thread
cap. Prints JSON. Run under `nice`, with nothing else heavy running.

    uv run python price_measure.py > price.json
"""

import json
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

import real_reference as rr
from prompt_set import prompts_for
from reference_layers import layer_forward

torch.set_num_threads(6)
cfg = rr.config_from(rr.ROOT / "models/gemma-4-26b-a4b-it")
src = rr.GgufSource(rr.ROOT / "models/gemma-4-26b-a4b-it/gemma-4-26B_q4_0-it.gguf")
tok = AutoTokenizer.from_pretrained(rr.ROOT / "models/gemma-4-26b-a4b-it")
out = {"prompts": [], "layers": []}
for p in prompts_for("gemma-4-26b-a4b-it"):
    n = len(tok(p["text"], add_special_tokens=False)["input_ids"]) + 1  # <bos>
    out["prompts"].append({"id": p["id"], "category": p["category"], "tokens": n})
out["total_prompt_tokens"] = sum(p["tokens"] for p in out["prompts"])

model = rr.build_skeleton(cfg)
embed = src.get("model.embed_tokens.weight")
long_text = next(p["text"] for p in prompts_for("gemma-4-26b-a4b-it") if p["id"] == "long-32k-gemma")
ids_all = [2] + tok(long_text, add_special_tokens=False)["input_ids"]
scale = float(cfg.hidden_size) ** 0.5
for index in (0, 5):
    layer = model.model.layers[index]
    t0 = time.perf_counter()
    layer.to_empty(device="cpu")
    layer.load_state_dict({n: src.get(f"model.layers.{index}.{n}") for n, _ in list(layer.named_parameters()) + list(layer.named_buffers())})
    dequant = time.perf_counter() - t0
    for t in (1, 40, 512, 2048, 4096, 8192):
        hidden = (embed[torch.tensor(ids_all[:t])] * scale).unsqueeze(0)
        chunk = None if t <= 512 else 512
        a = time.perf_counter()
        with torch.no_grad():
            y = layer_forward(model, index, hidden, chunk)
        out["layers"].append({"layer": index, "kind": cfg.layer_types[index], "tokens": t, "chunk": chunk, "compute_s": round(time.perf_counter() - a, 2),
                              "dequantize_s": round(dequant, 2), "finite": bool(torch.isfinite(y).all())})
        print(json.dumps(out["layers"][-1]), flush=True)
    layer.to("meta")
out["peak_gib"] = rr.peak_gib()
print(json.dumps(out))
