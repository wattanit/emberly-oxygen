"""Task 3.4: a 32-bit weight cache on disk, or dequantise the GGUF again at every step, for the 64-token
continuations (plan 1.0.0-alpha.1, §5). Measured on a tiny model; the real model is the same procedure with
more bytes, so the result is given as per-byte rates and scaled in the plan with the caveats stated there.

A continuation step needs every layer (the next token depends on the last layer's logits), so the 32-bit weights
are needed once per step, 64 times per prompt. Three costs per layer per step are timed, all on the CPU:
  dequantise : GGUF bytes -> 32-bit tensors (numpy, the `gguf` package)
  cache read : a 32-bit safetensors file for the layer, written once beforehand, read back
  compute    : one decoder layer on one new token through the library, with the cache of earlier tokens

Run: uv run python measure_cache.py <tiny model dir with model.gguf and model.safetensors>
"""

import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from gguf import GGMLQuantizationType, GGUFReader
from gguf.quants import dequantize
from safetensors.torch import load_file, save_file

import reference_layers
import tiny_models


def timed(f, repeat=20):
    f()
    t = time.perf_counter()
    for _ in range(repeat):
        f()
    return (time.perf_counter() - t) / repeat


def main(model_dir: Path):
    torch.set_num_threads(6)
    reader = GGUFReader(str(model_dir / "model.gguf"))
    blk0 = [t for t in reader.tensors if t.name.startswith("blk.0.")]
    q_bytes = sum(t.n_bytes for t in blk0)

    def deq():
        for t in blk0:
            d = np.array(t.data)
            d.astype(np.float32) if t.tensor_type.name == "F32" else dequantize(d, t.tensor_type)

    f32_layer = {t.name: torch.from_numpy(
        (np.array(t.data).astype(np.float32) if t.tensor_type.name == "F32" else dequantize(np.array(t.data), t.tensor_type)).copy())
        for t in blk0}
    f32_bytes = sum(v.numel() * 4 for v in f32_layer.values())
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "layer0.safetensors"
        save_file(f32_layer, str(path))
        read = lambda: load_file(str(path))
        t_deq, t_read = timed(deq), timed(read)

    model = tiny_models.build(GGMLQuantizationType.Q6_K)
    ids = [2] + list(range(10, 80))
    hidden = model.model.embed_tokens(torch.tensor([ids]))
    with torch.no_grad():
        t_compute = timed(lambda: reference_layers.layer_forward(model, 0, hidden[:, :1]), 50)
    print(f"layer 0: {q_bytes/1e6:.2f} MB quantised -> {f32_bytes/1e6:.2f} MB in 32 bits ({f32_bytes/q_bytes:.2f}x)")
    print(f"dequantise {t_deq*1e3:.2f} ms  ({q_bytes/t_deq/1e9:.2f} GB/s of quantised bytes)")
    print(f"cache read {t_read*1e3:.2f} ms  ({f32_bytes/t_read/1e9:.2f} GB/s of 32-bit bytes, page cache warm)")
    print(f"compute    {t_compute*1e3:.2f} ms  (one token)")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
