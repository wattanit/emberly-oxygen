"""The real model's reference, one decoder layer at a time (plan 1.0.0-alpha.1, tasks 3.5, 3.6, 3.8; FR-101, FR-6).

The 32-bit weights of the 26B model would take about 100 GB, so each pass over the model holds one layer's weights
at a time: read, dequantize (GGUF) or widen (bfloat16), load into the reference library's own Gemma 4 decoder layer
through `reference_layers.layer_forward`, run, and drop. The continuation is greedy and recomputed from the whole
sequence at every step (no cache), so a step is one pass over the layers; the last pass covers the prompt and all but
the last continuation token, which is what the stored logits are (as for the tiny models).

CPU only, at most 6 threads, meant to run under `nice`. Resumable: a layer whose output of this pass is on disk is not
computed again, and a finished pass is in `state.json`. It stops cleanly, between layers, when the file named by
`--stop-file` exists or the thermal file (written by `thermal_watch.sh`) says serious or worse.

    uv run python real_reference.py --source gguf --out DIR --prompt prompt_a.json [--continuation 8]
    uv run python real_reference.py --source hf --hf-dir models/DIR --out DIR --prompt prompt_a.json

Every event (stage, seconds, peak memory, thermal state, hidden-state norms) is appended to `timing.jsonl` in DIR.
"""

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import Gemma4ForCausalLM, Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding

from reference_layers import layer_forward
from tiny_models import gguf_name

ROOT = Path(__file__).resolve().parent.parent
THERMAL = ["nominal", "fair", "serious", "critical"]


def now() -> float:
    return time.perf_counter()


def peak_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30  # bytes on macOS


class Log:
    def __init__(self, out: Path, thermal_file: Path | None, echo: bool = True):
        self.echo = echo
        self.path = out / "timing.jsonl"
        self.thermal_file = thermal_file
        self.max_thermal = 0

    def thermal(self) -> str:
        try:
            level = int(self.thermal_file.read_text().split()[0]) if self.thermal_file else 0
        except (OSError, ValueError, IndexError):
            level = 0
        self.max_thermal = max(self.max_thermal, level)
        return THERMAL[min(level, 3)]

    def event(self, **fields):
        fields.update(t=time.strftime("%Y-%m-%dT%H:%M:%S"), peak_gib=round(peak_gib(), 2), thermal=self.thermal())
        with self.path.open("a") as f:
            f.write(json.dumps(fields) + "\n")
        if self.echo:
            print(json.dumps(fields), flush=True)


class Stop(Exception):
    pass


def config_from(model_dir: Path) -> Gemma4TextConfig:
    c = Gemma4TextConfig(**json.loads((model_dir / "config.json").read_text())["text_config"])
    c._attn_implementation = "eager"
    c._experts_implementation = "eager"
    return c


class GgufSource:
    """The pinned GGUF: Q4_0 and Q6_K tensors dequantized exactly to 32 bits (each weight is (q - 8) x scale)."""

    def __init__(self, path: Path):
        from gguf import GGUFReader

        self.tensors = {t.name: t for t in GGUFReader(str(path)).tensors}
        self.path = path

    def get(self, hf_name: str) -> torch.Tensor:
        from gguf.quants import dequantize

        t = self.tensors[gguf_name(hf_name)]
        shape = tuple(int(x) for x in reversed(t.shape))
        if t.tensor_type.name in ("F32", "F16"):
            a = np.asarray(t.data, dtype=np.float32)
        else:
            a = dequantize(t.data, t.tensor_type)
        return torch.from_numpy(np.ascontiguousarray(a.reshape(shape), dtype=np.float32))

    def has(self, hf_name: str) -> bool:
        return gguf_name(hf_name) in self.tensors


class HfSource:
    """The original bfloat16 weights, widened to 32 bits (exact)."""

    def __init__(self, directory: Path):
        index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
        self.dir, self.index = directory, index
        names = list(index)
        self.prefix = "model.language_model." if any(n.startswith("model.language_model.") for n in names) else "model."

    def get(self, hf_name: str) -> torch.Tensor:
        name = self.prefix + hf_name[len("model."):]
        with safe_open(str(self.dir / self.index[name]), framework="pt") as f:
            return f.get_tensor(name).to(torch.float32)

    def has(self, hf_name: str) -> bool:
        return (self.prefix + hf_name[len("model."):]) in self.index


def build_skeleton(cfg: Gemma4TextConfig) -> Gemma4ForCausalLM:
    with torch.device("meta"):
        model = Gemma4ForCausalLM(cfg)
    model.model.rotary_emb = Gemma4TextRotaryEmbedding(cfg)  # buffers computed on the CPU
    return model


def prepare(cfg: Gemma4TextConfig, source):
    """The skeleton and the embedding table (32-bit), which every pass needs."""
    model = build_skeleton(cfg)
    embed_w = source.get("model.embed_tokens.weight")
    model.model.embed_tokens.embed_scale = torch.tensor(float(cfg.hidden_size) ** 0.5)
    return model, embed_w


def drop_layer(model, i: int):
    model.model.layers[i].to("meta")


def run_pass(model, source, cfg, ids: list[int], work: Path, log: Log, tag: str, embed_w: torch.Tensor, stop):
    """All layers over the sequence `ids`; returns (per-layer outputs [T, H], logits [T, V]) in 32 bits."""
    t0 = now()
    scale = model.model.embed_tokens.embed_scale
    hidden = (embed_w[torch.tensor(ids)] * scale.to(torch.float32)).unsqueeze(0)
    embedded = hidden[0].clone()
    outputs = []
    work.mkdir(parents=True, exist_ok=True)
    for i in range(cfg.num_hidden_layers):
        f = work / f"layer{i:03}.safetensors"
        if f.exists():
            hidden = load_file(str(f))["h"].unsqueeze(0)
            outputs.append(hidden[0])
            continue
        stop(tag, i)
        a = now()
        # reading and dequantizing, and loading into the layer, are timed apart
        layer_state_t0 = now()
        materialize_t = {}
        layer = model.model.layers[i]
        layer.to_empty(device="cpu")
        prefix = f"model.layers.{i}"
        state = {}
        for name, _ in list(layer.named_parameters()) + list(layer.named_buffers()):
            state[name] = source.get(f"{prefix}.{name}")
        dequant = now() - layer_state_t0
        b = now()
        layer.load_state_dict(state, strict=True)
        del state
        load = now() - b
        c = now()
        with torch.no_grad():
            hidden = layer_forward(model, i, hidden, None)
        compute = now() - c
        drop_layer(model, i)
        save_file({"h": hidden[0].contiguous()}, str(f))
        outputs.append(hidden[0])
        h = hidden[0]
        log.event(stage="layer", tag=tag, layer=i, kind=cfg.layer_types[i], tokens=len(ids), dequantize_s=round(dequant, 2),
                  load_s=round(load, 2), compute_s=round(compute, 2), total_s=round(now() - a, 2),
                  abs_max=float(h.abs().max()), rms=float(h.pow(2).mean().sqrt()), finite=bool(torch.isfinite(h).all()))
    norm = model.model.norm
    norm.to_empty(device="cpu")
    norm.load_state_dict({"weight": source.get("model.norm.weight")})
    c = now()
    with torch.no_grad():
        normed = norm(hidden)[0]
        logits = normed @ embed_w.T
        cap = cfg.final_logit_softcapping
        if cap is not None:
            logits = torch.tanh(logits / cap) * cap
    log.event(stage="head", tag=tag, compute_s=round(now() - c, 2), pass_s=round(now() - t0, 2), finite=bool(torch.isfinite(logits).all()))
    return embedded, outputs, logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["gguf", "hf"], required=True)
    ap.add_argument("--gguf", default=str(ROOT / "models/gemma-4-26b-a4b-it/gemma-4-26B_q4_0-it.gguf"))
    ap.add_argument("--hf-dir")
    ap.add_argument("--config-dir", default=str(ROOT / "models/gemma-4-26b-a4b-it"))
    ap.add_argument("--prompt", default=str(Path(__file__).parent / "prompt_a.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--continuation", type=int, default=8)
    ap.add_argument("--force-continuation", help="a reference.json whose continuation is used instead of the greedy one (one pass, teacher-forced)")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--stop-file")
    ap.add_argument("--thermal-file")
    args = ap.parse_args()
    if args.threads > 6:
        sys.exit("error: at most 6 threads (owner's cap)")
    torch.set_num_threads(args.threads)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out, Path(args.thermal_file) if args.thermal_file else None)
    stop_file = Path(args.stop_file) if args.stop_file else None

    def stop(tag, layer):
        if (stop_file and stop_file.exists()) or log.thermal() in ("serious", "critical"):
            log.event(stage="stopped", tag=tag, before_layer=layer, reason="stop file" if stop_file and stop_file.exists() else "thermal")
            raise Stop

    prompt = json.loads(Path(args.prompt).read_text())
    ids = prompt["prompt"]
    cfg = config_from(Path(args.config_dir))
    source = GgufSource(Path(args.gguf)) if args.source == "gguf" else HfSource(Path(args.hf_dir))
    log.event(stage="start", source=args.source, threads=args.threads, prompt_tokens=len(ids), continuation=args.continuation,
              torch=torch.__version__, torch_threads=torch.get_num_threads())
    a = now()
    model, embed_w = prepare(cfg, source)
    log.event(stage="embedding", seconds=round(now() - a, 2), shape=list(embed_w.shape))

    state_file = out / "state.json"
    state = json.loads(state_file.read_text()) if state_file.exists() else {"generated": []}
    generated = state["generated"]
    forced = None
    if args.force_continuation:
        # S-19 compares the two references on the same text, so the unquantized model is run on the continuation the
        # same-weights model chose: one pass over the prompt and all but its last token (what its logits are for)
        forced = json.loads(Path(args.force_continuation).read_text())["prompts"][0]["continuation"]
        generated = forced[:-1]
        args.continuation = len(forced)
    try:
        while True:
            step = len(generated)
            seq = ids + generated
            last = step == args.continuation - 1
            embedded, outputs, logits = run_pass(model, source, cfg, seq, out / "work" / f"pass{step}", log, f"pass{step}", embed_w, stop)
            nxt = int(logits[-1].argmax())
            top2 = torch.topk(logits[-1], 2).values
            log.event(stage="token", step=step, token=nxt, margin=float(top2[0] - top2[1]))
            if forced is not None:
                own = [int(t) for t in logits[len(ids) - 1 :].argmax(-1)]
                log.event(stage="forced", forced=forced, own_top_token_at_each_step=own, agree=sum(a == b for a, b in zip(own, forced)))
                save_final(out, prompt, ids, generated, forced[-1], embedded, outputs, logits, forced=True)
                break
            if last:
                save_final(out, prompt, ids, generated, nxt, embedded, outputs, logits)
                break
            generated.append(nxt)
            state_file.write_text(json.dumps({"generated": generated}))
    except Stop:
        log.event(stage="paused", max_thermal=THERMAL[log.max_thermal])
        sys.exit(3)
    log.event(stage="done", max_thermal=THERMAL[log.max_thermal])


def save_final(out: Path, prompt: dict, ids, generated, last_token, embedded, outputs, logits, forced=False):
    """The stored reference in the format the Rust harness reads (`quality/reference.rs`): reference.json and
    reference.safetensors with p0.seq_logits (prompt + continuation minus its last token), p0.embed, p0.layer{i}
    (the prompt's positions)."""
    n = len(ids)
    tensors = {"p0.seq_logits": logits.contiguous(), "p0.embed": embedded[:n].contiguous()}
    for i, h in enumerate(outputs):
        tensors[f"p0.layer{i}"] = h[:n].contiguous()
    save_file(tensors, str(out / "reference.safetensors"))
    entry = {"id": prompt["id"], "category": prompt["category"], "text": prompt["text"], "prompt": ids, "continuation": generated + [last_token]}
    meta = {"continuation_tokens": len(generated) + 1, "prompts": [entry]}
    if forced:
        meta["continuation_forced"] = True  # the continuation is another model's, not this model's own greedy one
    (out / "reference.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
