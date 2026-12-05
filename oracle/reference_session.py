"""The session-ready real-model reference (plan 1.0.0-alpha.1, task 3.8; Spec §11; FR-101, FR-6).

One run covers every prompt of the set. The model is read one decoder layer at a time, so a *stage* is a pass over
the layers in which each layer is read once and run for all prompts (layer-major):

- stage 0, the prefill: every prompt's whole text, a long one in query chunks, with a key/value cache per prompt and
  layer that is written to disk;
- stages 1..N-1, the continuation: one token per prompt, run against those caches (greedy, or the tokens of a
  reference given with `--force-continuation`, for the unquantized model on the same text).

The stored logits follow Spec §11: all positions of a short prompt; for a long one the last positions and every Nth
of the prompt, then every continuation position. The per-layer outputs are kept only for the prompts named in
`--layer-prompts`. The files are the ones the Rust harness reads (`quality/reference.rs`).

Resumable at the layer: a layer finished in a stage has a marker; its outputs (the hidden states and the new
key/value entries) are on disk, written so that running it again gives the same files. A stage finished is in
`state.json`. It stops between layers when the stop file exists or the thermal file says serious or worse, and
exits with status 3; started again, it goes on where it was.

    uv run python reference_session.py --source gguf --prompts prompts.json --out DIR --layer-prompts id1,id2
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import DynamicCache

import real_reference as rr
from reference_layers import _masks

ROOT = rr.ROOT


def write_atomic(path: Path, text: str):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def save_atomic(tensors: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    save_file(tensors, str(tmp))
    os.replace(tmp, path)


def make_stop(log: rr.Log, stop_file: Path | None):
    def stop(stage, step, layer):
        asked = stop_file is not None and stop_file.exists()
        if asked or log.thermal() in ("serious", "critical"):
            log.event(stage="stopped", tag=f"{stage}{step}", before_layer=layer, reason="stop file" if asked else "thermal")
            raise rr.Stop

    return stop


def stored_positions(n: int, over: int, last: int, every: int) -> list[int]:
    """Prompt positions whose logits are stored: all of them, or for a prompt longer than `over` the last `last`
    and every `every`-th."""
    if n <= over:
        return list(range(n))
    return sorted({p for p in range(n) if p >= n - last or p % every == 0})


def cache_for(cfg, index: int, files: list[Path]):
    """A cache whose entry for layer `index` holds what the files of the earlier stages hold, also standing in for the
    first layer of its kind (the library builds each kind's mask from that one)."""
    cache = DynamicCache(config=cfg)
    kind = cfg.layer_types[index]
    layer = cache.layers[index]
    if files:
        parts = [load_file(str(f)) for f in files]
        k = torch.cat([p["k"] for p in parts], dim=2)
        v = torch.cat([p["v"] for p in parts], dim=2)
        layer.lazy_initialization(k, v)
        if layer.is_sliding:
            k, v = k[:, :, -layer.sliding_window + 1 :], v[:, :, -layer.sliding_window + 1 :]
            layer.cumulative_length = int(parts[-1]["cum"][0])
        layer.keys, layer.values = k, v
    cache.layers[cfg.layer_types.index(kind)] = layer
    return cache, layer


@torch.no_grad()
def layer_step(model, index: int, hidden: torch.Tensor, start: int, cache, chunk: int) -> torch.Tensor:
    """Layer `index` over `hidden` [1, T, H], the tokens at positions start.., in query chunks, against `cache`.
    The same calls as `reference_layers.layer_forward`, which is the whole-sequence case."""
    text, cfg = model.model, model.config
    kind = cfg.layer_types[index]
    layer = text.layers[index]
    outs = []
    for s in range(0, hidden.shape[1], chunk):
        h = hidden[:, s : s + chunk].clone()  # the layer scales in place
        pos = torch.arange(start + s, start + s + h.shape[1]).unsqueeze(0)
        masks = _masks(cfg, h, pos, cache)
        emb = text.rotary_emb(h, pos, kind)
        outs.append(layer(h, None, shared_kv_states={}, position_embeddings=emb, attention_mask=masks[kind],
                          position_ids=pos, past_key_values=cache))
    return torch.cat(outs, dim=1)


def run_session(prompts, cfg, source, out: Path, log: rr.Log, stop, fault=None, continuation=64, chunk=1024, forced=None,
                layer_prompts=frozenset(), subset_over=2048, subset_last=256, subset_every=64):
    """Runs (or goes on with) the session in `out`; writes reference.json and reference.safetensors when it is done.
    `stop(stage, step, layer)` may raise `real_reference.Stop` between layers; `fault(step, layer, prompt)` is a test hook,
    called after a prompt's part of a layer is on disk and before the layer's marker."""
    out.mkdir(parents=True, exist_ok=True)
    state_file = out / "state.json"
    state = json.loads(state_file.read_text()) if state_file.exists() else {"done": -1, "generated": {p["id"]: [] for p in prompts}}
    if (out / "reference.safetensors").exists() and state["done"] == continuation - 1:
        return
    nl = cfg.num_hidden_layers
    model, embed_w = rr.prepare(cfg, source)
    scale = model.model.embed_tokens.embed_scale.to(torch.float32)
    log.event(stage="session", prompts=len(prompts), continuation=continuation, chunk=chunk, done_stages=state["done"] + 1)
    kv = out / "kv"
    for step in range(state["done"] + 1, continuation):
        work = out / "work" / f"stage{step}"
        work.mkdir(parents=True, exist_ok=True)
        stage = "prefill" if step == 0 else "decode"

        def tokens(p):  # the tokens this stage runs, and the position of the first
            return (p["prompt"], 0) if step == 0 else ([state["generated"][p["id"]][step - 1]], len(p["prompt"]) + step - 1)

        for i in range(nl):
            marker = work / f"layer{i:03}.done"
            if marker.exists():
                continue
            stop(stage, step, i)
            t0 = rr.now()
            layer = model.model.layers[i]
            layer.to_empty(device="cpu")
            prefix = f"model.layers.{i}"
            layer.load_state_dict({n: source.get(f"{prefix}.{n}") for n, _ in list(layer.named_parameters()) + list(layer.named_buffers())}, strict=True)
            load_s = rr.now() - t0
            compute_s, tokens_n = 0.0, 0
            for k, p in enumerate(prompts):
                ids, start = tokens(p)
                tokens_n += len(ids)
                if i == 0:
                    hidden = (embed_w[torch.tensor(ids)] * scale).unsqueeze(0)
                    if step == 0 and p["id"] in layer_prompts:
                        save_atomic({"h": hidden[0].contiguous()}, out / "kept" / f"p{k}" / "embed.safetensors")
                else:
                    hidden = load_file(str(work / f"p{k}" / f"h{i - 1:03}.safetensors"))["h"].unsqueeze(0)
                c = rr.now()
                files = [kv / f"p{k}" / f"L{i:03}" / f"s{s:03}.safetensors" for s in range(step)]
                cache, clayer = cache_for(cfg, i, files)
                hidden = layer_step(model, i, hidden, start, cache, chunk)
                compute_s += rr.now() - c
                keep = min(len(ids), clayer.sliding_window - 1) if clayer.is_sliding else len(ids)
                cum = clayer.cumulative_length if clayer.is_sliding else clayer.keys.shape[2]
                save_atomic({"k": clayer.keys[:, :, -keep:].contiguous(), "v": clayer.values[:, :, -keep:].contiguous(),
                             "cum": torch.tensor([cum])}, kv / f"p{k}" / f"L{i:03}" / f"s{step:03}.safetensors")
                save_atomic({"h": hidden[0].contiguous()}, work / f"p{k}" / f"h{i:03}.safetensors")
                if step == 0 and p["id"] in layer_prompts:
                    save_atomic({"h": hidden[0].contiguous()}, out / "kept" / f"p{k}" / f"layer{i}.safetensors")
                del cache, clayer
                if fault is not None:
                    fault(step, i, k)
            rr.drop_layer(model, i)
            marker.write_text("")
            if i > 0:
                for k in range(len(prompts)):
                    (work / f"p{k}" / f"h{i - 1:03}.safetensors").unlink(missing_ok=True)
            log.event(stage="layer", tag=f"{stage}{step}", layer=i, kind=cfg.layer_types[i], tokens=tokens_n, load_s=round(load_s, 2),
                      compute_s=round(compute_s, 2), total_s=round(rr.now() - t0, 2))

        # the head: the stored positions' logits, and the next token of each prompt
        norm = model.model.norm
        norm.to_empty(device="cpu")
        norm.load_state_dict({"weight": source.get("model.norm.weight")})
        gen = {k: list(v) for k, v in state["generated"].items()}
        for k, p in enumerate(prompts):
            ids, start = tokens(p)
            last = nl - 1
            hidden = load_file(str(work / f"p{k}" / f"h{last:03}.safetensors"))["h"].unsqueeze(0)
            if step == 0:
                positions = stored_positions(len(ids), subset_over, subset_last, subset_every)
            else:
                positions = [start]
            with torch.no_grad():
                normed = norm(hidden)[0][[q - start for q in positions]]
                logits = normed @ embed_w.T
                cap = cfg.final_logit_softcapping
                if cap is not None:
                    logits = torch.tanh(logits / cap) * cap
            top = torch.topk(logits[-1], 2).values
            own = int(logits[-1].argmax())
            nxt = forced[p["id"]][step] if forced is not None else own
            gen[p["id"]].append(nxt)
            save_atomic({"rows": logits.contiguous(), "positions": torch.tensor(positions)}, out / "logits" / f"p{k}_s{step:03}.safetensors")
            log.event(stage="token", prompt=p["id"], step=step, token=nxt, own=own, margin=float(top[0] - top[1]), finite=bool(torch.isfinite(logits).all()))
        write_atomic(state_file, json.dumps({"done": step, "generated": gen}))
        state = {"done": step, "generated": gen}
        shutil.rmtree(work)
        log.event(stage="stage_done", tag=f"{stage}{step}", max_thermal=rr.THERMAL[log.max_thermal])

    write_final(prompts, cfg, out, state["generated"], continuation, layer_prompts, forced is not None, nl)
    log.event(stage="done", max_thermal=rr.THERMAL[log.max_thermal])


def write_final(prompts, cfg, out, generated, continuation, layer_prompts, forced, nl):
    tensors, entries = {}, []
    for k, p in enumerate(prompts):
        parts = [load_file(str(out / "logits" / f"p{k}_s{s:03}.safetensors")) for s in range(continuation)]
        tensors[f"p{k}.seq_logits"] = torch.cat([q["rows"] for q in parts]).contiguous()
        positions = [int(x) for q in parts for x in q["positions"]]
        entry = {"id": p["id"], "category": p["category"], "text": p["text"], "prompt": p["prompt"], "continuation": generated[p["id"]]}
        if positions != list(range(len(positions))):
            entry["logit_positions"] = positions
        entries.append(entry)
        if p["id"] in layer_prompts:
            tensors[f"p{k}.embed"] = load_file(str(out / "kept" / f"p{k}" / "embed.safetensors"))["h"]
            for i in range(nl):
                tensors[f"p{k}.layer{i}"] = load_file(str(out / "kept" / f"p{k}" / f"layer{i}.safetensors"))["h"]
    save_atomic(tensors, out / "reference.safetensors")
    meta = {"continuation_tokens": continuation, "prompts": entries}
    if forced:
        meta["continuation_forced"] = True
    write_atomic(out / "reference.json", json.dumps(meta, indent=1))


def load_prompts(path: Path):
    d = json.loads(path.read_text())
    d = d["prompts"] if isinstance(d, dict) and "prompts" in d else d
    return d if isinstance(d, list) else [d]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["gguf", "hf"], required=True)
    ap.add_argument("--gguf", default=str(ROOT / "models/gemma-4-26b-a4b-it/gemma-4-26B_q4_0-it.gguf"))
    ap.add_argument("--hf-dir")
    ap.add_argument("--config-dir", default=str(ROOT / "models/gemma-4-26b-a4b-it"))
    ap.add_argument("--prompts", required=True, help="a JSON file: a prompt, a list of prompts, or {prompts: [...]} (id, category, text, prompt)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--continuation", type=int, default=64, help="continuation tokens per prompt")
    ap.add_argument("--chunk", type=int, default=1024, help="query chunk for attention")
    ap.add_argument("--layer-prompts", default="", help="comma-separated ids of prompts whose layer outputs are stored")
    ap.add_argument("--subset-over", type=int, default=2048)
    ap.add_argument("--subset-last", type=int, default=256)
    ap.add_argument("--subset-every", type=int, default=64)
    ap.add_argument("--force-continuation", help="a reference.json whose continuations are used instead of the greedy ones")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--stop-file")
    ap.add_argument("--thermal-file")
    a = ap.parse_args()
    if a.threads > 6:
        sys.exit("error: at most 6 threads (owner's cap)")
    torch.set_num_threads(a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = rr.Log(out, Path(a.thermal_file) if a.thermal_file else None)
    prompts = load_prompts(Path(a.prompts))
    forced = None
    if a.force_continuation:
        forced = {e["id"]: e["continuation"] for e in json.loads(Path(a.force_continuation).read_text())["prompts"]}
        if any(p["id"] not in forced or len(forced[p["id"]]) < a.continuation for p in prompts):
            sys.exit("error: the forced reference lacks a prompt or has too short a continuation")
        forced = {k: v[: a.continuation] for k, v in forced.items()}
    cfg = rr.config_from(Path(a.config_dir))
    source = rr.GgufSource(Path(a.gguf)) if a.source == "gguf" else rr.HfSource(Path(a.hf_dir))
    log.event(stage="start", source=a.source, threads=a.threads, torch=torch.__version__, torch_threads=torch.get_num_threads(),
              tokens=sum(len(p["prompt"]) for p in prompts))
    try:
        run_session(prompts, cfg, source, out, log, make_stop(log, Path(a.stop_file) if a.stop_file else None), continuation=a.continuation,
                    chunk=a.chunk, forced=forced, layer_prompts={x for x in a.layer_prompts.split(",") if x}, subset_over=a.subset_over,
                    subset_last=a.subset_last, subset_every=a.subset_every)
    except rr.Stop:
        log.event(stage="paused", max_thermal=rr.THERMAL[log.max_thermal])
        sys.exit(3)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
