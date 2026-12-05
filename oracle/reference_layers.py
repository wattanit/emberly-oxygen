"""Layer-by-layer reference runner (plan 1.0.0-alpha.1, task 3.3; Spec §10, FR-3).

The 26B model's 32-bit weights (about 100 GB) do not fit in memory, so the reference runs one decoder layer at a
time through the library's own `Gemma4TextDecoderLayer`, with the library's own rotary embedding and masks, and
keeps the hidden states between layers on disk. Attention for a long prompt runs in query chunks: each chunk
goes through the layer with a fresh per-layer key/value cache, so the layer never builds a sequence-squared
score matrix. On a tiny model the result is checked equal to the whole-model forward (`test_tiny_models.py`).

A run is resumable: a layer whose output file exists is not computed again.

    run(model, input_ids, chunk=None, save_dir=None) -> (layer_outputs, logits)

`model` is a `Gemma4ForCausalLM`; for the real model a loader hands each layer in turn (`layer_weights`), which
is the part Phase 3 task 3.5 adds with the real files.
"""

from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import DynamicCache
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask


def _masks(config, embeds, position_ids, cache):
    kw = dict(config=config, inputs_embeds=embeds, attention_mask=None, past_key_values=cache, position_ids=position_ids)
    return {
        "full_attention": create_causal_mask(**kw),
        "sliding_attention": create_sliding_window_causal_mask(**kw),
    }


@torch.no_grad()
def layer_forward(model, index: int, hidden: torch.Tensor, chunk: int | None = None) -> torch.Tensor:
    """One decoder layer over the whole sequence `hidden` [1, T, H], in query chunks of `chunk` (or all at once)."""
    text = model.model
    config = model.config
    layer = text.layers[index]
    kind = config.layer_types[index]
    t = hidden.shape[1]
    step = t if chunk is None else chunk
    cache = DynamicCache(config=config)
    # the library builds a mask of each kind from the first layer of that kind; this run only ever updates layer
    # `index`, so that layer's cache entry stands in for the first layer of its kind (same object, same sizes)
    first = config.layer_types.index(kind)
    cache.layers[first] = cache.layers[index]
    outs = []
    for start in range(0, t, step):
        h = hidden[:, start : start + step].clone()  # the layer scales in place
        pos = torch.arange(start, start + h.shape[1]).unsqueeze(0)
        masks = _masks(config, h, pos, cache)
        emb = text.rotary_emb(h, pos, kind)
        out = layer(
            h, None, shared_kv_states={}, position_embeddings=emb, attention_mask=masks[kind],
            position_ids=pos, past_key_values=cache,
        )
        outs.append(out)
    return torch.cat(outs, dim=1)


@torch.no_grad()
def run(model, input_ids: list[int], chunk: int | None = None, save_dir: Path | None = None):
    """All layers one at a time. Returns ([per-layer output [T, H]], logits [T, V]) in 32 bits."""
    text = model.model
    ids = torch.tensor([input_ids])
    hidden = text.embed_tokens(ids)
    outputs = []
    for i in range(model.config.num_hidden_layers):
        f = None if save_dir is None else Path(save_dir) / f"layer{i:03}.safetensors"
        if f is not None and f.exists():
            hidden = load_file(str(f))["h"].unsqueeze(0)
        else:
            hidden = layer_forward(model, i, hidden, chunk)
            if f is not None:
                Path(save_dir).mkdir(parents=True, exist_ok=True)
                save_file({"h": hidden[0].contiguous()}, str(f))
        outputs.append(hidden[0])
    normed = text.norm(hidden)
    logits = model.lm_head(normed)
    cap = model.config.final_logit_softcapping
    if cap is not None:
        logits = torch.tanh(logits / cap) * cap
    return outputs, logits[0]
