"""Tiny Gemma-4-shaped models for the engine's tests (plan 1.0.0-alpha.1, task 3.2).

Each model has the real model's structure at a size that runs in milliseconds: sliding and global layers with
the real head layouts (global layers have no value projection, `attention_k_eq_v`), the dense MLP plus the
MoE block with fused gate+up experts, the tied embedding, the final soft-cap, partial-rotary proportional RoPE
on the global layers. Weights are random but sit exactly on the quantisation grid of the real file: every
Q4_0 tensor is the dequantised Q4_0 form of a random tensor, so the 32-bit reference and the engine start from
the same numbers (FR-11 style: nothing is converted, the file *is* the weights).

Two variants (the tied embedding is Q6_K in the real file, Q4_0 would be the other choice):
  tiny-q6k : token_embd.weight is Q6_K  (what the pinned file has; the one the loader accepts)
  tiny-q40 : token_embd.weight is Q4_0  (exercises the other dequantisation path)

Writes, per model, into the output directory:
  config.json            the library config (text only, as the loader reads `text_config`)
  model.safetensors      32-bit weights, library names (the oracle's input)
  model.gguf             the engine's input: real GGUF tensor names, fused experts, Q4_0 / Q6_K / F32
  reference.safetensors  32-bit logits at every position (and for prompt + continuation as `seq_logits`), the scaled embedding (layer 0's input) and every layer's
                         output, per prompt
  reference.json         prompts, greedy continuations (64 tokens), settings

Run: uv run python tiny_models.py <outdir>
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from gguf import GGMLQuantizationType as Q
from gguf import GGUFWriter
from gguf.quants import dequantize, quantize
from safetensors.torch import save_file
from transformers import Gemma4ForCausalLM, Gemma4TextConfig

SEED = 20260514
VOCAB = 512
HIDDEN = 256  # Q6_K blocks hold 256 values, so a Q6_K embedding row is one block
LAYER_TYPES = ["sliding_attention"] * 5 + ["full_attention"]
CONTINUATION = 64

TINY = dict(
    vocab_size=VOCAB,
    hidden_size=HIDDEN,
    intermediate_size=128,
    moe_intermediate_size=64,
    num_experts=4,
    top_k_experts=2,
    num_hidden_layers=len(LAYER_TYPES),
    layer_types=LAYER_TYPES,
    num_attention_heads=4,
    num_key_value_heads=2,
    num_global_key_value_heads=1,
    head_dim=64,
    global_head_dim=128,
    sliding_window=16,
    max_position_embeddings=512,
    final_logit_softcapping=30.0,
    attention_k_eq_v=True,
    enable_moe_block=True,
    hidden_size_per_layer_input=0,
    num_kv_shared_layers=0,
    rms_norm_eps=1e-6,
    hidden_activation="gelu_pytorch_tanh",
    tie_word_embeddings=True,
    pad_token_id=0,
    bos_token_id=2,
    eos_token_id=1,
    use_bidirectional_attention=None,
    rope_parameters={
        "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional"},
        "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
    },
)


def quantize_q6k(a: np.ndarray) -> np.ndarray:
    """Q6_K encoder (the gguf package has none): 256-value blocks, 16 sub-blocks of 16 with an int8 scale, one
    f16 super-scale, 6-bit values. Any valid encoding will do for a test model; `dequantize` reads it."""
    rows = a.reshape(-1, 256).astype(np.float32)
    sub = rows.reshape(-1, 16, 16)
    idx = np.abs(sub).argmax(-1)
    peak = np.take_along_axis(sub, idx[..., None], -1)[..., 0]
    sc = peak / -32.0  # per sub-block scale, signed
    d = (np.abs(sc).max(-1) / 127.0).astype(np.float16)
    d32 = d.astype(np.float32)
    safe = np.where(d32 == 0, 1.0, d32)
    scales = np.clip(np.rint(sc / safe[:, None]), -128, 127).astype(np.int8)
    eff = (d32[:, None] * scales.astype(np.float32))[..., None]
    q = np.clip(np.rint(sub / np.where(eff == 0, 1.0, eff)), -32, 31).astype(np.int32) + 32  # 0..63
    q = q.reshape(-1, 2, 4, 32)  # block, half, quarter (y[l], y[l+32], y[l+64], y[l+96]), l
    ql = np.zeros((len(rows), 2, 64), np.uint8)
    qh = np.zeros((len(rows), 2, 32), np.uint8)
    ql[:, :, :32] = (q[:, :, 0] & 15) | ((q[:, :, 2] & 15) << 4)
    ql[:, :, 32:] = (q[:, :, 1] & 15) | ((q[:, :, 3] & 15) << 4)
    qh[:] = (q[:, :, 0] >> 4) | ((q[:, :, 1] >> 4) << 2) | ((q[:, :, 2] >> 4) << 4) | ((q[:, :, 3] >> 4) << 6)
    out = np.concatenate(
        [ql.reshape(-1, 128), qh.reshape(-1, 64), scales.view(np.uint8), d.view(np.uint8).reshape(-1, 2)], axis=1
    )
    return out.reshape(*a.shape[:-1], -1)


def qz(a: np.ndarray, kind: Q) -> np.ndarray:
    return quantize_q6k(a) if kind == Q.Q6_K else quantize(a, kind)


def config() -> Gemma4TextConfig:
    c = Gemma4TextConfig(**TINY)
    c._attn_implementation = "eager"
    c._experts_implementation = "eager"  # the library's plain per-expert loop: works in 64 bits, no fused kernel
    return c


def engine_config() -> dict:
    """The `config.json` the engine reads: the real file's fields (so the loader's checks see the same shape of
    file) with this model's sizes. The library is given `TINY` directly."""
    c = TINY
    text = {
        "attention_bias": False, "attention_dropout": 0.0, "attention_k_eq_v": True, "bos_token_id": 2, "dtype": "float32",
        "enable_moe_block": True, "eos_token_id": 1, "final_logit_softcapping": c["final_logit_softcapping"],
        "global_head_dim": c["global_head_dim"], "head_dim": c["head_dim"], "hidden_activation": "gelu_pytorch_tanh",
        "hidden_size": c["hidden_size"], "hidden_size_per_layer_input": 0, "initializer_range": 0.02,
        "intermediate_size": c["intermediate_size"], "layer_types": c["layer_types"],
        "max_position_embeddings": c["max_position_embeddings"], "model_type": "gemma4_text",
        "moe_intermediate_size": c["moe_intermediate_size"], "num_attention_heads": c["num_attention_heads"],
        "num_experts": c["num_experts"], "num_global_key_value_heads": c["num_global_key_value_heads"],
        "num_hidden_layers": c["num_hidden_layers"], "num_key_value_heads": c["num_key_value_heads"],
        "num_kv_shared_layers": 0, "pad_token_id": 0, "rms_norm_eps": c["rms_norm_eps"], "rope_parameters": c["rope_parameters"],
        "sliding_window": c["sliding_window"], "tie_word_embeddings": True, "top_k_experts": c["top_k_experts"],
        "use_bidirectional_attention": "vision", "use_cache": True, "use_double_wide_mlp": False,
        "vocab_size": c["vocab_size"], "vocab_size_per_layer_input": c["vocab_size"],
    }
    return {
        "architectures": ["Gemma4ForConditionalGeneration"], "audio_config": None, "dtype": "float32",
        "eos_token_id": [1], "initializer_range": 0.02, "model_type": "gemma4", "text_config": text,
        "tie_word_embeddings": True,
    }


def gguf_name(hf: str) -> str:
    """Library tensor name -> GGUF tensor name (the table from the plan, §6)."""
    if hf == "model.embed_tokens.weight":
        return "token_embd.weight"
    if hf == "model.norm.weight":
        return "output_norm.weight"
    parts = hf.split(".")
    assert parts[:2] == ["model", "layers"], hf
    i, rest = parts[2], ".".join(parts[3:])
    m = {
        "input_layernorm.weight": "attn_norm.weight",
        "post_attention_layernorm.weight": "post_attention_norm.weight",
        "pre_feedforward_layernorm.weight": "ffn_norm.weight",
        "post_feedforward_layernorm.weight": "post_ffw_norm.weight",
        "post_feedforward_layernorm_1.weight": "post_ffw_norm_1.weight",
        "post_feedforward_layernorm_2.weight": "post_ffw_norm_2.weight",
        "pre_feedforward_layernorm_2.weight": "pre_ffw_norm_2.weight",
        "layer_scalar": "layer_output_scale.weight",
        "mlp.gate_proj.weight": "ffn_gate.weight",
        "mlp.up_proj.weight": "ffn_up.weight",
        "mlp.down_proj.weight": "ffn_down.weight",
        "router.proj.weight": "ffn_gate_inp.weight",
        "router.scale": "ffn_gate_inp.scale",
        "router.per_expert_scale": "ffn_down_exps.scale",
        "experts.gate_up_proj": "ffn_gate_up_exps.weight",
        "experts.down_proj": "ffn_down_exps.weight",
        "self_attn.q_proj.weight": "attn_q.weight",
        "self_attn.k_proj.weight": "attn_k.weight",
        "self_attn.v_proj.weight": "attn_v.weight",
        "self_attn.o_proj.weight": "attn_output.weight",
        "self_attn.q_norm.weight": "attn_q_norm.weight",
        "self_attn.k_norm.weight": "attn_k_norm.weight",
    }
    return f"blk.{i}.{m[rest]}"


def on_grid(t: torch.Tensor, kind: Q) -> torch.Tensor:
    """Round a tensor to the nearest values of a quantisation type; return the dequantised 32-bit tensor."""
    a = t.detach().numpy().astype(np.float32)
    return torch.from_numpy(dequantize(qz(a, kind), kind).reshape(a.shape).copy())


def build(embedding: Q) -> Gemma4ForCausalLM:
    """A model whose weights are on the grid; the library's own initialiser is replaced by seeded values."""
    torch.manual_seed(SEED)
    model = Gemma4ForCausalLM(config()).float().eval()
    g = torch.Generator().manual_seed(SEED)
    with torch.no_grad():
        for name, p in list(model.named_parameters()) + list(model.named_buffers()):
            if "rotary" in name or "embed_scale" in name:
                continue
            n = gguf_name(name)
            shape = p.shape
            if n == "token_embd.weight":
                v = on_grid(torch.randn(shape, generator=g) * 0.6, embedding)
            elif n.endswith("layer_output_scale.weight"):
                v = torch.rand(shape, generator=g) * 0.7 + 0.3
            elif n.endswith("ffn_gate_inp.weight"):
                v = torch.randn(shape, generator=g) * 0.15
            elif n.endswith("ffn_gate_inp.scale"):
                v = 1.0 + 0.1 * torch.randn(shape, generator=g)
            elif n.endswith("ffn_down_exps.scale"):
                v = 1.0 + 0.05 * torch.randn(shape, generator=g)
            elif "norm" in n:
                v = 1.0 + 0.1 * torch.randn(shape, generator=g)
            else:  # a Q4_0 weight matrix
                v = on_grid(torch.randn(shape, generator=g) * 0.06, Q.Q4_0)
            p.copy_(v)
    return model


def rope_freqs() -> np.ndarray:
    """`rope_freqs.weight`: 1.0 for the rotated pairs and 1e30 for the rest, as in the real file."""
    hd = TINY["global_head_dim"]
    rotated_pairs = int(hd * 0.25) // 2
    f = np.full(hd // 2, 1e30, dtype=np.float32)
    f[:rotated_pairs] = 1.0
    return f


def write_gguf(model: Gemma4ForCausalLM, path: Path, embedding: Q) -> None:
    c = TINY
    w = GGUFWriter(str(path), "gemma4")
    w.add_context_length(c["max_position_embeddings"])
    w.add_embedding_length(c["hidden_size"])
    w.add_block_count(c["num_hidden_layers"])
    w.add_feed_forward_length(c["intermediate_size"])
    w.add_head_count(c["num_attention_heads"])
    kinds = c["layer_types"]
    w.add_array("gemma4.attention.head_count_kv", [c["num_key_value_heads"] if k == "sliding_attention" else c["num_global_key_value_heads"] for k in kinds])
    w.add_array("gemma4.attention.sliding_window_pattern", [k == "sliding_attention" for k in kinds])
    w.add_uint32("gemma4.expert_count", c["num_experts"])
    w.add_uint32("gemma4.expert_used_count", c["top_k_experts"])
    w.add_uint32("gemma4.expert_feed_forward_length", c["moe_intermediate_size"])
    w.add_uint32("gemma4.attention.key_length", c["global_head_dim"])
    w.add_uint32("gemma4.attention.value_length", c["global_head_dim"])
    w.add_uint32("gemma4.attention.key_length_swa", c["head_dim"])
    w.add_uint32("gemma4.attention.value_length_swa", c["head_dim"])
    w.add_uint32("gemma4.attention.sliding_window", c["sliding_window"])
    w.add_uint32("gemma4.attention.shared_kv_layers", 0)
    w.add_uint32("gemma4.embedding_length_per_layer_input", 0)
    w.add_float32("gemma4.rope.freq_base", c["rope_parameters"]["full_attention"]["rope_theta"])
    w.add_float32("gemma4.rope.freq_base_swa", c["rope_parameters"]["sliding_attention"]["rope_theta"])
    w.add_float32("gemma4.final_logit_softcapping", c["final_logit_softcapping"])
    w.add_float32("gemma4.attention.layer_norm_rms_epsilon", c["rms_norm_eps"])
    w.add_array("tokenizer.ggml.tokens", token_strings())
    tensors = {gguf_name(n): p.detach().numpy().astype(np.float32) for n, p in model.named_parameters()}
    tensors.update({gguf_name(n): b.detach().numpy().astype(np.float32) for n, b in model.named_buffers() if n.endswith("layer_scalar")})
    tensors["rope_freqs.weight"] = rope_freqs()
    for name in sorted(tensors, key=lambda n: (not n.startswith(("output_norm", "rope", "token")), n)):
        a = tensors[name]
        if name == "token_embd.weight":
            w.add_tensor(name, qz(a, embedding), raw_dtype=embedding)
        elif a.ndim >= 2 and not name.endswith(("ffn_gate_inp.weight",)):
            w.add_tensor(name, quantize(a, Q.Q4_0), raw_dtype=Q.Q4_0)
        else:
            w.add_tensor(name, a)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def token_strings() -> list[str]:
    toks = ["<pad>", "<eos>", "<bos>", "<unk>"] + [f"<0x{i:02X}>" for i in range(256)]
    toks += [f"▁t{i}" for i in range(VOCAB - len(toks))]
    return toks


# What the quality harness (Phase 11) groups the tiny prompts by (S-5): by length against the sliding window of 16.
PROMPT_NAMES = ["single-token", "five-tokens", "twelve-tokens", "forty-tokens", "seventy-tokens", "repeated-run"]
PROMPT_CATEGORIES = ["short", "short", "medium", "beyond-window", "beyond-window", "repeated-run"]


def prompts(g: torch.Generator) -> list[list[int]]:
    """Token-id prompts: short, one longer than the sliding window, and one with a repeated run."""
    lens = [1, 5, 12, 40, 70]
    out = [[2] + torch.randint(4, VOCAB, (n - 1,), generator=g).tolist() if n > 1 else [2] for n in lens]
    out.append([2] + [7, 8, 9] * 10)
    return out


@torch.no_grad()
def references(model: Gemma4ForCausalLM, prompt_ids: list[list[int]]):
    tensors, meta = {}, []
    layers = model.model.layers
    for k, ids in enumerate(prompt_ids):
        captured = []
        embedded = []
        hooks = [l.register_forward_hook(lambda _m, _i, out: captured.append(out.detach().clone())) for l in layers]
        hooks.append(model.model.embed_tokens.register_forward_hook(lambda _m, _i, out: embedded.append(out.detach().clone())))
        x = torch.tensor([ids])
        logits = model(x, use_cache=False).logits[0]
        for h in hooks:
            h.remove()
        tensors[f"p{k}.logits"] = logits.contiguous()
        tensors[f"p{k}.embed"] = embedded[0][0].contiguous()  # the input of layer 0: embedding times sqrt(hidden)
        for i, c in enumerate(captured):
            tensors[f"p{k}.layer{i}"] = c[0].contiguous()
        seq = list(ids)
        for _ in range(CONTINUATION):
            nxt = int(model(torch.tensor([seq]), use_cache=False).logits[0, -1].argmax())
            seq.append(nxt)
        # logits for the whole sequence prompt + continuation (all but its last token fed): position n-1+t predicts
        # continuation token t, so the continuation's margins and a teacher-forced run can be checked
        tensors[f"p{k}.seq_logits"] = model(torch.tensor([seq[:-1]]), use_cache=False).logits[0].contiguous()
        meta.append({"id": PROMPT_NAMES[k], "category": PROMPT_CATEGORIES[k], "prompt": ids, "continuation": seq[len(ids):]})
    return tensors, meta


def make(outdir: Path, embedding: Q) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    model = build(embedding)
    (outdir / "config.json").write_text(json.dumps(engine_config(), indent=1))
    sd = {k: v.detach().contiguous() for k, v in model.state_dict().items() if "rotary" not in k and "embed_scale" not in k}
    sd.pop("lm_head.weight", None)
    save_file(sd, str(outdir / "model.safetensors"))
    write_gguf(model, outdir / "model.gguf", embedding)
    g = torch.Generator().manual_seed(SEED + 1)
    tensors, meta = references(model, prompts(g))
    save_file(tensors, str(outdir / "reference.safetensors"))
    (outdir / "reference.json").write_text(
        json.dumps({"embedding": embedding.name, "seed": SEED, "continuation_tokens": CONTINUATION, "prompts": meta}, indent=1)
    )


if __name__ == "__main__":
    out = Path(sys.argv[1])
    make(out / "tiny-q6k", Q.Q6_K)
    make(out / "tiny-q40", Q.Q4_0)
