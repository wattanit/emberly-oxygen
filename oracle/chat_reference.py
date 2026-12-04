"""Generate the chat fixtures for the instruct model (Spec §10, FR-39).

For each conversation in conversations.json this renders the reference library's
chat template (with the generation prompt), encodes the rendered text, runs the
instruct model in float64 on CPU (the same reference as the base model's, see
reference_common.py), and stores the logits at every prompt position and a greedy
reply produced by this script's own argmax loop, stopping after <|im_end|>.

Output, in fixtures/<model-id>/: `chat.json` (SmolLM2's instruct folder has no manifest.json,
so the harness's manifest discovery never judges that model by S-1 to S-4; Qwen2.5's folder has one) and one
`<id>.f64.safetensors` per conversation holding `logits`.

usage: uv run python chat_reference.py [--model MODEL-ID] [--out DIR]
"""

import argparse
import datetime
import json
import sys
from importlib.metadata import version
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from download import MODELS, ROOT
from reference_common import check_float64_pure_ops, float64_pure_ops, machine, top2_gaps

MODEL_ID = "smollm2-135m-instruct"
REPLY_TOKENS = 64  # initial; tune with use

# What the engine's chat defaults are (Spec §8, FR-63, FR-64). The oracle checks them against the
# published template and generation_config.json, so a changed revision fails here (S-11).
# SmolLM2's sampling defaults come from its model card, not from a file, so none is checked.
CHAT_CONSTANTS = {
    "smollm2-135m-instruct": {
        "system": "You are a helpful AI assistant named SmolLM, trained by Hugging Face",
        "sampling": None,
        "markers": {"<|im_start|>": 1, "<|im_end|>": 2},
    },
    "smollm2-360m-instruct": {
        "system": "You are a helpful AI assistant named SmolLM, trained by Hugging Face",
        "sampling": None,
        "markers": {"<|im_start|>": 1, "<|im_end|>": 2},
    },
    "qwen2.5-0.5b-instruct": {
        "system": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
        "sampling": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "repetition_penalty": 1.1},
        "markers": {"<|im_start|>": 151644, "<|im_end|>": 151645},
    },
}


def check_default_system(tok, text: str) -> None:
    """The published template's default system message must be the engine's constant."""
    rendered = tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False, add_generation_prompt=True)
    expected = f"<|im_start|>system\n{text}<|im_end|>\n<|im_start|>user\nx<|im_end|>\n<|im_start|>assistant\n"
    assert rendered == expected, f"the template renders {rendered!r}, the engine's constant gives {expected!r}"


def check_sampling_constants(model_dir: Path, expected: dict) -> None:
    """Each engine sampling constant must equal the model's generation_config.json value."""
    published = json.loads((model_dir / "generation_config.json").read_text())
    for key, value in expected.items():
        assert key in published, f"generation_config.json has no {key}"
        assert published[key] == value, f"{key}: the engine has {value}, generation_config.json {published[key]}"
    sampling_keys = {"temperature", "top_p", "top_k", "repetition_penalty", "min_p", "typical_p"}
    extra = (set(published) & sampling_keys) - set(expected)
    assert not extra, f"generation_config.json sets {sorted(extra)}, which the engine's constants lack"


def second_stop_ids(generation_config: dict, eos: int) -> list[int]:
    """The configuration's other end-of-sequence IDs, which the engine does not stop on."""
    listed = generation_config.get("eos_token_id", [])
    listed = [listed] if isinstance(listed, int) else list(listed)
    return [i for i in listed if i != eos]


def ids_of(encoded) -> list[int]:
    """Token ids from whatever apply_chat_template(tokenize=True) returns."""
    return list(encoded["input_ids"] if hasattr(encoded, "keys") else encoded)


def render(tok, messages: list[dict]) -> tuple[str, list[int]]:
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tok(text, add_special_tokens=False)["input_ids"]
    # The library's own tokenizing path must agree with encoding the text ourselves.
    library_ids = ids_of(tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
    assert ids == library_ids, "encoding the rendered text differs from apply_chat_template(tokenize=True)"
    return text, ids


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=MODEL_ID, choices=sorted(CHAT_CONSTANTS))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    MODEL_ID_ = args.model
    model_dir = ROOT / "models" / MODEL_ID_
    out_dir = args.out or ROOT / "fixtures" / MODEL_ID_
    constants = CHAT_CONSTANTS[MODEL_ID_]
    if not model_dir.joinpath("model.safetensors").is_file():
        print(f"error: model files missing in {model_dir}; run `uv run python download.py {MODEL_ID_}`", file=sys.stderr)
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(model_dir)
    conversations = json.loads((Path(__file__).parent / "conversations.json").read_text())

    records = []
    check_default_system(tok, constants["system"])
    if constants["sampling"] is not None:
        check_sampling_constants(model_dir, constants["sampling"])
    for marker, marker_id in constants["markers"].items():
        assert tok.convert_tokens_to_ids(marker) == marker_id, f"{marker} is not ID {marker_id}"
    with float64_pure_ops():
        check_float64_pure_ops()
        model = AutoModelForCausalLM.from_pretrained(
            model_dir, dtype=torch.float64, attn_implementation="eager"
        ).eval()
        assert next(model.parameters()).dtype == torch.float64
        assert next(model.parameters()).device.type == "cpu"
        eos = model.config.eos_token_id
        assert isinstance(eos, int) and eos == tok.convert_tokens_to_ids("<|im_end|>") == constants["markers"]["<|im_end|>"]
        gen_config = json.loads(model_dir.joinpath("generation_config.json").read_text()) if model_dir.joinpath("generation_config.json").is_file() else {}
        others = second_stop_ids(gen_config, eos)

        for c in conversations:
            text, ids = render(tok, c["messages"])
            start = constants["markers"]["<|im_start|>"]
            assert ids[0] == start and ids.count(start) >= 2, "the markers must be single tokens"
            tensor = torch.tensor([ids])
            with torch.no_grad():
                logits = model(tensor, use_cache=False).logits[0]
                assert logits.dtype == torch.float64
                prompt_gaps = top2_gaps(logits)
                seq, reply, gaps, hit_eos = tensor, [], [], False
                last = logits[-1:]
                for _ in range(REPLY_TOKENS):
                    gaps.append(top2_gaps(last)[0])
                    token = int(torch.argmax(last[0]))
                    reply.append(token)
                    if token == eos:
                        hit_eos = True
                        break
                    seq = torch.cat([seq, torch.tensor([[token]])], dim=1)
                    last = model(seq, use_cache=False).logits[0, -1:]
            file = f"{c['id']}.f64.safetensors"
            save_file({"logits": logits.contiguous()}, out_dir / file)
            shown = reply[:-1] if hit_eos else reply
            records.append(
                {
                    "id": c["id"],
                    "messages": c["messages"],
                    "rendered": text,
                    "token_ids": ids,
                    "prompt_top2_gaps": prompt_gaps,
                    "reply_ids": reply,
                    "reply_text": tok.decode(shown),
                    "reply_top2_gaps": gaps,
                    "stopped_at_eos": hit_eos,
                    "produced_other_stop_ids": sorted(set(reply) & set(others)),
                    "tensors_file": file,
                }
            )
            print(f"{c['id']:<12} positions={len(ids):>4} reply={len(reply)} eos={hit_eos} {tok.decode(shown)!r}")
    # The library is the stock one again: the replacement must have been undone.
    try:
        check_float64_pure_ops()
    except AssertionError:
        pass
    else:
        raise AssertionError("the float64 replacement was not undone")

    config = model.config
    spec = MODELS[MODEL_ID_]
    chat = {
        "model_id": MODEL_ID_,
        "repo": spec["repo"],
        "commit": spec["revision"],
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "machine": machine(),
        "libraries": {n: version(n) for n in ["torch", "transformers", "huggingface_hub", "safetensors", "numpy"]},
        "tensors": {"logits": "[positions, vocab], float64, at every position of the rendered prompt"},
        "dims": {"vocab": config.vocab_size},
        "reply_tokens": REPLY_TOKENS,
        "eos_token_id": eos,
        "other_stop_ids_not_used": others,
        "conversations": records,
    }
    (out_dir / "chat.json").write_text(json.dumps(chat, ensure_ascii=False, indent=2) + "\n")
    print(f"wrote {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
