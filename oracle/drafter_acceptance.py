"""Acceptance of Google's Gemma 4 assistant (the drafter) against the tokens our own engine produced (plan task 29.4).

Offline and on the CPU only: the 0.4B drafter runs here on what `emberly-oxygen dump-drafter-inputs` wrote (the
target's final hidden vectors and the keys and values of its last sliding and global layers, for greedy chats of
our 4-bit engine). The 26B target is never run. Nothing is written to the repository.

For every position t of a chat from the last prompt token on, a round starts the way Transformers'
`SinglePositionMultiTokenCandidateGenerator` starts it: the drafter reads the embedding of the token the target just
chose (tokens[t+1]) joined with the target's hidden vector at t, attends to the target's keys and values of
positions 0..t, and proposes the token after it; each further step reads the embedding of its own last proposal and
the drafter's projected state. The accepted run of a greedy round is how many proposals in a row equal the tokens the
engine actually produced next.

usage: drafter_acceptance.py DUMP_DIR DRAFTER_DIR UNQUANTIZED_DIR OUT.json [--k 6] [--stride 1] [--hidden pre|post|both]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

SCALE_NOTE = "embedding rows are read from the unquantized shards (only the rows used), scaled by sqrt(hidden)"


def load_embeddings(unquantized: Path, token_ids):
    index = json.loads((unquantized / "model.safetensors.index.json").read_text())["weight_map"]
    name = "model.language_model.embed_tokens.weight"
    rows = {}
    with safe_open(str(unquantized / index[name]), framework="pt") as f:
        sl = f.get_slice(name)
        for t in sorted(set(token_ids)):
            rows[t] = sl[t : t + 1].to(torch.float32)[0]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("drafter")
    ap.add_argument("unquantized")
    ap.add_argument("out")
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--hidden", default="both", choices=["pre", "post", "both"])
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="only the first N chats (a trial)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    from transformers import Gemma4AssistantForCausalLM

    model = Gemma4AssistantForCausalLM.from_pretrained(args.drafter, dtype=torch.float32)
    model.eval()
    dump = Path(args.dump)
    chats = sorted(dump.glob("*.json"))
    if args.limit:
        chats = chats[: args.limit]
    headers = [json.loads(p.read_text()) for p in chats]
    all_tokens = [t for h in headers for t in h["tokens"]]
    emb = load_embeddings(Path(args.unquantized), all_tokens)
    scale = float(np.float32(2816 ** 0.5))
    variants = ["pre", "post"] if args.hidden == "both" else [args.hidden]
    result = {v: {} for v in variants}
    started = time.time()
    for h, path in zip(headers, chats):
        raw = np.frombuffer(path.with_suffix(".bin").read_bytes(), dtype=np.float16)
        hid, hp, fed = h["hidden"], h["hidden_positions"], h["fed"]
        o = 0
        pre = raw[o : o + hp * hid].reshape(hp, hid); o += hp * hid
        post = raw[o : o + hp * hid].reshape(hp, hid); o += hp * hid
        kv = {}
        for kind in ("sliding", "global"):
            n = h[kind]["kv_heads"] * h[kind]["head_dim"]
            k_ = raw[o : o + fed * n].reshape(fed, h[kind]["kv_heads"], h[kind]["head_dim"]); o += fed * n
            v_ = raw[o : o + fed * n].reshape(fed, h[kind]["kv_heads"], h[kind]["head_dim"]); o += fed * n
            kv[kind] = (
                torch.from_numpy(k_.astype(np.float32)).permute(1, 0, 2)[None],
                torch.from_numpy(v_.astype(np.float32)).permute(1, 0, 2)[None],
            )
        assert o == raw.size, (o, raw.size)
        tokens, P = h["tokens"], h["prompt_len"]
        for variant in variants:
            hidden_all = torch.from_numpy((pre if variant == "pre" else post).astype(np.float32))
            matches = []  # per start: list of 0/1 per step, None past the end of the chat
            for t in range(P - 1, len(tokens) - 2, args.stride):
                i = t - (P - 1)
                shared = {name: (kv[kind][0][:, :, : t + 1], kv[kind][1][:, :, : t + 1]) for kind, name in (("sliding", "sliding_attention"), ("global", "full_attention"))}
                state = hidden_all[i : i + 1][None]  # [1, 1, hidden]
                token = tokens[t + 1]
                row = []
                for step in range(args.k):
                    if token not in emb:
                        emb.update(load_embeddings(Path(args.unquantized), [token]))
                    e = (emb[token] * scale)[None, None]
                    with torch.no_grad():
                        out = model(inputs_embeds=torch.cat([e, state], dim=-1), position_ids=torch.tensor([[t + 1]]), shared_kv_states=shared, use_cache=False)
                    token = int(out.logits[0, -1].argmax())
                    state = out.last_hidden_state
                    want_at = t + 2 + step
                    row.append(None if want_at >= len(tokens) else int(token == tokens[want_at]))
                matches.append(row)
            result[variant][h["id"]] = {"language": h["language"], "matches": matches}
        print(f"{h['id']} done, {time.time() - started:.0f} s", flush=True)
    Path(args.out).write_text(json.dumps(result))


if __name__ == "__main__":
    main()
