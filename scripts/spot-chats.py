#!/usr/bin/env python3
"""Run the spot-check chats (oracle/spot_chats.json) through `emberly-oxygen chat`, greedy, and write their text as
markdown for the owner to read. Used by scripts/spot-chats.sh; stdlib only.

usage: spot-chats.py BINARY MODEL_DIR OUT.md [--max-new-tokens N] [--chats FILE]

`chat` prints each reply followed by a newline and has no other marker, so a second turn is found by running the chat
twice (greedy runs repeat): the run with both messages starts with the first run's text, and what follows is the
second reply.
"""
import json
import subprocess
import sys


def run_chat(binary, model, max_new, turns):
    p = subprocess.run(
        [binary, "chat", "--model-dir", model, "--max-new-tokens", str(max_new), "--temperature", "0"],
        input="\n".join(turns) + "\n", capture_output=True, text=True, timeout=1800,
    )
    if p.returncode != 0:
        sys.exit(f"chat failed ({p.returncode}): {p.stderr.strip()[-500:]}")
    return p.stdout


def main(argv):
    args = list(argv)
    max_new, chats_file = 300, "oracle/spot_chats.json"
    for flag in ("--max-new-tokens", "--chats"):
        if flag in args:
            i = args.index(flag)
            value = args[i + 1]
            del args[i : i + 2]
            if flag == "--chats":
                chats_file = value
            else:
                max_new = int(value)
    if len(args) != 3:
        sys.exit(__doc__)
    binary, model, out = args
    chats = json.load(open(chats_file, encoding="utf-8"))
    lines = [
        "# Spot-check chats",
        "",
        f"Greedy, at most {max_new} new tokens per reply, from `oracle/spot_chats.json`. Read them: each should be a "
        "fluent, on-topic answer in the language asked. This is a reading check for the lead and the owner, not a score.",
        "",
    ]
    for chat in chats:
        turns = chat["turns"]
        replies, previous = [], ""
        for n in range(1, len(turns) + 1):
            text = run_chat(binary, model, max_new, turns[:n])
            if text.startswith(previous):
                reply = text[len(previous):].rstrip("\n")
            else:  # the earlier reply did not repeat: keep the whole text rather than guess
                reply = text.rstrip("\n")
            replies.append(reply)
            previous = text if text.endswith("\n") else text + "\n"
        lines += [f"## {chat['id']} ({chat['language']})", ""]
        for turn, reply in zip(turns, replies):
            lines += [f"**User:** {turn}", "", "**Reply:**", "", "```text", reply, "```", ""]
    open(out, "w", encoding="utf-8").write("\n".join(lines))
    print(f"{len(chats)} chats written to {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
