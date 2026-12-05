"""Which prompts of prompts.json apply to a model (Spec §10).

The set is shared by the models, but a prompt's properties are properties of a
tokenizer. A prompt that fails the rules for a model is never edited, because
the fixtures of the models that pass it are generated from it: a prompt for that
model is appended instead, with `"models"` (the IDs it applies to) and
`"replaces"` (the ID of the prompt it stands in for). A prompt without `"models"`
applies to every model, unless a prompt tagged for this model replaces it.
"""

import json
from pathlib import Path

PROMPTS = Path(__file__).parent / "prompts.json"


def prompts_for(model_id: str, prompts: list[dict] | None = None) -> list[dict]:
    prompts = json.loads(PROMPTS.read_text()) if prompts is None else prompts
    mine = [p for p in prompts if model_id in p.get("models", [])]
    replaced = {p["replaces"] for p in mine if "replaces" in p}
    untagged = [p for p in prompts if "models" not in p and p["id"] not in replaced]
    return untagged + mine


CONVERSATIONS = Path(__file__).parent / "conversations.json"


def conversations_for(model_id: str) -> list[dict]:
    """The conversations that apply to a model: those without `"models"`, and those tagged for it."""
    all_ = json.loads(CONVERSATIONS.read_text())
    return [c for c in all_ if "models" not in c or model_id in c["models"]]
