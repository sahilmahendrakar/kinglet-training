"""Pickers: every model that can be scored by kinglet.evaluate, as "name": "module:Class".

The off-the-shelf models here are the starting point of the post (none has seen the training data).
"""
import importlib

REGISTRY = {
    "rules": "kinglet.models.rules:RulesPicker",                         # a keyword baseline, no model
    # embeddings: similarity between the words and each option
    "embed-minilm": "kinglet.models.embed:EmbedPicker",
    # cross-encoder rerankers: one score per (words, option) pair
    "ce-minilm-l6": "kinglet.models.ce_minilm:CEMiniLMPicker",
    "gte-reranker-modernbert": "kinglet.models.gte_modernbert:GTEModernBertPicker",
    "bge-reranker-v2-m3": "kinglet.models.bge_v2_m3:BGEv2M3Picker",
    # decision models: read the whole option list, one softmax over the options
    "laya": "kinglet.models.laya:LayaPicker",
    "d1-omni-600m": "kinglet.models.d1_omni:D1OmniPicker",
    "d1-3b": "kinglet.models.d1_3b:D1ThreeBPicker",                      # needs a GPU
    "d1-2b": "kinglet.models.d1_2b:D1TwoBPicker",                        # needs a GPU
    # an instruct LLM that answers with the letter of an option
    "qwen3.5-4b-letters": "kinglet.models.qwen35_4b:Qwen35_4BPicker",    # needs a GPU
}


# The trained gate: "bienc@<run or checkpoint folder>", e.g. "bienc@runs/gate" (kinglet.gate).
TRAINED_FAMILIES = ("bienc",)
# The trained action model: "<base>@<run or adapter folder>", e.g. "d1-2b@runs/action": the base model with
# a LoRA adapter from kinglet.action. d1-tiny is the random stand-in of the tests.
POSTTRAINED_BASES = ("d1-2b", "d1-omni-600m", "d1-tiny")


def is_posttrained(name: str) -> bool:
    base, at, path = name.partition("@")
    return bool(at) and base in POSTTRAINED_BASES and bool(path)


def is_trained(name: str) -> bool:
    """A trained checkpoint: a kinglet.gate family or a kinglet.action adapter."""
    fam, at, path = name.partition("@")
    return bool(at) and bool(path) and (fam in TRAINED_FAMILIES or fam in POSTTRAINED_BASES)


def valid_name(name: str) -> bool:
    return name in REGISTRY or is_trained(name)


def result_stem(name: str) -> str:
    """File-name-safe label for result files (registry names are returned unchanged)."""
    if not is_trained(name):
        return name
    fam, _, path = name.partition("@")
    if is_posttrained(name):
        from kinglet.action.model import label as pt_label
        return pt_label(fam, path)
    from kinglet.gate.pickers import label
    return label(fam, path)


def make(name: str, **kw):
    if is_posttrained(name):
        from kinglet.action.model import load_posttrained_picker
        base, _, path = name.partition("@")
        return load_posttrained_picker(base, path, **kw)
    if is_trained(name):
        from kinglet.gate.pickers import load_picker
        fam, _, path = name.partition("@")
        return load_picker(fam, path, **kw)
    mod, cls = REGISTRY[name].split(":")
    return getattr(importlib.import_module(mod), cls)(**kw)
