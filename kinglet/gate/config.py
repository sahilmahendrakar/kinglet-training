"""Run configuration: one YAML per run, merged strictly onto the family's defaults.

Strict means: a key that is not in the defaults is an error (a typo must not silently
leave a default in place), and a value whose type differs from the default's is an
error (except int where a float is expected, and null where the default is null).
"""
from __future__ import annotations

import copy
from typing import Any

import yaml

COMMON: dict[str, Any] = {
    "family": None,                 # bienc (see families.families)
    "seed": 13,
    "device": "cpu",                # overridden by --device
    "encoder": {
        "name": "sentence-transformers/all-MiniLM-L6-v2",   # HF repo, or "tiny-random" (tests)
        "revision": None,
        "pooling": "mean",          # mean (all-MiniLM-L6-v2) | cls
        "max_option_tokens": 24,
        "max_query_tokens": 40,
        "freeze": False,            # ablation: frozen pretrained encoder, only the head trains
        "gradient_checkpointing": False,
        "option_chunk": 0,          # encode unique option texts in chunks of this many (0 = one pass)
        "tiny": {"hidden": 32, "layers": 2, "heads": 2, "intermediate": 64},   # only for tiny-random
    },
    "data": {
        "train": [],                # folders with contexts.jsonl + commands.jsonl, combined
        "test": [],                 # never trained on, never used for selection (guard)
        "dev_frac": 0.1,            # share of commands held out as dev (by command)
        "dev_context_frac": 0.0,    # optional: hold out whole contexts (commands touching them -> dev)
        "dev_contexts": [],         # optional: explicit context ids to hold out
        "split_seed": 13,
        "max_train_commands": 0,    # learning curves: keep this many train commands (0 = all), after the
                                    # dev split, seeded and stratified by the screen of each command's first step
        "allow_test_context_overlap": False,   # refuse to train on a screen that is in a test set
        "near_dup_threshold": 0.8,  # token-set Jaccard for the leakage report
    },
    "train": {
        "max_steps": 600,
        "lr_encoder": 3.0e-5,
        "lr_head": 1.0e-3,
        "weight_decay": 0.01,
        "warmup_steps": 50,
        "grad_clip": 1.0,
        "contexts_per_batch": 2,    # groups per batch; a group = one screen + its moments
        "moments_per_context": 16,
        "eval_every": 100,
        "eval_at_start": True,      # dev metrics of the untrained model (step 0); step 0 can win "best"
        "log_every": 10,
        "amp": "bf16",              # bf16 | off. Used on cuda only (CPU and mps always fp32).
        "select_metric": "dev_loss",   # dev_loss (min) | any key of the dev report (max)
        "final_weight": 1.0,        # loss weight of last-word moments (others 1.0)
        "num_threads": 0,           # torch CPU threads (0 = torch default)
    },
    "augment": {
        "enabled": True,
        "candidate_keep_min": 0.6,  # per group keep each non-gold candidate with p ~ U(keep_min, 1)
        "shuffle": True,
        "state_drop_window_p": 0.3,  # drop window title / focus from the state text (screens often lack them)
    },
    "distill": {
        "enabled": False,
        "teacher_scores": [],       # <model>.scores.jsonl files from `kinglet.evaluate --save-scores`
        "weight": 0.5,              # x mean T^2 KL over the distilled moments (not over the whole batch)
        "temperature": 1.0,         # d1-2b's softmax over the candidates is already soft
        "acting_only": True,        # only moments whose gold includes a candidate (fire_at .. last word)
        "fixed_answers": False,     # wait / hand off / none inside the KL (an untrained teacher's are unreliable)
    },
    "model": {},                    # family-specific, see families.<family>.DEFAULTS
}


def _merge(base: Any, over: Any, path: str) -> Any:
    if isinstance(base, dict):
        if not isinstance(over, dict):
            raise ValueError(f"config {path or '<root>'}: expected a mapping, got {over!r}")
        out = copy.deepcopy(base)
        for k, v in over.items():
            if k not in base:
                raise ValueError(f"config: unknown key {path + '.' + k if path else k!r} "
                                 f"(known: {sorted(base)})")
            out[k] = _merge(base[k], v, f"{path}.{k}" if path else k)
        return out
    if base is None or over is None:
        return over
    if isinstance(base, bool) != isinstance(over, bool):
        raise ValueError(f"config {path}: expected {type(base).__name__}, got {over!r}")
    if isinstance(base, float) and isinstance(over, int):
        return float(over)
    if not isinstance(over, type(base)):
        raise ValueError(f"config {path}: expected {type(base).__name__}, got {over!r}")
    return over


def defaults_for(family: str) -> dict:
    from .families import get_family
    fam = get_family(family)
    d = copy.deepcopy(COMMON)
    d["family"] = family
    d["model"] = copy.deepcopy(fam.DEFAULTS)
    return _merge(d, fam.COMMON_OVERRIDES, "")


def resolve(raw: dict) -> dict:
    if "family" not in raw:
        raise ValueError("config: 'family' is required")
    return _merge(defaults_for(raw["family"]), raw, "")


def parse_override(s: str) -> tuple[list[str], Any]:
    """'train.max_steps=200' -> (['train', 'max_steps'], 200). The value is parsed as YAML."""
    key, eq, val = s.partition("=")
    if not eq or not key:
        raise ValueError(f"--set expects key.path=value, got {s!r}")
    return key.split("."), yaml.safe_load(val)


def apply_overrides(raw: dict, overrides: list[str]) -> dict:
    raw = copy.deepcopy(raw)
    for s in overrides:
        keys, val = parse_override(s)
        d = raw
        for k in keys[:-1]:
            d = d.setdefault(k, {})
        d[keys[-1]] = val
    return raw


def load(path: str, overrides: list[str] | None = None) -> dict:
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    return resolve(apply_overrides(raw, overrides or []))


def dump(cfg: dict, path: str) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
