"""Checkpoints: a folder with model.pt (state dict), config.yaml (resolved run config) and
meta.json; `last/` also holds train_state.pt (optimiser, step, best-so-far) for resuming.
Folders are written to a temporary name and renamed, so a killed run never leaves half a
checkpoint behind."""
from __future__ import annotations

import json
import os
import shutil

import torch

from . import config as C


def save(path: str, cfg: dict, model: torch.nn.Module, meta: dict, train_state: dict | None = None) -> None:
    tmp = path.rstrip("/") + ".tmp"
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)
    torch.save(model.state_dict(), os.path.join(tmp, "model.pt"))
    C.dump(cfg, os.path.join(tmp, "config.yaml"))
    with open(os.path.join(tmp, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    if train_state is not None:
        torch.save(train_state, os.path.join(tmp, "train_state.pt"))
    old = path.rstrip("/") + ".old"
    if os.path.exists(path):
        os.rename(path, old)
    os.rename(tmp, path)
    if os.path.exists(old):
        shutil.rmtree(old)


def resolve_dir(path: str) -> str:
    """A checkpoint folder, or a run folder (-> its best/)."""
    if os.path.exists(os.path.join(path, "model.pt")):
        return path
    best = os.path.join(path, "best")
    if os.path.exists(os.path.join(best, "model.pt")):
        return best
    raise FileNotFoundError(f"no checkpoint at {path!r} (expected model.pt there or in {best!r})")


def load(path: str) -> tuple[dict, dict, dict]:
    """(config, state dict, meta) of a checkpoint folder or run folder."""
    d = resolve_dir(path)
    import yaml
    with open(os.path.join(d, "config.yaml")) as f:
        cfg = C.resolve(yaml.safe_load(f))
    state = torch.load(os.path.join(d, "model.pt"), map_location="cpu", weights_only=True)
    with open(os.path.join(d, "meta.json")) as f:
        meta = json.load(f)
    return cfg, state, meta


def build_from(path: str, device: str = "cpu"):
    """(family instance, model in eval mode on device, config, meta)."""
    from .families import get_family
    cfg, state, meta = load(path)
    fam = get_family(cfg["family"])(cfg)
    model = fam.build()
    model.load_state_dict(state, strict=True)
    return fam, model.to(device).eval(), cfg, meta
