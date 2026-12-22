"""The trained gate as a picker for kinglet.evaluate: `--models bienc@runs/gate`.

The path is a run folder (its best/ checkpoint is used) or a checkpoint folder. The gate reads the
pending words alone; if KINGLET_QUERY is set to anything but "heard" loading refuses, rather than
silently reading a different input than it was trained on.
"""
from __future__ import annotations

import os

from .checkpoint import build_from, resolve_dir


def label(family: str, path: str) -> str:
    """File-name-safe model label: <family>-<run folder>[-<checkpoint>] (best is implied)."""
    d = os.path.normpath(path)
    base = os.path.basename(d)
    if base in ("best", "last"):
        run = os.path.basename(os.path.dirname(d))
        return f"{family}-{run}" + ("" if base == "best" else f"-{base}")
    return f"{family}-{base}"


def load_picker(family: str, path: str, device: str = "cpu"):
    from ..models._common import resolve_device
    q = os.environ.get("KINGLET_QUERY")
    if q and q != "heard":
        raise ValueError(f"{family}@{path}: trained on the pending words alone; run evaluate with "
                         f"--query heard (KINGLET_QUERY is {q!r})")
    device = resolve_device(device)
    fam, model, cfg, meta = build_from(path, device)
    if cfg["family"] != family:
        raise ValueError(f"{path} holds a {cfg['family']!r} checkpoint, not {family!r}")
    p = fam.make_picker(model, device, label(family, path))
    base_info = p.info

    def info():
        d = base_info()
        d.update({"checkpoint": resolve_dir(path), "checkpoint_step": meta.get("step"),
                  "selected_by": meta.get("selected_by")})
        return d
    p.info = info
    return p
