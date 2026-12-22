"""What the trainer needs from a model. Kinglet's gate is the one family here (bienc, a bi-encoder).

A family turns augmented views of screens (data.View) into scored option lists; the trainer owns the
loss (losses.multi_positive_nll, optional distillation), the optimiser, evaluation and checkpoints. To
try another design, subclass Family and add it to families().
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import nn


@dataclass
class Scored:
    """Logits of some moments over one option list (candidates in view order, then SPECIALS)."""
    logits: torch.Tensor          # (B, K)
    option_ids: list[str]         # K
    moments: list                 # B schema.Moment


@dataclass
class Output:
    scored: list[Scored]
    extra_loss: torch.Tensor | None = None      # already weighted
    logs: dict = field(default_factory=dict)


class Family:
    name = "family"
    DEFAULTS: dict = {}           # the config's `model` section
    COMMON_OVERRIDES: dict = {}   # family-specific changes to the common defaults
    eval_prefilter: str | None = None

    def __init__(self, cfg: dict):
        self.cfg = cfg

    def build(self) -> nn.Module:
        raise NotImplementedError

    def encoder_params(self, model: nn.Module) -> list[nn.Parameter]:
        """Parameters that get lr_encoder (pretrained). Everything else gets lr_head."""
        raise NotImplementedError

    def prepare(self, data, device) -> None:
        """Per-run precompute before training (e.g. shortlists). Default: nothing."""

    def forward(self, model: nn.Module, views: list, train: bool) -> Output:
        raise NotImplementedError

    def make_picker(self, model: nn.Module, device: str, name: str):
        raise NotImplementedError

    def dev_extra(self, model: nn.Module, picker, moments: list) -> dict:
        """Extra dev metrics. Default: none."""
        return {}

    def param_counts(self, model: nn.Module) -> dict:
        enc = {id(p) for p in self.encoder_params(model)}
        n_enc = sum(p.numel() for p in model.parameters() if id(p) in enc)
        n_all = sum(p.numel() for p in model.parameters())
        return {"encoder": n_enc, "head": n_all - n_enc, "total": n_all}


def families() -> dict[str, type[Family]]:
    """name -> Family class. Imported here (not at module top) because biencoder imports this module."""
    from .biencoder import BiEncoderFamily
    return {f.name: f for f in (BiEncoderFamily,)}


def get_family(name: str) -> type[Family]:
    fams = families()
    if name not in fams:
        raise ValueError(f"unknown model family {name!r}; use one of {sorted(fams)}")
    return fams[name]
