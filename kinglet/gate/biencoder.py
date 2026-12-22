"""Fine-tuned bi-encoder: pooled cosine with a learned temperature over the whole screen.

The fixed answers are their schema.SPECIAL_TEXT sentences, embedded like any option, so
at step 0 this is the untrained `embed-minilm` baseline run on the heard words (same
encoder, same mean pooling, same texts; options are cut at max_option_tokens, where
sentence-transformers would keep up to 256 tokens). Loss: the shared multi-positive softmax
over [all candidates, wait, hand off, none] (= multi-positive InfoNCE over the screen).
It is also the "trained shortlist": its candidate scores rank the whole screen.
"""
from __future__ import annotations

import math
import time

import torch
import torch.nn.functional as F
from torch import nn

from ..models.base import Picker
from ..schema import SPECIAL_TEXT, SPECIALS, Moment
from .data import View
from .encoder import TextEncoder, count
from .families import Family, Output, Scored


class BiEncoderModel(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        self.encoder = TextEncoder(cfg["encoder"], cfg["seed"])
        self.log_scale = nn.Parameter(torch.tensor(math.log(1.0 / cfg["model"]["init_temperature"])))

    def embed(self, texts: list[str], max_len: int) -> torch.Tensor:
        _, pooled, _ = self.encoder.encode_texts(texts, max_len, self.cfg["encoder"]["option_chunk"])
        return F.normalize(pooled, dim=-1)

    def scale(self) -> torch.Tensor:
        return self.log_scale.clamp(max=math.log(100.0)).exp()


def option_texts(cands) -> list[str]:
    return [c.render() for c in cands] + [SPECIAL_TEXT[s] for s in SPECIALS]


class BiEncoderFamily(Family):
    name = "bienc"
    DEFAULTS = {"init_temperature": 0.05}

    def build(self):
        return BiEncoderModel(self.cfg)

    def encoder_params(self, model):
        return list(model.encoder.parameters())

    def forward(self, model: BiEncoderModel, views: list[View], train: bool) -> Output:
        max_opt = self.cfg["encoder"]["max_option_tokens"]
        texts: dict[str, int] = {}
        for v in views:
            for t in option_texts(v.context.candidates):
                texts.setdefault(t, len(texts))
        opt = model.embed(list(texts), max_opt)
        moments = [m for v in views for m in v.moments]
        q = model.embed([m.pending for m in moments], self.cfg["encoder"]["max_query_tokens"])
        out, row0 = [], 0
        for v in views:
            idx = torch.tensor([texts[t] for t in option_texts(v.context.candidates)], device=opt.device)
            B = len(v.moments)
            logits = model.scale() * (q[row0:row0 + B] @ opt[idx].T)
            out.append(Scored(logits, v.option_ids, v.moments))
            row0 += B
        return Output(out, None, {"temperature": float(1.0 / model.scale().detach())})

    def make_picker(self, model, device, name):
        return BiEncoderPickerAdapter(model, device, name)


class BiEncoderPickerAdapter(Picker):
    """Option vectors cached per screen in warm(); per decision: embed the pending words + dot."""
    calibrated = False

    def __init__(self, model: BiEncoderModel, device: str, name: str):
        self.model, self.device, self.name = model.eval(), device, name
        self._screens: dict[str, tuple[dict[str, int], torch.Tensor]] = {}
        self.screen_ms: list[float] = []
        self.lazy_screens = 0

    @torch.no_grad()
    def _encode_screen(self, ctx):
        t0 = time.perf_counter()
        ids = [c.id for c in ctx.candidates] + list(SPECIALS)
        vec = self.model.embed(option_texts(ctx.candidates), self.model.cfg["encoder"]["max_option_tokens"])
        self.screen_ms.append((time.perf_counter() - t0) * 1000)
        self._screens[ctx.id] = ({o: i for i, o in enumerate(ids)}, vec)

    def warm(self, contexts) -> None:
        for ctx in contexts:
            self._encode_screen(ctx)

    @torch.no_grad()
    def score(self, moment: Moment) -> dict[str, float]:
        if moment.context.id not in self._screens:
            self.lazy_screens += 1
            self._encode_screen(moment.context)
        pos, vec = self._screens[moment.context.id]
        ids = moment.option_ids()
        missing = [o for o in ids if o not in pos]
        if missing:
            raise KeyError(f"candidates {missing[:3]} are not in the cached screen {moment.context.id}")
        sel = vec[torch.tensor([pos[o] for o in ids], device=vec.device)]
        q = self.model.embed([moment.pending], self.model.cfg["encoder"]["max_query_tokens"])
        s = (self.model.scale() * (q @ sel.T))[0].float().tolist()
        return dict(zip(ids, s))

    def info(self) -> dict:
        ms = sorted(self.screen_ms)
        return {"family": "bienc", "encoder": self.model.cfg["encoder"]["name"],
                "params_m": round(count(self.model) / 1e6, 2), "device": self.device,
                "temperature": round(float(1.0 / self.model.scale().detach()), 4),
                "per_decision": "query embedding + dot product against the cached screen",
                "screen_encode_ms": {"n_screens": len(ms), "p50": round(ms[len(ms) // 2], 2) if ms else None,
                                     "mean": round(sum(ms) / len(ms), 2) if ms else None},
                "lazy_screen_encodes": self.lazy_screens,
                "encoder_frozen": self.model.cfg["encoder"]["freeze"]}
