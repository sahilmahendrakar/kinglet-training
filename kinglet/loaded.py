"""The two trained models behind the small interface kinglet.streaming uses: score(...) -> a row.

A row holds the best candidate and its score, the runner-up's score and the scores of the three fixed
answers; the gate's row also has the shortlist. Both models read the pending words of the step alone, as
they were trained.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, replace

from .schema import SPECIALS, Context

QUERY = "heard"


@dataclass
class _Probe:
    """What a picker reads from a Moment (screen and pending words) and nothing else."""
    context: Context
    pending: str

    def option_ids(self) -> list[str]:
        return [c.id for c in self.context.candidates] + list(SPECIALS)


def row_from_scores(scores: dict[str, float], candidate_ids: list[str]) -> dict:
    """Ties go to the earlier candidate in screen order, as in kinglet.evaluate."""
    cs = sorted(candidate_ids, key=lambda c: -scores[c])
    return {"best_cand": cs[0] if cs else None, "best_cand_score": scores[cs[0]] if cs else None,
            "second_cand_score": scores[cs[1]] if len(cs) > 1 else None,
            "fixed": {s: scores[s] for s in SPECIALS}}


class GateModel:
    """The gate decision model: every candidate of the screen is embedded once, each word costs one query.
    The embedded candidates of the last few screens are kept (a context id must name one screen)."""
    SCREENS = 64

    def __init__(self, path: str, device: str = "cpu", k: int = 32):
        os.environ["KINGLET_QUERY"] = QUERY
        from .gate.pickers import load_picker
        self.picker, self.k = load_picker("bienc", path, device=device), k

    def score(self, context: Context, pending: str) -> dict:
        scores = self.picker.score(_Probe(context, pending))
        cache = self.picker._screens
        while len(cache) > self.SCREENS:
            cache.pop(next(iter(cache)))         # the oldest one
        ids = [c.id for c in context.candidates]
        order = sorted(range(len(ids)), key=lambda i: (-scores[ids[i]], i))
        return {**row_from_scores(scores, ids), "shortlist": [ids[i] for i in order[:self.k]]}


class ActionModel:
    """The action decision model on the shortlisted candidates, in screen order."""

    def __init__(self, path: str, base: str = "d1-2b", device: str = "cuda"):
        os.environ["KINGLET_QUERY"] = QUERY
        from .action.model import load_posttrained_picker
        self.picker = load_posttrained_picker(base, path, device=device)
        self.picker.load()

    def score(self, context: Context, pending: str, shortlist: list[str]) -> dict:
        keep = set(shortlist)
        context = replace(context, candidates=[c for c in context.candidates if c.id in keep])
        return row_from_scores(self.picker.score(_Probe(context, pending)), [c.id for c in context.candidates])
