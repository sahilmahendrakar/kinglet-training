"""The loss of both models, and the optional distillation term.

The decision at a moment is one softmax over [candidates..., wait, hand off, none]. The
gold at a moment is a SET (schema.expand: e.g. {right candidate, wait} between fire_at and
the last word, {wait, hand off} early in a hand-off step), so the loss is the negative log
of the total probability of the acceptable set:

    loss = -log sum_{o in gold} p(o) = logsumexp(all logits) - logsumexp(gold logits)
"""
from __future__ import annotations

import json
import math

import torch

from ..schema import SPECIALS


def multi_positive_nll(logits: torch.Tensor, gold: torch.Tensor) -> torch.Tensor:
    """Per-row loss. logits (B, K) float, gold (B, K) bool with at least one True per row."""
    if logits.shape != gold.shape:
        raise ValueError(f"logits {tuple(logits.shape)} vs gold mask {tuple(gold.shape)}")
    if not bool(gold.any(dim=1).all()):
        raise ValueError("a row has no acceptable option")
    logits = logits.float()
    neg = torch.finfo(logits.dtype).min
    return torch.logsumexp(logits, 1) - torch.logsumexp(logits.masked_fill(~gold, neg), 1)


def distill_kl(logits: torch.Tensor, teacher: torch.Tensor, support: torch.Tensor,
               temperature: float) -> torch.Tensor:
    """Per-row T^2 * KL(teacher || student), both restricted to `support` and renormalised.

    support (B, K) bool marks options the teacher scored that are also in the student's view
    (a teacher run behind a shortlist scored only the shortlist). Rows with fewer than two
    supported options carry no information and give 0.
    """
    if not (logits.shape == teacher.shape == support.shape):
        raise ValueError("distill_kl: shapes differ")
    neg = -1e9          # finite: finfo.min / T can overflow to -inf and give inf - inf
    T = float(temperature)
    if T <= 0:
        raise ValueError("distill temperature must be > 0")
    s = torch.log_softmax(logits.float().masked_fill(~support, neg) / T, 1)
    t = torch.log_softmax(teacher.float().masked_fill(~support, neg) / T, 1)
    pt = t.exp() * support
    kl = (pt * (t - s)).masked_fill(~support, 0.0).sum(1) * T * T
    return torch.where(support.sum(1) >= 2, kl, torch.zeros_like(kl))


PROB_FLOOR = 1e-12      # log of a teacher probability of 0 (bf16 underflow) stays finite


class TeacherScores:
    """Per-moment teacher LOG-scores: {moment id: {option id: logit or log-probability}}.

    Files are `<model>.scores.jsonl` written by `python -m kinglet.evaluate --save-scores`
    (one row {"id": moment id, "scores": {option id: score}}). A row marked
    `"probs": true` (a calibrated picker such as d1-2b, whose scores are its own softmax)
    holds probabilities; they are stored as log(max(p, PROB_FLOOR)) so that a softmax over
    them gives the teacher's distribution back. Other rows are logits, kept as they are.
    Several files may be given; a moment id that occurs twice is an error.
    """

    def __init__(self, paths: list[str]):
        self.by_id: dict[str, dict[str, float]] = {}
        for p in paths:
            with open(p) as f:
                for i, line in enumerate(f, 1):
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    if "id" not in r or "scores" not in r:
                        raise ValueError(f"{p}:{i}: expected keys id and scores")
                    if r["id"] in self.by_id:
                        raise ValueError(f"{p}:{i}: moment {r['id']} already has teacher scores")
                    if any(v is None for v in r["scores"].values()):
                        raise ValueError(f"{p}:{i}: a score is null (NaN or inf in the teacher run)")
                    if r.get("probs"):
                        self.by_id[r["id"]] = {k: math.log(max(float(v), PROB_FLOOR))
                                               for k, v in r["scores"].items()}
                    else:
                        self.by_id[r["id"]] = {k: float(v) for k, v in r["scores"].items()}
        if not self.by_id:
            raise ValueError(f"no teacher scores in {paths}")

    def __contains__(self, moment_id: str) -> bool:
        return moment_id in self.by_id

    def rows(self, moment_ids: list[str], option_ids: list[str],
             fixed_answers: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        """(teacher log-scores B x K, support B x K) aligned to `option_ids`.

        fixed_answers=False leaves wait / hand off / none out of the support, so the KL only
        shapes the ranking among candidates."""
        t = torch.zeros(len(moment_ids), len(option_ids))
        sup = torch.zeros(len(moment_ids), len(option_ids), dtype=torch.bool)
        for i, mid in enumerate(moment_ids):
            sc = self.by_id.get(mid)
            if not sc:
                continue
            for j, o in enumerate(option_ids):
                if o in sc and (fixed_answers or o not in SPECIALS):
                    t[i, j] = sc[o]
                    sup[i, j] = True
        return t, sup


def distill_moment(m, teacher: TeacherScores, acting_only: bool) -> bool:
    """Does this moment get the distillation term? It needs teacher scores, and with
    `acting_only` its gold must include a candidate (from fire_at to the last word of a
    candidate step): before fire_at the label says wait whatever the ranking, and on
    hand-off / none steps no candidate is right, so the teacher's ranking teaches nothing
    the decision needs."""
    if m.id not in teacher:
        return False
    return not acting_only or any(g not in SPECIALS for g in m.gold_ids)
