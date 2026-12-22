"""Dev-time evaluation with the same definitions as kinglet.evaluate."""
from __future__ import annotations

import torch

from .. import evaluate as ev
from ..metrics import report
from ..schema import NOT_YET
from .data import BatchPlan, make_view
from .losses import multi_positive_nll


class DevSet:
    """Dev moments plus their (fixed) shortlist, computed once per run."""

    def __init__(self, moments, prefilter: str | None, device: str):
        self.moments = moments
        self.contexts = list({m.context.id: m.context for m in moments}.values())
        self.reduced, self.has_gold, _, self.sl_info = ev.shortlist_all(
            prefilter, moments, "cpu" if device == "mps" else device)


def harness_metrics(picker, devset: DevSet) -> dict:
    picker.warm(devset.contexts)
    decisions = ev.run(picker, devset.reduced, has_gold=devset.has_gold)
    rep = report(decisions)
    # steps whose answer is a candidate, at their last word (a gold cut by the shortlist counts as missed)
    cand = [d for d in decisions if d.moment.is_final and d.moment.step_gold.type == "candidate"]
    return {
        "cand_top1_last_word": (round(sum(d.detail["gold_rank"] == 1 for d in cand) / len(cand), 4) if cand else None),
        "step_right_first_time": rep["step_right_first_time"],
        "wrong_fire_rate": rep["wrong_fire_rate"],
        "command_success": rep["command_success"],
        "moment_accuracy": rep["moment_accuracy"],
        "early_right_rate": rep["early_right_rate"],
        "chose_wait_share": round(sum(d.choice == NOT_YET for d in decisions) / len(decisions), 4),
        "final_errors": rep["final_errors"],
        "latency_ms_p50": rep["latency_ms"]["p50"],
        "n_moments": rep["n_moments"], "n_steps": rep["n_steps"], "n_commands": rep["n_commands"],
        "shortlist": devset.sl_info,
    }


@torch.no_grad()
def dev_loss(family, model, moments, mpc: int, cpb: int, final_weight: float) -> float:
    """Mean per-moment decision loss on dev (no augmentation, model in eval mode)."""
    plan = BatchPlan(moments, mpc, cpb, seed=0, shuffle=False)
    tot = n = 0.0
    for groups in plan.all_batches():
        views = [make_view(moments[g.moment_idx[0]].context, [moments[i] for i in g.moment_idx], None, None)
                 for g in groups]
        out = family.forward(model, views, train=False)
        for s in out.scored:
            gold = torch.tensor([[o in set(m.gold_ids) for o in s.option_ids] for m in s.moments],
                                device=s.logits.device)
            w = torch.tensor([final_weight if m.is_final else 1.0 for m in s.moments], device=s.logits.device)
            tot += float((multi_positive_nll(s.logits, gold) * w).sum())
            n += float(w.sum())
    return tot / n if n else float("nan")
