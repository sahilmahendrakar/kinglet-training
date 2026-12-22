"""Recorded multi-step decisions (kinglet.multistep.record rows) as training examples for the action model.

One example per decision: the goal state, the goal question, and the options shown (every element and key of
the screen, plus the gate's top `k_rest` of the other candidates for the goal's words; training rows also
force the right answer in). The loss is the one-step loss (kinglet.action.model.example_loss) with every
option in it.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, replace

from ..action.model import Example
from . import prompt as P
from . import record as R


@dataclass
class GoalItem:
    """Stands in for a Moment in the trainer (it reads .id for messages)."""
    id: str
    row: dict


def load_rows(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def load_contexts(path: str) -> dict:
    out = {}
    with open(path) as f:
        for l in f:
            if l.strip():
                c = R.context_from(json.loads(l))
                out[c.id] = c
    return out


def shown_ids(ctx, goal: str, gate=None, k_rest: int = 24, force: str | None = None, seed: str = "") -> list[str]:
    always = [c.id for c in ctx.candidates if c.kind in ("element", "key")]
    rest = [c for c in ctx.candidates if c.kind not in ("element", "key")]
    if gate is not None and rest:
        row = gate.score(replace(ctx, candidates=rest), goal)
        picked = list(row.get("shortlist", []))[:k_rest]
    else:
        ids = [c.id for c in rest]
        random.Random(seed).shuffle(ids)
        picked = ids[:k_rest]
    keep = set(always) | set(picked)
    if force and not force.startswith("@"):
        keep.add(force)
    return [c.id for c in ctx.candidates if c.id in keep]


THOUGHT = False       # set by the trainer from goal.thought: steps after the first read the teacher's reason


def thinks(row: dict) -> bool:
    """A thought before this pick: only with goal.thought, never on a task's first step (so the first action
    stays as fast as a one-step command), and only where the teacher wrote a reason."""
    return THOUGHT and bool(row.get("history")) and bool(P.clean_thought(row.get("thought", "")))


def build(item: GoalItem, ctx, shown: list[str], shuffle_seed: str | None = None) -> Example:
    row = item.row
    ctx = P.with_keys(ctx)
    keep = set(shown) | {c.id for c in ctx.candidates if c.kind == "key"}
    cands = [c for c in ctx.candidates if c.id in keep]
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(cands)
    sub = replace(ctx, candidates=cands)
    state, q, opts = P.request(row["goal"], row["history"], sub)
    texts = list(q["criteria"])
    by_text: dict[str, list[str]] = {t: [] for t in texts}
    for oid, t in opts:
        by_text[t].append(oid)
    ids = [by_text[t] for t in texts]
    gold = [row["gold"] in g for g in ids]
    if not any(gold):
        raise ValueError(f"{item.id}: gold {row['gold']!r} not among the options shown")
    thought = None
    if thinks(row):
        thought = (P.thought_prompt(state, texts), P.clean_thought(row["thought"]))
        state = P.with_thought(state, row["thought"])
    ex = Example(item, state, q, ids, gold, [True] * len(ids))
    ex.thought = thought            # (prompt, target) for the trainer's writing loss; None: no thought here
    return ex
