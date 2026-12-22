"""Practice runs on disk, and the training rows made from them.

An episode file (episodes.jsonl) holds one line per run:

    {"task_id", "goal", "app", "split", "chooser", "status", "judge": {"ok", "why"}, "seconds",
     "steps": [{"context_id", "shown", "history", "answer", "values", "status", "reason", "why", "ms", "label"}]}

and contexts.jsonl one line per screen read during the runs (schema.Context as a dict; ids unique). Screens
are text only (the candidates as the model reads them); screenshots are never written.

`training_rows(...)` turns the episodes the judge accepted into one decision per step: (goal, history,
context restricted to what the student would be shown, gold answer), plus a final @done row on the screen
after the last action when the run ended done.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict

from ..schema import Candidate, Context


def context_dict(ctx: Context) -> dict:
    return asdict(ctx)


def context_from(d: dict) -> Context:
    d = dict(d)
    d["candidates"] = [Candidate(**c) for c in d.get("candidates", [])]
    return Context(**d)


class Recorder:
    def __init__(self, folder: str):
        self.folder = folder
        os.makedirs(folder, exist_ok=True)
        self.ep_path = os.path.join(folder, "episodes.jsonl")
        self.ctx_path = os.path.join(folder, "contexts.jsonl")
        self.seen: set[str] = set()
        if os.path.exists(self.ctx_path):
            with open(self.ctx_path) as f:
                self.seen = {json.loads(l)["id"] for l in f if l.strip()}

    def done_ids(self) -> set[tuple[str, str]]:
        if not os.path.exists(self.ep_path):
            return set()
        with open(self.ep_path) as f:
            return {(json.loads(l)["task_id"], json.loads(l).get("chooser", "")) for l in f if l.strip()}

    def write(self, task: dict, chooser: str, outcome, judge: dict | None = None, extra: dict | None = None) -> dict:
        with open(self.ctx_path, "a") as f:
            for s in outcome.steps:
                if s.context.id not in self.seen:
                    self.seen.add(s.context.id)
                    f.write(json.dumps(context_dict(s.context), ensure_ascii=False) + "\n")
        ep = {"task_id": task["id"], "goal": outcome.goal, "app": task.get("app", ""), "split": task.get("split", ""),
              "chooser": chooser, "status": outcome.status, "text": outcome.text, "judge": judge or {},
              "seconds": outcome.seconds, "actions": outcome.actions,
              "steps": [{"context_id": s.context.id, "shown": s.shown, "history": s.history,
                         "answer": s.choice.answer, "values": s.choice.values, "p": s.choice.p,
                         "status": s.status, "reason": s.reason, "why": s.choice.why, "ms": s.choice.ms,
                         **({"label": s.choice.label} if s.choice.label else {})}
                        for s in outcome.steps]}
        if extra:
            ep.update(extra)
        with open(self.ep_path, "a") as f:
            f.write(json.dumps(ep, ensure_ascii=False) + "\n")
        return ep


def load(folder: str) -> tuple[list[dict], dict[str, Context]]:
    eps, ctxs = [], {}
    with open(os.path.join(folder, "episodes.jsonl")) as f:
        eps = [json.loads(l) for l in f if l.strip()]
    with open(os.path.join(folder, "contexts.jsonl")) as f:
        for l in f:
            if l.strip():
                c = context_from(json.loads(l))
                ctxs[c.id] = c
    return eps, ctxs


def accepted(ep: dict) -> bool:
    """A practice run worth learning from: ended done, the judge agrees, and no action failed."""
    return ep["status"] == "done" and bool((ep.get("judge") or {}).get("ok")) and \
        all(s["status"] in ("ok", "done", "wait") for s in ep["steps"])


def label_rows(eps: list[dict], ctxs: dict[str, Context]) -> list[dict]:
    """DAgger rows: every step of a corrected run (DaggerChooser) whose screen the teacher labelled, whatever the
    run's outcome. Gold = the teacher's answer on the screen the student reached; the history is what the student
    did (its own mistakes included), so the model learns to recover and not to stop early."""
    rows = []
    for ep in eps:
        for i, s in enumerate(ep["steps"]):
            lab = s.get("label")
            if not lab or not lab.get("answer") or s["context_id"] not in ctxs:
                continue
            rows.append({"id": f"{ep['task_id']}/d{i}", "task_id": ep["task_id"], "goal": ep["goal"],
                         "history": s["history"], "context_id": s["context_id"], "gold": lab["answer"],
                         "values": lab.get("values"), "thought": lab.get("why") or "", "source": "dagger"})
    return rows


def training_rows(eps: list[dict], ctxs: dict[str, Context], split: str | None = None) -> list[dict]:
    """One row per decision of every accepted episode: {"id", "goal", "history", "context_id", "gold",
    "values"}. `gold` is a candidate id or P.DONE / P.WAIT. Rows keep the teacher's history lines."""
    rows = []
    for ep in eps:
        if split is not None and ep.get("split") != split:
            continue
        if not accepted(ep):
            continue
        for i, s in enumerate(ep["steps"]):
            if s["context_id"] not in ctxs:
                continue
            rows.append({"id": f"{ep['task_id']}/s{i}", "task_id": ep["task_id"], "goal": ep["goal"],
                         "history": s["history"], "context_id": s["context_id"], "gold": s["answer"],
                         "values": s.get("values"), "thought": s.get("why") or ""})
    return rows
