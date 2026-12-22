"""Facts about steps, and command-level outcomes, computed from decision rows.

A decision row is one line of `<model>.decisions.jsonl` (kinglet.evaluate): one model's answer at one
moment. A step is right when the answer at its last word is in the gold. A command succeeds when
every step is right and no candidate was fired wrongly at an earlier word. This is the strict scoring
of the post ("the right action, and no wrong action at any word before it").
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .confirm import CAUGHT
from .schema import NOT_YET, SPECIALS


@dataclass
class StepInfo:
    gold_type: str                       # candidate | handoff | none
    gold_ids: list[str]                  # gold candidate ids (candidate steps)
    kind: str                            # gold candidate kind, or "none" / "handoff"
    tiers: dict[str, str] = field(default_factory=dict)   # candidate id -> tier on the step's screen
    last: bool = True                    # is it the command's last step
    text: str = ""


def step_infos(commands, contexts) -> dict[tuple[str, int], StepInfo]:
    out = {}
    for c in commands:
        for i, s in enumerate(c.steps):
            ctx, g = contexts[s.context_id], s.gold
            kinds = {x.id: x.kind for x in ctx.candidates}
            out[(c.id, i)] = StepInfo(
                gold_type=g.type, gold_ids=list(g.candidate_ids),
                kind=kinds.get(g.candidate_ids[0], "-") if g.type == "candidate" else g.type,
                tiers={x.id: x.tier for x in ctx.candidates}, last=(i == len(c.steps) - 1), text=s.text)
    return out


def last_steps(steps: dict[tuple[str, int], StepInfo]) -> dict[str, int]:
    out: dict[str, int] = {}
    for (cid, i) in steps:
        out[cid] = max(out.get(cid, 0), i)
    return out


def join(small: list[dict], big: list[dict]) -> list[tuple[dict, dict]]:
    """The gate's rows and the action model's rows, paired by moment id."""
    by = {r["id"]: r for r in big}
    miss = [r["id"] for r in small if r["id"] not in by]
    if miss:
        raise ValueError(f"{len(miss)} gate moments have no action-model row, e.g. {miss[:3]}")
    return [(s, by[s["id"]]) for s in small]


# ---------------------------------------------------------------- outcomes

def fired_wrong(r: dict) -> bool:
    """A candidate was executed and it was wrong (an action the confirmation caught was not executed)."""
    return r["choice"] not in SPECIALS and r["choice"] != CAUGHT and not r["ok"]


def command_ok(rows: list[dict]) -> dict[str, bool]:
    """command id -> success, as kinglet.metrics.report counts it."""
    ok: dict[str, bool] = {}
    for r in rows:
        good = r["ok"] if r["final"] else not (fired_wrong(r) or r["choice"] == CAUGHT)
        ok[r["command_id"]] = ok.get(r["command_id"], True) and good
    return ok


def summary(rows: list[dict]) -> dict:
    fin = [r for r in rows if r["final"]]
    waits = [r for r in rows if not r["final"] and NOT_YET in r["gold"]]
    ok = command_ok(rows)
    irreversible = {(r["command_id"], r["step_index"]) for r in rows if fired_wrong(r) and r.get("tier") == "final"}
    return {"commands": len(ok), "command_ok": sum(ok.values()),
            "steps": len(fin), "right_first_time": sum(r["ok"] for r in fin),
            "wait_moments": len(waits), "wrong_fire": sum(fired_wrong(r) for r in waits),
            "wrong_act_last_word": sum(fired_wrong(r) for r in fin),
            "irreversible_wrong_steps": len(irreversible)}
