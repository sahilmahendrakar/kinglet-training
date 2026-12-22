"""Earliness: does the system act on its own, mid-sentence, as soon as the action is clear?

Whole-command success with end signals (end of speech, a connective) hides this, so it is measured on
the system's OWN decisions: what fires while the person is still talking (kinglet.system.rows with
own=True).

Per step whose gold is a candidate, in speaking order:

  earliest   the first word at which acting is right (the first moment whose gold holds a candidate:
             Step.fire_at, Step.also_at; usually the step's last word)
  own_right  the first candidate the system fires on its own is right;
             words_late = its word minus `earliest` (0 = acted the moment the action was clear)
  own_wrong  the first candidate it fires on its own is wrong (before or at the last word)
  waited     it never fires on its own: it needs an end signal (one word late at a connective,
             a pause at end of speech)

For none / hand-off steps: `fired` when a candidate is fired on its own (always wrong). An abstain
(@none / @handoff) is not a fire.
"""
from __future__ import annotations

from collections import defaultdict

from .schema import SPECIALS


def _is_cand(x: str) -> bool:
    return x not in SPECIALS


def step_timing(rows: list[dict], accept: dict | None = None) -> dict[tuple[str, int], dict]:
    """(command id, step index) -> timing record of the system's own decisions on that step.

    `accept` (optional, sensitivity analyses only; labels are not changed): (command id, step
    index) -> (word, [candidate ids]): from that word on, firing one of those ids also counts as
    right, and on time when it is before the labelled earliest word (words_late 0).

    Added fields (no existing one changed): "fired" (the first fired candidate) and, for own_wrong,
    "wrong_kind": "early_gold" (a gold candidate of the step's last word, fired before the labels
    allow it) or "other"."""
    by: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for r in rows:
        by[(r["command_id"], r["step_index"])].append(r)
    out = {}
    for key, rs in by.items():
        rs = sorted(rs, key=lambda r: r["word_index"])
        last = rs[-1]
        cand_step = any(_is_cand(g) for g in last["gold"])
        fired = next((r for r in rs if _is_cand(r["choice"])), None)
        acc = (accept or {}).get(key)

        def right(r):
            return bool(r["ok"]) or (acc is not None and r["word_index"] >= acc[0] and r["choice"] in acc[1])
        rec = {"candidate_step": cand_step, "n_words": last["word_index"],
               "fired_at": fired["word_index"] if fired else None,
               "fired_ok": right(fired) if fired else None,
               "tier": fired.get("tier") if fired else None,
               "fired": fired["choice"] if fired else None}
        if cand_step:
            earliest = next(r["word_index"] for r in rs if any(_is_cand(g) for g in r["gold"]))
            rec["earliest"] = earliest
            if fired is None:
                rec["outcome"] = "waited"
            elif right(fired):
                rec["outcome"] = "own_right"
                rec["words_late"] = max(0, fired["word_index"] - earliest)
            else:
                rec["outcome"] = "own_wrong"
                rec["wrong_kind"] = "early_gold" if fired["choice"] in last["gold"] else "other"
        else:
            rec["outcome"] = "fired" if fired else "quiet"
        out[key] = rec
    return out


def summary(rows: list[dict], accept: dict | None = None) -> dict:
    """Counts over steps. Rates to report: own_right / candidate_steps (acted right on its own),
    on_time / candidate_steps (at the earliest right word), waited / candidate_steps (needs an
    end signal), own_wrong / candidate_steps and fired_on_abstain_steps (wrong actions on its own)."""
    t = step_timing(rows, accept)
    c = [v for v in t.values() if v["candidate_step"]]
    a = [v for v in t.values() if not v["candidate_step"]]
    right = [v for v in c if v["outcome"] == "own_right"]
    return {"candidate_steps": len(c),
            "own_right": len(right),
            "on_time": sum(v["words_late"] == 0 for v in right),
            "mean_words_late_when_right": (sum(v["words_late"] for v in right) / len(right)) if right else None,
            "own_wrong": sum(v["outcome"] == "own_wrong" for v in c),
            "waited": sum(v["outcome"] == "waited" for v in c),
            "abstain_steps": len(a),
            "fired_on_abstain_steps": sum(v["outcome"] == "fired" for v in a)}


# ---------------------------------------------------------------- acting before the labelled word
#
# The labels say "act at word k" (Step.fire_at). A step's own action fired one word before that is still
# what the person asked for, so the end-to-end scoring (kinglet.end_to_end) accepts it. Not extended to
# steps whose action takes spoken text: before the text is said the action cannot be carried out.

def early_ok_steps(commands) -> dict[tuple[str, int], list[str]]:
    """(command id, step index) -> the step's gold candidate ids, for candidate steps without slots."""
    out = {}
    for c in commands:
        for si, s in enumerate(c.steps):
            if s.gold.type == "candidate" and not s.gold.slots:
                out[(c.id, si)] = list(s.gold.candidate_ids)
    return out
