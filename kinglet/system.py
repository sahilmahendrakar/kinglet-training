"""Kinglet = the gate decision model + the action decision model + three fitted thresholds.

At every word a small, cheap model asks "has something actionable been said so far?". Only when it says
maybe is the larger decision model asked, and that one picks an action or answers "not yet".

  1. GATE     the gate's wait score minus its best candidate's score (`gate_margin`) is at most `theta`
              (fitted on the dev split for a recall of the moments where acting is right).
  2. ACTION   if the gate opens, the action model answers. Its best answer other than wait is a candidate
              AND log p(candidate) - log p(@not_yet) > `tau` -> act now. Otherwise keep listening. An
              abstain (@handoff / @none) also waits here: it ends the step, so it needs an end signal.
  3. END      at an end signal (end of speech, or a connective: kinglet.boundary) waiting is no longer an
              answer: the action model's best answer other than wait decides, whatever the gate says.
  4. CONFIRM  irreversible actions ask first (kinglet.confirm, applied to the rows afterwards).

Everything here works on decision rows (kinglet.evaluate), so thresholds can be fitted and changed without
running a model again. `rows(...)` returns the system's rows; with `own=True` its OWN decisions, with no
end signal at all: what fires while the person is still talking, which kinglet.earliness reads.

  python -m kinglet.system --set data/test --gate-rows GATE.decisions.jsonl \
      --action-rows ACTION.decisions.jsonl --settings runs/thresholds.json
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Iterable

from .boundary import no_wait_choice
from .fastpath import WHO as FAST_WHO
from .schema import NONE, NOT_YET, SPECIALS
from .steps import StepInfo, join, last_steps

EPS = 1e-12


def gate_margin(small: dict) -> float:
    """Gate: wait score minus best candidate score (lower = more likely actionable)."""
    if small.get("best_cand_score") is None:
        return math.inf
    return small["fixed"][NOT_YET] - small["best_cand_score"]


def gate_pass(small: dict, theta: float) -> bool:
    return theta == math.inf or gate_margin(small) <= theta


def act_margin(big: dict) -> float:
    """Action model: log p(best candidate) - log p(@not_yet). Its rows store probabilities."""
    p_c = big.get("best_cand_score")
    p_w = (big.get("fixed") or {}).get(NOT_YET)
    if p_c is None or p_w is None:
        return -math.inf
    return math.log(max(p_c, EPS)) - math.log(max(p_w, EPS))


END_FLOOR_WHO = "action:end-floor"
FLOOR_SHARE = 0.005


def end_margin(big: dict, choice: str) -> float:
    """Action model at an end signal: log p(its forced choice) - log p(@not_yet). Very negative = it is all but
    sure the words are not a finished command (the "please" or "for me" left after an early action:
    p(@not_yet) > 0.99 there, and the forced choice picks among crumbs)."""
    fx = big.get("fixed") or {}
    p_c = fx.get(choice) if choice in SPECIALS else big.get("best_cand_score")
    p_w = fx.get(NOT_YET)
    if p_c is None or p_w is None:
        return math.inf
    return math.log(max(p_c, EPS)) - math.log(max(p_w, EPS))


def fit_floor(big: list[dict], share: float = FLOOR_SHARE) -> tuple[float, dict]:
    """The end floor (fit on DEV only): over the last words of steps where the action model's forced choice is a
    right action or hand-off, the largest observed margin such that at most `share` of them are at or
    below it. A forced choice at or below the floor becomes @none ("not a command")."""
    ms = sorted(end_margin(b, c) for b in big if b["final"]
                for c in [no_wait_choice(b)] if c != NONE and c in b["gold"])
    allowed = int(share * len(ms))
    floor = ms[allowed - 1] if allowed >= 1 else -math.inf
    return floor, {"right_end_decisions": len(ms), "at_or_below_floor": allowed, "share": share}


def needs_action_model(small: dict, *, theta: float, end_here: bool) -> bool:
    """Does `decide` read the action model's row at this moment?"""
    return end_here or gate_pass(small, theta)


def decide(small: dict, big: dict, *, theta: float, tau: float, end_here: bool,
           floor: float | None = None) -> tuple[str, str, bool]:
    """(answer, who decided, action model asked) at one moment. `big` is read only if `needs_action_model`.
    `floor`: at an end signal a forced choice with `end_margin` at or below it is @none."""
    if not needs_action_model(small, theta=theta, end_here=end_here):
        return NOT_YET, "gate", False
    bc = no_wait_choice(big)
    if end_here:
        if floor is not None and bc != NONE and end_margin(big, bc) <= floor:
            return NONE, END_FLOOR_WHO, True
        return bc, "action:end", True
    if bc not in SPECIALS and act_margin(big) > tau:
        return bc, "action:act", True
    return NOT_YET, ("action:wait" if bc not in SPECIALS else "action:abstain-wait"), True


def rows(small: list[dict], big: list[dict], steps: dict[tuple[str, int], StepInfo], *, theta: float,
         tau: float, own: bool = False, step_end: Iterable[str] = (), gold: dict[str, list[str]] | None = None,
         fast: dict[str, str] | None = None, floor: float | None = None) -> list[dict]:
    """System rows. `small`: the gate's rows; `big`: the action model's rows of the same
    moments; `step_end`: moment ids where a step boundary is known (connective);
    `gold`: moment id -> gold ids to use instead of the rows' own (e.g. with Step.also_at folded);
    `fast`: moment id -> candidate id where the app-name fast path fires (kinglet.fastpath.moments):
    that candidate is the answer there, no model is asked."""
    last = last_steps(steps)
    se = set(step_end)
    out = []
    for s, b in join(small, big):
        info = steps[(s["command_id"], s["step_index"])]
        end = (not own) and ((s["final"] and s["step_index"] == last[s["command_id"]]) or s["id"] in se)
        if fast and s["id"] in fast:
            ch, who, called = fast[s["id"]], FAST_WHO, False
        else:
            ch, who, called = decide(s, b, theta=theta, tau=tau, end_here=end, floor=floor)
        g = gold[s["id"]] if gold is not None else s["gold"]
        out.append({"id": s["id"], "command_id": s["command_id"], "step_index": s["step_index"],
                    "word_index": s["word_index"], "final": s["final"], "gold": g, "choice": ch,
                    "ok": ch in g, "who": who, "big_called": called,
                    "tier": info.tiers.get(ch) if ch not in SPECIALS else None,
                    "best_cand_score": b.get("best_cand_score"), "second_cand_score": b.get("second_cand_score"),
                    "shortlist_has_gold": b.get("shortlist_has_gold"), "gate_margin": gate_margin(s),
                    "act_margin": act_margin(b)})
    return out


def calls(rs: list[dict]) -> dict:
    """Action-model calls until each step's first fire (a fire commits the step), per command and per word."""
    by: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for r in rs:
        by[(r["command_id"], r["step_index"])].append(r)
    n = 0
    for v in by.values():
        for r in sorted(v, key=lambda r: r["word_index"]):
            n += bool(r["big_called"])
            if r["choice"] not in SPECIALS:
                break
    n_cmd = len({r["command_id"] for r in rs})
    return {"calls": n, "words": len(rs), "commands": n_cmd,
            "per_command": n / n_cmd if n_cmd else None, "per_word": n / len(rs) if rs else None}


def act_moments(rs: list[dict], gold: dict[str, list[str]] | None = None) -> list[str]:
    """Moment ids where acting on a candidate is right (the gold holds a candidate)."""
    return [r["id"] for r in rs if any(x not in SPECIALS for x in (gold[r["id"]] if gold else r["gold"]))]


def fit_theta(small: list[dict], recall: float, gold: dict[str, list[str]] | None = None) -> float:
    """Smallest gate threshold that passes at least `recall` of the act moments (fit on DEV only)."""
    ids = set(act_moments(small, gold))
    xs = sorted(gate_margin(r) for r in small if r["id"] in ids)
    if not xs:
        raise ValueError("no act moments")
    return xs[min(len(xs) - 1, max(0, math.ceil(recall * len(xs)) - 1))]


def gate_stats(small: list[dict], theta: float, gold: dict[str, list[str]] | None = None) -> dict:
    ids = set(act_moments(small, gold))
    p = [r for r in small if gate_pass(r, theta)]
    n_cmd = len({r["command_id"] for r in small})
    return {"theta": theta, "act_moments": len(ids), "recall": sum(r["id"] in ids for r in p) / len(ids),
            "passed": len(p), "pass_rate": len(p) / len(small), "passed_per_command": len(p) / n_cmd}


def tau_grid(big: list[dict], n: int = 400) -> list[float]:
    """Candidate act thresholds: quantiles of the action model's act margins (plus +-inf)."""
    xs = sorted(x for x in (act_margin(b) for b in big) if math.isfinite(x))
    if not xs:
        return [0.0]
    qs = sorted({xs[min(len(xs) - 1, int(i * len(xs) / n))] for i in range(n)})
    return [-math.inf] + [q - 1e-9 for q in qs] + [xs[-1] + 1.0]


def wrong_own(summary: dict) -> int:
    """Wrong fires on the system's own (kinglet.earliness.summary): a wrong first fire on a candidate
    step plus any fire on a none / hand-off step."""
    return summary["own_wrong"] + summary["fired_on_abstain_steps"]


def sweep_tau(small: list[dict], big: list[dict], steps: dict, *, theta: float,
              gold: dict[str, list[str]] | None = None, grid: list[float] | None = None) -> list[tuple[float, dict]]:
    """(tau, what the system does on its own at that tau) for every candidate threshold."""
    from .earliness import summary
    return [(tau, summary(rows(small, big, steps, theta=theta, tau=tau, own=True, gold=gold)))
            for tau in (tau_grid(big) if grid is None else grid)]


def pick_tau(sweep: list[tuple[float, dict]], budget: float) -> tuple[float, dict]:
    """The act threshold with the most right own fires whose wrong own fires (`wrong_own`) stay within
    `budget` x candidate steps (fit on DEV only; ties -> the larger, more careful tau)."""
    ok = [(s["own_right"], tau, i) for i, (tau, s) in enumerate(sweep) if wrong_own(s) <= budget * s["candidate_steps"]]
    if not ok:
        return math.inf, {}
    return sweep[max(ok)[2]]


# ---------------------------------------------------------------- scoring saved rows

def score(small: list[dict], big: list[dict], commands, contexts, *, theta: float, tau: float,
          floor: float | None) -> dict:
    """The strict numbers of the post: whole commands (the right action at every step's last word and no
    wrong action at any word before it) and what the system does on its own, before any end signal."""
    from . import confirm, steps as ST
    from .boundary import LIVE_CONNECTIVES, boundary_moments
    from .earliness import summary as earliness
    from .fastpath import moments as fast_moments
    steps, fast = ST.step_infos(commands, contexts), fast_moments(commands, contexts)
    full = rows(small, big, steps, theta=theta, tau=tau, fast=fast, floor=floor,
                step_end=boundary_moments(commands, LIVE_CONNECTIVES))
    own = rows(small, big, steps, theta=theta, tau=tau, own=True, fast=fast)
    checked = confirm.apply_to_rows(full, lambda r, c: steps[(r["command_id"], r["step_index"])].tiers.get(c))
    return {**ST.summary(checked), "action_model_calls_per_command": round(calls(full)["per_command"], 2),
            "before_any_end_signal": earliness(own)}


def main(argv=None) -> None:
    import argparse
    import json
    import os
    from .schema import load_commands, load_contexts
    from .streaming import EAGERNESS, load_settings
    ap = argparse.ArgumentParser(description="Score the two models together from their decision rows.")
    ap.add_argument("--set", required=True, help="folder with contexts.jsonl and commands.jsonl")
    ap.add_argument("--gate-rows", required=True)
    ap.add_argument("--action-rows", required=True)
    ap.add_argument("--settings", required=True, help="thresholds.json of scripts/fit_thresholds.py")
    ap.add_argument("--options", type=int, default=16, help="candidates the action rows were scored on")
    ap.add_argument("--recall", default="95", help="gate recall setting (%%)")
    ap.add_argument("--eagerness", nargs="+", default=list(EAGERNESS), choices=EAGERNESS)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    contexts = load_contexts(os.path.join(a.set, "contexts.jsonl"))
    commands = load_commands(os.path.join(a.set, "commands.jsonl"))
    small, big = ([json.loads(l) for l in open(p) if l.strip()] for p in (a.gate_rows, a.action_rows))
    out = {}
    for e in a.eagerness:
        st = load_settings(a.settings, e, a.recall, a.options)
        out[e] = score(small, big, commands, contexts, theta=st.theta, tau=st.tau, floor=st.floor)
    print(json.dumps(out, indent=1))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
