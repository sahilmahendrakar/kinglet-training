"""Follow every command from its first word to its end, as Kinglet hears it, and score the whole command.

  python -m kinglet.end_to_end --set data/test --gate runs/gate --action runs/action --settings runs/thresholds.json \
      --device cuda --eagerness eager

kinglet.system scores every moment of the labelled steps on its own. Here the steps are the ones Kinglet
makes: a step ends when it acts, and the words after that start a new step on the next screen (the next
labelled step's screen; for a last step, the same screen). So "open notes for me" acts at "notes", and
"for me" is heard as a new step, which has to end in nothing.

A command succeeds when every labelled step ends with its right action and nothing else is done. The
right action a word or two before the labelled word counts as right (kinglet.earliness.early_ok_steps).
"unknown": the run left what the labels can judge (for example a hand-off with later steps still to come,
which the larger agent would do); it is not counted as a success.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter

from .earliness import early_ok_steps
from .schema import HANDOFF, NONE, SPECIALS, expand, load_commands, load_contexts
from .streaming import EAGERNESS, Settings, Streaming, load_settings


class Cached:
    """A model whose answers are kept by (screen, words): test commands share many beginnings."""

    def __init__(self, model):
        self.model, self.rows = model, {}

    def score(self, context, pending, *shortlist) -> dict:
        key = (context.id, pending)
        if key not in self.rows:
            self.rows[key] = self.model.score(context, pending, *shortlist)
        return self.rows[key]


class _Unknown(Exception):
    pass


def run_command(kinglet: Streaming, command, contexts) -> dict:
    """{"outcome": success | failure | unknown, "why", "fires": [...], "leftovers": [...]}"""
    steps = command.steps
    n_words = [len(s.text.split()) for s in steps]
    flat = [(si, k, w) for si, s in enumerate(steps) for k, w in enumerate(s.text.split(), 1)]
    gold = {(m.step_index, m.word_index): m.gold_ids for m in expand(command, contexts)}
    early = early_ok_steps([command])
    res = {"outcome": None, "why": "", "confirmations": 0, "fires": [], "leftovers": []}
    done: set[int] = set()

    def start(i: int) -> tuple[int, int]:
        """Begin a step at word i. Returns (labelled step, words of it heard before)."""
        si, k, _ = flat[i]
        after = si in done and si + 1 < len(steps)
        kinglet.begin(contexts[steps[si + 1 if after else si].context_id])
        return si, k - 1

    def judge(d, si: int, heard_before: int) -> tuple[str, str] | None:
        """(outcome, why) when the decision settles the command, else None."""
        if not d.terminal:
            return None
        k = heard_before + d.word_index
        if k > n_words[si]:
            raise _Unknown(f"a step that started inside labelled step {si} ran into the next one")
        if si in done:                                   # the words left over after the step's action
            res["leftovers"].append({"step": si, "words": d.pending, "answer": d.answer})
            if d.answer == NONE:
                return None
            res["confirmations"] += d.confirm
            return "failure", ("handed off" if d.answer == HANDOFF else "acted again on") + " the leftover words"
        right = d.answer in gold[(si, k)] or d.answer in early.get((command.id, si), ())
        fires = d.answer not in SPECIALS
        res["fires"].append({"step": si, "word": k, "n_words": n_words[si], "answer": d.answer, "right": right,
                             "own": d.late is None, "candidate": fires, "passed": False})
        res["confirmations"] += d.confirm
        if d.confirm and not right:
            return "failure", "wrong irreversible action, stopped by the confirmation"
        if d.answer == HANDOFF and right:
            if si == len(steps) - 1:
                done.add(si)
                return "success", ""
            return "unknown", "handed off with later steps still to come"
        if k < n_words[si]:                              # ended before the labelled step's last word
            if fires:
                if not right:
                    return "failure", "wrong action before the step's last word"
                done.add(si)
                return None
            if d.answer == NONE:                         # nothing done: the rest is heard as a new step
                res["fires"][-1]["passed"] = True
                return None
            return "failure", "handed off before the step's last word"
        if not right:
            return "failure", "wrong answer at the step's last word"
        done.add(si)
        return None

    def finish(outcome: str, why: str = "") -> dict:
        res["outcome"], res["why"] = outcome, why
        return res

    try:
        (si, before), i = start(0), 0
        while True:
            at_end = i >= len(flat)
            ds = kinglet.end_of_speech() if at_end else kinglet.hear(flat[i][2])
            i += 0 if at_end else 1
            restarted = False
            for d in ds:
                settled = judge(d, si, before)
                if settled:
                    if settled[0] == "success":
                        missing = [j for j in range(len(steps)) if j not in done]
                        return finish("success") if not missing else finish("failure", f"steps {missing} never ended")
                    return finish(*settled)
                if d.terminal:
                    i -= len(d.carry)                    # the carried words are heard again
                    if i < len(flat):
                        (si, before), restarted = start(i), True
            if at_end and not restarted:
                break
    except _Unknown as e:
        return finish("unknown", str(e))
    missing = [j for j in range(len(steps)) if j not in done]
    return finish("failure", f"steps {missing} never ended with an action") if missing else finish("success")


def summarize(results: dict[str, dict], commands) -> dict:
    n_steps = {c.id: len(c.steps) for c in commands}
    gold_type = {(c.id, si): s.gold.type for c in commands for si, s in enumerate(c.steps)}
    c = Counter()
    for cid, r in results.items():
        seen = set()
        for f in r["fires"]:
            key = (cid, f["step"])
            if f["step"] in seen or f["passed"]:
                continue
            seen.add(f["step"])
            if gold_type[key] != "candidate":
                continue
            c["steps"] += 1
            own = f["own"] and f["candidate"]
            c["acted_before_the_pause_right"] += own and f["right"]
            c["acted_before_the_pause_wrong"] += own and not f["right"]
            c["acted_before_the_last_word_right"] += own and f["right"] and f["word"] < f["n_words"]
            if f["step"] < n_steps[cid] - 1:
                c["steps_with_more_to_come"] += 1
                c["steps_with_more_to_come_acted_right"] += own and f["right"]
    out = Counter(r["outcome"] for r in results.values())
    return {"commands": len(results), "success": out["success"], "failure": out["failure"],
            "unknown": out["unknown"], "confirmations": sum(r["confirmations"] for r in results.values()),
            "candidate_steps": dict(c),
            "reasons": dict(Counter(f"{r['outcome']}: {r['why']}" for r in results.values()
                                    if r["outcome"] != "success").most_common())}


def evaluate(gate, action, settings: Settings, commands, contexts) -> tuple[dict, dict]:
    """(summary, per-command results) of these commands."""
    k = Streaming(gate, action, settings)
    results = {c.id: run_command(k, c, contexts) for c in commands}
    return summarize(results, commands), results


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", required=True, help="folder with contexts.jsonl and commands.jsonl")
    ap.add_argument("--gate", required=True, help="gate run folder")
    ap.add_argument("--action", required=True, help="action model run folder (or adapter folder)")
    ap.add_argument("--base", default="d1-2b", help="the action model's base")
    ap.add_argument("--settings", required=True, help="thresholds.json of scripts/fit_thresholds.py")
    ap.add_argument("--options", type=int, default=16)
    ap.add_argument("--recall", default="95", help="gate recall setting (%%)")
    ap.add_argument("--eagerness", nargs="+", default=list(EAGERNESS), choices=EAGERNESS)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="", help="also write the numbers and every command's outcome here (JSON)")
    a = ap.parse_args(argv)
    from .loaded import ActionModel, GateModel
    contexts = load_contexts(os.path.join(a.set, "contexts.jsonl"))
    commands = load_commands(os.path.join(a.set, "commands.jsonl"))
    if a.limit:
        commands = commands[:a.limit]
    gate = Cached(GateModel(a.gate, a.device, k=a.options))
    action = Cached(ActionModel(a.action, a.base, a.device))
    out = {}
    for e in a.eagerness:
        s, per = evaluate(gate, action, load_settings(a.settings, e, a.recall, a.options), commands, contexts)
        out[e] = {**s, "per_command": per}
        print(e, json.dumps(s, indent=1))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
