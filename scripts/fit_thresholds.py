"""Fit the thresholds that turn the two models into one system, on the dev split only.

  python scripts/fit_thresholds.py --set data/train/round3 --gate-rows runs/examples/gate-dev.decisions.jsonl \
      --action-rows 16=runs/eval/dev-k16/action.decisions.jsonl 32=runs/eval/dev-k32/action.decisions.jsonl \
      --out runs/thresholds.json

theta   the gate opens when its wait score minus its best candidate score is at most theta: the smallest value
        that lets through 95% (or 98%) of the dev moments where acting is right.
tau     the action model acts when log p(candidate) - log p(not yet) is above tau: the value with the most
        right early actions whose wrong ones stay within a budget of the steps (careful 1%, balanced 2%,
        eager 3%; "eager" is what the app ships with).
floor   at the end of a step, a forced choice the action model gives almost no chance against waiting does
        nothing ("please" left over after an early action).

The dev split is the held-out tenth of the training commands. No test set is read here.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kinglet import system as S  # noqa: E402
from kinglet.gate.data import split  # noqa: E402
from kinglet.schema import add_boundary_alternatives, expand, load_commands, load_contexts  # noqa: E402
from kinglet.steps import step_infos  # noqa: E402

RECALLS = {"95": 0.95, "98": 0.98}
BUDGETS = {"careful": 0.01, "balanced": 0.02, "eager": 0.03}


def read_rows(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def fit(gate: list[dict], action: dict[int, list[dict]], commands, contexts) -> dict:
    """`gate` / `action[options]`: decision rows that cover every moment of the dev `commands`."""
    gold = {m.id: m.gold_ids for c in commands for m in expand(c, contexts)}

    def dev(rows):                       # the split's own moments, with the acceptable alternatives folded in
        rows = [{**r, "gold": gold[r["id"]], "ok": r["choice"] in gold[r["id"]]} for r in rows if r["id"] in gold]
        if len(rows) != len(gold):
            raise SystemExit(f"{len(rows)} decision rows for {len(gold)} dev moments")
        return rows

    gate, steps = dev(gate), step_infos(commands, contexts)
    theta = {name: S.fit_theta(gate, recall) for name, recall in RECALLS.items()}
    out = {"fitted_on": f"dev split: {len(commands)} commands, {len(gold)} moments", "budgets": BUDGETS, "options": {}}
    for k, rows in sorted(action.items()):
        rows = dev(rows)
        tau = {}
        for name, t in theta.items():
            sweep = S.sweep_tau(gate, rows, steps, theta=t)
            tau[name] = {e: S.pick_tau(sweep, b)[0] for e, b in BUDGETS.items()}
        out["options"][str(k)] = {"theta": theta, "tau": tau, "floor": S.fit_floor(rows)[0]}
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", required=True, help="the training folder")
    ap.add_argument("--gate-rows", required=True, help="the gate's decision rows on the dev split")
    ap.add_argument("--action-rows", required=True, nargs="+", metavar="K=PATH",
                    help="the action model's decision rows on the dev split, shown K candidates")
    ap.add_argument("--dev-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    commands = load_commands(os.path.join(a.set, "commands.jsonl"))
    contexts = load_contexts(os.path.join(a.set, "contexts.jsonl"))
    alternatives = os.path.join(a.set, "boundary_alternatives.jsonl")
    if os.path.exists(alternatives):
        add_boundary_alternatives(commands, read_rows(alternatives))
    _, dev, _ = split(commands, contexts, a.dev_frac, a.seed)
    action = {}
    for spec in a.action_rows:
        k, _, path = spec.partition("=")
        action[int(k)] = read_rows(path)
    out = fit(read_rows(a.gate_rows), action, dev, contexts)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
