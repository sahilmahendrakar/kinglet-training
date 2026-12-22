"""Which moments the action decision model trains on, chosen with the trained gate.

  python scripts/action_examples.py --set data/train/round3 --gate runs/gate --out runs/examples --device cuda

In the running system the action model is only asked when the gate opens, so it is trained mostly on those
moments. The gate scores every moment of the training folder; its threshold is fitted on the dev split at
--recall of the moments where acting is right. Selected, for each split:

  train  every moment where acting is right (or where acting and waiting are both fine), the last word of
         every none / hand-off step, every waiting moment the gate lets through, and a seeded share
         (--sample-other) of the other waiting moments. The gate has seen its own training commands, so it
         lets fewer waiting moments through on them than it will on new commands; the sample makes up for it.
  dev    the same without the sample.

Writes train.txt and dev.txt (moment ids, for `when.train_moments` and `when.dev_moments`), dev-all.txt (every
moment of the dev split), stats.json and gate-dev.decisions.jsonl (the gate's rows on the dev split, which
scripts/fit_thresholds.py reads).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kinglet import system as S  # noqa: E402
from kinglet.gate.data import split  # noqa: E402
from kinglet.schema import NOT_YET, SPECIALS, add_boundary_alternatives, expand, load_commands, load_contexts  # noqa: E402


def read_rows(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def gate_rows(gate: str, moments, device: str) -> dict[str, dict]:
    """The gate's decision row at every moment, exactly as `kinglet.evaluate --query heard` writes them."""
    os.environ["KINGLET_QUERY"] = "heard"
    from kinglet.evaluate import decision_row, run
    from kinglet.gate.pickers import load_picker
    picker = load_picker("bienc", gate, device=device)
    return {d.moment.id: decision_row(d) for d in run(picker, moments)}


def kind(m) -> str:
    if any(g not in SPECIALS for g in m.gold_ids):
        return "act" if NOT_YET not in m.gold_ids or m.is_final else "act-or-wait"
    return "fixed" if m.is_final else "wait"


def select(moments, rows: dict[str, dict], theta: float, sample: float, seed: str) -> tuple[list[str], Counter]:
    rng = random.Random(seed)
    keep, count = [], Counter()
    for m in moments:
        k = kind(m)
        if k == "wait":
            passed = S.gate_pass(rows[m.id], theta)
            k = "wait, gate open" if passed else "wait, gate closed"
            count[k + " (available)"] += 1
            if not passed and rng.random() >= sample:
                continue
        count[k] += 1
        keep.append(m.id)
    return keep, count


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", required=True, help="training folder: contexts.jsonl, commands.jsonl, boundary_alternatives.jsonl")
    ap.add_argument("--gate", default="runs/gate", help="the trained gate's run folder")
    ap.add_argument("--train-rows", default="", help="saved decision rows of the gate instead of scoring (with --dev-rows)")
    ap.add_argument("--dev-rows", default="")
    ap.add_argument("--recall", type=float, default=0.98)
    ap.add_argument("--sample-other", type=float, default=0.15)
    ap.add_argument("--dev-frac", type=float, default=0.1, help="the gate config's data.dev_frac")
    ap.add_argument("--seed", type=int, default=13, help="the gate config's data.split_seed")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    commands = load_commands(os.path.join(a.set, "commands.jsonl"))
    contexts = load_contexts(os.path.join(a.set, "contexts.jsonl"))
    alternatives = os.path.join(a.set, "boundary_alternatives.jsonl")
    if os.path.exists(alternatives):
        add_boundary_alternatives(commands, read_rows(alternatives))
    train, dev, _ = split(commands, contexts, a.dev_frac, a.seed)
    train_moments = [m for c in train for m in expand(c, contexts)]
    dev_moments = [m for c in dev for m in expand(c, contexts)]
    if a.train_rows or a.dev_rows:
        rows = {r["id"]: r for p in (a.train_rows, a.dev_rows) for r in read_rows(p)}
        missing = [m.id for m in train_moments + dev_moments if m.id not in rows]
        if missing:
            raise SystemExit(f"{len(missing)} moments have no gate row, e.g. {missing[:3]}")
    else:
        rows = gate_rows(a.gate, train_moments + dev_moments, a.device)

    gold = {m.id: m.gold_ids for m in train_moments + dev_moments}
    dev_rows = [rows[m.id] for m in dev_moments]
    theta = S.fit_theta(dev_rows, a.recall, gold)
    train_ids, train_count = select(train_moments, rows, theta, a.sample_other, f"{a.seed}/train")
    dev_ids, dev_count = select(dev_moments, rows, theta, 0.0, f"{a.seed}/dev")
    os.makedirs(a.out, exist_ok=True)
    for name, ids in (("train", train_ids), ("dev", dev_ids)):
        with open(os.path.join(a.out, f"{name}.txt"), "w") as f:
            f.write(f"# {name} moments: gate threshold {theta:.4f} ({a.recall:.0%} recall on dev), "
                    f"sample_other {a.sample_other}, seed {a.seed}\n" + "\n".join(ids) + "\n")
    with open(os.path.join(a.out, "dev-all.txt"), "w") as f:
        f.write("\n".join(m.id for m in dev_moments) + "\n")
    with open(os.path.join(a.out, "gate-dev.decisions.jsonl"), "w") as f:
        for r in dev_rows:
            f.write(json.dumps(r) + "\n")
    stats = {"theta": theta, "recall_target": a.recall, "sample_other": a.sample_other,
             "gate_dev": S.gate_stats(dev_rows, theta, gold),
             "train": {"commands": len(train), "moments": len(train_moments), "selected": len(train_ids), **train_count},
             "dev": {"commands": len(dev), "moments": len(dev_moments), "selected": len(dev_ids), **dev_count}}
    with open(os.path.join(a.out, "stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
