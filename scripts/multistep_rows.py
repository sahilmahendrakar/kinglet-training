"""Training rows for multi-step tasks, merged from the run folders of several practice machines.

  python scripts/multistep_rows.py --runs runs/practice/mac1/teacher runs/practice/mac1/corrections ... \
      --out runs/multistep-data

A run folder holds episodes.jsonl and contexts.jsonl (kinglet.multistep.record). Two kinds of runs make rows:

  the teacher's own runs    only runs that ended done, that the judge accepted and in which no action failed.
                            A task done on two machines counts once.
  corrected student runs    (DAgger) the student acted and the teacher wrote down its own answer at every
                            step: every labelled step makes a row, whatever became of the run.

Dev is about one task in --dev-every, chosen by task id, so no task is in both. Tasks of the split "test" are
never used. Writes rows.jsonl, dev_rows.jsonl, contexts.jsonl and stats.json; the folder is what
configs/multistep.yaml reads.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import zlib
from collections import Counter
from dataclasses import replace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kinglet.multistep import record as R  # noqa: E402


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dev-every", type=int, default=20)
    a = ap.parse_args(argv)
    done, contexts, train, dev, count = set(), {}, [], [], Counter()
    for n, run in enumerate(a.runs):
        episodes, screens = R.load(run)
        # screen ids are unique within one run folder only
        screens = {f"{n}:{k}": replace(c, id=f"{n}:{k}") for k, c in screens.items()}
        for ep in episodes:
            count["episodes"] += 1
            if ep.get("split") == "test":
                count["test tasks skipped"] += 1
                continue
            ep = dict(ep, steps=[dict(s, context_id=f"{n}:{s['context_id']}") for s in ep["steps"]])
            if any(s.get("label") for s in ep["steps"]):
                count["corrected runs"] += 1
                rows = R.label_rows([ep], screens)
            elif R.accepted(ep) and ep["task_id"] not in done:
                count["accepted teacher runs"] += 1
                done.add(ep["task_id"])
                rows = R.training_rows([ep], screens)
            else:
                continue
            contexts.update((r["context_id"], screens[r["context_id"]]) for r in rows)
            (dev if zlib.crc32(ep["task_id"].encode()) % a.dev_every == 0 else train).extend(rows)
    os.makedirs(a.out, exist_ok=True)
    for name, items in (("rows", train), ("dev_rows", dev), ("contexts", map(R.context_dict, contexts.values()))):
        with open(os.path.join(a.out, f"{name}.jsonl"), "w") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
    stats = {**count, "train_rows": len(train), "dev_rows": len(dev), "contexts": len(contexts)}
    with open(os.path.join(a.out, "stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
