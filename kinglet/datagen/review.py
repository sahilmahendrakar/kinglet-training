"""Print a random sample of kept commands and rejects, with their answers as the screen shows them, to read
by hand against the screen.

  python -m kinglet.datagen.review --dir data/train/round3 --kept 150 --rejects 50 --seed 1
  python -m kinglet.datagen.review --screen CONTEXT_ID        # one screen's list
"""
from __future__ import annotations

import argparse
import os
import random

from kinglet.schema import load_commands
from . import common as C


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m kinglet.datagen.review")
    ap.add_argument("--dir", default=C.OUT_DIR, help="a round's folder")
    ap.add_argument("--kept", type=int, default=150)
    ap.add_argument("--rejects", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--screen")
    args = ap.parse_args(argv)
    ctxs = C.load_screens()
    if args.screen:
        print(C.render_screen(ctxs[args.screen]))
        return
    rng = random.Random(args.seed)
    cmds = load_commands(os.path.join(args.dir, "commands.jsonl"))
    for k, cmd in enumerate(rng.sample(cmds, min(args.kept, len(cmds))), 1):
        print(f'K{k:03d} {cmd.id}  "{cmd.utterance}"')
        for s in cmd.steps:
            have = ctxs[s.context_id].by_id()
            gold = [have[i].render() for i in s.gold.candidate_ids] or [f"@{s.gold.type}"]
            print(f'   [{ctxs[s.context_id].front_app}] "{s.text}" -> {" | ".join(gold)}'
                  + (f" slots={s.gold.slots}" if s.gold.slots else "") + f"  tags={','.join(s.tags)}"
                  + (f" fire_at={s.fire_at}" if s.fire_at else ""))
    rejects = C.read_jsonl(os.path.join(args.dir, "rejects.jsonl"))
    for k, r in enumerate(rng.sample(rejects, min(args.rejects, len(rejects))), 1):
        have = ctxs[r["context_id"]].by_id()
        want = [have[i].render() for i in r["intended"]] or [r["target"]]
        got = [have[i].render() if i in have else i for i in (r.get("checker") or {}).get("answer") or ["-"]]
        print(f'R{k:03d} [{ctxs[r["context_id"]].front_app}] "{r["text"]}" ({r["style"]}, {r["reason"]})\n'
              f"   writer:  {' | '.join(want)}\n   checker: {' | '.join(got)}")


if __name__ == "__main__":
    main()
