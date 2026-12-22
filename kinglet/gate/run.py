"""Train the gate decision model from a config file.

  python -m kinglet.gate.run --config configs/gate.yaml --out runs/gate \
      [--device cuda|mps|cpu] [--max-steps N] [--set train.lr_head=5e-4 ...]

Reads data only from the config's data.train / data.test folders and writes only under
--out: resolved_config.yaml, run_info.json (machine, parameter counts),
split.json, leakage.json, train_log.jsonl, dev_metrics.jsonl, best/, last/, metrics.json.
If --out already holds a last/ checkpoint of the same config, training resumes from it.
"""
from __future__ import annotations

import argparse
import json

from . import config as C


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None, help="cpu | mps | cuda[:N] (default: the config's device)")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                    help="override one config value, e.g. --set train.lr_head=5e-4 (repeatable)")
    args = ap.parse_args(argv)
    overrides = list(args.overrides)
    if args.device:
        if args.device.split(":")[0] not in ("cpu", "mps", "cuda"):
            ap.error("--device must be cpu, mps or cuda[:N]")
        overrides.append(f"device={args.device}")
    if args.max_steps is not None:
        if args.max_steps < 1:
            ap.error("--max-steps must be >= 1")
        overrides.append(f"train.max_steps={args.max_steps}")
    cfg = C.load(args.config, overrides)
    from .trainer import train
    metrics = train(cfg, args.out)
    print(json.dumps({k: metrics[k] for k in ("family", "best_step", "best_value", "select_metric")}))


if __name__ == "__main__":
    main()
