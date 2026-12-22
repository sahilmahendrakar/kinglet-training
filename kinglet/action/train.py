"""Train the action decision model: LoRA on a d1 decision model, over the gate's shortlists.

  python -m kinglet.action.train --config configs/action.yaml --out runs/action --device cuda \
      [--set shortlist.spec=bienc@runs/gate --set shortlist.k=16 ...]

One example is one moment of a training command. The trained gate cuts the screen to its top K
candidates, exactly as `kinglet.evaluate --prefilter bienc@PATH:K` does at test time
(`prefilter.apply` + `reduce_moment`). In training only, a gold candidate the cut lost replaces the
K-th (`evaluate.keep_gold`). The candidates are then shuffled (a new order every epoch), so the gold
sits at a uniformly random position; the three fixed answers stay last, where the inference prompt has
them. The loss is the cross-entropy over the candidates, @not_yet, @handoff and @none, with several
acceptable answers where a moment has them (kinglet.action.model.example_loss).

Which moments: `when.train_moments` and `when.dev_moments` list moment ids (scripts/action_examples.py
writes them: every moment where acting is right, and the waiting moments the gate lets through plus a
sample of the rest). Without lists, only the moments where acting is right are used.

Dev: the same moments of the held-out commands (split by command with kinglet.gate.data, the gate's
split_seed), shortlisted the same way but with NO forced gold and candidates in screen order, exactly
what the model sees at test time. Moments whose shortlist lost the gold are left out of the dev loss
and counted. The checkpoint with the lowest dev loss is best/. data.test is never read here except by
the overlap guard.

With `goal.rows`, multi-step decisions (kinglet.multistep) are added to the one-step examples; the
multi-step adapter is trained this way, starting from the one-step adapter (`init_adapter`).

Writes under --out: resolved_config.yaml, run_info.json, split.json, leakage.json,
shortlists-{train,dev}.jsonl (every example's shortlist), train_log.jsonl, dev_metrics.jsonl, best/ and
last/ (LoRA adapter + config.yaml + meta.json; last/ also train_state.pt), metrics.json.
A run with last/train_state.pt resumes from it. `train.max_minutes` is a hard wall-clock limit on the
training loop: when it is reached the loop stops, evaluates and checkpoints.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import random
import shutil
import time

import torch
import yaml

from ..schema import NOT_YET, SPECIALS
from ..gate import config as TC
from ..gate.data import prepare
from ..gate.trainer import lr_factor, _append, _truncate_log, _diff
from .. import prefilter as pf
from .model import (NOT_YET_MODES, Example, PostTrainModel, build_example, example_loss, get_base,
                    shown_order)

DEFAULTS: dict = {
    "kind": "posttrain",
    "seed": 13,
    "device": "cpu",
    "base": "d1-2b",                 # d1-2b | d1-omni-600m | d1-tiny (tests)
    "query": "heard",                # KINGLET_QUERY during training; evaluation must use the same
    "shortlist": {
        "spec": "bienc@runs/gate",   # the trained gate used at test time
        "k": 32,
        "force_gold": True,          # training examples only
    },
    "options": {
        "shuffle": True,             # candidates in a new random order every epoch (training only)
        "not_yet": "train",          # train: an answer like the others | mask: shown, not in the loss |
                                     # negative: in the softmax as wrong
    },
    "moments": {
        "fixed_answer_steps": True,  # also the last word of none / hand-off steps
    },
    # which moments, and what counts as right before a step's last word
    "when": {
        "train_moments": "",         # file of training moment ids (one per line, # comments) from
                                     # scripts/action_examples.py; "" = the moments where acting is right
        "dev_moments": "",           # the same for the dev loss
        "also_at": False,            # fold <train folder>/boundary_alternatives.jsonl into Step.also_at
        "early_act": "either",       # before a step's last word, where its own gold is acceptable
                                     # (k >= fire_at): either = {candidate, @not_yet} (schema.expand);
                                     # candidate = the candidate only ("act as soon as it is clear")
    },
    "lora": {"r": 16, "alpha": 32.0, "dropout": 0.05, "target_modules": ""},   # "" = the base's default
    # start from an existing LoRA adapter (same base, r and targets); "" = a fresh one
    "init_adapter": "",
    # multi-step tasks (kinglet.multistep): recorded decisions added to the training / dev examples.
    # Empty rows = off.
    "goal": {
        "rows": "",                  # training rows (kinglet.multistep.record.training_rows as JSONL)
        "dev_rows": "",              # dev rows (other tasks)
        "contexts": "",              # contexts.jsonl of the screens the rows name (train and dev)
        "repeat": 1.0,               # each goal row this many times per epoch (fractions sample)
        "thought": False,            # steps after the first write the teacher's reason, then pick with it
        "thought_weight": 0.5,       # the writing loss's weight next to the pick loss
        "k_rest": 24,                # gate top-k of the candidates that are not on-screen elements
        "step_share": 1.0,           # share of the one-step training moments kept (to protect one-step skills)
    },
    "data": copy.deepcopy(TC.COMMON["data"]),
    "train": {
        "epochs": 2.0,               # over the training examples; max_steps = ceil(epochs * steps per epoch)
        "max_steps": 0,              # optimiser steps; > 0 overrides epochs
        "micro_batch": 4,            # examples per forward
        "grad_accum": 8,             # micro-batches per optimiser step
        "lr": 1.0e-4,
        "weight_decay": 0.0,
        "warmup_frac": 0.05,
        "grad_clip": 1.0,
        "amp": "auto",               # auto (the base's: bf16 for d1-2b, off for d1-omni) | bf16 | off; cuda only
        "dtype": "auto",             # frozen weights on a GPU: auto (the base's) | bfloat16 | float16 | float32
        "gradient_checkpointing": False,
        "eval_every": 50,            # optimiser steps
        "eval_at_start": True,       # the untrained model's dev loss (step 0 can win best)
        "log_every": 5,
        "max_minutes": 0.0,          # hard wall-clock limit of the training loop (0 = none)
        "dev_batch": 8,
        "dev_max_examples": 0,       # 0 = every dev example
        "max_train_examples": 0,     # 0 = all (smoke runs)
        "consistency_examples": 2,   # checked against the model's own system_one_batch before step 1
        "consistency_tol": 0.0,      # 0 = by dtype: 1e-4 float32, 2e-2 half precision
        "num_threads": 0,
    },
}

RESUME_FREE = {("train", "max_steps"), ("train", "epochs"), ("device",), ("train", "num_threads"),
               ("train", "eval_every"), ("train", "log_every"), ("train", "max_minutes")}


# ---------------------------------------------------------------- config

def resolve(raw: dict) -> dict:
    if raw.get("kind", "posttrain") != "posttrain":
        raise ValueError("not a post-training config (kind must be posttrain)")
    cfg = TC._merge(DEFAULTS, raw, "")
    get_base(cfg["base"])
    if cfg["options"]["not_yet"] not in NOT_YET_MODES:
        raise ValueError(f"options.not_yet must be one of {NOT_YET_MODES}")
    if cfg["when"]["early_act"] not in ("either", "candidate"):
        raise ValueError("when.early_act must be either or candidate")
    if cfg["train"]["amp"] not in ("auto", "bf16", "off"):
        raise ValueError("train.amp must be auto, bf16 or off")
    if cfg["query"] not in ("heard", "full"):
        raise ValueError("query must be heard or full")
    if cfg["shortlist"]["k"] < 1:
        raise ValueError("shortlist.k must be >= 1")
    return cfg


def load_config(path: str, overrides: list[str] | None = None) -> dict:
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    return resolve(TC.apply_overrides(raw, overrides or []))


# ---------------------------------------------------------------- data

def acting(m, fixed_answer_steps: bool = True) -> bool:
    """A moment where acting (or a fixed answer) is right: the gold includes a candidate (fire_at ..
    last word of a candidate step), or, if enabled, the last word of a none / hand-off step."""
    if any(g not in SPECIALS for g in m.gold_ids):
        return True
    return fixed_answer_steps and m.is_final and m.step_gold.type in ("none", "handoff")


def read_ids(path: str) -> list[str]:
    with open(path) as f:
        return [l.strip() for l in f if l.strip() and not l.startswith("#")]


def early_act(m, mode: str):
    """The moment with its gold under when.early_act. "candidate": before the last word, where the
    step's own gold candidate is acceptable (k >= fire_at), waiting is no longer gold (act as soon
    as the action is clear). also_at alternatives (another candidate, a prefix collision) keep
    {alternative, @not_yet}: acting or waiting are both right there."""
    if mode == "either" or m.is_final or m.step_gold.type != "candidate":
        return m
    if not any(g in m.gold_ids for g in m.step_gold.candidate_ids):
        return m
    import dataclasses
    return dataclasses.replace(m, gold_ids=[g for g in m.gold_ids if g != NOT_YET])


def when_moments(data, cfg: dict) -> tuple[list, list]:
    """(train moments, dev moments): the listed ids of each split, with
    boundary alternatives folded in (when.also_at) and the early-act gold (when.early_act)."""
    from ..schema import add_boundary_alternatives, expand
    wc = cfg["when"]
    if wc["also_at"]:
        for folder in cfg["data"]["train"]:
            p = os.path.join(folder, "boundary_alternatives.jsonl")
            if os.path.exists(p):
                ids = {c.id for c in data.train_cmds} | {c.id for c in data.dev_cmds}
                rows = [json.loads(l) for l in open(p) if l.strip()]
                rows = [r for r in rows if r["moment_id"].rsplit("/", 2)[0] in ids]
                add_boundary_alternatives(data.train_cmds + data.dev_cmds, rows)
    out = []
    for cmds, path in ((data.train_cmds, wc["train_moments"]), (data.dev_cmds, wc["dev_moments"])):
        allm = [m for c in cmds for m in expand(c, data.contexts)]
        if path:
            want = read_ids(path)
            by = {m.id: m for m in allm}
            missing = [i for i in want if i not in by]
            if missing:
                raise ValueError(f"{path}: {len(missing)} ids are not moments of this split, e.g. {missing[:3]}")
            sel = [by[i] for i in want]
        else:
            sel = [m for m in allm if acting(m, cfg["moments"]["fixed_answer_steps"])]
        out.append([early_act(m, wc["early_act"]) for m in sel])
    return out[0], out[1]


def when_enabled(cfg: dict) -> bool:
    wc = cfg["when"]
    return bool(wc["train_moments"] or wc["dev_moments"] or wc["also_at"] or wc["early_act"] != "either")


_SHORTLISTERS: dict = {}


def shortlist_moments(moments, spec: str, k: int, device: str, force_gold: bool):
    """[(reduced moment, row)] with the same calls as kinglet.evaluate.shortlist_all."""
    from ..evaluate import keep_gold, step_gold_candidates
    key = (spec, device)
    if key not in _SHORTLISTERS:
        _SHORTLISTERS[key] = pf.make_shortlister(spec, device=device)
        _SHORTLISTERS[key].load()
    sl = _SHORTLISTERS[key]
    out = []
    for m in moments:
        r = pf.apply(sl, m, k)
        gold = pf.gold_candidates(m)
        has = pf.has_gold(r.ranked, gold, k) if gold else None
        forced = False
        reduced = r.moment
        if force_gold:
            keep, forced = keep_gold(r.ranked, step_gold_candidates(m), k)
            if forced:
                reduced = pf.reduce_moment(m, keep)
        out.append((reduced, {"id": m.id, "kept": [c.id for c in reduced.context.candidates],
                              "has_gold": has, "forced": forced}))
    return out


def _shortlists(moments, cfg, out_dir: str, name: str, force: bool, log) -> list:
    """Shortlist once per run; cached in <out>/<name> so a resumed run reuses the same lists."""
    path = os.path.join(out_dir, name)
    by = {m.id: m for m in moments}
    if os.path.exists(path):
        rows = [json.loads(l) for l in open(path) if l.strip()]
        if [r["id"] for r in rows] == [m.id for m in moments]:
            log(f"shortlists: reusing {path}")
            return [(pf.reduce_moment(by[r["id"]], r["kept"]), r) for r in rows]
    sc = cfg["shortlist"]
    t0 = time.perf_counter()
    res = shortlist_moments(moments, sc["spec"], sc["k"], cfg["device"], force)
    with open(path + ".tmp", "w") as f:
        for _, r in res:
            f.write(json.dumps(r) + "\n")
    os.replace(path + ".tmp", path)
    log(f"shortlists: {len(res)} moments in {time.perf_counter() - t0:.0f} s -> {path}")
    return res


def shortlist_stats(rows) -> dict:
    cand = [r for _, r in rows if r["has_gold"] is not None]
    return {"n": len(rows), "n_candidate_moments": len(cand),
            "recall": round(sum(r["has_gold"] for r in cand) / len(cand), 4) if cand else None,
            "n_forced_gold": sum(r["forced"] for _, r in rows)}


_GOAL_CTX: dict = {}
_GOAL_SHOWN: dict = {}


def example_for(picker, moment, cfg, epoch: int | None) -> Example:
    """Training (epoch given): candidates shuffled by (seed, epoch, moment). Dev (None): screen order."""
    from ..multistep.examples import GoalItem, build as goal_build
    if isinstance(moment, GoalItem):
        seed = f"{cfg['seed']}/goal/{epoch}/{moment.id}" if epoch is not None and cfg["options"]["shuffle"] else None
        return goal_build(moment, _GOAL_CTX[moment.row["context_id"]], _GOAL_SHOWN[moment.id], seed)
    if epoch is not None and cfg["options"]["shuffle"]:
        ids = [c.id for c in moment.context.candidates]
        random.Random(f"{cfg['seed']}/options/{epoch}/{moment.id}").shuffle(ids)
        moment = shown_order(moment, ids)
    return build_example(picker, moment, cfg["options"]["not_yet"])


class Plan:
    """Deterministic micro-batches: global micro-batch index -> example indices (resume-safe)."""

    def __init__(self, n: int, micro: int, seed: int):
        self.n, self.micro, self.seed = n, micro, seed
        self.per_epoch = -(-n // micro)
        self._cache = None

    def order(self, epoch: int) -> list[int]:
        if self._cache and self._cache[0] == epoch:
            return self._cache[1]
        idx = list(range(self.n))
        random.Random(f"{self.seed}/epoch/{epoch}").shuffle(idx)
        self._cache = (epoch, idx)
        return idx

    def micro_batch(self, i: int) -> tuple[int, list[int]]:
        e, j = divmod(i, self.per_epoch)
        return e, self.order(e)[j * self.micro:(j + 1) * self.micro]


# ---------------------------------------------------------------- dev

def dev_eval(pm: PostTrainModel, examples: list[Example], batch: int, amp: bool) -> dict:
    """Dev loss (mean over examples) and two plain accuracies of the argmax over the options
    in the loss: candidate top-1 at the last word, and the fixed answer on none / hand-off steps."""
    pm.model.eval()
    tot, n, top1, n_top1, fixed_ok, n_fixed, toks = 0.0, 0, 0, 0, 0, 0, []
    when = {"wait_ok": 0, "wait_n": 0, "act_ok": 0, "act_n": 0}   # only when @not_yet is in the loss
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        for i in range(0, len(examples), batch):
            exs = examples[i:i + batch]
            logits, t = pm.logits(exs)
            toks += t
            for z, e in zip(logits, exs):
                tot += float(example_loss(z, e))
                n += 1
                m = e.moment
                i_wait = [j for j, ids in enumerate(e.option_ids) if NOT_YET in ids]
                if i_wait and e.in_loss[i_wait[0]]:
                    keep = [j for j, k in enumerate(e.in_loss) if k]
                    best = max(keep, key=lambda j: float(z[j]))
                    if set(m.gold_ids) <= {NOT_YET, "@handoff"} and NOT_YET in m.gold_ids:
                        when["wait_n"] += 1                 # only waiting (or an early hand-off) is right
                        when["wait_ok"] += best == i_wait[0]
                    elif any(g not in SPECIALS for g in m.gold_ids) and NOT_YET not in m.gold_ids:
                        when["act_n"] += 1                  # only acting is right
                        when["act_ok"] += e.gold[best]
                if not m.is_final:
                    continue
                keep = [j for j, k in enumerate(e.in_loss) if k]
                if m.step_gold.type == "candidate":
                    cand = [j for j in keep if not any(o in SPECIALS for o in e.option_ids[j])]
                    best = max(cand, key=lambda j: float(z[j]))
                    top1 += e.gold[best]
                    n_top1 += 1
                else:
                    best = max(keep, key=lambda j: float(z[j]))
                    fixed_ok += e.gold[best]
                    n_fixed += 1
    pm.model.train()
    return {"dev_loss": round(tot / n, 5) if n else None, "dev_n": n,
            "dev_cand_top1_last_word": round(top1 / n_top1, 4) if n_top1 else None,
            "dev_fixed_answer_acc": round(fixed_ok / n_fixed, 4) if n_fixed else None,
            "dev_n_last_word_cand": n_top1, "dev_n_fixed": n_fixed,
            "dev_tokens_mean": round(sum(toks) / len(toks), 1) if toks else None,
            **({"dev_wait_acc": round(when["wait_ok"] / when["wait_n"], 4) if when["wait_n"] else None,
                "dev_act_acc": round(when["act_ok"] / when["act_n"], 4) if when["act_n"] else None,
                "dev_n_wait": when["wait_n"], "dev_n_act": when["act_n"]} if when["wait_n"] + when["act_n"] else {})}


def goal_dev_eval(pm: PostTrainModel, examples: list[Example], batch: int, amp: bool) -> dict:
    """Goal dev: loss and top-1 (the argmax option is an acceptable answer), split by gold kind."""
    pm.model.eval()
    tot, n, ok, n_done, ok_done = 0.0, 0, 0, 0, 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        for i in range(0, len(examples), batch):
            exs = examples[i:i + batch]
            logits, _t = pm.logits(exs)
            for z, e in zip(logits, exs):
                tot += float(example_loss(z, e))
                n += 1
                best = int(torch.argmax(z.float()))
                ok += bool(e.gold[best])
                if e.moment.row["gold"].startswith("@"):
                    n_done += 1
                    ok_done += bool(e.gold[best])
    pm.model.train()
    return {"goal_dev_loss": round(tot / n, 5) if n else None, "goal_dev_n": n,
            "goal_dev_top1": round(ok / n, 4) if n else None,
            "goal_dev_fixed_acc": round(ok_done / n_done, 4) if n_done else None, "goal_dev_n_fixed": n_done}


def _goal_items(cfg: dict, log) -> tuple[list, list]:
    """Goal training items (repeated per cfg.goal.repeat) and dev items; fills _GOAL_CTX / _GOAL_SHOWN."""
    gc = cfg.get("goal") or {}
    if not gc.get("rows") and not gc.get("dev_rows"):
        return [], []
    from ..multistep import examples as GE
    GE.THOUGHT = bool(gc.get("thought"))
    _GOAL_CTX.update(GE.load_contexts(gc["contexts"]))
    gate = None
    spec = cfg["shortlist"]["spec"]
    if spec.startswith("bienc@"):
        from ..loaded import GateModel
        gate = GateModel(spec.split("@", 1)[1].split(":")[0], device="cpu", k=gc["k_rest"])

    def items(path: str, force: bool) -> list:
        out = []
        for r in GE.load_rows(path):
            if r["context_id"] not in _GOAL_CTX:
                continue
            it = GE.GoalItem(r["id"], r)
            ctx = _GOAL_CTX[r["context_id"]]
            _GOAL_SHOWN[it.id] = GE.shown_ids(ctx, r["goal"], gate, gc["k_rest"], r["gold"] if force else None, it.id)
            if not force and not r["gold"].startswith("@") and r["gold"] not in _GOAL_SHOWN[it.id] and \
                    not r["gold"].startswith("key:"):
                continue                                  # dev: the shortlist lost the gold (counted below)
            out.append(it)
        return out
    tr = items(gc["rows"], True) if gc.get("rows") else []
    dv = items(gc["dev_rows"], False) if gc.get("dev_rows") else []
    rep = float(gc.get("repeat", 1.0))
    whole, frac = int(rep), rep - int(rep)
    rnd = random.Random(f"{cfg['seed']}/goalrep")
    tr = [it for it in tr for _ in range(whole)] + [it for it in tr if rnd.random() < frac]
    return tr, dv


# ---------------------------------------------------------------- checkpoints

def _save(pm: PostTrainModel, path: str, cfg: dict, meta: dict, train_state: dict | None = None) -> None:
    tmp = path.rstrip("/") + ".tmp"
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)
    pm.save(tmp, {"query": cfg["query"], "shortlist": cfg["shortlist"]["spec"], "k": cfg["shortlist"]["k"],
                  "not_yet": cfg["options"]["not_yet"], "step": meta.get("step"),
                  "selected_by": meta.get("selected_by")})
    TC.dump(cfg, os.path.join(tmp, "config.yaml"))
    with open(os.path.join(tmp, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    if train_state is not None:
        torch.save(train_state, os.path.join(tmp, "train_state.pt"))
    old = path.rstrip("/") + ".old"
    if os.path.exists(path):
        os.rename(path, old)
    os.rename(tmp, path)
    if os.path.exists(old):
        shutil.rmtree(old)


def _load_lora_into(pm: PostTrainModel, folder: str) -> None:
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    res = set_peft_model_state_dict(pm.model, load_file(os.path.join(folder, "adapter_model.safetensors")))
    if getattr(res, "unexpected_keys", None):
        raise ValueError(f"{folder}: adapter does not match the model ({res.unexpected_keys[:3]})")


# ---------------------------------------------------------------- training

def train(cfg: dict, out: str, log=print) -> dict:
    t_start = time.time()
    tc = cfg["train"]
    device = cfg["device"]
    base = get_base(cfg["base"])
    cuda = device.startswith("cuda")
    amp_mode = base.amp if tc["amp"] == "auto" else tc["amp"]
    amp = cuda and amp_mode == "bf16"
    train_dtype = (base.train_dtype if tc["dtype"] == "auto" else tc["dtype"]) if cuda else "float32"
    if tc["num_threads"]:
        torch.set_num_threads(tc["num_threads"])
    if cuda:
        torch.set_float32_matmul_precision("high")
    os.environ["KINGLET_QUERY"] = cfg["query"]     # instruction_text() reads it, as in evaluate --query
    os.makedirs(out, exist_ok=True)
    last_dir, best_dir = os.path.join(out, "last"), os.path.join(out, "best")
    log_path, dev_path = os.path.join(out, "train_log.jsonl"), os.path.join(out, "dev_metrics.jsonl")
    resume = os.path.exists(os.path.join(last_dir, "train_state.pt"))
    if resume:
        with open(os.path.join(last_dir, "config.yaml")) as f:
            saved = resolve(yaml.safe_load(f))
        bad = [p for p in _diff(saved, cfg) if p not in RESUME_FREE]
        if bad:
            raise ValueError(f"{out} holds a run with a different config ({['.'.join(p) for p in bad][:5]}); "
                             f"use a new --out")
    elif any(os.path.exists(os.path.join(out, f)) for f in ("train_log.jsonl", "metrics.json")):
        raise ValueError(f"{out} has training output but no last/ checkpoint; use a new --out")
    TC.dump(cfg, os.path.join(out, "resolved_config.yaml"))
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])

    # data: the kinglet.gate split (by command, guards against test folders), acting moments only
    data = prepare(cfg)
    fas = cfg["moments"]["fixed_answer_steps"]
    if when_enabled(cfg):
        tr_m, dv_m = when_moments(data, cfg)
    else:
        tr_m = [m for m in data.train_moments if acting(m, fas)]
        dv_m = [m for m in data.dev_moments if acting(m, fas)]
    if tc["max_train_examples"]:
        tr_m = random.Random(f"{cfg['seed']}/sub").sample(tr_m, min(len(tr_m), tc["max_train_examples"]))
    if tc["dev_max_examples"]:
        dv_m = random.Random(f"{cfg['seed']}/devsub").sample(dv_m, min(len(dv_m), tc["dev_max_examples"]))
    with open(os.path.join(out, "split.json"), "w") as f:
        json.dump({"folders": data.folders, "train_commands": [c.id for c in data.train_cmds],
                   "dev_commands": [c.id for c in data.dev_cmds], "held_out_contexts": data.held_contexts,
                   "n_train_examples": len(tr_m), "n_dev_moments": len(dv_m)}, f, indent=1)
    with open(os.path.join(out, "leakage.json"), "w") as f:
        json.dump({**data.leakage, "test_context_overlap": data.test_context_overlap}, f, indent=1)
    sl_seen = _shortlister_overlap(cfg["shortlist"]["spec"], data.dev_cmds)
    tr_rows = _shortlists(tr_m, cfg, out, "shortlists-train.jsonl", cfg["shortlist"]["force_gold"], log)
    dv_rows = _shortlists(dv_m, cfg, out, "shortlists-dev.jsonl", False, log)
    # without forced gold, a training moment whose shortlist lost the gold has nothing to learn
    # (with @not_yet trained, a moment whose gold holds @not_yet always has an acceptable option)
    wait_ok = cfg["options"]["not_yet"] == "train"
    train_moments = [m for m, r in tr_rows if r["has_gold"] is not False or r["forced"]
                     or (wait_ok and NOT_YET in m.gold_ids)]
    # dev: only moments with an acceptable option among the options in the loss
    dev_moments = [m for m, r in dv_rows if r["has_gold"] is not False or (wait_ok and NOT_YET in m.gold_ids)]
    log(f"data: {len(data.train_cmds)} train / {len(data.dev_cmds)} dev commands; "
        f"{len(train_moments)} train examples, {len(dev_moments)} dev examples "
        f"({len(dv_rows) - len(dev_moments)} dev moments lost the gold in the shortlist)")
    if not train_moments:
        raise ValueError("no training examples")

    goal_tr, goal_dv = _goal_items(cfg, log)
    if goal_tr or goal_dv:
        share = cfg["goal"]["step_share"]
        if share < 1.0:
            train_moments = random.Random(f"{cfg['seed']}/stepshare").sample(
                train_moments, int(round(share * len(train_moments))))
        train_moments = train_moments + goal_tr
        log(f"multi-step: {len(goal_tr)} training examples (with repeats), {len(goal_dv)} dev examples; "
            f"{len(train_moments) - len(goal_tr)} one-step examples kept")

    pm = PostTrainModel(cfg["base"], device, train_dtype)
    pm.load()
    if tc["gradient_checkpointing"]:
        pm.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lc = cfg["lora"]
    pm.add_lora(lc["r"], lc["alpha"], lc["dropout"], lc["target_modules"])
    if cfg.get("init_adapter") and not resume:
        _load_lora_into(pm, cfg["init_adapter"])
        log(f"started from the adapter {cfg['init_adapter']}")
    params = pm.trainable()
    opt = torch.optim.AdamW(params, lr=tc["lr"], weight_decay=tc["weight_decay"])
    dev_ex = [example_for(pm.picker, m, cfg, None) for m in dev_moments]
    goal_dev_ex = [example_for(pm.picker, m, cfg, None) for m in goal_dv]
    plan = Plan(len(train_moments), tc["micro_batch"], cfg["seed"])
    steps_per_epoch = -(-plan.per_epoch // tc["grad_accum"])
    max_steps = tc["max_steps"] or max(1, int(round(tc["epochs"] * steps_per_epoch)))
    warmup = int(tc["warmup_frac"] * max_steps)

    # the training readout must be the model's own readout (before any update)
    probe = (dev_ex or [example_for(pm.picker, m, cfg, None) for m in train_moments])[:tc["consistency_examples"]]
    tol = tc["consistency_tol"] or (1e-4 if pm.picker.dtype == "float32" else 2e-2)
    diff = pm.consistency(probe) if probe else None
    log(f"consistency: largest |p_train - p_model| = {diff} on {len(probe)} examples (tolerance {tol})")
    if diff is not None and diff > tol:
        raise RuntimeError(f"training readout differs from the model's own system_one_batch by {diff} > {tol}")

    start, best, best_step = 0, None, None
    if resume:
        st = torch.load(os.path.join(last_dir, "train_state.pt"), map_location="cpu", weights_only=False)
        _load_lora_into(pm, last_dir)
        opt.load_state_dict(st["optimizer"])
        start, best, best_step = st["step"], st["best"], st["best_step"]
        _truncate_log(log_path, start)
        _truncate_log(dev_path, start)
        log(f"resuming from step {start} (best dev loss {best} at step {best_step})")
    counts = pm.param_counts()
    run_info = {"machine": platform.platform(), "torch": torch.__version__,
                "device": device, "base": cfg["base"], "train_dtype": pm.picker.dtype, "amp": amp,
                "hub_kernels": pm.hub_kernels,
                "params": counts, "lora_modules_example": pm.lora_modules[:4],
                "steps_per_epoch": steps_per_epoch, "max_steps": max_steps,
                "micro_batches_per_epoch": plan.per_epoch, "consistency_max_abs_diff": diff,
                "shortlist_train": shortlist_stats(tr_rows), "shortlist_dev": shortlist_stats(dv_rows),
                "dev_commands_trained_on_by_shortlister": sl_seen,
                "resumed_from": start if resume else None}
    with open(os.path.join(out, "run_info.json"), "w") as f:
        json.dump(run_info, f, indent=2)
    log(f"{cfg['base']}: params {counts}; {steps_per_epoch} steps per epoch, {max_steps} steps")

    def evaluate(step: int) -> dict:
        t0 = time.perf_counter()
        row = {"step": step, **(dev_eval(pm, dev_ex, tc["dev_batch"], amp) if dev_ex else {})}
        if goal_dev_ex:
            g = goal_dev_eval(pm, goal_dev_ex, tc["dev_batch"], amp)
            row.update(g)
            if row.get("dev_loss") is not None:        # selection: the mean of both dev losses
                row["dev_loss_step"] = row["dev_loss"]
                row["dev_loss"] = round((row["dev_loss"] + g["goal_dev_loss"]) / 2, 5)
            else:
                row["dev_loss"] = g["goal_dev_loss"]
        row["eval_seconds"] = round(time.perf_counter() - t0, 1)
        return row

    def checkpoint(step: int, row: dict | None) -> None:
        nonlocal best, best_step
        meta = {"step": step, "base": cfg["base"], "dev": row, "params": counts}
        if row is not None and row.get("dev_loss") is not None and (best is None or row["dev_loss"] < best):
            best, best_step = row["dev_loss"], step
            _save(pm, best_dir, cfg, {**meta, "selected_by": "dev_loss"})
            log(f"  new best dev loss {best} at step {step}")
        elif not dev_ex:
            best_step = step
            _save(pm, best_dir, cfg, {**meta, "selected_by": "last (no dev set)"})
        _save(pm, last_dir, cfg, meta, {"optimizer": opt.state_dict(), "step": step, "best": best,
                                        "best_step": best_step})

    pm.model.train()
    if not resume and tc["eval_at_start"]:
        row = evaluate(0)
        _append(dev_path, row)
        log("step 0 dev: " + json.dumps(row))
        checkpoint(0, row)
    t_loop = time.time()
    limit_s = tc["max_minutes"] * 60
    stopped_by = "max_steps"
    done = start
    last_eval = start
    for step in range(start, max_steps):
        t0 = time.perf_counter()
        f = lr_factor(step, warmup, max_steps)
        for g in opt.param_groups:
            g["lr"] = tc["lr"] * f
        torch.manual_seed(cfg["seed"] * 1_000_003 + step)
        opt.zero_grad(set_to_none=True)
        tot, n_ex, n_tok = 0.0, 0, 0
        n_thought, thought_tot = 0, 0.0
        micro = [plan.micro_batch(step * tc["grad_accum"] + a) for a in range(tc["grad_accum"])]
        n_step = sum(len(idx) for _, idx in micro)
        for epoch, idx in micro:
            exs = [example_for(pm.picker, train_moments[i], cfg, epoch) for i in idx]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                logits, toks = pm.logits(exs)
                losses = torch.stack([example_loss(z, e) for z, e in zip(logits, exs)])
            (losses.sum() / n_step).backward()
            # the writing loss: one thought at a time, each with its own backward (a pick graph and a
            # full-vocabulary causal pass together do not fit a 24 GB GPU)
            w_th = float(cfg["goal"].get("thought_weight", 0.5))
            for pair in [e.thought for e in exs if getattr(e, "thought", None)]:
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    wl = pm.thought_loss([pair])
                (wl * w_th / n_step).backward()
                n_thought += 1
                thought_tot += float(wl.detach())
            tot += float(losses.detach().sum())
            n_ex += len(exs)
            n_tok += sum(toks)
        loss = tot / n_ex
        if not torch.isfinite(torch.tensor(loss)):
            raise FloatingPointError(f"non-finite loss {loss} at step {step}")
        gn = torch.nn.utils.clip_grad_norm_(params, tc["grad_clip"])
        opt.step()
        done = step + 1
        if done % tc["log_every"] == 0 or done == max_steps:
            row = {"step": done, "loss": round(loss, 5), "lr": round(tc["lr"] * f, 8), "grad_norm": round(float(gn), 4),
                   "sec": round(time.perf_counter() - t0, 3), "examples": n_ex, "tokens": n_tok,
                   "epoch": round(done * tc["grad_accum"] / plan.per_epoch, 3),
                   **({"thought_loss": round(thought_tot / n_thought, 4), "thoughts": n_thought} if n_thought else {})}
            _append(log_path, row)
            log(json.dumps(row))
        out_of_time = bool(limit_s) and time.time() - t_loop > limit_s
        if done % tc["eval_every"] == 0 or done == max_steps or out_of_time:
            row = evaluate(done)
            _append(dev_path, row)
            log(f"step {done} dev: " + json.dumps(row))
            checkpoint(done, row)
            last_eval = done
        if out_of_time:
            stopped_by = "max_minutes"
            log(f"stopping at step {done}: train.max_minutes={tc['max_minutes']} reached")
            break
    if done != last_eval and done > start:          # (only if the loop ended between evaluations)
        row = evaluate(done)
        _append(dev_path, row)
        checkpoint(done, row)

    dev_rows = [json.loads(l) for l in open(dev_path)] if os.path.exists(dev_path) else []
    by_step = {r["step"]: r for r in dev_rows}
    metrics = {"base": cfg["base"], "k": cfg["shortlist"]["k"], "steps_done": done, "max_steps": max_steps,
               "stopped_by": stopped_by, "best_step": best_step, "best_dev_loss": best,
               "dev_at_best": by_step.get(best_step), "dev_at_start": by_step.get(0),
               "dev_at_last": by_step.get(done), "params": counts,
               "train_loop_seconds_this_session": round(time.time() - t_loop, 1),
               "seconds_this_session": round(time.time() - t_start, 1),
               "n_train_examples": len(train_moments), "n_dev_examples": len(dev_ex)}
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def _shortlister_overlap(spec: str, dev_cmds) -> dict | None:
    """How many of our dev commands the shortlist checkpoint trained on (its split.json):
    its shortlists on those are optimistic. None if the checkpoint has no split.json."""
    if not spec.startswith(pf.TRAINED_PREFIX):
        return None
    run = spec[len(pf.TRAINED_PREFIX):]
    run = os.path.dirname(run) if os.path.basename(os.path.normpath(run)) in ("best", "last") else run
    p = os.path.join(run, "split.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        trained = set(json.load(f)["train_commands"])
    ids = [c.id for c in dev_cmds]
    return {"dev_commands": len(ids), "in_shortlister_training": sum(i in trained for i in ids)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None, help="cpu | mps | cuda[:N]")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--max-minutes", type=float, default=None, help="hard wall-clock limit of the training loop")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args(argv)
    ov = list(args.overrides)
    if args.device:
        if args.device.split(":")[0] not in ("cpu", "mps", "cuda"):
            ap.error("--device must be cpu, mps or cuda[:N]")
        ov.append(f"device={args.device}")
    if args.max_steps is not None:
        ov.append(f"train.max_steps={args.max_steps}")
    if args.max_minutes is not None:
        ov.append(f"train.max_minutes={args.max_minutes}")
    cfg = load_config(args.config, ov)
    metrics = train(cfg, args.out)
    print(json.dumps({k: metrics[k] for k in ("base", "best_step", "best_dev_loss", "steps_done", "stopped_by")}))


if __name__ == "__main__":
    main()
