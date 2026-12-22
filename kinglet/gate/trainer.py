"""The training loop of the gate decision model.

Per step: a deterministic batch of screen groups (data.BatchPlan) -> per-group augmented
views (data.make_view) -> family.forward -> shared decision loss (multi-positive softmax
over [candidates, wait, hand off, none], optional distillation) + the family's extra loss
-> AdamW with separate learning rates for the pretrained encoder and the new head.
Every `eval_every` steps: dev loss + harness metrics, best/last checkpoints.

Reproducibility: the batch for step t, its augmentation and the torch RNG (dropout) are
all derived from (seed, t), so a CPU run gives the same numbers again, also after resume.
"""
from __future__ import annotations

import json
import os
import platform
import random
import time

import torch

from . import checkpoint as ckpt
from . import config as C
from .data import BatchPlan, make_view, prepare
from .evaluation import DevSet, dev_loss, harness_metrics
from .families import get_family
from .losses import TeacherScores, distill_kl, distill_moment, multi_positive_nll
from ..schema import NOT_YET

# keys that may differ between the saved config and a resumed run
RESUME_FREE = {("train", "max_steps"), ("device",), ("train", "num_threads"), ("train", "eval_every"),
               ("train", "log_every")}


def _diff(a, b, path=()):
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in set(a) | set(b):
            out += _diff(a.get(k), b.get(k), path + (k,))
        return out
    return [] if a == b else [path]


def decision_loss(out, final_weight: float, teacher: TeacherScores | None, dcfg: dict):
    """Weighted mean multi-positive NLL over all moments of the batch (+ distillation).

    Distillation: `weight` x the weighted mean of T^2 KL(teacher || student) over the moments
    that get it (losses.distill_moment: teacher-scored, and with `acting_only` only where
    the gold includes a candidate), on the options both sides see (without the fixed
    answers unless `fixed_answers`). Averaged over those moments, not the whole batch, so
    `weight` does not depend on how many moments of a batch are covered."""
    tot = tot_w = 0.0
    kl_tot = kl_w = 0.0
    n_kl = 0
    stats = {"n": 0, "wait_argmax_nonfinal": 0, "wait_argmax_final": 0, "n_nonfinal": 0, "n_final": 0,
             "p_wait_nonfinal": 0.0, "p_wait_final": 0.0}
    for s in out.scored:
        dev = s.logits.device
        gold = torch.tensor([[o in set(m.gold_ids) for o in s.option_ids] for m in s.moments], device=dev)
        w = torch.tensor([final_weight if m.is_final else 1.0 for m in s.moments], device=dev)
        nll = multi_positive_nll(s.logits, gold)
        tot = tot + (nll * w).sum()
        tot_w += float(w.sum())
        if teacher is not None:
            t, sup = teacher.rows([m.id for m in s.moments], s.option_ids, dcfg["fixed_answers"])
            on = torch.tensor([distill_moment(m, teacher, dcfg["acting_only"]) for m in s.moments])
            sup = sup & on[:, None]
            on = sup.sum(1) >= 2                      # distill_kl gives 0 to rows with < 2 options
            kl = distill_kl(s.logits, t.to(dev), sup.to(dev), dcfg["temperature"])
            kl_tot = kl_tot + (kl * w).sum()
            kl_w += float(w[on.to(dev)].sum())
            n_kl += int(on.sum())
        with torch.no_grad():
            wi = s.option_ids.index(NOT_YET)
            p = torch.softmax(s.logits.float(), 1)[:, wi]
            arg = s.logits.argmax(1) == wi
            for b, m in enumerate(s.moments):
                k = "final" if m.is_final else "nonfinal"
                stats["n_" + k] += 1
                stats["wait_argmax_" + k] += int(arg[b])
                stats["p_wait_" + k] += float(p[b])
            stats["n"] += len(s.moments)
    loss = tot / tot_w
    logs = {"decision_loss": float(loss.detach())}
    if teacher is not None:
        kl_mean = kl_tot / kl_w if kl_w else kl_tot * 0.0
        loss = loss + dcfg["weight"] * kl_mean
        logs["distill_kl"] = float(kl_mean.detach()) if torch.is_tensor(kl_mean) else kl_mean
        logs["distill_frac"] = round(n_kl / stats["n"], 4) if stats["n"] else 0.0
    for k in ("final", "nonfinal"):
        n = stats["n_" + k]
        logs[f"wait_argmax_{k}"] = round(stats["wait_argmax_" + k] / n, 4) if n else None
        logs[f"p_wait_{k}"] = round(stats["p_wait_" + k] / n, 4) if n else None
    return loss, logs


def distill_coverage(moments, teacher: TeacherScores, acting_only: bool) -> dict:
    """How many training moments the teacher file covers (a check that the ids match)."""
    ids = {m.id for m in moments}
    return {"train_moments": len(moments), "with_teacher": sum(m.id in teacher for m in moments),
            "distilled": sum(distill_moment(m, teacher, acting_only) for m in moments),
            "teacher_rows_not_in_train": sum(1 for i in teacher.by_id if i not in ids)}


def lr_factor(step: int, warmup: int, total: int) -> float:
    """Linear warm-up, then linear decay to 0 at `total`."""
    if warmup and step < warmup:
        return (step + 1) / warmup
    return max(0.0, (total - step) / max(1, total - warmup))


def _append(path: str, row: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def _truncate_log(path: str, last_step: int) -> None:
    """Drop rows after `last_step` (written by a run that died after its last checkpoint)."""
    if not os.path.exists(path):
        return
    with open(path) as f:
        rows = [l for l in f if l.strip() and json.loads(l).get("step", -1) <= last_step]
    with open(path, "w") as f:
        f.writelines(rows)


def train(cfg: dict, out: str, log=print) -> dict:
    device = cfg["device"]
    tc, aug, dcfg = cfg["train"], cfg["augment"], cfg["distill"]
    if tc["amp"] not in ("bf16", "off"):
        raise ValueError(f"train.amp must be bf16 or off, got {tc['amp']!r}")
    if tc["num_threads"]:
        torch.set_num_threads(tc["num_threads"])
    os.makedirs(out, exist_ok=True)
    last_dir, best_dir = os.path.join(out, "last"), os.path.join(out, "best")
    log_path, dev_path = os.path.join(out, "train_log.jsonl"), os.path.join(out, "dev_metrics.jsonl")
    resume = os.path.exists(os.path.join(last_dir, "train_state.pt"))
    if resume:
        saved, _, _ = ckpt.load(last_dir)
        bad = [p for p in _diff(saved, cfg) if p not in RESUME_FREE]
        if bad:
            raise ValueError(f"{out} holds a run with a different config ({['.'.join(p) for p in bad][:5]}); "
                             f"use a new --out")
    elif any(os.path.exists(os.path.join(out, f)) for f in ("train_log.jsonl", "metrics.json")):
        raise ValueError(f"{out} has training output but no last/ checkpoint; use a new --out")
    C.dump(cfg, os.path.join(out, "resolved_config.yaml"))

    seed = cfg["seed"]
    random.seed(seed)
    torch.manual_seed(seed)
    t_prep = time.perf_counter()
    data = prepare(cfg)
    with open(os.path.join(out, "split.json"), "w") as f:
        json.dump({"folders": data.folders, "train_commands": [c.id for c in data.train_cmds],
                   "dev_commands": [c.id for c in data.dev_cmds], "held_out_contexts": data.held_contexts,
                   "n_train_moments": len(data.train_moments), "n_dev_moments": len(data.dev_moments)},
                  f, indent=1)
    with open(os.path.join(out, "leakage.json"), "w") as f:
        json.dump({**data.leakage, "test_context_overlap": data.test_context_overlap}, f, indent=1)
    log(f"data: {len(data.train_cmds)} train / {len(data.dev_cmds)} dev commands, "
        f"{len(data.train_moments)} / {len(data.dev_moments)} moments; leakage vs test: "
        f"{data.leakage['exact']} exact, {data.leakage['near']} near-duplicate texts")

    fam = get_family(cfg["family"])(cfg)
    model = fam.build().to(device)
    fam.prepare(data, device)
    teacher = TeacherScores(dcfg["teacher_scores"]) if dcfg["enabled"] else None
    if teacher is not None:
        cov = distill_coverage(data.train_moments, teacher, dcfg["acting_only"])
        with open(os.path.join(out, "distill_coverage.json"), "w") as f:
            json.dump(cov, f, indent=1)
        log(f"distill: {cov}")
        if not cov["distilled"]:
            raise ValueError(f"distill: no training moment has teacher scores in {dcfg['teacher_scores']} "
                             f"(moment ids must match kinglet.schema.expand ids of the training set)")
    enc_ids = {id(p) for p in fam.encoder_params(model)}
    enc_p = [p for p in model.parameters() if id(p) in enc_ids and p.requires_grad]
    head_p = [p for p in model.parameters() if id(p) not in enc_ids and p.requires_grad]
    groups = [g for g in ({"params": enc_p, "base_lr": tc["lr_encoder"]},
                          {"params": head_p, "base_lr": tc["lr_head"]}) if g["params"]]
    opt = torch.optim.AdamW(groups, lr=tc["lr_head"], weight_decay=tc["weight_decay"])
    counts = fam.param_counts(model)
    counts["trainable"] = sum(p.numel() for g in groups for p in g["params"])
    plan = BatchPlan(data.train_moments, tc["moments_per_context"], tc["contexts_per_batch"], seed)
    devset = DevSet(data.dev_moments, fam.eval_prefilter, device) if data.dev_moments else None
    prep_s = time.perf_counter() - t_prep

    start, best, best_step = 0, None, None
    if resume:
        st = torch.load(os.path.join(last_dir, "train_state.pt"), map_location="cpu", weights_only=False)
        model.load_state_dict(torch.load(os.path.join(last_dir, "model.pt"), map_location="cpu",
                                         weights_only=True))
        opt.load_state_dict(st["optimizer"])
        start, best, best_step = st["step"], st["best"], st["best_step"]
        _truncate_log(log_path, start)
        _truncate_log(dev_path, start)
        log(f"resuming from step {start} (best {best} at step {best_step})")
    run_info = {"machine": platform.platform(), "torch": torch.__version__,
                "device": device, "params": counts, "batches_per_epoch": plan.batches_per_epoch,
                "prepare_seconds": round(prep_s, 1), "resumed_from": start if resume else None}
    with open(os.path.join(out, "run_info.json"), "w") as f:
        json.dump(run_info, f, indent=2)
    log(f"{cfg['family']}: params {counts}; {plan.batches_per_epoch} batches per epoch")

    sel = tc["select_metric"]
    amp = device.startswith("cuda") and tc["amp"] == "bf16"

    def evaluate(step: int) -> dict:
        model.eval()
        t0 = time.perf_counter()
        row = {"step": step}
        if devset is not None:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                row["dev_loss"] = round(dev_loss(fam, model, data.dev_moments, tc["moments_per_context"],
                                                 tc["contexts_per_batch"], tc["final_weight"]), 5)
            picker = fam.make_picker(model, device, "dev")
            with torch.no_grad():
                row.update(harness_metrics(picker, devset))
                row.update(fam.dev_extra(model, picker, data.dev_moments))
        row["eval_seconds"] = round(time.perf_counter() - t0, 1)
        model.train()
        return row

    def is_better(row) -> bool:
        if sel not in row or row[sel] is None:
            raise ValueError(f"train.select_metric {sel!r} is not in the dev metrics {sorted(row)}")
        return best is None or (row[sel] < best if sel == "dev_loss" else row[sel] > best)

    def checkpoint(step: int, row: dict | None):
        nonlocal best, best_step
        meta = {"step": step, "family": cfg["family"], "dev": row, "params": counts}
        if row is not None and devset is not None and is_better(row):
            best, best_step = row[sel], step
            ckpt.save(best_dir, cfg, model, {**meta, "selected_by": sel})
            log(f"  new best {sel} = {best} at step {step}")
        if devset is None:           # nothing to select on: best = last
            ckpt.save(best_dir, cfg, model, {**meta, "selected_by": "last (no dev set)"})
            best_step = step
        ckpt.save(last_dir, cfg, model, meta,
                  {"optimizer": opt.state_dict(), "step": step, "best": best, "best_step": best_step})

    model.train()
    if not resume and tc["eval_at_start"]:
        row = evaluate(0)
        _append(dev_path, row)
        log("step 0 dev: " + json.dumps({k: row.get(k) for k in ("dev_loss", "cand_top1_last_word",
                                                                  "step_right_first_time", "wrong_fire_rate")}))
        checkpoint(0, row)
    t_run = time.perf_counter()
    for step in range(start, tc["max_steps"]):
        t0 = time.perf_counter()
        f = lr_factor(step, tc["warmup_steps"], tc["max_steps"])
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * f
        views = []
        for gi, g in enumerate(plan.batch(step)):
            ms = [data.train_moments[i] for i in g.moment_idx]
            rng = random.Random(f"{seed}/aug/{step}/{gi}")
            views.append(make_view(ms[0].context, ms, rng, aug))
        torch.manual_seed(seed * 1_000_003 + step)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            out_ = fam.forward(model, views, train=True)
            loss, logs = decision_loss(out_, tc["final_weight"], teacher, dcfg)
            if out_.extra_loss is not None:
                loss = loss + out_.extra_loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss {float(loss)} at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], tc["grad_clip"])
        opt.step()
        done = step + 1
        if done % tc["log_every"] == 0 or done == tc["max_steps"]:
            row = {"step": done, "loss": round(float(loss.detach()), 5), "lr_factor": round(f, 5),
                   "grad_norm": round(float(gn), 4), "sec": round(time.perf_counter() - t0, 3),
                   "epoch": round(done / plan.batches_per_epoch, 3), **logs, **out_.logs}
            _append(log_path, row)
            log(json.dumps(row))
        if done % tc["eval_every"] == 0 or done == tc["max_steps"]:
            row = evaluate(done)
            _append(dev_path, row)
            log(f"step {done} dev: " + json.dumps({k: row.get(k) for k in (
                "dev_loss", "cand_top1_last_word", "step_right_first_time", "wrong_fire_rate",
                "command_success", "chose_wait_share")}))
            checkpoint(done, row)
    train_s = time.perf_counter() - t_run

    dev_rows = []
    if os.path.exists(dev_path):
        with open(dev_path) as f:
            dev_rows = [json.loads(l) for l in f if l.strip()]
    by_step = {r["step"]: r for r in dev_rows}
    metrics = {"family": cfg["family"], "encoder": cfg["encoder"]["name"], "steps": tc["max_steps"],
               "select_metric": sel, "best_step": best_step, "best_value": best,
               "dev_at_best": by_step.get(best_step), "dev_at_last": by_step.get(tc["max_steps"]),
               "dev_at_start": by_step.get(0), "params": counts,
               "train_seconds_this_session": round(train_s, 1),
               "n_train_moments": len(data.train_moments), "n_dev_moments": len(data.dev_moments),
               "leakage": {k: data.leakage[k] for k in ("exact", "near", "exact_utterances", "near_utterances")}}
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    return metrics

