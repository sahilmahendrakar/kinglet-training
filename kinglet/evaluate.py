"""Score models on a set of commands, one decision per word.

  python -m kinglet.evaluate --set data/test --models embed-minilm --query heard
  python -m kinglet.evaluate --set data/test --models d1-2b --device cuda --prefilter hybrid:32 --query heard
  python -m kinglet.evaluate --set data/test --models d1-2b@runs/action --device cuda \
      --prefilter bienc@runs/gate:16 --query heard --out results/action

For each model it writes, under --out:
  <model>[-tag].json              headline numbers (kinglet.metrics.report)
  <model>[-tag].decisions.jsonl   one row per moment, with the scores that kinglet.system needs
The two models together are scored by kinglet.system (from these rows) and kinglet.end_to_end.
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import time

from .schema import SPECIALS, expand, load_commands, load_contexts, validate
from .metrics import Decision, report, latency_by_options
from .models import make, REGISTRY, valid_name, is_trained, result_stem
from . import prefilter as pf


def _f(x) -> float | None:
    x = float(x)
    return None if (math.isnan(x) or math.isinf(x)) else x


def score_detail(scores: dict[str, float], moment, calibrated: bool = False) -> dict:
    """Facts about one moment's scores that the analysis needs. Candidates only = no fixed answers.

    gold_rank: 1-based rank of the best-scored gold candidate among the candidates the
    picker saw; ties with a wrong candidate count against gold (pessimistic). None when
    the moment's gold has no candidate, or every gold candidate was cut by the shortlist.
    p_best: probability of the best candidate over all options shown (the picker's own
    distribution if it is calibrated, else a softmax of the raw scores).
    """
    cands = [c.id for c in moment.context.candidates]
    cs = sorted(cands, key=lambda c: -scores[c])
    best = cs[0] if cs else None
    best_s = scores[best] if best else None
    second_s = scores[cs[1]] if len(cs) > 1 else None
    allv = [scores[o] for o in moment.option_ids()]
    p_best = None
    if best is not None:
        if calibrated:
            tot = sum(allv)
            p_best = best_s / tot if tot > 0 else None
        else:
            m = max(allv)
            z = sum(math.exp(v - m) for v in allv)
            p_best = math.exp(best_s - m) / z
    gold = set(g for g in moment.gold_ids if g not in SPECIALS) & set(cands)
    rank = ties = None
    if gold:
        g_s = max(scores[g] for g in gold)
        above = sum(1 for c in cands if c not in gold and scores[c] > g_s)
        ties = sum(1 for c in cands if c not in gold and scores[c] == g_s)
        rank = 1 + above + ties
    return {"best_cand": best, "best_cand_score": _f(best_s) if best_s is not None else None,
            "second_cand_score": _f(second_s) if second_s is not None else None,
            "fixed": {s: _f(scores[s]) for s in SPECIALS},
            "p_best": _f(p_best) if p_best is not None else None,
            "gold_rank": rank, "gold_ties": ties}


def run(picker, moments, limit_options: int | None = None, has_gold: list | None = None,
        keep_scores: list | None = None, probs: bool = False) -> list[Decision]:
    """Score every moment. `has_gold[i]`: did the shortlist keep a gold candidate (None = no candidate gold).
    If `keep_scores` is a list, every moment's full score dict is appended to it; `probs`
    marks the rows as probabilities (a calibrated picker) rather than logits, so a reader
    takes their log before a softmax."""
    out = []
    calibrated = bool(getattr(picker, "calibrated", False))
    for i, m in enumerate(moments):
        t0 = time.perf_counter()
        scores = picker.score(m)
        dt = time.perf_counter() - t0
        missing = set(m.option_ids()) - set(scores)
        if missing:
            raise RuntimeError(f"{picker.name} returned no score for {sorted(missing)[:3]} on {m.id}")
        ranked = sorted(m.option_ids(), key=lambda o: -scores[o])
        margin = scores[ranked[0]] - scores[ranked[1]] if len(ranked) > 1 else 0.0
        d = Decision(m, ranked[0], dt, margin)
        d.detail = score_detail(scores, m, calibrated)
        d.shortlist_has_gold = has_gold[i] if has_gold is not None else None
        out.append(d)
        if keep_scores is not None:
            row = {"id": m.id, "scores": {o: _f(scores[o]) for o in m.option_ids()}}
            if probs:
                row["probs"] = True
            keep_scores.append(row)
    return out


def decision_row(d: Decision, shortlist_ms: float | None = None) -> dict:
    m = d.moment
    det = getattr(d, "detail", None) or {}
    return {"id": m.id, "command_id": m.command_id, "step_index": m.step_index,
            "word_index": m.word_index, "n_words": m.n_words, "final": m.is_final,
            "pending": m.pending, "n_options": len(m.option_ids()), "gold": m.gold_ids,
            "choice": d.choice, "ok": d.correct, "ms": round(d.seconds * 1000, 3),
            **det,
            "shortlist_has_gold": getattr(d, "shortlist_has_gold", None),
            "shortlist_ms": shortlist_ms, "tags": m.tags, "gold_type": m.step_gold.type}


def _accepts_device(name: str) -> bool:
    if is_trained(name):
        return True
    import importlib
    mod, cls = REGISTRY[name].split(":")
    try:
        return "device" in inspect.signature(getattr(importlib.import_module(mod), cls).__init__).parameters
    except (ValueError, TypeError):
        return False


def _make(name: str, device: str | None):
    if device and _accepts_device(name):
        return make(name, device=device)
    return make(name)


def read_moment_ids(path: str) -> list[str]:
    """Moment ids, one per line (blank lines and lines starting with # are skipped)."""
    with open(path) as f:
        ids = [l.strip() for l in f if l.strip() and not l.lstrip().startswith("#")]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: a moment id is listed twice")
    return ids


def select_moments(moments, ids: list[str]):
    """The moments with these ids, in set order. An id that is not in the set is an error."""
    want = set(ids)
    unknown = want - {m.id for m in moments}
    if unknown:
        raise ValueError(f"{len(unknown)} moment id(s) not in the set, e.g. {sorted(unknown)[:3]}")
    return [m for m in moments if m.id in want]


def step_gold_candidates(m) -> list[str]:
    """The step's candidate answer(s), also at words before fire_at (where m.gold_ids is just wait)."""
    return list(m.step_gold.candidate_ids) if m.step_gold.type == "candidate" else []


def keep_gold(ranked: list[str], gold: list[str], k: int) -> tuple[list[str], bool]:
    """The top k of `ranked`, with the best-ranked gold candidate swapped in for the k-th if the
    cut lost every gold. For TEACHER SCORING ON TRAINING DATA only: it uses the label."""
    top = ranked[:k]
    if not gold or any(g in top for g in gold) or k < 1:
        return top, False
    best = min((g for g in gold if g in ranked), key=ranked.index, default=None)
    if best is None:
        return top, False
    return top[:-1] + [best], True


def shortlist_all(spec, moments, device: str | None, force_gold: bool = False):
    """Shortlist every moment once, shared by all models. Returns (reduced, has_gold, ms, info).

    has_gold always reports the shortlist's own recall (before any forcing). With
    `force_gold`, a step's gold candidate that the cut lost replaces the K-th candidate
    (labels used: training-data teacher scoring only, never a test measurement)."""
    parsed = pf.parse_spec(spec)
    gold_c = [pf.gold_candidates(m) for m in moments]
    if parsed is None:
        has = [(True if g else None) for g in gold_c]
        return moments, has, [None] * len(moments), {"name": "none", "k": None}
    name, k = parsed
    sl = pf.make_shortlister(name, device=device or "cpu")
    sl.load()
    if moments:
        pf.apply(sl, moments[0], k)   # warm-up, not timed
    reduced, has, ms = [], [], []
    n_forced = 0
    for m, g in zip(moments, gold_c):
        r = pf.apply(sl, m, k)
        if force_gold:
            keep, forced = keep_gold(r.ranked, step_gold_candidates(m), k)
            n_forced += forced
            reduced.append(pf.reduce_moment(m, keep) if forced else r.moment)
        else:
            reduced.append(r.moment)
        has.append(pf.has_gold(r.ranked, g, k) if g else None)
        ms.append(round(r.seconds * 1000, 3))
    fin = [h for m, h in zip(moments, has) if m.is_final and h is not None]
    act = [h for h in has if h is not None]
    srt = sorted(ms)
    info = {"name": name, "k": k,
            "recall_final": round(sum(fin) / len(fin), 4) if fin else None,
            "recall_actionable": round(sum(act) / len(act), 4) if act else None,
            "n_final": len(fin), "n_actionable": len(act),
            "force_gold": force_gold, "n_forced_gold": n_forced,
            "latency_ms": {"p50": srt[len(srt) // 2] if srt else None,
                           "p95": srt[int(0.95 * (len(srt) - 1))] if srt else None}}
    return reduced, has, ms, info


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", required=True, help="folder with contexts.jsonl and commands.jsonl")
    ap.add_argument("--models", nargs="+", default=["rules"],
                    help="registry names (" + ", ".join(sorted(REGISTRY)) + ") or trained checkpoints "
                         "as bienc@RUN (the gate) or d1-2b@RUN (the action model)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--tag", default="")
    ap.add_argument("--limit", type=int, default=0, help="only the first N commands")
    ap.add_argument("--device", default=None,
                    help="cpu | mps | cuda (or cuda:N). Passed to adapters that accept it and "
                         "exported as KINGLET_DEVICE. Default: leave KINGLET_DEVICE / adapter defaults alone.")
    ap.add_argument("--prefilter", default=None, metavar="NAME:K",
                    help="shortlist before the picker: fuzzy|embed|hybrid with K kept candidates "
                         "(e.g. hybrid:32). Default: none, the picker sees the full list.")
    ap.add_argument("--query", default=None, choices=["full", "heard"],
                    help="how the heard words are shown to the model: with the screen-state "
                         "line (full, default) or alone (heard); sets KINGLET_QUERY")
    ap.add_argument("--save-scores", action="store_true",
                    help="also write <model>.scores.jsonl: every option's score at every moment "
                         "(teacher files for kinglet.gate distillation)")
    ap.add_argument("--moments-file", default=None, metavar="PATH",
                    help="only score the moments whose ids are listed in this file (one per line), "
                         "e.g. a subsample of a training set for teacher scoring")
    ap.add_argument("--prefilter-keep-gold", action="store_true",
                    help="with --prefilter: if the shortlist lost the step's gold candidate, swap it in "
                         "for the K-th. Uses the labels: for teacher scoring of TRAINING sets only")
    args = ap.parse_args(argv)
    if args.prefilter_keep_gold and not args.prefilter:
        ap.error("--prefilter-keep-gold needs --prefilter")
    bad = [m for m in args.models if not valid_name(m)]
    if bad:
        ap.error(f"unknown model(s) {bad}: use a registry name or FAMILY@PATH")
    if args.query:
        os.environ["KINGLET_QUERY"] = args.query
    if args.device:
        if args.device.split(":")[0] not in ("cpu", "mps", "cuda"):
            ap.error("--device must be cpu, mps or cuda[:N]")
        os.environ["KINGLET_DEVICE"] = args.device
    try:
        pf.parse_spec(args.prefilter)
    except ValueError as e:
        ap.error(str(e))

    contexts = load_contexts(os.path.join(args.set, "contexts.jsonl"))
    commands = load_commands(os.path.join(args.set, "commands.jsonl"))
    errs = validate(commands, contexts)
    if errs:
        raise SystemExit("the set has problems:\n  " + "\n  ".join(errs[:40]))
    if args.limit:
        commands = commands[: args.limit]
    moments = [m for c in commands for m in expand(c, contexts)]
    if args.moments_file:
        try:
            moments = select_moments(moments, read_moment_ids(args.moments_file))
        except ValueError as e:
            ap.error(f"--moments-file: {e}")
    print(f"{len(commands)} commands, {len(moments)} decision moments, {len(contexts)} contexts"
          + (f" (subset from {args.moments_file})" if args.moments_file else ""))

    reduced, has_gold, sl_ms, sl_info = shortlist_all(args.prefilter, moments, args.device,
                                                      force_gold=args.prefilter_keep_gold)
    if sl_info["name"] != "none":
        print(f"shortlist {sl_info['name']}:{sl_info['k']}  recall last word {sl_info['recall_final']}  "
              f"all acting moments {sl_info['recall_actionable']}  p50 {sl_info['latency_ms']['p50']} ms")

    os.makedirs(args.out, exist_ok=True)
    for name in args.models:
        stem = os.path.join(args.out, f"{result_stem(name)}{('-' + args.tag) if args.tag else ''}")
        picker = _make(name, args.device)
        picker.load()
        picker.warm(list(contexts.values()))          # untimed per-screen work (embed every candidate once)
        if reduced:
            picker.score(reduced[0])                  # warm-up, not timed
        all_scores = [] if args.save_scores else None
        decisions = run(picker, reduced, has_gold=has_gold, keep_scores=all_scores,
                        probs=bool(getattr(picker, "calibrated", False)))
        rep = report(decisions)
        fin = [d for d in decisions if d.moment.is_final]
        kept = [d for d in fin if d.shortlist_has_gold is not False]
        rep.update({
            "model": name, "info": picker.info(), "calibrated": bool(getattr(picker, "calibrated", False)),
            "set": args.set, "moments_file": args.moments_file,
            "query_style": os.environ.get("KINGLET_QUERY", "full"),
            "device": args.device or os.environ.get("KINGLET_DEVICE") or "default",
            "prefilter": sl_info,
            "steps_gold_cut_by_shortlist": sum(1 for d in fin if d.shortlist_has_gold is False),
            "step_right_first_time_given_shortlist_kept_gold":
                round(sum(d.correct for d in kept) / len(kept), 4) if kept else None,
            "latency_by_options": latency_by_options(decisions),
        })
        with open(stem + ".json", "w") as f:
            json.dump(rep, f, indent=2)
        with open(stem + ".decisions.jsonl", "w") as f:
            for d, ms in zip(decisions, sl_ms):
                f.write(json.dumps(decision_row(d, ms)) + "\n")
        if all_scores is not None:
            with open(stem + ".scores.jsonl", "w") as f:
                for row in all_scores:
                    f.write(json.dumps(row) + "\n")
        print(f"{name:28s} right-first-time {rep['step_right_first_time']}  "
              f"wrong-fire {rep['wrong_fire_rate']}  command {rep['command_success']}  "
              f"p50 {rep['latency_ms']['p50']} ms")


if __name__ == "__main__":
    main()
