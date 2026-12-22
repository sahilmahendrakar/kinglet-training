"""The label check: a second model answers every command without seeing the intended action.

This is "checked by a second model", not "verified by execution": nothing is run.

  python -m kinglet.datagen.check train               # round1/work/written.jsonl -> checked.jsonl + rejects
  python -m kinglet.datagen.check measure --set DIR   # how often the checker agrees with hand labels

The checker gets one screen's full rendered candidate list and a batch of requests
(many per call, so the long list is paid for once per call) and answers, for each
request, every candidate that fully does it, or @handoff, or @none.

Decision per written command (intended = the target and its known equivalents):
  keep    the checker's answer is within the intended set (and agrees on slots)
  widen   the answer contains an intended id plus extra ids: the extras go to the
          confirm model; those it confirms join the accepted set
  drop    no overlap, a different kind of answer, or a slot disagreement -> rejects file

One exception: when the writer says
hand-off and the checker says none (or the reverse), both agree that no listed
action does it; the confirm model then decides none vs hand-off, and the row is
kept only if it sides with the writer (verdict "adjudicated").
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict

from kinglet.schema import HANDOFF, NONE, Context, load_commands, load_contexts
from . import common as C
from .teacher import BudgetExceeded, Client, TeacherError, make_client

BATCH = 15

CHECK_SYSTEM = """You label voice commands for a Mac. A person says one step to their Mac. You see everything the Mac can do on the current screen, one candidate per line as "<id> = <label>". For each request, answer with the ids of EVERY candidate that fully does the step on this screen, or "@handoff", or "@none".

The requests come from a speech recogniser: lowercase, no punctuation, and sometimes a misheard word (a homophone or a split or merged word, e.g. "knew" for "new", "spot if i" for "spotify"). Read them as the person said them; if a misheard request is still clearly one action, label it as that action.

""" + C.CONVENTIONS + """

Answer with JSON only:
{"answers": [{"n": <request number>, "answer": ["<id>", ...], "slots": {"<slot name>": "<value>"}}, ...]}
- "answer" holds candidate ids copied exactly from the list, or exactly ["@handoff"], or exactly ["@none"].
- "slots" only when the answer is an action with <slot> names in its label (e.g. <query>, <path>, <text>, <url>): give each slot's value as an exact run of words from the request. Otherwise {}.
- Answer every request once, in order."""


def checker_prompt(ctx: Context, items: list[dict]) -> str:
    reqs = []
    for it in items:
        line = f'{it["n"]}. "{it["text"]}"'
        if it.get("of", 1) > 1:
            line += f' (step {it["step_number"]} of {it["of"]} in "{it["utterance"]}")'
        reqs.append(line)
    return ("SCREEN\n" + C.render_screen(ctx) + "\n\nREQUESTS\n" + "\n".join(reqs)
            + "\n\nLabel every request. JSON only.")


def _validator(ctx: Context, ns: list[int]):
    ids = {c.id for c in ctx.candidates if not C.is_masked(c)}

    def v(obj):
        errs = []
        if not isinstance(obj, dict) or not isinstance(obj.get("answers"), list):
            return ['top level must be {"answers": [...]}']
        got = {}
        for a in obj["answers"]:
            if not isinstance(a, dict) or "n" not in a or not isinstance(a.get("answer"), list):
                errs.append(f"bad entry {str(a)[:80]}")
                continue
            ans = a["answer"]
            if not ans:
                errs.append(f'request {a["n"]}: empty answer (use ["@none"])')
            for x in ans:
                if x in (HANDOFF, NONE):
                    if len(ans) != 1:
                        errs.append(f'request {a["n"]}: {x} must be the only answer')
                elif x not in ids:
                    errs.append(f'request {a["n"]}: unknown id {x!r}')
            if "slots" in a and not isinstance(a["slots"], dict):
                errs.append(f'request {a["n"]}: slots must be an object')
            got[a["n"]] = a
        missing = [n for n in ns if n not in got]
        if missing:
            errs.append(f"missing answers for requests {missing[:20]}")
        return errs
    return v


def run_checker(client: Client, ctx: Context, items: list[dict], stage: str = "check") -> dict[int, dict]:
    """items: dicts with n, text (and optionally utterance, step_number, of). Returns n -> answer dict."""
    res = run_checker_many(client, [(ctx, items)], stage=stage)
    return {n: a for (cid, n), a in res.items()}


def run_checker_many(client: Client, jobs: list[tuple[Context, list[dict]]], stage: str = "check",
                     batch: int | None = None, keys: list | None = None, model: str | None = None,
                     params: dict | None = None, role: str = "checker") -> dict[tuple, dict]:
    """All screens' batches in one bounded-concurrency pool. Returns (job key, n) -> answer,
    where the job key is the context id unless `keys` are given (one per job). `model` and
    `params` default to the checker role (the second checker passes its own)."""
    m = model or C.model("checker")
    prm = params if params is not None else C.params("checker")
    bs = batch or BATCH
    keys = keys or [ctx.id for ctx, _ in jobs]
    work = [(ctx, items[i:i + bs], key) for (ctx, items), key in zip(jobs, keys) for i in range(0, len(items), bs)]

    def ask(ctx, b, key):
        obj = client.ask_json(m, CHECK_SYSTEM, checker_prompt(ctx, b), prm,
                              validate=_validator(ctx, [it["n"] for it in b]), stage=stage, role=role)
        return {(key, a["n"]): {"answer": list(dict.fromkeys(a["answer"])), "slots": a.get("slots") or {}}
                for a in obj["answers"] if a["n"] in {it["n"] for it in b}}

    def one(job):
        """A batch that still fails after the re-asks is split in halves and asked again,
        down to single requests; a single request that fails stays unanswered."""
        ctx, b, key = job
        try:
            return ask(ctx, b, key)
        except BudgetExceeded:
            raise
        except TeacherError as e:
            if len(b) == 1:
                client.reask_log.append({"stage": stage, "attempt": -1, "errors": f"unanswered {ctx.id} n={b[0]['n']}: {e}"[:300]})
                return {}
            h = len(b) // 2
            return {**one((ctx, b[:h], key)), **one((ctx, b[h:], key))}
    out: dict[tuple[str, int], dict] = {}
    for job, res in zip(work, client.map(one, work)):
        if isinstance(res, Exception):
            print(f"  checker batch failed ({job[0].id}, {len(job[1])} requests): {str(res)[:200]}", file=sys.stderr)
            continue
        out.update(res)
    return out


# ---------------------------------------------------------------- decision logic

def _norm_slot(v: str) -> str:
    w = C.norm_text(v).split()
    while w and w[0] in ("the", "some", "my", "a", "an"):
        w = w[1:]
    return " ".join(w)


def decide(gold_type: str, intended: set[str], slots: dict[str, str], checker: dict | None) -> tuple[str, set[str]]:
    """Return (verdict, extra ids). verdict in keep | widen | drop | no-answer."""
    if checker is None:
        return "no-answer", set()
    ans = set(checker["answer"])
    if gold_type == "handoff":
        return ("keep" if ans == {HANDOFF} else "drop"), set()
    if gold_type == "none":
        return ("keep" if ans == {NONE} else "drop"), set()
    if not (ans & intended):
        return "drop", set()
    if slots:
        cs = checker.get("slots") or {}
        for k, v in slots.items():
            if _norm_slot(cs.get(k, "")) != _norm_slot(v):
                return "drop", set()
    extra = ans - intended
    return ("widen" if extra else "keep"), extra


ADJUDICATE_SYSTEM = """You are the senior reviewer of labels for Mac voice commands. Each case is a spoken request on a Mac screen for which a first annotator found that NO single listed action does it. Decide which of two answers is right:
- "none": the request is complete and specific and would be ONE direct action (one menu command, one button, one app to open, one setting) if the Mac offered it, but it is not on the list.
- "handoff": the request needs judgement, information that is not on the screen (what is in files, notes, messages, listening history, the web), or several actions in a row, or bulk or conditional work. A bigger agent must plan it.

""" + C.CONVENTIONS + """

Answer with JSON only: {"cases": [{"n": <case number>, "answer": "none" | "handoff", "reason": "<short>"}]}"""


def run_adjudicate(client: Client, cases: list[dict], ctxs: dict[str, Context], batch: int = 20) -> dict[int, str]:
    """none vs hand-off, for requests the checker and the writer agree no listed action does."""
    m = C.model("confirm")

    def val(ns):
        def v(obj):
            if not isinstance(obj, dict) or not isinstance(obj.get("cases"), list):
                return ['top level must be {"cases": [...]}']
            got = {c.get("n"): c for c in obj["cases"] if isinstance(c, dict)}
            errs = [f"missing case {n}" for n in ns if n not in got]
            errs += [f"case {n}: answer must be none or handoff" for n in ns
                     if n in got and got[n].get("answer") not in ("none", "handoff")]
            return errs
        return v
    out: dict[int, str] = {}
    batches = [cases[i:i + batch] for i in range(0, len(cases), batch)]

    def one(b):
        prompt = "\n".join(f'{c["n"]}. [{ctxs[c["context_id"]].front_app} in front] "{c["text"]}"' for c in b)
        obj = client.ask_json(m, ADJUDICATE_SYSTEM, prompt + "\n\nJSON only.", C.params("confirm"),
                              validate=val([c["n"] for c in b]), stage="adjudicate", role="confirm")
        return {c["n"]: c["answer"] for c in obj["cases"]}
    for res in client.map(one, batches):
        if isinstance(res, Exception):
            print(f"  adjudicate batch failed: {res}", file=sys.stderr)
            continue
        out.update(res)
    return out


def special_conflict(r: dict, checker: dict | None) -> bool:
    """Writer says none and checker says hand-off, or the other way round."""
    if checker is None or r["gold_type"] not in ("none", "handoff"):
        return False
    other = HANDOFF if r["gold_type"] == "none" else NONE
    return checker["answer"] == [other]


CONFIRM_SYSTEM = """You are the senior reviewer of labels for Mac voice commands. For each case you get a spoken request, the screen it is said on (front app), the action it was written for, and one or more OTHER candidate actions that a second annotator also proposed. For each other candidate decide whether it ALSO fully does the request on this screen, exactly as well as the intended action, following the conventions. Partly right, a different effect, a different state, a broader or narrower action: answer false.

""" + C.CONVENTIONS + """

Answer with JSON only:
{"cases": [{"n": <case number>, "verdicts": [{"id": "<candidate id>", "fully_does_it": true|false, "reason": "<short>"}]}]}"""


def confirm_prompt(cases: list[dict], ctxs: dict[str, Context]) -> str:
    out = []
    for cs in cases:
        ctx = ctxs[cs["context_id"]]
        have = ctx.by_id()
        out.append(f'CASE {cs["n"]}\n{ctx.line()}\nrequest: "{cs["text"]}"\n'
                   f"intended: " + "; ".join(C.render_line(have[i]) for i in sorted(cs["intended"])) + "\n"
                   "other candidates:\n" + "\n".join("  " + C.render_line(have[i]) for i in sorted(cs["extra"])))
    return "\n\n".join(out) + "\n\nJudge every other candidate of every case. JSON only."


def run_confirm(client: Client, cases: list[dict], ctxs: dict[str, Context], batch: int = 15,
                model: str | None = None, params: dict | None = None, stage: str = "confirm") -> dict[int, dict[str, bool]]:
    m = model or C.model("confirm")
    prm = params if params is not None else C.params("confirm")

    def val(ns, extras):
        def v(obj):
            if not isinstance(obj, dict) or not isinstance(obj.get("cases"), list):
                return ['top level must be {"cases": [...]}']
            got = {c.get("n"): c for c in obj["cases"] if isinstance(c, dict)}
            errs = [f"missing case {n}" for n in ns if n not in got]
            for n in ns:
                if n in got:
                    ids = {x.get("id") for x in got[n].get("verdicts", []) if isinstance(x, dict)}
                    if not extras[n] <= ids:
                        errs.append(f"case {n}: judge every other candidate {sorted(extras[n] - ids)}")
            return errs
        return v

    out: dict[int, dict[str, bool]] = {}
    batches = [cases[i:i + batch] for i in range(0, len(cases), batch)]

    def one(b):
        extras = {c["n"]: set(c["extra"]) for c in b}
        obj = client.ask_json(m, CONFIRM_SYSTEM, confirm_prompt(b, ctxs), prm,
                              validate=val([c["n"] for c in b], extras), stage=stage, role="confirm")
        return {c["n"]: {x["id"]: bool(x.get("fully_does_it")) for x in c["verdicts"]} for c in obj["cases"]}
    for res in client.map(one, batches):
        if isinstance(res, Exception):
            print(f"  confirm batch failed: {res}", file=sys.stderr)
            continue
        out.update(res)
    return out


def apply_checks(rows: list[dict], answers: dict[str, dict], confirms: dict[str, dict[str, bool]],
                 adjudicated: dict[str, str] | None = None):
    """rows: written commands (one step each) with id, gold_type, intended, slots.
    answers: row id -> checker answer; confirms: row id -> {extra id: bool};
    adjudicated: row id -> "none" | "handoff" for none/hand-off conflicts.
    Returns kept rows (with accepted ids) and rejects."""
    kept, rejects = [], []
    adjudicated = adjudicated or {}
    for r in rows:
        ch = answers.get(r["id"])
        verdict, extra = decide(r["gold_type"], set(r["intended"]), r.get("slots", {}), ch)
        r = dict(r, checker=ch, verdict=verdict)
        if verdict == "drop" and special_conflict(r, ch):
            adj = adjudicated.get(r["id"])
            r["adjudicated"] = adj
            if adj == r["gold_type"]:
                kept.append(dict(r, verdict="adjudicated", accepted=[]))
                continue
            rejects.append(dict(r, reason="checker disagrees (none vs hand-off), adjudication "
                                + ("agrees with checker" if adj else "missing")))
            continue
        if verdict == "keep":
            kept.append(dict(r, accepted=sorted(r["intended"])))
        elif verdict == "widen":
            conf = confirms.get(r["id"])
            if conf is None:
                rejects.append(dict(r, reason="widen not confirmed (no confirm answer)"))
                continue
            yes = {i for i in extra if conf.get(i)}
            kept.append(dict(r, accepted=sorted(set(r["intended"]) | yes), widened=sorted(yes),
                             widen_refused=sorted(extra - yes)))
        else:
            reason = {"drop": "checker disagrees", "no-answer": "checker gave no answer"}[verdict]
            if verdict == "drop" and ch and set(ch["answer"]) & set(r["intended"]):
                reason = "slot disagreement"
            rejects.append(dict(r, reason=reason))
    return kept, rejects


# ---------------------------------------------------------------- CLIs

def cmd_measure(args):
    """Measure the checker on a hand-labelled set. The output is a measurement only: no prompt or
    training-data code reads it."""
    set_dir = args.set
    ctxs = load_contexts(f"{set_dir}/contexts.jsonl")
    cmds = load_commands(f"{set_dir}/commands.jsonl")
    client = make_client(root=C.CACHE_DIR, ledger_path=C.LEDGER, max_workers=args.workers)
    by_ctx: dict[str, list] = defaultdict(list)
    for cmd in cmds:
        for i, s in enumerate(cmd.steps):
            by_ctx[s.context_id].append((f"{cmd.id}/s{i}", s, cmd, i))
    rows, exact, inset, overlap, n = [], 0, 0, 0, 0
    per_kind: dict[str, Counter] = defaultdict(Counter)
    jobs = []
    for cid, steps in by_ctx.items():
        jobs.append((ctxs[cid], [{"n": k + 1, "text": s.text, "utterance": cmd.utterance, "step_number": i + 1,
                                  "of": len(cmd.steps)} for k, (key, s, cmd, i) in enumerate(steps)]))
    ans = run_checker_many(client, jobs, stage="measure")
    for cid, steps in by_ctx.items():
        for k, (key, s, cmd, i) in enumerate(steps):
            g = set(s.gold.candidate_ids) if s.gold.type == "candidate" else {HANDOFF if s.gold.type == "handoff" else NONE}
            got = ans.get((cid, k + 1))
            a = set((got or {}).get("answer", []))
            n += 1
            e, ins, o = a == g, bool(a) and a <= g, bool(a & g)
            exact, inset, overlap = exact + e, inset + ins, overlap + o
            kind = s.tags[0] if s.tags else s.gold.type
            per_kind[kind].update({"n": 1, "exact": e, "within": ins, "overlap": o, "unanswered": got is None})
            if not e:
                rows.append({"step": key, "context": cid, "gold": sorted(g), "checker": sorted(a),
                             "status": "unanswered" if got is None else
                             ("within" if ins else ("overlap" if o else "disagree"))})
    res = {"checker_model": C.model("checker"), "steps": n,
           "exact_match": round(exact / n, 4), "checker_within_gold": round(inset / n, 4),
           "any_overlap": round(overlap / n, 4), "hard_disagreements": sum(r["status"] == "disagree" for r in rows),
           "unanswered": sum(r["status"] == "unanswered" for r in rows), "params": C.params("checker"),
           "per_kind": {k: {kk: (round(vv / v["n"], 3) if kk != "n" else vv) for kk, vv in v.items()}
                        for k, v in per_kind.items()},
           "ledger": client.ledger.summary(), "rows": rows}
    out = os.path.join(C.WORK_DIR, "checker_vs_hand_labels.json")
    os.makedirs(C.WORK_DIR, exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("rows",)}, indent=1))


def cmd_train(args):
    ctxs = C.load_screens()
    rows = C.read_jsonl(os.path.join(C.WORK_DIR, "written.jsonl"))
    client = make_client(root=C.CACHE_DIR, ledger_path=C.LEDGER, max_workers=args.workers)
    by_ctx: dict[str, list] = defaultdict(list)
    for r in rows:
        by_ctx[r["context_id"]].append(r)
    answers: dict[str, dict] = {}
    try:
        jobs, order = [], {}
        for cid, rs in sorted(by_ctx.items()):
            # batches follow the writer jobs (stable order inside), so new writer jobs make new
            # batches and leave the cached ones untouched
            groups: dict[str, list] = defaultdict(list)
            for r in sorted(rs, key=lambda r: r["id"]):
                groups[r.get("jobkey", "")].append(r)
            for gk, grs in sorted(groups.items()):
                for i in range(0, len(grs), BATCH):
                    chunk = grs[i:i + BATCH]
                    key = (cid, gk, i)
                    order[key] = chunk
                    jobs.append((ctxs[cid], [{"n": k + 1, "text": r["text"]} for k, r in enumerate(chunk)], key))
            print(f"check {cid}: {len(rs)} requests")
        ans = run_checker_many(client, [(c, items) for c, items, _ in jobs], keys=[k for _, _, k in jobs])
        for key, rs in order.items():
            for k, r in enumerate(rs):
                if (key, k + 1) in ans:
                    answers[r["id"]] = ans[(key, k + 1)]
        cases, idx = [], {}
        for r in rows:
            v, extra = decide(r["gold_type"], set(r["intended"]), r.get("slots", {}), answers.get(r["id"]))
            if v == "widen":
                n = len(cases) + 1
                idx[n] = r["id"]
                cases.append({"n": n, "context_id": r["context_id"], "text": r["text"],
                              "intended": sorted(r["intended"]), "extra": sorted(extra)})
        print(f"confirm: {len(cases)} widen cases, spend so far ${client.ledger.total():.3f}")
        conf_n = run_confirm(client, cases, ctxs)
        adj_cases, adj_idx = [], {}
        for r in rows:
            if special_conflict(r, answers.get(r["id"])):
                n = len(adj_cases) + 1
                adj_idx[n] = r["id"]
                adj_cases.append({"n": n, "context_id": r["context_id"], "text": r["text"]})
        print(f"adjudicate: {len(adj_cases)} none/hand-off conflicts, spend so far ${client.ledger.total():.3f}")
        adj = {adj_idx[n]: v for n, v in run_adjudicate(client, adj_cases, ctxs).items()}
    except BudgetExceeded as e:
        print(f"STOP: {e}", file=sys.stderr)
        raise SystemExit(2)
    confirms = {idx[n]: v for n, v in conf_n.items()}
    kept, rejects = apply_checks(rows, answers, confirms, adj)
    C.write_jsonl(os.path.join(C.WORK_DIR, "check_reasks.jsonl"), client.reask_log)
    C.write_jsonl(os.path.join(C.WORK_DIR, "checked.jsonl"), kept)
    C.write_jsonl(os.path.join(C.OUT_DIR, "rejects.jsonl"), rejects)
    st = Counter(r["verdict"] for r in kept) + Counter(r["verdict"] for r in rejects)
    print(dict(st), "kept", len(kept), "rejected", len(rejects), "client", client.stats,
          "spend", round(client.ledger.total(), 4))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m kinglet.datagen.check")
    ap.add_argument("what", choices=["train", "measure"])
    ap.add_argument("--set", help="measure: a labelled set (contexts.jsonl, commands.jsonl)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    if args.what == "measure" and not args.set:
        ap.error("measure needs --set")
    {"train": cmd_train, "measure": cmd_measure}[args.what](args)


if __name__ == "__main__":
    main()
