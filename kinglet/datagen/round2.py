"""Round 2: hard cases, a second checker and completeness, on top of round 1.

  python -m kinglet.datagen.round2 write      # hard cases and openers               -> work/written.jsonl
  python -m kinglet.datagen.round2 check      # first blind check                    -> work/checked1.jsonl
  python -m kinglet.datagen.round2 base       # round 1's checked rows (no calls)    -> work/base.jsonl
  python -m kinglet.datagen.round2 check2     # second blind check, another model family: every hard row
                                              # and a sample of the rest             -> work/check2.jsonl
  python -m kinglet.datagen.round2 complete   # other candidates that are just as right -> work/complete.jsonl
  python -m kinglet.datagen.round2 assemble   # caps, leaks, multi-step commands, the act-now rule

Every call is cached on disk (the key includes the prompt and the model), so a stage can be stopped and
rerun; a rerun pays only for missing calls.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
from collections import Counter, defaultdict

from rapidfuzz import fuzz

from kinglet.schema import HANDOFF, NONE, Command, Context, Gold, Step, dump_jsonl, load_commands, load_contexts, validate
from . import actnow as A
from . import assemble as R1
from . import check as K
from . import common as C
from . import hard as H
from .teacher import BudgetExceeded, Ledger, make_client

SOURCE = "datagen-round2"
OUT_DIR = os.path.join(C.DATA_DIR, "round2")
WORK_DIR = os.path.join(OUT_DIR, "work")
LEDGER = os.path.join(WORK_DIR, "ledger.jsonl")
R1_DIR = C.OUT_DIR

CHECK2_SAMPLE = 500          # random rows of the rest (base pool + openers) for the second checker
TARGET_COMMANDS = 5000
MULTI_SHARE = 0.15
TAIL_SHARE = 0.05
CONNECTORS = [("and", 0.40), ("then", 0.20), ("and then", 0.20), ("", 0.20)]   # "" = run-on, no pause word


def client(workers: int = 8):
    return make_client(root=C.CACHE_DIR, ledger_path=LEDGER, max_workers=workers)


def wpath(name: str, work: str | None = None) -> str:
    return os.path.join(work or WORK_DIR, name)


# ================================================================ write

def cmd_write(args):
    ctxs = C.load_screens()
    inv = C.read_jsonl(os.path.join(R1_DIR, "work/inventory.jsonl"))
    jobs = H.build_jobs(ctxs, inv, args.scale)
    if args.only:
        jobs = [j for j in jobs if j["category"] in args.only]
    if args.limit:
        jobs = jobs[:args.limit]
    cl = client(args.workers)
    eq_by = {cid: C.equivalents(ctx) for cid, ctx in ctxs.items()}
    print(f"{len(jobs)} hard-category writer jobs, spend so far ${cl.ledger.total():.3f}")
    try:
        res = cl.map(lambda j: H.run_job(cl, ctxs, eq_by, j), jobs)
    except BudgetExceeded as e:
        print(f"STOP: {e}", file=sys.stderr)
        raise SystemExit(2)
    rows, fails = [], 0
    for j, r in zip(jobs, res):
        if isinstance(r, Exception):
            fails += 1
            print(f"  job failed {j['category']} {j['context_id']}: {str(r)[:200]}", file=sys.stderr)
        else:
            rows += r
    placed = H.place([r for r in rows if r["text"]], ctxs)
    uniq = {}
    for r in placed:
        uniq.setdefault(r["id"], r)
    C.write_jsonl(wpath("written.jsonl"), uniq.values())
    print(f"wrote {len(uniq)} rows ({fails} failed jobs)", dict(Counter(r["category"] for r in uniq.values())),
          "spend", round(cl.ledger.total(), 4))


# ================================================================ first check

def decide1(r: dict, ans: dict | None) -> tuple[str, set[str]]:
    """First checker. Candidate rows as in round 1 (keep / widen / drop). Special rows: kept for
    the second checker when the first agrees no listed candidate does it (none or hand-off),
    dropped when it names a candidate."""
    if r["gold_type"] == "candidate":
        return K.decide("candidate", set(r["intended"]), r.get("slots", {}), ans)
    if ans is None:
        return "no-answer", set()
    a = set(ans["answer"])
    if a == {"@" + r["gold_type"]}:
        return "keep", set()
    if a <= {HANDOFF, NONE}:
        return "special-conflict", set()
    return "drop", set()


def cmd_check(args):
    first_check(client(args.workers), WORK_DIR)


def first_check(cl, work: str) -> None:
    """The first blind check, on every row of <work>/written.jsonl."""
    ctxs = C.load_screens()
    rows = C.read_jsonl(wpath("written.jsonl", work))
    jobs, order = [], {}
    by_ctx: dict[str, list] = defaultdict(list)
    for r in rows:
        by_ctx[r["context_id"]].append(r)
    for cid, rs in sorted(by_ctx.items()):
        groups: dict[str, list] = defaultdict(list)
        for r in sorted(rs, key=lambda r: r["id"]):
            groups[r.get("jobkey", "")].append(r)
        for gk, grs in sorted(groups.items()):
            for i in range(0, len(grs), K.BATCH):
                chunk = grs[i:i + K.BATCH]
                key = (cid, gk, i)
                order[key] = chunk
                jobs.append((ctxs[cid], [{"n": k + 1, "text": r["text"]} for k, r in enumerate(chunk)], key))
    print(f"check1: {len(rows)} rows in {len(jobs)} batches, spend so far ${cl.ledger.total():.3f}")
    try:
        ans = K.run_checker_many(cl, [(c, it) for c, it, _ in jobs], keys=[k for _, _, k in jobs],
                                 stage="check1", model=C.model("checker"), params=C.params("checker"))
    except BudgetExceeded as e:
        print(f"STOP: {e}", file=sys.stderr)
        raise SystemExit(2)
    out, rejects = [], []
    for key, rs in order.items():
        for k, r in enumerate(rs):
            a = ans.get((key, k + 1))
            v, extra = decide1(r, a)
            r = dict(r, checker=a, verdict=v, extra=sorted(extra))
            if v in ("keep", "widen", "special-conflict"):
                out.append(dict(r, accepted=sorted(r["intended"])))
            else:
                reason = {"drop": "checker 1 disagrees", "no-answer": "checker 1 gave no answer"}[v]
                if v == "drop" and a and r["gold_type"] == "candidate" and set(a["answer"]) & set(r["intended"]):
                    reason = "checker 1 slot disagreement"
                rejects.append(dict(r, reason=reason))
    C.write_jsonl(wpath("checked1.jsonl", work), out)
    C.write_jsonl(wpath("rejects1.jsonl", work), rejects)
    print("check1:", dict(Counter(r["verdict"] for r in out + rejects)), "spend", round(cl.ledger.total(), 4))


# ================================================================ base pool (round 1, no calls)

def cmd_base(args):
    """The base pool: round 1's checked one-step rows, through its convention filter, de-duplication, leak removal and caps,
    then a per-action cap so the hard categories get room. No calls."""
    ctxs = C.load_screens()
    rows = C.read_jsonl(os.path.join(R1_DIR, "work/checked.jsonl"))
    st = {"in": len(rows)}
    rows = [dict(r, category="base") for r in rows if r["text"] and len(r["text"].split()) <= 30]
    rows, filt = R1.convention_filter(rows, ctxs)
    st["convention_filter"] = len(filt)
    rows, st["near_duplicates"] = R1.dedupe(rows)
    rows, leaks = R1.remove_leaks(rows, R1.load_test_items(C.TEST_SETS))
    st["leaks"] = len(leaks)
    rows, st["capped_for_mix"] = R1.cap(rows)
    rows, st["capped_per_action"] = cap_per_action(rows, args.per_action)
    st["out"] = len(rows)
    C.write_jsonl(wpath("base.jsonl"), rows)
    C.write_jsonl(wpath("base_leaks.jsonl"), leaks)
    json.dump(st, open(wpath("base_stats.json"), "w"), indent=1)
    print("base:", st)


def cap_per_action(rows: list[dict], per_action: int, seed: int = 13) -> tuple[list[dict], int]:
    """At most `per_action` one-step rows per dense-screen action (styles round-robin)."""
    rng = random.Random(seed)
    groups: dict[tuple, list] = defaultdict(list)
    out = []
    for r in sorted(rows, key=lambda r: r["id"]):
        if r["job"] == "action":
            groups[(r["context_id"], r["target"])].append(r)
        else:
            out.append(r)
    for _, g in sorted(groups.items()):
        rng.shuffle(g)
        by_style = defaultdict(list)
        for r in g:
            by_style[r["style"]].append(r)
        picked = []
        while len(picked) < per_action and any(by_style.values()):
            for s in sorted(by_style):
                if by_style[s] and len(picked) < per_action:
                    picked.append(by_style[s].pop(0))
        out += picked
    return out, len(rows) - len(out)


# ================================================================ second checker

PRECAP = 1.6     # hard rows that can reach the set: at most target x share x PRECAP per category


def check2_subset(hard_rows: list[dict], base_rows: list[dict], n_sample: int, seed: int = 21,
                  target: int = TARGET_COMMANDS) -> list[dict]:
    """All hard-category rows that passed the first check and can reach the set (at most
    target x share x PRECAP per category, a seeded random pick; the assembly caps at x 1.15),
    plus a random sample of the rest (base pool and openers)."""
    rng = random.Random(seed)
    hard = []
    for cat, share in H.CATEGORIES.items():
        g = sorted([r for r in hard_rows if r["category"] == cat], key=lambda r: r["id"])
        random.Random(f"{seed}-{cat}").shuffle(g)
        hard += g[:round(target * share * PRECAP)]
    rest = sorted([r for r in hard_rows if r["category"] not in H.CATEGORIES] + base_rows, key=lambda r: r["id"])
    sample = rng.sample(rest, min(n_sample, len(rest)))
    return [dict(r, c2_subset="hard") for r in hard] + [dict(r, c2_subset="random") for r in sample]


def run_check2(cl, rows: list[dict], ctxs, batch: int = 20) -> dict[str, dict]:
    by_ctx: dict[str, list] = defaultdict(list)
    for r in rows:
        by_ctx[r["context_id"]].append(r)
    jobs, keys, order = [], [], {}
    for cid, rs in sorted(by_ctx.items()):
        rs = sorted(rs, key=lambda r: r["id"])
        for i in range(0, len(rs), batch):
            chunk = rs[i:i + batch]
            key = (cid, i)
            order[key] = chunk
            jobs.append((ctxs[cid], [{"n": k + 1, "text": r["text"]} for k, r in enumerate(chunk)]))
            keys.append(key)
    ans = K.run_checker_many(cl, jobs, keys=keys, stage="check2", batch=batch, model=C.model("checker2"),
                             params=C.params("checker2"), role="checker2")
    out = {}
    for key, rs in order.items():
        for k, r in enumerate(rs):
            if (key, k + 1) in ans:
                out[r["id"]] = ans[(key, k + 1)]
    return out


def cmd_check2(args):
    ctxs = C.load_screens()
    hard_rows = C.read_jsonl(wpath("checked1.jsonl"))
    base_rows = C.read_jsonl(wpath("base.jsonl"))
    sub = check2_subset(hard_rows, base_rows, args.sample)
    cl = client(args.workers)
    # incremental: rows answered by an earlier run keep their answer; only new rows are batched
    # (together, so earlier batches and their cache entries are untouched)
    prev = {r["id"]: r["answer"] for r in C.read_jsonl(wpath("check2.jsonl")) if r["answer"] is not None}
    todo = [r for r in sub if r["id"] not in prev]
    print(f"check2: {len(sub)} rows ({Counter(r['c2_subset'] for r in sub)}), {len(todo)} new, "
          f"spend so far ${cl.ledger.total():.3f}")
    try:
        ans = dict(prev)
        if todo:
            ans.update(run_check2(cl, todo, ctxs) if prev else run_check2(cl, sub, ctxs))
    except BudgetExceeded as e:
        print(f"STOP: {e}", file=sys.stderr)
        raise SystemExit(2)
    C.write_jsonl(wpath("check2.jsonl"), [{"id": r["id"], "subset": r["c2_subset"], "category": r["category"],
                                                  "answer": ans.get(r["id"])} for r in sub])
    print(f"check2: {sum(1 for r in sub if r['id'] in ans)} answered of {len(sub)}, spend", round(cl.ledger.total(), 4))


# ================================================================ multi-gold completeness

COMPLETE_SYSTEM = """You review labels for Mac voice commands. A person says one step to their Mac. You see everything the Mac can do on the current screen, one candidate per line as "<id> = <label>". For each request you also get the answer(s) already accepted as right.

Your job: the accepted list may be incomplete. Find every OTHER candidate on this screen that would ALSO be a right answer: if the Mac ran it, the person would say "yes, that is what I asked for". Typical cases: a menu item and a toolbar button with the same effect; two items that both do what was asked when the words do not pick between them (a request to make something "bigger" when both a text-size item and a zoom item enlarge what the person reads; a request to make a window "fill the screen" when both a full-screen item and a fill item do it); an app and a menu item that opens the same thing. Think about what each nearby candidate really does on a Mac. Do NOT list a candidate that does something different from what was asked: a broader or narrower action, another object, the opposite direction, a different state, a search when a specific item is named, or one that only opens a place where the request could then be done. If no other candidate is right, answer [].

""" + C.CONVENTIONS + """

Answer with JSON only:
{"answers": [{"n": <request number>, "also": ["<id>", ...]}, ...]}
Copy ids exactly from the list; never repeat an accepted id. Answer every request once."""


def complete_prompt(ctx: Context, items: list[dict]) -> str:
    have = ctx.by_id()
    reqs = [f'{it["n"]}. "{it["text"]}"  accepted: ' + "; ".join(C.render_line(have[i]) for i in it["accepted"])
            for it in items]
    return "SCREEN\n" + C.render_screen(ctx) + "\n\nREQUESTS\n" + "\n".join(reqs) + "\n\nJSON only."


def _complete_validator(ctx: Context, items: list[dict]):
    ids = {c.id for c in ctx.candidates if not C.is_masked(c)}
    acc = {it["n"]: set(it["accepted"]) for it in items}

    def v(obj):
        if not isinstance(obj, dict) or not isinstance(obj.get("answers"), list):
            return ['top level must be {"answers": [...]}']
        errs, got = [], set()
        for a in obj["answers"]:
            if not isinstance(a, dict) or a.get("n") not in acc or not isinstance(a.get("also"), list):
                errs.append(f"bad entry {str(a)[:80]}")
                continue
            got.add(a["n"])
            for x in a["also"]:
                if x not in ids:
                    errs.append(f'request {a["n"]}: unknown id {x!r}')
        missing = sorted(set(acc) - got)
        if missing:
            errs.append(f"missing answers for requests {missing[:20]}")
        return errs
    return v


def run_complete(cl, rows: list[dict], ctxs, batch: int = 15) -> dict[str, list[str]]:
    by_ctx: dict[str, list] = defaultdict(list)
    for r in rows:
        by_ctx[r["context_id"]].append(r)
    work = []
    for cid, rs in sorted(by_ctx.items()):
        rs = sorted(rs, key=lambda r: r["id"])
        for i in range(0, len(rs), batch):
            work.append((ctxs[cid], rs[i:i + batch]))

    def one(job):
        ctx, rs = job
        items = [{"n": k + 1, "text": r["text"], "accepted": r["accepted"]} for k, r in enumerate(rs)]
        obj = cl.ask_json(C.model("complete"), COMPLETE_SYSTEM, complete_prompt(ctx, items), C.params("complete"),
                          validate=_complete_validator(ctx, items), stage="complete", role="complete")
        got = {a["n"]: a["also"] for a in obj["answers"]}
        return {r["id"]: sorted(set(got.get(k + 1, [])) - set(r["accepted"])) for k, r in enumerate(rs)}
    out = {}
    for job, res in zip(work, cl.map(one, work)):
        if isinstance(res, Exception):
            print(f"  complete batch failed ({job[0].id}, {len(job[1])}): {str(res)[:200]}", file=sys.stderr)
            continue
        out.update(res)
    return out


def candidate_pool() -> list[dict]:
    """Every one-step candidate row that can reach the set: the base pool, openers, and the
    hard rows selected for check 2."""
    sel = {r["id"] for r in C.read_jsonl(wpath("check2.jsonl"))}
    hard = [r for r in C.read_jsonl(wpath("checked1.jsonl"))
            if r["category"] not in H.CATEGORIES or r["id"] in sel]
    rows = C.read_jsonl(wpath("base.jsonl")) + hard
    return [r for r in rows if r["gold_type"] == "candidate"]


def cmd_complete(args):
    ctxs = C.load_screens()
    rows = candidate_pool()
    c2 = {r["id"]: r["answer"] for r in C.read_jsonl(wpath("check2.jsonl"))}
    cl = client(args.workers)
    prev = {r["id"]: r["also"] for r in C.read_jsonl(wpath("complete_proposals.jsonl"))}
    todo = [r for r in rows if r["id"] not in prev]
    print(f"complete: {len(rows)} candidate rows, {len(todo)} new, spend so far ${cl.ledger.total():.3f}")
    try:
        # incremental, as check 2: new rows are batched among themselves, in batches of 5 (a
        # batch that failed before, e.g. an empty reply, is then asked with other prompts)
        prop = dict(prev)
        if todo:
            prop.update(run_complete(cl, todo, ctxs, batch=5) if prev else run_complete(cl, rows, ctxs))
        prop = {k: v for k, v in prop.items() if k in {r["id"] for r in rows}}
        # proposals to confirm: the completeness pass, checker 1's extra ids, checker 2's extra ids
        cases, idx = [], {}
        for r in sorted(rows, key=lambda r: r["id"]):
            have = ctxs[r["context_id"]].by_id()
            extra = set(prop.get(r["id"], [])) | set(r.get("extra", []))
            a2 = c2.get(r["id"])
            if a2 and set(a2["answer"]) & set(r["accepted"]):
                extra |= {i for i in a2["answer"] if i in have} - set(r["accepted"])
            extra = {i for i in extra if i in have and not C.is_masked(have[i])} - set(r["accepted"])
            if extra:
                n = len(cases) + 1
                idx[n] = r["id"]
                cases.append({"n": n, "context_id": r["context_id"], "text": r["text"],
                              "intended": sorted(r["accepted"]), "extra": sorted(extra)})
        prev_conf = {r["id"]: (r["proposed"], r["confirmed"]) for r in C.read_jsonl(wpath("complete.jsonl"))
                     if r.get("confirmed") is not None}
        old_cases = [c for c in cases if idx[c["n"]] in prev_conf and prev_conf[idx[c["n"]]][0] == c["extra"]]
        new_cases = [c for c in cases if c not in old_cases]
        print(f"confirm: {len(cases)} rows with proposed extra answers, {len(new_cases)} new, "
              f"spend so far ${cl.ledger.total():.3f}")
        conf = {c["n"]: prev_conf[idx[c["n"]]][1] for c in old_cases}
        if new_cases:
            if old_cases:
                renum = {k: c["n"] for k, c in enumerate(new_cases, 1)}
                batch = [dict(c, n=k) for k, c in enumerate(new_cases, 1)]
                got = K.run_confirm(cl, batch, ctxs, model=C.model("confirm"), params=C.params("confirm"),
                                    stage="confirm")
                conf.update({renum[k]: v for k, v in got.items()})
            else:
                conf.update(K.run_confirm(cl, cases, ctxs, model=C.model("confirm"), params=C.params("confirm"),
                                          stage="confirm"))
    except BudgetExceeded as e:
        print(f"STOP: {e}", file=sys.stderr)
        raise SystemExit(2)
    out = []
    for cs in cases:
        rid = idx[cs["n"]]
        v = conf.get(cs["n"])
        src = {i: [s for s, ids in (("complete", prop.get(rid, [])), ("checker1", next(
            (r.get("extra", []) for r in rows if r["id"] == rid), [])), ("checker2", (c2.get(rid) or {}).get("answer", [])))
                   if i in ids] for i in cs["extra"]}
        out.append({"id": rid, "proposed": cs["extra"], "sources": src, "confirmed": v,
                    "added": sorted(i for i in cs["extra"] if v and v.get(i))})
    C.write_jsonl(wpath("complete.jsonl"), out)
    C.write_jsonl(wpath("complete_proposals.jsonl"), [{"id": k, "also": v} for k, v in sorted(prop.items())])
    print(f"complete: {len(prop)} rows read, {len(cases)} with proposals, "
          f"{sum(1 for o in out if o['added'])} rows widened, {sum(len(o['added']) for o in out)} ids added; spend",
          round(cl.ledger.total(), 4))


# ================================================================ assemble

def decide2(r: dict, a2: dict | None) -> str:
    """Second checker, applied to the rows it read: agree | disagree | no-answer.
    Candidate: its answer overlaps the final accepted set and slots agree. Special: exactly the
    writer's special answer (this is the only independent read of none vs hand-off)."""
    if a2 is None:
        return "no-answer"
    ans = set(a2["answer"])
    if r["gold_type"] != "candidate":
        return "agree" if ans == {"@" + r["gold_type"]} else "disagree"
    if not ans & set(r["accepted"]):
        return "disagree"
    for k, v in (r.get("slots") or {}).items():
        if K._norm_slot((a2.get("slots") or {}).get(k, "")) != K._norm_slot(v):
            return "disagree-slot"
    return "agree"


def coarse(ans: dict | None, have=None) -> str:
    if ans is None:
        return "no-answer"
    a = set(ans["answer"])
    return "handoff" if a == {HANDOFF} else "none" if a == {NONE} else "candidate"


def agreement(rows: list[dict], c2: dict[str, dict]) -> dict:
    """Checker 1 vs checker 2 on the rows both read, before any row was dropped for it."""
    out: dict = {}

    def kappa(pairs):
        n = len(pairs)
        if not n:
            return None
        po = sum(a == b for a, b in pairs) / n
        ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
        pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n / n
        return round((po - pe) / (1 - pe), 3) if pe < 1 else None
    groups: dict[str, list] = defaultdict(list)
    for r in rows:
        a2 = c2.get(r["id"])
        a1 = r.get("checker")
        if a1 is None or a2 is None:
            continue
        groups["all"].append((r, a1, a2))
        groups["subset:" + r.get("c2_subset", "?")].append((r, a1, a2))
        groups["category:" + r["category"]].append((r, a1, a2))
    for g, items in sorted(groups.items()):
        n = len(items)
        exact = sum(set(a1["answer"]) == set(a2["answer"]) for _, a1, a2 in items)
        overlap = sum(bool(set(a1["answer"]) & set(a2["answer"])) for _, a1, a2 in items)
        typ = [(coarse(a1), coarse(a2)) for _, a1, a2 in items]
        c2_label = sum(decide2(r, a2) == "agree" for r, _, a2 in items)
        c1_label = sum(bool(set(a1["answer"]) & set(r["accepted"])) if r["gold_type"] == "candidate"
                       else set(a1["answer"]) == {"@" + r["gold_type"]} for r, a1, _ in items)
        out[g] = {"n": n, "exact_same_answer": round(exact / n, 3), "any_overlap": round(overlap / n, 3),
                  "answer_type_agreement": round(sum(a == b for a, b in typ) / n, 3), "answer_type_kappa": kappa(typ),
                  "checker1_agrees_with_label": round(c1_label / n, 3),
                  "checker2_agrees_with_label": round(c2_label / n, 3)}
    return out


def add_tails(rows: list[dict], share: float, seed: int = 7) -> int:
    """Trailing politeness on a share of slot-free one-step candidate rows (the text grows;
    the label is still decided by the act-now rule, not here)."""
    rng = random.Random(seed)
    cand = [r for r in rows if r["gold_type"] == "candidate" and not r.get("slots")
            and r["style"] in ("literal", "paraphrase", "indirect") and r["text"].split()[-1] not in R1.POLITE
            and r["text"].split()[-1] not in ("please", "now", "me", "quick", "thanks")
            and (r["text"].split() or ["x"])[0] not in R1.QUESTION_OR_NEED]
    rng.shuffle(cand)
    n = 0
    for r in cand[:int(len(rows) * share)]:
        r["core"] = r["text"]
        r["text"] = r["text"] + " " + rng.choice(R1.POLITE)
        r["tail"] = True
        n += 1
    return n


def _pick_conn(rng) -> str:
    x = rng.random()
    acc = 0.0
    for c, p in CONNECTORS:
        acc += p
        if x < acc:
            return c
    return CONNECTORS[-1][0]


def regold(r: dict, cid: str, ctxs, eqs) -> dict | None:
    """Move a checked system/app row to another screen (they are the same on every screen):
    its gold is the target's equivalents there."""
    have = ctxs[cid].by_id()
    if r["gold_type"] != "candidate" or r["target"] not in have:
        return None
    acc = sorted(set(eqs[cid][r["target"]]) | {i for i in r["accepted"] if i in have})
    return dict(r, context_id=cid, accepted=acc, moved_from=r["context_id"])


# System actions that leave the app in front where it was, so a next step on the same capture
# still makes sense (no sleep, lock, log out, screen savers, launchers or window overviews).
MULTI_SYSTEM = {"sys:volume_up", "sys:volume_down", "sys:mute", "sys:brightness_up", "sys:brightness_down",
                "sys:keyboard_brightness_up", "sys:keyboard_brightness_down", "sys:dark_mode", "sys:do_not_disturb",
                "sys:night_shift", "sys:wifi", "sys:bluetooth", "sys:airdrop", "sys:low_power_mode",
                "sys:play_pause", "sys:next_track", "sys:previous_track", "sys:screenshot",
                "sys:screenshot_window", "sys:eject_disks"}


def compose_multi(rows: list[dict], ctxs, n_total: int, seed: int = 11) -> list[list[dict]]:
    """Multi-step commands from checked one-step rows. Weighted toward a bare first step that opens or goes
    somewhere, followed by an action there:
      45%  open a dense app -> 1 or 2 actions on that app's screen
      15%  Finder "go to <place>" -> a Finder action (same screen)
      10%  open another app -> a system action on that app's screen
      30%  two (or three) actions on one dense screen, or a system action then an action
    Later steps are literal, paraphrase or indirect, never with a filler lead-in."""
    rng = random.Random(seed)
    eqs = {cid: C.equivalents(c) for cid, c in ctxs.items()}
    by_app = C.screen_by_app(ctxs)
    dense, first = C.dense(ctxs), C.first_screen(ctxs)
    lead_bad = ("hey", "um", "uh", "so", "ok", "okay", "could", "can", "would", "please", "and", "then")
    later_ok = [r for r in rows if r["gold_type"] == "candidate" and r["style"] in ("literal", "paraphrase", "indirect")
                and not r.get("tail") and r["text"].split()[0] not in lead_bad and len(r["text"].split()) <= 12]
    later_by_ctx: dict[str, list] = defaultdict(list)
    for r in later_ok:
        if r["context_id"] in dense and r["job"] == "action":
            later_by_ctx[r["context_id"]].append(r)
    systems = [r for r in later_ok if r["job"] == "system" and r["target"] in MULTI_SYSTEM]
    openers = [r for r in rows if r["gold_type"] == "candidate" and r["target"].startswith("app:")
               and by_app.get(r["target"][4:]) and r["style"] != "indirect" and not r.get("tail")
               and by_app[r["target"][4:]] != r["context_id"]]
    dense_open = [r for r in openers if by_app[r["target"][4:]] in dense]
    held_open = [r for r in openers if by_app[r["target"][4:]] not in dense]
    # bare openers first (2:1 over the base pool's app rows)
    dense_open = sorted(dense_open, key=lambda r: (r.get("category") != "opener", r["id"]))
    goto = [r for r in later_by_ctx[first] if ctxs[first].by_id()[r["target"]].text.startswith("Go > ")]
    plan = [("open-dense", 0.45), ("goto", 0.15), ("open-held", 0.10), ("same", 0.30)]
    out: list[list[dict]] = []
    seen: set[tuple] = set()

    def pick(pool):
        return pool[rng.randrange(len(pool))]

    def pick_opener(pool):
        b = [r for r in pool if r.get("category") == "opener"]
        return pick(b) if b and rng.random() < 0.67 else pick(pool)
    for kind, share in plan:
        want = round(n_total * share)
        got, tries = 0, 0
        while got < want and tries < want * 50:
            tries += 1
            if kind == "open-dense" and dense_open:
                o = pick_opener(dense_open)
                dest = by_app[o["target"][4:]]
                steps = [o, pick(later_by_ctx[dest])]
                if rng.random() < 0.25:
                    steps.append(pick(later_by_ctx[dest]))
            elif kind == "goto" and goto:
                g = pick(goto)
                steps = [g, pick(later_by_ctx[first])]
            elif kind == "open-held" and held_open and systems:
                o = pick_opener(held_open)
                dest = by_app[o["target"][4:]]
                s = regold(pick(systems), dest, ctxs, eqs)
                if s is None:
                    continue
                steps = [o, s]
            elif kind == "same":
                cid = rng.choice(dense)
                if rng.random() < 0.2 and systems:
                    s = regold(pick(systems), cid, ctxs, eqs)
                    if s is None:
                        continue
                    steps = [s, pick(later_by_ctx[cid])]
                else:
                    steps = [pick(later_by_ctx[cid]), pick(later_by_ctx[cid])]
                    if rng.random() < 0.15:
                        steps.append(pick(later_by_ctx[cid]))
            else:
                break
            targets = [s["target"] for s in steps]
            if len(set(targets)) < len(targets):
                continue
            key = tuple(s["id"] for s in steps)
            if key in seen:
                continue
            seen.add(key)
            out.append([dict(s, multi_kind=kind) for s in steps])
            got += 1
    return out


def step_of(r: dict, ctxs, eqs, text: str | None = None, multi: bool = False) -> Step:
    ctx = ctxs[r["context_id"]]
    if r["gold_type"] == "candidate":
        gold = Gold("candidate", R1.ordered_gold(r), dict(r.get("slots") or {}))
    else:
        gold = Gold(r["gold_type"])
    tags = R1.step_tags(r, ctx, eqs[ctx.id], multi=multi)
    if r.get("category") and r["category"] != "base":
        tags.append("cat:" + r["category"])
    if r.get("tail"):
        tags.append("tail")
    return Step(text=text or r["text"], context_id=r["context_id"], gold=gold, fire_at=0, tags=tags)


def cmd_assemble(args):
    ctxs = C.load_screens()
    eqs = {cid: C.equivalents(c) for cid, c in ctxs.items()}
    test_items = R1.load_test_items(C.TEST_SETS)
    st: dict = {}
    base = C.read_jsonl(wpath("base.jsonl"))
    hard = C.read_jsonl(wpath("checked1.jsonl"))
    c2rows = C.read_jsonl(wpath("check2.jsonl"))
    c2 = {r["id"]: r["answer"] for r in c2rows if r["answer"] is not None}
    c2sub = {r["id"]: r["subset"] for r in c2rows}
    comp = {r["id"]: r for r in C.read_jsonl(wpath("complete.jsonl"))}
    rejects = [dict(r, stage="check1") for r in C.read_jsonl(wpath("rejects1.jsonl"))]
    st["base_rows"] = len(base)
    st["hard_rows_after_check1"] = len(hard)
    # completeness: extra confirmed answers
    widened = 0
    for r in base + hard:
        c = comp.get(r["id"])
        if c and c["added"]:
            r["accepted"] = sorted(set(r["accepted"]) | set(c["added"]))
            r["completed"] = c["added"]
            widened += 1
    st["rows_widened_by_completeness"] = widened
    # second checker on its subset
    agree_rows = []
    kept = []
    unselected = [r for r in hard if r["category"] in H.CATEGORIES and r["id"] not in c2sub]
    st["hard_rows_not_selected_for_check2"] = len(unselected)
    hard = [r for r in hard if not (r["category"] in H.CATEGORIES and r["id"] not in c2sub)]
    for r in base + hard:
        if r["id"] in c2sub:
            r["c2_subset"] = c2sub[r["id"]]
            v = decide2(r, c2.get(r["id"]))
            r["checker2"] = c2.get(r["id"])
            r["verdict2"] = v
            agree_rows.append(r)
            if v in ("disagree", "disagree-slot"):
                rejects.append(dict(r, stage="check2", reason="checker 2 disagrees" + (" (slot)" if v == "disagree-slot" else "")))
                continue
            if v == "no-answer" and r["category"] in H.CATEGORIES:
                rejects.append(dict(r, stage="check2", reason="checker 2 gave no answer (hard row)"))
                continue
        elif r.get("verdict") == "special-conflict":
            rejects.append(dict(r, stage="check2", reason="none/hand-off conflict not read by checker 2"))
            continue
        kept.append(r)
    st["agreement"] = agreement(agree_rows, c2)
    st["check2_verdicts"] = dict(Counter(r["verdict2"] for r in agree_rows))
    st["check2_verdicts_by_category"] = {k: dict(v) for k, v in sorted(
        _by(agree_rows, lambda r: r["category"], lambda r: r["verdict2"]).items())}
    # hard rows: round 1's convention filter, de-duplication and leak removal (base rows had them)
    hrows = [r for r in kept if r["category"] != "base"]
    brows = [r for r in kept if r["category"] == "base"]
    hrows, filt = R1.convention_filter(hrows, ctxs)
    rejects += [dict(r, stage="convention", reason=r["filter_reason"]) for r in filt]
    hrows, st["hard_near_duplicates"] = R1.dedupe(hrows)
    hrows, leaks = R1.remove_leaks(hrows, test_items)
    st["hard_leaks"] = len(leaks)
    # cross-pool near duplicates (a hard row that repeats a base row for the same action)
    base_by_key: dict[tuple, list[str]] = defaultdict(list)
    for r in brows:
        base_by_key[(r["context_id"], R1.action_key(r))].append(r["text"])
    hh = []
    for r in hrows:
        pool = base_by_key.get((r["context_id"], R1.action_key(r)), [])
        if pool and max(fuzz.token_sort_ratio(r["text"], t) for t in pool) >= R1.SIM:
            st["hard_dupes_of_base"] = st.get("hard_dupes_of_base", 0) + 1
            continue
        hh.append(r)
    hrows = hh
    # category caps to the target shares
    singles_target = round(args.target * (1 - MULTI_SHARE))
    capped = []
    rng = random.Random(17)
    for cat, share in H.CATEGORIES.items():
        g = sorted([r for r in hrows if r["category"] == cat], key=lambda r: r["id"])
        rng.shuffle(g)
        limit = round(args.target * share * 1.15)
        capped += g[:limit]
        st.setdefault("category_cap_dropped", {})[cat] = max(0, len(g) - limit)
    openers = [r for r in hrows if r["category"] == "opener"]
    lexicon_rows = brows + capped + openers + [r for r in hrows if r not in capped and r["category"] in H.CATEGORIES]
    # base rows fill the rest of the one-step budget (openers are kept for multi-step commands
    # and a few stand alone)
    room = singles_target - len(capped)
    rng2 = random.Random(19)
    brows_sorted = sorted(brows, key=lambda r: r["id"])
    rng2.shuffle(brows_sorted)
    base_kept = brows_sorted[:max(0, room)]
    st["base_dropped_for_room"] = len(brows) - len(base_kept)
    singles = base_kept + capped
    for r in singles:
        r.pop("tail", None)
    st["tail_variants"] = add_tails(singles, TAIL_SHARE)
    singles, leaks2 = R1.remove_leaks(singles, test_items)
    leaks += leaks2
    # multi-step: from singles + openers (openers only appear inside multi-step commands)
    n_multi = round(len(singles) * MULTI_SHARE / (1 - MULTI_SHARE))
    multis = compose_multi(singles + openers, ctxs, n_multi)
    mleak = 0
    rng3 = random.Random(23)
    built_multi = []
    for m in multis:
        texts = []
        for i, r in enumerate(m):
            t = r["text"]
            if i > 0:
                conn = _pick_conn(rng3)
                t = (conn + " " + t).strip() if conn else t
            texts.append(t)
        u = " ".join(texts)
        gold = set().union(*(R1.gold_set(r) for r in m))
        if R1.is_leak(u, gold, test_items) or any(R1.is_leak(t, R1.gold_set(r), test_items) or
                                                  R1.is_leak(R1.strip_connector(t), R1.gold_set(r), test_items)
                                                  for t, r in zip(texts, m)):
            mleak += 1
            continue
        built_multi.append((m, texts))
    st["multi_leaks"] = mleak
    st["leaks_removed"] = len(leaks) + mleak
    C.write_jsonl(wpath("leaks_removed.jsonl"), leaks)
    # build commands
    cmds: list[Command] = []
    counter: Counter = Counter()
    for r in sorted(singles, key=lambda r: (r["context_id"], r["job"], r["target"], r["id"])):
        app = C.short(ctxs[r["context_id"]])
        counter[app] += 1
        step = step_of(r, ctxs, eqs)
        cmds.append(Command(id=f"r2-{app}-{counter[app]:04d}", utterance=step.text, steps=[step], source=SOURCE,
                            tags=[]))
    for k, (m, texts) in enumerate(built_multi, 1):
        steps = [step_of(r, ctxs, eqs, text=t, multi=True) for r, t in zip(m, texts)]
        for s, r in zip(steps, m):
            s.tags.append("mk:" + r["multi_kind"])
        cmds.append(Command(id=f"r2-multi-{k:04d}", utterance=" ".join(texts), steps=steps, source=SOURCE,
                            tags=["multi:" + m[0]["multi_kind"]]))
    # gold-blind leak filter: the training loader's own leakage report (exact text, or token-set
    # Jaccard >= 0.8, against any test step or utterance, whatever the gold); flagged commands are
    # dropped. Only counts are kept (no test text is written anywhere).
    cmds, st["leaks_gold_blind"] = drop_gold_blind_leaks(cmds, leaks_out=leaks)
    C.write_jsonl(wpath("leaks_removed.jsonl"), leaks)
    st["leaks_removed"] += st["leaks_gold_blind"]
    # the act-now rule, on every step
    lex = A.build_lexicon((r["context_id"], r.get("core") or r["text"], r["accepted"], bool(r.get("slots")))
                          for r in lexicon_rows + singles if r["gold_type"] == "candidate")
    cmds, rule_summary, alts = A.relabel(cmds, ctxs, lex)
    st["act_now"] = rule_summary
    problems = validate(cmds, ctxs) + R1.house_checks(cmds, ctxs)
    os.makedirs(OUT_DIR, exist_ok=True)
    shutil.copyfile(C.SCREENS_FILE, os.path.join(OUT_DIR, "contexts.jsonl"))
    dump_jsonl(os.path.join(OUT_DIR, "commands.jsonl"), cmds)
    C.write_jsonl(os.path.join(OUT_DIR, "boundary_alternatives.jsonl"), alts)
    C.write_jsonl(os.path.join(OUT_DIR, "rejects.jsonl"), [_slim(r) for r in rejects])
    back = load_commands(os.path.join(OUT_DIR, "commands.jsonl"))
    problems += validate(back, load_contexts(os.path.join(OUT_DIR, "contexts.jsonl")))
    man = manifest(back, ctxs, st, rejects, Ledger(LEDGER, 0).summary(), args.target)
    man["validate_problems"] = problems[:50]
    json.dump(man, open(os.path.join(OUT_DIR, "manifest.json"), "w"), indent=1)
    print(json.dumps({k: man[k] for k in ("commands", "steps", "steps_per_command", "steps_by_gold_type",
                                          "commands_by_category")}, indent=1))
    if problems:
        print("PROBLEMS:", problems[:20])
        raise SystemExit(1)


def drop_gold_blind_leaks(cmds: list[Command], test_cmds: list[Command] | None = None,
                          leaks_out: list | None = None, threshold: float = 0.8) -> tuple[list[Command], int]:
    """Drop every command that `kinglet.gate.data.leakage_report` flags against the test sets
    (exact text or near duplicate, any gold). Records ids and match kind only, never text."""
    from kinglet.gate.data import leakage_report
    if test_cmds is None:
        test_cmds = [c for d in C.TEST_SETS if os.path.exists(os.path.join(d, "commands.jsonl"))
                     for c in load_commands(os.path.join(d, "commands.jsonl"))]
    rep = leakage_report(cmds, test_cmds, threshold, max_examples=10 ** 9)
    bad: dict[str, str] = {}
    for kind in ("exact", "near"):
        for e in rep[f"{kind}_examples"]:
            bad.setdefault(e["train"].split("/")[0], kind)
    if leaks_out is not None:
        leaks_out += [{"id": cid, "stage": "gold-blind", "match": kind} for cid, kind in sorted(bad.items())]
    return [c for c in cmds if c.id not in bad], len(bad)


def _by(rows, kf, vf):
    out: dict = defaultdict(Counter)
    for r in rows:
        out[kf(r)][vf(r)] += 1
    return out


def _slim(r: dict) -> dict:
    keep = ("id", "stage", "reason", "category", "job", "kind", "style", "context_id", "text", "target", "gold_type",
            "intended", "accepted", "slots", "checker", "checker2", "verdict", "verdict2")
    return {k: r[k] for k in keep if k in r}


def manifest(cmds: list[Command], ctxs, st: dict, rejects: list[dict], ledger: dict, target: int) -> dict:
    steps = [s for c in cmds for s in c.steps]
    n = len(cmds)
    cat_cmd = Counter()
    for c in cmds:
        cats = {t[4:] for s in c.steps for t in s.tags if t.startswith("cat:")}
        if len(c.steps) == 1:
            cat_cmd[next(iter(cats)) if cats else "base"] += 1
        else:
            cat_cmd["multi-step"] += 1
    cat_steps = Counter(t[4:] for s in steps for t in s.tags if t.startswith("cat:"))
    by_cat = {}
    for cat, share in H.CATEGORIES.items():
        by_cat[cat] = {"target_share": share, "target_commands": round(target * share),
                       "one_step_commands": cat_cmd.get(cat, 0), "share": round(cat_cmd.get(cat, 0) / n, 4),
                       "steps_incl_multi": cat_steps.get(cat, 0)}
    multi = [c for c in cmds if len(c.steps) > 1]
    first = Counter()
    for c in multi:
        s = c.steps[0]
        if s.gold.type == "candidate" and s.gold.candidate_ids[0].startswith("app:"):
            first["opens an app"] += 1
        elif s.gold.type == "candidate" and ctxs[s.context_id].by_id()[s.gold.candidate_ids[0]].text.startswith("Go > "):
            first["goes to a place"] += 1
        else:
            first["other action"] += 1
    conn = Counter()
    for c in multi:
        for s in c.steps[1:]:
            w = s.text.split()
            conn["and then" if w[:2] == ["and", "then"] else w[0] if w[0] in ("and", "then") else "run-on"] += 1
    gold_n = Counter(len(s.gold.candidate_ids) for s in steps if s.gold.type == "candidate")
    return {
        "source": SOURCE,
        "commands": n, "steps": len(steps), "decision_moments": sum(len(s.text.split()) for s in steps),
        "steps_per_command": dict(sorted(Counter(len(c.steps) for c in cmds).items())),
        "multi_step_share": round(len(multi) / n, 4),
        "multi_step_kinds": dict(Counter(c.tags[0] for c in multi)),
        "multi_step_first_step": dict(first), "multi_step_connectors": dict(conn),
        "commands_by_category": dict(cat_cmd.most_common()), "hard_categories": by_cat,
        "steps_by_gold_type": dict(Counter(s.gold.type for s in steps)),
        "candidate_steps_by_gold_size": dict(sorted(gold_n.items())),
        "steps_by_screen": dict(Counter(C.short(ctxs[s.context_id]) for s in steps)),
        "commands_by_screen_one_step": dict(Counter(C.short(ctxs[c.steps[0].context_id]) for c in cmds if len(c.steps) == 1)),
        "steps_by_tag": dict(Counter(t for s in steps for t in s.tags if not t.startswith(("cat:", "mk:"))).most_common()),
        "early_steps": sum(1 for s in steps if s.fire_at),
        "rejects": {"total": len(rejects), "by_stage": dict(Counter(r["stage"] for r in rejects)),
                    "by_reason": dict(Counter(r["reason"] for r in rejects).most_common()),
                    "by_category": dict(Counter(r.get("category", "?") for r in rejects))},
        "assembly": st, "models": C.models(), "usage": ledger,
    }


# ================================================================ CLI

def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m kinglet.datagen.round2")
    stages = {"write": cmd_write, "check": cmd_check, "base": cmd_base, "check2": cmd_check2,
              "complete": cmd_complete, "assemble": cmd_assemble}
    ap.add_argument("what", choices=list(stages))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="write: only the first N jobs")
    ap.add_argument("--scale", type=float, default=1.0, help="write: share of the rows per job")
    ap.add_argument("--only", nargs="*", help="write: only these categories")
    ap.add_argument("--sample", type=int, default=CHECK2_SAMPLE, help="check2: rows read besides the hard ones")
    ap.add_argument("--per-action", type=int, default=7, help="base: rows kept per action")
    ap.add_argument("--target", type=int, default=TARGET_COMMANDS, help="assemble: commands in the set")
    args = ap.parse_args(argv)
    os.makedirs(WORK_DIR, exist_ok=True)
    stages[args.what](args)


if __name__ == "__main__":
    main()
