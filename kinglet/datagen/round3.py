"""Round 3: every screen covered, casual wordings and filler. The set Kinglet is trained on.

  python -m kinglet.datagen.round3 inventory   # actions of the screens rounds 1 and 2 left out  -> work/inventory.jsonl
  python -m kinglet.datagen.round3 base        # round 2's one-step rows (no calls)              -> work/base.jsonl
  python -m kinglet.datagen.round3 write       # new rows                                        -> work/written.jsonl
  python -m kinglet.datagen.round3 check       # first blind check, every new row                -> work/checked1.jsonl
  python -m kinglet.datagen.round3 check2      # second blind check, every new row that passed   -> work/check2.jsonl
  python -m kinglet.datagen.round3 complete    # other candidates that are just as right         -> work/complete.jsonl
  python -m kinglet.datagen.round3 assemble    # caps, leaks, multi-step commands, the act-now rule

What is new against round 2:
  * every screen is dense: the app-specific candidates of the screens outside KINGLET_DENSE_APPS get an
    inventory, action rows, the hard categories, both checks and completeness;
  * category "colloquial": wordings that share no content word with the item's label (enforced by code),
    dropped when a checker finds them ambiguous;
  * category "filler-none": steps of 1 to 4 words of filler or politeness, where nothing is to be done, alone
    and after a complete command inside multi-step commands;
  * multi-step commands start from and go into every app.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from contextlib import contextmanager

from rapidfuzz import fuzz

from kinglet.schema import Command, Context, dump_jsonl, load_commands, load_contexts, validate
from . import actnow as A
from . import assemble as R1
from . import check as K
from . import common as C
from . import hard as H
from . import inventory as I
from . import round2 as R2
from . import write as W
from .teacher import BudgetExceeded, Ledger, make_client

SOURCE = "datagen-round3"
OUT_DIR = os.path.join(C.DATA_DIR, "round3")
WORK_DIR = os.path.join(OUT_DIR, "work")
LEDGER = os.path.join(WORK_DIR, "ledger.jsonl")
R2_DIR = R2.OUT_DIR

TARGET_COMMANDS = 10000
MULTI_SHARE = 0.15
TAIL_SHARE = 0.05
FILLER_SHARE = 0.03            # one-step filler-none commands
NEW_PER_ACTION = 6             # one-step rows per action of a newly dense screen
COLLOQ_PER_ACTION = 3


@contextmanager
def all_dense(ctxs, only: list[str] | None = None):
    """Rounds 1 and 2's code with every screen dense (or only these screens)."""
    old = C.DENSE_APPS
    C.DENSE_APPS = [ctxs[cid].front_app for cid in (sorted(ctxs) if only is None else only)]
    try:
        yield
    finally:
        C.DENSE_APPS = old


def new_screens(ctxs) -> list[str]:
    """The screens rounds 1 and 2 wrote no app-specific commands for."""
    dense = C.dense(ctxs)
    return [cid for cid in sorted(ctxs) if cid not in dense]


def client(workers: int = 8):
    return make_client(root=C.CACHE_DIR, ledger_path=LEDGER, max_workers=workers)


def wpath(name: str) -> str:
    return os.path.join(WORK_DIR, name)


# ================================================================ inventory

def cmd_inventory(args):
    """Round 1's rules and teacher pass for the screens it left out; its rows for the others, unchanged."""
    ctxs = C.load_screens()
    new = new_screens(ctxs)
    with all_dense(ctxs):
        rows = [r for r in I.rule_rows(ctxs) if r["screen"] in new]
    cl = client(args.workers)
    I.teacher_pass(cl, rows, ctxs)
    # window commands are kept on every screen, so they are trained the same way everywhere
    for r in rows:
        if not r["keep"] and r["decided_by"] == "teacher" and " Window > " in r["line"] and "Services" not in r["line"]:
            r.update(keep=True, reason="window item kept for consistency across screens", decided_by="rule:window-kept")
    old = C.read_jsonl(os.path.join(C.WORK_DIR, "inventory.jsonl"))
    C.write_jsonl(wpath("inventory.jsonl"), [r for r in old if r["screen"] not in new] + rows)
    print("inventory (new screens):", dict(Counter((C.short(ctxs[r["screen"]]), r["keep"]) for r in rows)),
          "spend", round(cl.ledger.total(), 4))


def load_inventory() -> list[dict]:
    p = wpath("inventory.jsonl")
    if not os.path.exists(p):
        raise SystemExit("run `python -m kinglet.datagen.round3 inventory` first")
    return C.read_jsonl(p)


# ================================================================ base pool (round 2, no calls)

POLITE_TAILS = list(R1.POLITE) + ["thank you"]


def strip_tail(text: str) -> str:
    """The text without one trailing politeness tail (round 1's tail list plus "thank you")."""
    for p in sorted(POLITE_TAILS, key=len, reverse=True):
        if text.endswith(" " + p):
            return text[: -len(p) - 1]
    return text


def cmd_base(args):
    """Round 2's one-step commands as the base pool, without the politeness tails it added (this round adds
    tails over the whole pool), and its checked opener rows (used inside multi-step commands). No calls."""
    ctxs = C.load_screens()
    eqs = {cid: C.equivalents(c) for cid, c in ctxs.items()}
    rows_by = {}
    for f in ("work/base.jsonl", "work/checked1.jsonl"):
        for r in C.read_jsonl(os.path.join(R2_DIR, f)):
            rows_by.setdefault((r["context_id"], r["text"]), r)
    cmds = load_commands(os.path.join(R2_DIR, "commands.jsonl"))
    out, st = [], Counter()
    for c in cmds:
        if len(c.steps) != 1:
            st["multi_step_skipped"] += 1
            continue
        s = c.steps[0]
        core = strip_tail(s.text) if "tail" in s.tags else s.text
        src = rows_by.get((s.context_id, core)) or {}
        st["matched_work_row" if src else "rebuilt_from_tags"] += 1
        cat = next((t[4:] for t in s.tags if t.startswith("cat:")), "base")
        if s.gold.type == "candidate":
            acc = list(s.gold.candidate_ids)
            wide = sorted(set().union(*(eqs[s.context_id].get(i, {i}) for i in acc)))
            if set(wide) != set(acc):
                st["gold_widened"] += 1
            target = acc[0]
            kind = ctxs[s.context_id].by_id()[target].kind
            job = src.get("job") or ("app" if kind == "app" else "system" if kind == "system" else "action")
        else:
            wide, target, job = [], "@" + s.gold.type, src.get("job") or s.gold.type
        out.append({"id": src.get("id") or "r2-" + c.id, "from_r2": c.id, "text": core, "context_id": s.context_id,
                    "gold_type": s.gold.type, "target": target, "accepted": wide, "intended": wide,
                    "slots": dict(s.gold.slots), "style": src.get("style") or s.tags[1], "job": job,
                    "category": cat, "pool": "r2"})
    # round 2's openers (check 1; check 2 where it read them)
    c2 = {r["id"]: r["answer"] for r in C.read_jsonl(os.path.join(R2_DIR, "work/check2.jsonl")) if r["answer"]}
    ops = []
    for r in C.read_jsonl(os.path.join(R2_DIR, "work/checked1.jsonl")):
        if r["category"] != "opener":
            continue
        if r["id"] in c2 and R2.decide2(r, c2[r["id"]]) != "agree":
            st["openers_dropped_by_check2"] += 1
            continue
        ops.append(dict(r, pool="r2"))
    st["rows"] = len(out)
    st["openers"] = len(ops)
    C.write_jsonl(wpath("base.jsonl"), out)
    C.write_jsonl(wpath("base_openers.jsonl"), ops)
    json.dump(dict(st), open(wpath("base_stats.json"), "w"), indent=1)
    print("base:", dict(st))


# ================================================================ write

STOP = set("""the a an to of and or in on at by for with as all from into this that is it its my your up down out off
over under be is are""".split())


def stem(w: str) -> str:
    for suf in ("ing", "ies", "ed", "es", "er", "est", "ly", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)]
    return w


def label_content_words(c) -> set[str]:
    """Content words of a candidate's own label (menu leaf, element label, system label)."""
    t = C.leaf(c) if c.kind == "menu" else c.text
    return {w for w in C.norm_text(t.replace("&", " ")).split() if w not in STOP and not w.isdigit()}


def reuses_label(text: str, c) -> list[str]:
    """Words of `text` that are a content word of the label (or a form of one)."""
    lab = {stem(w) for w in label_content_words(c)}
    hit = []
    for w in text.split():
        if w in STOP:
            continue
        s = stem(w)
        if any(s == l or (min(len(s), len(l)) >= 3 and (s.startswith(l) or l.startswith(s)) and
                          abs(len(s) - len(l)) <= 3) for l in lab):
            hit.append(w)
    return hit


COLLOQ_HEAD = (
    "HARD CASE, colloquial: write what a person says when they do NOT know what this item is called. Describe the "
    "effect, the goal or the problem in everyday words and use NONE of the content words of the item's label, and no "
    "form of them (for an item \"Sort By > Date Modified\" never use sort, date or modified: \"put whatever i changed "
    "last at the top\"; for an item \"Show Sidebar\" never use show or sidebar: \"bring back that panel on the left\"). "
    "It must still mean exactly this item on this screen, and must NOT fit any near-miss neighbour or any other item "
    "of the screen. If the effect cannot be said without the label's words, or only in a way that also fits another "
    "item, write fewer commands (even none) rather than a vague one. Casual speech, not thesaurus words; not a how-to "
    "question.")

FILLER_SYSTEM = """You write training data for a Mac voice command layer. A person talks to their Mac in short steps. Sometimes a step is only filler: hesitation, politeness, thanks or acknowledgement, with no request in it at all. It often comes right after a complete command: the Mac has already acted, and the leftover words arrive as a step of their own. The right answer for such a step is "none": there is nothing to do.

Write steps of 1 to 4 words that carry NO request at all. Kinds (tag each):
- politeness: "please" and its variants
- thanks: ways of saying thank you
- leftover: trailing words of a request that was already done ("for me", "real quick", "if you can")
- hesitation: "um", "uh" and similar sounds or stalling words
- acknowledgement: "okay" and similar
- mixed: combinations of the kinds above
Rules: lowercase, no punctuation, no apostrophes, words a speech recogniser writes. Never anything that asks for something or could be read as a command or an answer: no action verbs (open, go, stop, wait, cancel, undo, close, next, back, more, again, done), no "yes", "no", "never mind", "hold on", no names of apps or of things on the screen, no numbers. Every step different; vary length and kind; real speech.

Answer with JSON only: {"requests": [{"kind": "<kind>", "text": "<step>"}]}"""

FILLER_FOCUS = ["politeness and thanks", "leftover trailing words and mixed combinations",
                "hesitation and acknowledgement", "a mix of every kind, two to four words each",
                "longer combinations of three or four words", "casual, slangy ways of saying thanks or okay",
                "what is left over after a polite request has been said (the request itself left out)",
                "acknowledgement and thanks combined"]

# words that make a short step more than filler (the writer is told to avoid them; checked here)
FILLER_BLOCK = C.COMMAND_WORDS | set("""yes no nope nah stop wait cancel never mind hold undo again more back next
done finish finished enough continue keep right left up down""".split())

HEAD3 = {"colloquial": COLLOQ_HEAD}

GENERIC_ROUTES = {"route:web.search", "route:web.open", "route:type"}
NO_SLOT_HARD = {"route:web.open", "route:aside.open"}          # website addresses made of command words
NO_INDIRECT = {"route:web.search", "route:aside.search", "route:type", "route:web.open", "route:aside.open"}


def build_jobs(ctxs: dict[str, Context], inv: list[dict], scale: float = 1.0) -> list[dict]:
    """Every writer job, in a fixed order. `scale` shrinks the counts (tests)."""
    new, first = new_screens(ctxs), C.first_screen(ctxs)
    keep = [r for r in inv if r["keep"]]
    jobs: list[dict] = []

    def n(x):
        return max(2, round(x * scale))
    # new-dense: every kept action of the new screens, twice (actions with free text three times)
    for cid in new:
        have = ctxs[cid].by_id()
        rs = [r for r in keep if r["screen"] == cid and not (have[r["id"]].kind == "menu" and
                                                              C.leaf(have[r["id"]]) in H.SKIP_LEAVES)]
        specs, extra = [], []
        for r in rs:
            route = r["kind"] == "route"
            st = W.ROUTE_STYLES if route and r["id"] not in GENERIC_ROUTES else W.ACTION_STYLES
            specs.append({"id": r["id"], "styles": st[:max(3, round(len(st) * scale))], "global": False})
            if r["id"] in GENERIC_ROUTES:
                continue
            extra.append({"id": r["id"], "styles": (W.ROUTE_STYLES if route else W.EXTRA_STYLES)[:max(3, round(5 * scale))],
                          "global": False, "round": 2})
            if route:
                extra.append({"id": r["id"], "styles": W.ROUTE_STYLES[:max(3, round(8 * scale))], "global": False,
                              "round": 3})
        for i in range(0, len(specs), 6):
            jobs.append({"type": "action", "category": "new-dense", "context_id": cid, "specs": specs[i:i + 6]})
        for i in range(0, len(extra), 6):
            jobs.append({"type": "action", "category": "new-dense", "context_id": cid, "specs": extra[i:i + 6],
                         "round": 2})
    # round 2's hard categories on the new screens
    with all_dense(ctxs):
        pairs = [p for p in H.opposite_pairs(ctxs) if p[0] in new and not p[1].startswith("sys:")]
    with all_dense(ctxs, only=new):
        sibs = H.sibling_groups(ctxs, inv)
        routes = [(cid, rid) for cid, rid in H.dense_routes(ctxs) if rid not in GENERIC_ROUTES - {"route:type"}]
    for cid, a, b in pairs:
        st = ["literal", "paraphrase", "indirect", "indirect", "paraphrase", "filler", "asr-noise"][:n(7)]
        jobs.append({"type": "action", "category": "opposite-direction", "context_id": cid,
                     "specs": [{"id": a, "styles": st, "global": False}, {"id": b, "styles": st, "global": False}]})
    for cid, ids in sibs:
        jobs.append({"type": "action", "category": "near-sibling", "context_id": cid,
                     "specs": [{"id": i, "styles": ["literal", "paraphrase"], "global": False} for i in ids]})
    for rnd in (1, 2):
        for cid, rid in routes:
            if rid not in NO_SLOT_HARD:
                jobs.append({"type": "action", "category": "slot-command-words", "context_id": cid, "round": rnd,
                             "specs": [{"id": rid, "styles": ["literal", "paraphrase", "literal", "filler", "paraphrase",
                                                              "asr-noise", "literal", "paraphrase", "filler",
                                                              "literal"][:n(10)], "global": False}]})
            if rid not in NO_INDIRECT:
                jobs.append({"type": "action", "category": "indirect-slot", "context_id": cid, "round": rnd,
                             "specs": [{"id": rid, "styles": ["indirect"] * n(12), "global": False}]})
    for cid in new:
        for part in range(4):
            jobs.append({"type": "special", "category": "negation-none", "context_id": cid, "n": n(15), "part": part})
        for part in range(3):
            jobs.append({"type": "special", "category": "absent-none", "context_id": cid, "n": n(15), "part": part})
        for part in range(3):
            jobs.append({"type": "special", "category": "handoff", "context_id": cid, "n": n(15), "part": part})
    # colloquial: menu items and on-screen controls of every screen, and the system actions
    colloq: dict[str, list] = defaultdict(list)
    for r in keep:
        if r["kind"] in ("menu", "element") and r["screen"] in ctxs:
            c = ctxs[r["screen"]].by_id()[r["id"]]
            if C.leaf(c) in H.SKIP_LEAVES or "Services" in c.text or not label_content_words(c):
                continue
            colloq[r["screen"]].append(r["id"])
        elif r["kind"] == "system":
            colloq["*"].append(r["id"])
    st3 = ["paraphrase", "indirect", "paraphrase"][:n(3)]
    for key in sorted(colloq):
        cid = first if key == "*" else key
        ids = colloq[key]
        for i in range(0, len(ids), 6):
            jobs.append({"type": "action", "category": "colloquial", "context_id": cid,
                         "specs": [{"id": x, "styles": st3, "global": key == "*"} for x in ids[i:i + 6]]})
    # filler-none on every screen
    for cid in sorted(ctxs):
        for part in range(8):
            jobs.append({"type": "filler", "category": "filler-none", "context_id": cid, "n": n(20), "part": part})
    return jobs


def filler_prompt(job: dict, ctx: Context) -> str:
    return (f"Screen: {ctx.front_app} is in front (its items do not matter: write steps that ask for nothing).\n"
            f"Batch {job['part'] + 1}: write {job['n']} different filler-only steps, mostly "
            f"{FILLER_FOCUS[job['part'] % len(FILLER_FOCUS)]}.\n\nJSON only.")


def run_job(cl, ctxs: dict[str, Context], eq_by: dict, job: dict) -> list[dict]:
    """One writer job -> rows (not yet placed). Hard and new-dense jobs use round 2's writer
    (H.run_job); colloquial jobs add their head; filler jobs have their own prompt."""
    cat = job["category"]
    ctx = ctxs[job["context_id"]]
    m = C.model("writer")
    if job["type"] == "special" or (job["type"] == "action" and cat not in HEAD3):
        return H.run_job(cl, ctxs, eq_by, job)
    rows = []
    if job["type"] == "action":
        prompt = HEAD3[cat] + "\n\n" + W.action_prompt(ctx, job["specs"], eq_by[ctx.id])
        obj = cl.ask_json(m, W.WRITE_SYSTEM, prompt, C.params("writer"), validate=W._action_validator(ctx, job["specs"]),
                          stage="write", role="writer")
        W.canon_ids(obj, ctx, job["specs"])
        for a in obj["actions"]:
            for cm in a.get("commands") or []:
                kind = ctx.by_id()[a["id"]].kind
                rows.append({"job": "system" if kind == "system" else "app" if kind == "app" else "action",
                             "category": cat, "target": a["id"], "home": ctx.id, "style": cm["style"],
                             "text": C.norm_text(cm["text"]), "slots": {}})
    elif job["type"] == "filler":
        def v(obj):
            if not isinstance(obj, dict) or not isinstance(obj.get("requests"), list):
                return ['top level must be {"requests": [...]}']
            return [f"bad request {str(r)[:60]}" for r in obj["requests"] if not isinstance(r, dict) or not r.get("text")]
        obj = cl.ask_json(m, FILLER_SYSTEM, filler_prompt(job, ctx), C.params("writer"), validate=v,
                          stage="write", role="writer")
        for r in obj["requests"]:
            rows.append({"job": "none", "category": cat, "target": "@none", "home": ctx.id, "style": "filler",
                         "text": C.norm_text(r["text"]), "slots": {}, "kind": str(r.get("kind", ""))[:30]})
    key = W.job_key(job)
    for r in rows:
        r["jobkey"] = key
    return rows


def place(rows: list[dict], ctxs: dict[str, Context]) -> list[dict]:
    """Screen and intended answer. System-action rows (written against any screen) are spread
    over the screens; everything else stays where it was written."""
    allc = sorted(ctxs)
    eq_by = {cid: C.equivalents(ctx) for cid, ctx in ctxs.items()}
    out = []
    for r in rows:
        if r["job"] == "system":
            cid = allc[W._h(r["text"] + r["target"]) % len(allc)]
        else:
            cid = r["home"]
        if r["target"].startswith("@"):
            gt, intended = r["target"][1:], []
        else:
            gt, intended = "candidate", sorted(eq_by[cid][r["target"]])
        rid = f"v{W._h(cid + '|' + r['target'] + '|' + r['text'] + '|' + r['category']):08x}"
        out.append(dict(r, id=rid, context_id=cid, gold_type=gt, intended=intended, pool="r3"))
    return out


def filler_problem(text: str, idx: A.ScreenIndex) -> str:
    """Why a filler-none row is not pure filler on this screen ('' if it is)."""
    w = text.split()
    if not 1 <= len(w) <= 4:
        return "not 1-4 words"
    bad = [x for x in w if x in FILLER_BLOCK]
    if bad:
        return "command or answer word: " + " ".join(bad)
    if idx.complete_at(w):
        return "names a candidate of this screen"
    return ""


def write_filter(rows: list[dict], ctxs) -> tuple[list[dict], list[dict]]:
    """Mechanical rules applied right after writing (before any check is paid for):
    colloquial rows must not reuse a content word of the label; filler rows must be pure filler."""
    idxs = {cid: A.ScreenIndex.build(c) for cid, c in ctxs.items()}
    keep, out = [], []
    for r in rows:
        why = ""
        if r["category"] == "colloquial":
            hit = reuses_label(r["text"], ctxs[r["context_id"]].by_id()[r["target"]])
            if hit:
                why = "colloquial reuses a label word: " + " ".join(hit)
        elif r["category"] == "filler-none":
            why = filler_problem(r["text"], idxs[r["context_id"]])
        if why:
            out.append(dict(r, filter_reason=why))
        else:
            keep.append(r)
    return keep, out


def cmd_write(args):
    ctxs = C.load_screens()
    inv = load_inventory()
    jobs = build_jobs(ctxs, inv)
    if args.only:
        jobs = [j for j in jobs if j["category"] in args.only]
    if args.limit:
        jobs = jobs[:args.limit]
    cl = client(args.workers)
    eq_by = {cid: C.equivalents(ctx) for cid, ctx in ctxs.items()}
    print(f"{len(jobs)} writer jobs ({dict(Counter(j['category'] for j in jobs))}), spend so far ${cl.ledger.total():.3f}")
    try:
        res = cl.map(lambda j: run_job(cl, ctxs, eq_by, j), jobs)
    except BudgetExceeded as e:
        print(f"STOP: {e}", file=sys.stderr)
        raise SystemExit(2)
    rows, fails = [], []
    for j, r in zip(jobs, res):
        if isinstance(r, Exception):
            fails.append({"category": j["category"], "context_id": j["context_id"], "error": str(r)[:300]})
            print(f"  job failed {j['category']} {j['context_id']}: {str(r)[:200]}", file=sys.stderr)
        else:
            rows += r
    placed = place([r for r in rows if r["text"]], ctxs)
    uniq = {}
    for r in placed:
        uniq.setdefault(r["id"], r)
    kept, filt = write_filter(list(uniq.values()), ctxs)
    C.write_jsonl(wpath("written.jsonl"), kept)
    C.write_jsonl(wpath("write_filtered.jsonl"), filt)
    C.write_jsonl(wpath("write_failed_jobs.jsonl"), fails)
    st = {"jobs": len(jobs), "failed_jobs": len(fails), "rows": len(uniq), "kept": len(kept),
          "filtered": dict(Counter(r["category"] for r in filt)),
          "by_category": dict(Counter(r["category"] for r in kept)), "spend": round(cl.ledger.total(), 4)}
    print("write:", st)


# ================================================================ checks and completeness

def cmd_check(args):
    """Round 2's first check on every written row."""
    R2.first_check(client(args.workers), WORK_DIR)


def cmd_check2(args):
    """The second blind check on EVERY new row that passed the first (round 2 read only its hard rows and a
    sample). Rows an earlier run answered keep their answer."""
    ctxs = C.load_screens()
    rows = [dict(r, c2_subset="new") for r in C.read_jsonl(wpath("checked1.jsonl"))]
    rows, skipped = precap(rows, C.read_jsonl(wpath("base.jsonl")), args.target)
    cl = client(args.workers)
    prev = {r["id"]: r["answer"] for r in C.read_jsonl(wpath("check2.jsonl")) if r["answer"] is not None}
    todo = [r for r in rows if r["id"] not in prev]
    print(f"check2: {len(rows)} rows ({skipped} hard rows over the precap not sent), {len(todo)} new, spend so far ${cl.ledger.total():.3f}")
    ans = dict(prev)
    try:
        if todo:
            ans.update(R2.run_check2(cl, todo, ctxs))
    except BudgetExceeded as e:
        print(f"STOP: {e}", file=sys.stderr)
        raise SystemExit(2)
    C.write_jsonl(wpath("check2.jsonl"), [{"id": r["id"], "subset": "new", "category": r["category"],
                                          "answer": ans.get(r["id"])} for r in rows])
    n_ans = sum(1 for r in rows if r["id"] in ans)
    print(f"check2: {n_ans} answered of {len(rows)}, spend", round(cl.ledger.total(), 4))


PRECAP = 1.6


def precap(rows: list[dict], base: list[dict], target: int) -> tuple[list[dict], int]:
    """Before the second check: hard-category rows beyond what the assembly can use
    (its cap minus round 2's rows of the category, x PRECAP) are not sent (a seeded pick)."""
    r2n = Counter(r["category"] for r in base)
    out = [r for r in rows if r["category"] not in H.CATEGORIES]
    for cat, share in H.CATEGORIES.items():
        g = sorted([r for r in rows if r["category"] == cat], key=lambda r: r["id"])
        random.Random(f"21-{cat}").shuffle(g)
        out += g[:max(0, round((round(target * share * 1.15) - r2n.get(cat, 0)) * PRECAP))]
    return out, len(rows) - len(out)


def candidate_rows_for_complete() -> list[dict]:
    """New candidate rows that checker 2 agreed with (only those can reach the set)."""
    c2 = {r["id"]: r["answer"] for r in C.read_jsonl(wpath("check2.jsonl"))}
    out = []
    for r in C.read_jsonl(wpath("checked1.jsonl")):
        if r["id"] in c2 and r["gold_type"] == "candidate" and R2.decide2(dict(r, accepted=r["intended"]), c2.get(r["id"])) == "agree":
            out.append(r)
    return out


def cmd_complete(args):
    """Completeness: the `complete` model proposes other equally right candidates; those, plus the extra ids
    of either checker, go to the `confirm` model; confirmed ids join the accepted answers."""
    ctxs = C.load_screens()
    rows = candidate_rows_for_complete()
    c2 = {r["id"]: r["answer"] for r in C.read_jsonl(wpath("check2.jsonl"))}
    cl = client(args.workers)
    prev = {r["id"]: r["also"] for r in C.read_jsonl(wpath("complete_proposals.jsonl"))}
    todo = [r for r in rows if r["id"] not in prev]
    print(f"complete: {len(rows)} candidate rows, {len(todo)} new, spend so far ${cl.ledger.total():.3f}")
    try:
        prop = dict(prev)
        if todo:
            prop.update(R2.run_complete(cl, todo, ctxs, batch=15 if not prev else 5))
        cases, idx = [], {}
        for r in sorted(rows, key=lambda r: r["id"]):
            have = ctxs[r["context_id"]].by_id()
            extra = set(prop.get(r["id"], [])) | set(r.get("extra", []))
            a2 = c2.get(r["id"])
            if a2:
                extra |= {i for i in a2["answer"] if i in have}
            extra = {i for i in extra if i in have and not C.is_masked(have[i])} - set(r["accepted"])
            if extra:
                n = len(cases) + 1
                idx[n] = r["id"]
                cases.append({"n": n, "context_id": r["context_id"], "text": r["text"],
                              "intended": sorted(r["accepted"]), "extra": sorted(extra)})
        prev_conf = {r["id"]: (r["proposed"], r["confirmed"]) for r in C.read_jsonl(wpath("complete.jsonl"))
                     if r.get("confirmed") is not None}
        old = [c for c in cases if idx[c["n"]] in prev_conf and prev_conf[idx[c["n"]]][0] == c["extra"]]
        new = [c for c in cases if c not in old]
        print(f"confirm: {len(cases)} rows with proposed extra answers, {len(new)} new")
        conf = {c["n"]: prev_conf[idx[c["n"]]][1] for c in old}
        if new:
            renum = {k: c["n"] for k, c in enumerate(new, 1)}
            got = K.run_confirm(cl, [dict(c, n=k) for k, c in enumerate(new, 1)], ctxs, model=C.model("confirm"),
                                params=C.params("confirm"), stage="confirm")
            conf.update({renum[k]: v for k, v in got.items()})
    except BudgetExceeded as e:
        print(f"STOP: {e}", file=sys.stderr)
        raise SystemExit(2)
    by_id = {r["id"]: r for r in rows}
    out = []
    for cs in cases:
        rid = idx[cs["n"]]
        v = conf.get(cs["n"])
        src = {i: [s for s, ids in (("complete", prop.get(rid, [])), ("checker1", by_id[rid].get("extra", [])),
                                    ("checker2", (c2.get(rid) or {}).get("answer", []))) if i in ids]
               for i in cs["extra"]}
        out.append({"id": rid, "proposed": cs["extra"], "sources": src, "confirmed": v,
                    "added": sorted(i for i in cs["extra"] if v and v.get(i)),
                    "refused": sorted(i for i in cs["extra"] if v and not v.get(i))})
    C.write_jsonl(wpath("complete.jsonl"), out)
    C.write_jsonl(wpath("complete_proposals.jsonl"), [{"id": k, "also": v} for k, v in sorted(prop.items())])
    msg = (f"complete: {len(prop)} rows read, {len(cases)} with proposals, {sum(1 for o in out if o['added'])} rows "
           f"widened ({sum(len(o['added']) for o in out)} ids)")
    print(msg, "spend", round(cl.ledger.total(), 4))


# ================================================================ assemble

def apply_checks(rows: list[dict], c2: dict, comp: dict, ctxs=None) -> tuple[list[dict], list[dict], Counter]:
    """New rows after check 1: completeness widening (only ids that take the same slots as the
    target: a slot action and a slot-free item cannot share one gold), check 2 (every row must agree), and the
    ambiguity rule for colloquial rows: when a checker named a candidate that the confirm model
    refused as equally right, the wording fits something else too, so the row is dropped."""
    kept, rejects, st = [], [], Counter()
    have_by = {cid: c.by_id() for cid, c in ctxs.items()} if ctxs else None
    for r in rows:
        r = dict(r, accepted=sorted(r["intended"]))
        c = comp.get(r["id"])
        if c and c["added"] and have_by is not None:
            have = have_by[r["context_id"]]
            want = set(have[r["target"]].slots) if r["gold_type"] == "candidate" else set()
            add = [i for i in c["added"] if set(have[i].slots) == want]
            if len(add) < len(c["added"]):
                st["completeness_ids_dropped_slot_mismatch"] += len(c["added"]) - len(add)
            if add:
                r["accepted"] = sorted(set(r["accepted"]) | set(add))
                r["completed"] = add
                st["widened_by_completeness"] += 1
        elif c and c["added"]:
            r["accepted"] = sorted(set(r["accepted"]) | set(c["added"]))
            r["completed"] = c["added"]
            st["widened_by_completeness"] += 1
        a2 = c2.get(r["id"])
        r["checker2"] = a2
        r["verdict2"] = v = R2.decide2(r, a2)
        if v != "agree":
            reason = {"disagree": "checker 2 disagrees", "disagree-slot": "checker 2 disagrees (slot)",
                      "no-answer": "checker 2 gave no answer"}[v]
            rejects.append(dict(r, stage="check2", reason=reason))
            continue
        if r["gold_type"] == "candidate":
            named = set((r.get("checker") or {}).get("answer", [])) | set((a2 or {}).get("answer", []))
            stray = named - set(r["accepted"])
            if stray:
                st[f"stray_ids:{r['category']}"] += 1
                if r["category"] == "colloquial":
                    rejects.append(dict(r, stage="ambiguity", reason="colloquial: a checker also named "
                                        + ", ".join(sorted(stray)) + " (not confirmed as equally right)"))
                    continue
        kept.append(r)
    return kept, rejects, st


def cap_filler(rows: list[dict], limit: int, per_text: int = 8, seed: int = 29) -> list[dict]:
    """Filler rows: each exact text on at most `per_text` screens (default: any), then a seeded pick of `limit`
    spread round-robin over the screens."""
    rng = random.Random(seed)
    rows = sorted(rows, key=lambda r: r["id"])
    rng.shuffle(rows)
    seen: Counter = Counter()
    by_ctx: dict[str, list] = defaultdict(list)
    for r in rows:
        if seen[r["text"]] < per_text:
            seen[r["text"]] += 1
            by_ctx[r["context_id"]].append(r)
    out = []
    while len(out) < limit and any(by_ctx.values()):
        for cid in sorted(by_ctx):
            if by_ctx[cid] and len(out) < limit:
                out.append(by_ctx[cid].pop(0))
    return out


def compose_multi(rows: list[dict], fillers: list[dict], ctxs, n_total: int, seed: int = 11) -> list[list[dict]]:
    """Multi-step commands from checked one-step rows, over every app:
      40%  open an app -> 1 or 2 actions on that app's screen
       6%  Finder "go to <place>" -> a Finder action
      30%  two (or three) actions on one screen, or a system action then an action
      24%  a complete command then a filler-only step (gold none) on the screen the command
           leaves in front: half bare openers ("open spotify" + "please" on Spotify's screen),
           half other actions
    and about 8% of the other kinds also end with a filler-only step."""
    rng = random.Random(seed)
    eqs = {cid: C.equivalents(c) for cid, c in ctxs.items()}
    by_app = C.screen_by_app(ctxs)
    allc, first_cid = sorted(ctxs), C.first_screen(ctxs)
    lead_bad = ("hey", "um", "uh", "so", "ok", "okay", "could", "can", "would", "please", "and", "then")
    later_ok = [r for r in rows if r["gold_type"] == "candidate" and r["style"] in ("literal", "paraphrase", "indirect")
                and not r.get("tail") and r["text"].split()[0] not in lead_bad and len(r["text"].split()) <= 12]
    later_by_ctx: dict[str, list] = defaultdict(list)
    for r in later_ok:
        if r["job"] == "action":
            later_by_ctx[r["context_id"]].append(r)
    systems = [r for r in later_ok if r["job"] == "system" and r["target"] in R2.MULTI_SYSTEM]
    openers = [r for r in rows if r["gold_type"] == "candidate" and r["target"].startswith("app:")
               and by_app.get(r["target"][4:]) and r["style"] != "indirect" and not r.get("tail")
               and by_app[r["target"][4:]] != r["context_id"]]
    goto = [r for r in later_by_ctx[first_cid] if ctxs[first_cid].by_id()[r["target"]].text.startswith("Go > ")]
    fill_by_ctx: dict[str, list] = defaultdict(list)
    for f in fillers:
        fill_by_ctx[f["context_id"]].append(f)
    plan = [("open", 0.40), ("goto", 0.06), ("same", 0.30), ("then-filler", 0.24)]
    out: list[list[dict]] = []
    seen: set[tuple] = set()

    def pick(pool):
        return pool[rng.randrange(len(pool))]

    def pick_opener():
        b = [r for r in openers if r.get("category") == "opener"]
        return pick(b) if b and rng.random() < 0.67 else pick(openers)

    def where_after(r):
        """The screen in front after step r: the opened app's, else the same screen."""
        if r["target"].startswith("app:") and by_app.get(r["target"][4:]):
            return by_app[r["target"][4:]]
        return r["context_id"]
    for kind, share in plan:
        want = round(n_total * share)
        got, tries = 0, 0
        while got < want and tries < want * 50:
            tries += 1
            if kind == "open" and openers:
                o = pick_opener()
                dest = by_app[o["target"][4:]]
                if not later_by_ctx[dest]:
                    continue
                steps = [o, pick(later_by_ctx[dest])]
                if rng.random() < 0.25:
                    steps.append(pick(later_by_ctx[dest]))
            elif kind == "goto" and goto:
                steps = [pick(goto), pick(later_by_ctx[first_cid])]
            elif kind == "same":
                cid = rng.choice(allc)
                if not later_by_ctx[cid]:
                    continue
                if rng.random() < 0.2 and systems:
                    s = R2.regold(pick(systems), cid, ctxs, eqs)
                    if s is None:
                        continue
                    steps = [s, pick(later_by_ctx[cid])]
                else:
                    steps = [pick(later_by_ctx[cid]), pick(later_by_ctx[cid])]
                    if rng.random() < 0.15:
                        steps.append(pick(later_by_ctx[cid]))
            elif kind == "then-filler" and fillers:
                first = pick_opener() if rng.random() < 0.5 else pick(later_ok)
                steps = [first]
            else:
                break
            if kind == "then-filler" or rng.random() < 0.08:
                dest = where_after(steps[-1])
                if not fill_by_ctx[dest]:
                    continue
                steps = steps + [pick(fill_by_ctx[dest])]
            targets = [s["target"] for s in steps if s["gold_type"] == "candidate"]
            if len(set(targets)) < len(targets):
                continue
            key = tuple(s["id"] for s in steps)
            if key in seen:
                continue
            seen.add(key)
            out.append([dict(s, multi_kind=kind) for s in steps])
            got += 1
    return out


def house_checks(cmds: list[Command], ctxs) -> list[str]:
    """Round 1's checks with every screen dense, plus:
    filler-none steps are none and 1-4 words; colloquial steps reuse no label word; a trailing
    filler step follows a candidate step."""
    with all_dense(ctxs):
        errs = R1.house_checks(cmds, ctxs)
    for c in cmds:
        for i, s in enumerate(c.steps):
            tags = set(s.tags)
            if "cat:filler-none" in tags:
                if s.gold.type != "none" or not 1 <= len(s.text.split()) <= 4:
                    errs.append(f"{c.id}/s{i}: filler-none step must be none and 1-4 words")
                if len(c.steps) > 1 and (i == 0 or c.steps[i - 1].gold.type != "candidate"):
                    errs.append(f"{c.id}/s{i}: filler step must follow a candidate step")
            if "cat:colloquial" in tags and s.gold.type == "candidate":
                core = A.lexicon_key(s.text) if i else s.text
                hit = reuses_label(core, ctxs[s.context_id].by_id()[s.gold.candidate_ids[0]])
                if hit and "tail" not in tags:
                    errs.append(f"{c.id}/s{i}: colloquial step reuses label words {hit}")
    return errs


def cmd_assemble(args):
    ctxs = C.load_screens()
    eqs = {cid: C.equivalents(c) for cid, c in ctxs.items()}
    test_items = R1.load_test_items(C.TEST_SETS)
    target = args.target
    st: dict = {}
    base = C.read_jsonl(wpath("base.jsonl"))
    r2_openers = C.read_jsonl(wpath("base_openers.jsonl"))
    new = C.read_jsonl(wpath("checked1.jsonl"))
    c2rows = C.read_jsonl(wpath("check2.jsonl"))
    c2 = {r["id"]: r["answer"] for r in c2rows if r["answer"] is not None}
    sel = {r["id"] for r in c2rows}
    st["new_rows_over_precap_not_checked2"] = sum(1 for r in new if r["id"] not in sel)
    new = [r for r in new if r["id"] in sel]
    comp = {r["id"]: r for r in C.read_jsonl(wpath("complete.jsonl"))}
    written = C.read_jsonl(wpath("written.jsonl"))
    wfilt = C.read_jsonl(wpath("write_filtered.jsonl"))
    rejects = [dict(r, stage="write-filter", reason=r["filter_reason"]) for r in wfilt]
    rejects += [dict(r, stage="check1") for r in C.read_jsonl(wpath("rejects1.jsonl"))]
    st["base_rows"] = len(base)
    st["new_rows_written"] = len(written) + len(wfilt)
    st["new_rows_after_check1"] = len(new)
    # every new row was sent to check 2; checker agreement before anything is dropped for it
    agree_rows = [dict(r, c2_subset="new", accepted=r["intended"]) for r in new if r["id"] in c2]
    st["agreement"] = R2.agreement(agree_rows, c2)
    new, rj, st["check_stats"] = apply_checks(new, c2, comp, ctxs)
    st["check_stats"] = dict(st["check_stats"])
    rejects += rj
    # round 1's convention filter, de-duplication (filler rows separately) and leak removal
    new, filt = R1.convention_filter(new, ctxs)
    rejects += [dict(r, stage="convention", reason=r["filter_reason"]) for r in filt]
    fill = [r for r in new if r["category"] == "filler-none"]
    rest = [r for r in new if r["category"] != "filler-none"]
    rest, st["new_near_duplicates"] = R1.dedupe(rest)
    seen_f, fill2 = set(), []
    for r in sorted(fill, key=lambda r: r["id"]):
        if (r["context_id"], r["text"]) not in seen_f:
            seen_f.add((r["context_id"], r["text"]))
            fill2.append(r)
    new = rest + fill2
    new, leaks = remove_leaks(new, test_items)
    st["new_leaks"] = dict(Counter(r["category"] for r in leaks))
    # cross-pool near duplicates (a new row that repeats a round 2 row for the same action)
    base_by_key: dict[tuple, list[str]] = defaultdict(list)
    for r in base:
        base_by_key[(r["context_id"], R1.action_key(r))].append(r["text"])
    nn = []
    for r in new:
        pool = base_by_key.get((r["context_id"], R1.action_key(r)), [])
        if r["category"] != "filler-none" and pool and max(fuzz.token_sort_ratio(r["text"], t) for t in pool) >= R1.SIM:
            st["new_dupes_of_round2"] = st.get("new_dupes_of_round2", 0) + 1
            continue
        nn.append(r)
    new = nn
    openers_new = [r for r in new if r["category"] == "opener"]
    # caps
    rng = random.Random(17)
    capped: list[dict] = []
    cap_st: dict = {}
    nd = [r for r in new if r["category"] == "new-dense"]
    nd_kept, cap_st["new-dense"] = R2.cap_per_action(nd, NEW_PER_ACTION)
    capped += nd_kept
    co = [dict(r, job="action") if r["job"] == "system" else r for r in new if r["category"] == "colloquial"]
    co_kept, cap_st["colloquial"] = R2.cap_per_action(co, COLLOQ_PER_ACTION)
    sys_ids = {r["id"] for r in new if r["category"] == "colloquial" and r["job"] == "system"}
    capped += [dict(r, job="system") if r["id"] in sys_ids else r for r in co_kept]
    r2_hard = Counter(r["category"] for r in base)
    for cat, share in H.CATEGORIES.items():
        g = sorted([r for r in new if r["category"] == cat], key=lambda r: r["id"])
        rng.shuffle(g)
        limit = max(0, round(target * share * 1.15) - r2_hard.get(cat, 0))
        capped += g[:limit]
        cap_st[cat] = max(0, len(g) - limit)
    fl = [r for r in new if r["category"] == "filler-none"]
    fl_single = cap_filler(fl, round(target * FILLER_SHARE))
    cap_st["filler-none"] = len(fl) - len(fl_single)
    capped += fl_single
    st["cap_dropped"] = cap_st
    # round 2 rows fill the one-step budget; its plain rows on the dense screens give way first
    dense = C.dense(ctxs)
    singles_target = round(target * (1 - MULTI_SHARE))
    room = singles_target - len(capped)
    r2_keep = sorted(base, key=lambda r: r["id"])
    random.Random(19).shuffle(r2_keep)
    give = [r for r in r2_keep if r["category"] == "base" and r["context_id"] in dense]
    stay = [r for r in r2_keep if not (r["category"] == "base" and r["context_id"] in dense)]
    n_give = max(0, len(give) - max(0, room - len(stay)))
    st["round2_rows_dropped_for_room"] = n_give
    r2_kept = stay + give[n_give:]
    singles = r2_kept + capped
    for r in singles:
        r.pop("tail", None)
    st["tail_variants"] = R2.add_tails([r for r in singles if r["category"] != "filler-none"], TAIL_SHARE)
    singles, leaks2 = remove_leaks(singles, test_items)
    leaks += leaks2
    # multi-step commands (composed with 30% to spare: the leak checks below drop some)
    n_multi = round(len(singles) * MULTI_SHARE / (1 - MULTI_SHARE))
    multis = compose_multi(singles + r2_openers + openers_new, fl, ctxs, round(n_multi * 1.3))
    rng3 = random.Random(23)
    built_multi, mleak = [], 0
    for m in multis:
        texts = []
        for i, r in enumerate(m):
            t = r["text"]
            if i > 0 and r["category"] != "filler-none":
                conn = R2._pick_conn(rng3)
                t = (conn + " " + t).strip() if conn else t
            texts.append(t)
        u = " ".join(texts)
        gold = set().union(*(R1.gold_set(r) for r in m if r["category"] != "filler-none"))
        if R1.is_leak(u, gold, test_items) or any(
                filler_leak(t, test_items) if r["category"] == "filler-none" else
                (R1.is_leak(t, R1.gold_set(r), test_items) or R1.is_leak(R1.strip_connector(t), R1.gold_set(r), test_items))
                for t, r in zip(texts, m)):
            mleak += 1
            continue
        built_multi.append((m, texts))
    st["multi_composed"] = len(multis)
    st["multi_leaks"] = mleak
    random.Random(31).shuffle(built_multi)
    built_multi = built_multi[:n_multi]
    cmds: list[Command] = []
    counter: Counter = Counter()
    for r in sorted(singles, key=lambda r: (r["context_id"], r["job"], r["target"], r["id"])):
        app = C.short(ctxs[r["context_id"]])
        counter[app] += 1
        s = step_of(r, ctxs, eqs)
        cmds.append(Command(id=f"r3-{app}-{counter[app]:04d}", utterance=s.text, steps=[s], source=SOURCE, tags=[]))
    for k, (m, texts) in enumerate(built_multi, 1):
        steps = [step_of(r, ctxs, eqs, text=t, multi=True) for r, t in zip(m, texts)]
        for s, r in zip(steps, m):
            s.tags.append("mk:" + r["multi_kind"])
        tags = ["multi:" + m[0]["multi_kind"]] + (["trailing-filler"] if m[-1]["category"] == "filler-none" else [])
        cmds.append(Command(id=f"r3-multi-{k:04d}", utterance=" ".join(texts), steps=steps, source=SOURCE, tags=tags))
    cmds, st["leaks_gold_blind"] = R2.drop_gold_blind_leaks(cmds, leaks_out=leaks)
    st["leaks_removed"] = len(leaks) + mleak
    C.write_jsonl(wpath("leaks_removed.jsonl"), [{"id": r.get("id"), "stage": r.get("stage", "gold-aware"),
                                                  "category": r.get("category"), "match": r.get("match", "")}
                                                 for r in leaks])
    # the act-now rule. The lexicon holds every checked one-step command, and the same commands without a
    # politeness tail: "... for me" was already complete before the tail.
    lex_rows = [r for r in base + r2_openers + new + singles if r["gold_type"] == "candidate"]
    lex: A.Lexicon = {}
    for text_of in (lambda t: t, strip_tail):
        for k, v in A.build_lexicon((r["context_id"], text_of(r.get("core") or r["text"]), r["accepted"],
                                     bool(r.get("slots"))) for r in lex_rows).items():
            lex.setdefault(k, set()).update(v)
    cmds, rule_summary, alts = A.relabel(cmds, ctxs, lex)
    st["act_now"] = dict(rule_summary, lexicon_entries=len(lex))
    problems = validate(cmds, ctxs) + house_checks(cmds, ctxs)
    os.makedirs(OUT_DIR, exist_ok=True)
    shutil.copyfile(C.SCREENS_FILE, os.path.join(OUT_DIR, "contexts.jsonl"))
    dump_jsonl(os.path.join(OUT_DIR, "commands.jsonl"), cmds)
    C.write_jsonl(os.path.join(OUT_DIR, "boundary_alternatives.jsonl"), alts)
    C.write_jsonl(os.path.join(OUT_DIR, "rejects.jsonl"), [R2._slim(r) for r in rejects])
    back = load_commands(os.path.join(OUT_DIR, "commands.jsonl"))
    problems += validate(back, load_contexts(os.path.join(OUT_DIR, "contexts.jsonl")))
    man = manifest(back, ctxs, st, rejects, written + wfilt, Ledger(LEDGER, 0).summary(), target)
    man["validate_problems"] = problems[:50]
    man["house_check_problems"] = len(problems)
    json.dump(man, open(os.path.join(OUT_DIR, "manifest.json"), "w"), indent=1)
    print(json.dumps({k: man[k] for k in ("commands", "steps", "multi_step_share", "commands_by_category",
                                          "commands_by_screen_one_step", "steps_by_gold_type")}, indent=1))
    if problems:
        print("PROBLEMS:", problems[:20])
        raise SystemExit(1)


def filler_leak(text: str, test_items, threshold: float = 0.8) -> bool:
    """Leak test for a filler-only text: exact, or token-set Jaccard >= 0.8, against any test step or
    utterance (the training loader's gold-blind criterion). The gold-aware test (rapidfuzz
    token_set_ratio >= 90 with an overlapping gold) is degenerate for 1-4 word texts: a lone
    "please" scores 100 against every none-labelled test text that contains the word."""
    q = set(text.split())
    for t, _ in test_items:
        ts = set(t.split())
        if t == text or (q and len(q & ts) / len(q | ts) >= threshold):
            return True
    return False


def remove_leaks(rows: list[dict], test_items) -> tuple[list[dict], list[dict]]:
    """Round 1's gold-aware leak removal; filler-none rows use `filler_leak` instead."""
    fill = [r for r in rows if r["category"] == "filler-none"]
    keep, leaks = R1.remove_leaks([r for r in rows if r["category"] != "filler-none"], test_items)
    for r in fill:
        (leaks if filler_leak(r["text"], test_items) else keep).append(r)
    return keep, leaks


def step_of(r: dict, ctxs, eqs, text: str | None = None, multi: bool = False):
    s = R2.step_of(r, ctxs, eqs, text=text, multi=multi)
    if r.get("pool") == "r2":
        s.tags.append("from:r2")
    return s


def manifest(cmds: list[Command], ctxs, st: dict, rejects: list[dict], written: list[dict], ledger: dict,
             target: int) -> dict:
    steps = [s for c in cmds for s in c.steps]
    n = len(cmds)
    cat_cmd: Counter = Counter()
    for c in cmds:
        cats = {t[4:] for s in c.steps for t in s.tags if t.startswith("cat:")}
        if len(c.steps) == 1:
            cat_cmd[(next(iter(cats)) if cats else "base") + (" (round 2)" if "from:r2" in c.steps[0].tags else "")] += 1
        else:
            cat_cmd["multi-step"] += 1
    cat_steps = Counter(t[4:] for s in steps for t in s.tags if t.startswith("cat:"))
    hard = {}
    for cat, share in H.CATEGORIES.items():
        one = cat_cmd.get(cat, 0) + cat_cmd.get(cat + " (round 2)", 0)
        hard[cat] = {"target_share": share, "target_commands": round(target * share), "one_step_commands": one,
                     "of_which_round2": cat_cmd.get(cat + " (round 2)", 0), "share": round(one / n, 4),
                     "steps_incl_multi": cat_steps.get(cat, 0)}
    multi = [c for c in cmds if len(c.steps) > 1]
    first, conn = Counter(), Counter()
    for c in multi:
        s = c.steps[0]
        if s.gold.type == "candidate" and s.gold.candidate_ids[0].startswith("app:"):
            first["opens an app"] += 1
        elif s.gold.type == "candidate" and ctxs[s.context_id].by_id()[s.gold.candidate_ids[0]].text.startswith("Go > "):
            first["goes to a place"] += 1
        else:
            first["other action"] += 1
        for s2 in c.steps[1:]:
            if "cat:filler-none" in s2.tags:
                conn["filler step (no connector)"] += 1
                continue
            w = s2.text.split()
            conn["and then" if w[:2] == ["and", "then"] else w[0] if w[0] in ("and", "then") else "run-on"] += 1
    apps_in_multi = Counter()
    for c in multi:
        for s in c.steps:
            apps_in_multi[C.short(ctxs[s.context_id])] += 1
    gold_n = Counter(len(s.gold.candidate_ids) for s in steps if s.gold.type == "candidate")
    # reject rates by category: written -> after write filter -> check1 -> check2 -> ambiguity -> convention
    wr = Counter(r["category"] for r in written)
    rj: dict[str, Counter] = defaultdict(Counter)
    for r in rejects:
        rj[r.get("category", "?")][r["stage"]] += 1
    rates = {}
    for cat in sorted(wr):
        tot = sum(rj[cat].values())
        rates[cat] = {"written": wr[cat], **{f"rejected_{k}": v for k, v in sorted(rj[cat].items())},
                      "rejected_total": tot, "reject_rate": round(tot / max(1, wr[cat]), 3),
                      "reject_rate_by_checkers": round((rj[cat]["check1"] + rj[cat]["check2"] + rj[cat]["ambiguity"])
                                                       / max(1, wr[cat] - rj[cat]["write-filter"]), 3)}
    one_step_screen = Counter(C.short(ctxs[c.steps[0].context_id]) for c in cmds if len(c.steps) == 1)
    app_specific = Counter()
    for c in cmds:
        for s in c.steps:
            if s.gold.type == "candidate":
                k = ctxs[s.context_id].by_id()[s.gold.candidate_ids[0]].kind
                if k in ("menu", "element", "route"):
                    app_specific[C.short(ctxs[s.context_id])] += 1
    trailing = sum(1 for c in multi if "trailing-filler" in c.tags)
    return {
        "source": SOURCE,
        "commands": n, "steps": len(steps), "decision_moments": sum(len(s.text.split()) for s in steps),
        "steps_per_command": dict(sorted(Counter(len(c.steps) for c in cmds).items())),
        "multi_step_share": round(len(multi) / n, 4),
        "multi_step_kinds": dict(Counter(c.tags[0] for c in multi)),
        "multi_step_with_trailing_filler": trailing,
        "multi_step_first_step": dict(first), "multi_step_connectors": dict(conn),
        "multi_step_steps_by_screen": dict(apps_in_multi),
        "commands_by_category": dict(cat_cmd.most_common()), "hard_categories": hard,
        "filler_none": {"one_step_commands": cat_cmd.get("filler-none", 0),
                        "share": round(cat_cmd.get("filler-none", 0) / n, 4),
                        "trailing_steps_in_multi": cat_steps.get("filler-none", 0) - cat_cmd.get("filler-none", 0)},
        "steps_by_gold_type": dict(Counter(s.gold.type for s in steps)),
        "candidate_steps_by_gold_size": dict(sorted(gold_n.items())),
        "steps_by_screen": dict(Counter(C.short(ctxs[s.context_id]) for s in steps)),
        "commands_by_screen_one_step": dict(one_step_screen),
        "app_specific_steps_by_screen": dict(app_specific),
        "steps_by_tag": dict(Counter(t for s in steps for t in s.tags if not t.startswith(("cat:", "mk:"))).most_common()),
        "early_steps": sum(1 for s in steps if s.fire_at),
        "reject_rates_by_category": rates,
        "rejects": {"total": len(rejects), "by_stage": dict(Counter(r["stage"] for r in rejects)),
                    "by_reason": dict(Counter(_reason_key(r["reason"]) for r in rejects).most_common(25))},
        "assembly": st, "models": C.models(), "usage": ledger,
    }


def _reason_key(reason: str) -> str:
    return re.sub(r":.*$", "", reason) if reason.startswith(("colloquial", "command or answer")) else reason


# ================================================================ CLI

def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m kinglet.datagen.round3")
    stages = {"inventory": cmd_inventory, "base": cmd_base, "write": cmd_write, "check": cmd_check,
              "check2": cmd_check2, "complete": cmd_complete, "assemble": cmd_assemble}
    ap.add_argument("what", choices=list(stages))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="write: only the first N jobs")
    ap.add_argument("--only", nargs="*", help="write: only these categories")
    ap.add_argument("--target", type=int, default=TARGET_COMMANDS, help="commands in the set")
    args = ap.parse_args(argv)
    os.makedirs(WORK_DIR, exist_ok=True)
    stages[args.what](args)


if __name__ == "__main__":
    main()
