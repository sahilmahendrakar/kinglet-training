"""Round 1: the teacher writes commands.

  python -m kinglet.datagen.write            # -> data/train/round1/work/written.jsonl

Jobs (all one step; multi-step commands are composed later from checked steps):
  action   every kept action of the dense screens (KINGLET_DENSE_APPS),
           ~7 commands each across the five styles; routes get varied slot fillings
  app      every kept installed app, 3 open/switch commands, spread over all screens
  system   every kept system action, 5 commands, spread over all screens
  none     complete, specific requests nothing on that screen's list does
  handoff  requests that need judgement, missing information or several actions

The writer sees the action, its app, its menu path, its known equivalents and its
near-miss neighbours on the same screen, so the wording does not also fit a neighbour.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter

from rapidfuzz import fuzz

from kinglet.schema import Context
from . import common as C
from .teacher import BudgetExceeded, make_client

STYLE_TEXT = """Styles (tag each command with exactly one):
- literal: plain and direct, may reuse the words of the label ("sort by date added"), but said the way a person says it: never read out the menu path or menu names ("finder services set desktop picture", "file new tab" are wrong; "set this as my desktop picture", "new tab" are right). Two literal commands for one target must differ in more than an added word.
- paraphrase: the same request in the everyday words people really use, sharing few or none of the label's content words ("put the newest stuff at the top" for sorting by date added). Casual speech, not thesaurus words: avoid "conceal", "display", "commence", "initiate", "utilize".
- indirect: a need, wish or complaint that implies the action without naming it ("i cant find anything i saved this week", "its way too loud in here"). Not a how-to question ("how do i ..." asks for help, not for the action).
- filler: a natural spoken version with hesitation or politeness around the request ("um could you go ahead and ...", "hey can you ... for me").
- asr-noise: what a speech recogniser really outputs when it mishears a spoken command. Recognisers output real dictionary words, never typos or broken words: use homophones or near-homophones ("knew folder", "hyde the side bar", "empty the trash can" -> "empty the trash and", "shut down the mack"), wrong word boundaries that make real words ("spot if i", "note pad" for notepad, "air drop"), or a dropped or added small word. Never write "fold er", "setings", "abou". Still clearly meant for this action.

Before writing, think about what the action really does on a Mac (an item named "Show All" un-hides hidden apps; "Hide Others" hides every other app) and write only commands that mean exactly that.

Text rules: lowercase, no punctuation at all, no apostrophes ("dont", "whats"), numbers as a recogniser writes them. Do not end literal, paraphrase, indirect or asr-noise commands with "please", "now" or "for me". Sound like a real person talking to their Mac, short (usually 2 to 12 words), varied: do not start every command with the same verb, do not reuse the same frame."""

WRITE_SYSTEM = """You write training data for a Mac voice command layer. A person says a short step and the Mac must pick the one right action from everything on the current screen. For each target action you write commands that a real person would say to get EXACTLY that action on that screen, and that would NOT be better served by one of the listed near-miss neighbours (read them; make the wording exclude them). The listed "also right" actions do the same thing and need not be avoided.

""" + STYLE_TEXT + """

Rules for actions with <slots>: every command includes a value for each slot, and you return the value exactly as it appears in the command text (an exact run of its words), leaving out a leading "the", "some", "my" and introducing words like "called", "named", "saying". Vary the values (realistic names, titles, topics, paths); some values must themselves contain command-like words (for example a song called "stop", a file named "close window notes", a note about "delete old backups").

Answer with JSON only:
{"actions": [{"id": "<action id>", "commands": [{"style": "<style>", "text": "<command>", "slots": {"<slot>": "<value>"}}]}]}
Copy each "id" exactly as given after "TARGET id=" (for example "app:Notes", "sys:mute"). Use "slots": {} for actions without slots. If an action really cannot be asked for by voice, return it with "commands": [] and add "skip_reason"."""

NONE_SYSTEM = """You write training data for a Mac voice command layer. A person says a short step and the Mac must pick the one right action from the screen's list, or say "none" when the request is complete and specific but NOTHING on the list does it.

Write requests that are complete, specific and plausible for this screen, but that no listed action does. Mix these kinds and tag each:
- missing-app: open or switch to an app that is not installed (check the installed apps).
- missing-feature: a single command this app could plausibly have but that is not on its list.
- absent-object: an action on something that is not there or a state the screen is already in (e.g. hide something whose menu only offers Show).
- other-app-feature: a feature of a different kind of app (e.g. formatting text in a music player).
Do NOT write requests that one listed action, an equivalent, a search action or "type text" could do; do NOT write vague or multi-step requests.

""" + STYLE_TEXT + """

Answer with JSON only: {"requests": [{"kind": "<kind>", "style": "<style>", "text": "<request>", "why_none": "<which listed action comes closest and why it does not do it>"}]}"""

HANDOFF_SYSTEM = """You write training data for a Mac voice command layer. A person says a request; a small fast model either does ONE listed action, or hands the request off to a bigger agent. Hand-off is for requests that need judgement, information the screen does not show, or several actions in sequence. A request that one listed action fully does is NOT a hand-off.

Write hand-off requests that are realistic for this screen and its app. Mix kinds and tag each: judgement (choose, decide, compare, summarise by meaning), information (needs content not on the list, such as what is inside files, notes, messages or listening history), multi-action (several steps, bulk or conditional work).
Multi-action means bulk, repeated or conditional work ("move every pdf from this week into one folder"), not two listed actions joined by "and" or "then" (those are split into steps elsewhere; do not write them).
Check every request against the list: if one listed action (including a search action with the words as its query, "type text", a volume or playback item, opening one app) would fully do it, it is NOT a hand-off; do not write it.

""" + STYLE_TEXT + """

Answer with JSON only: {"requests": [{"kind": "<kind>", "style": "<style>", "text": "<request>"}]}"""


# ---------------------------------------------------------------- neighbours

def neighbours(ctx: Context, cid: str, eq: dict[str, set[str]], k: int = 8) -> list[str]:
    have = ctx.by_id()
    a = have[cid]
    same = eq.get(cid, {cid})
    pool = [c for c in ctx.candidates if c.id not in same and not C.is_masked(c)]
    la = C.leaf(a).lower()
    scored = sorted(pool, key=lambda c: -max(fuzz.token_set_ratio(la, C.leaf(c).lower()),
                                             0.8 * fuzz.WRatio(a.render(), c.render())))
    sib = [c for c in pool if a.kind == "menu" and C.parent(c) == C.parent(a) and C.parent(a).count(">") >= 1]
    out, seen = [], set()
    for c in sib[:3] + scored:
        if c.id not in seen:
            out.append(c.id)
            seen.add(c.id)
        if len(out) >= k:
            break
    return out


def _h(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


# ---------------------------------------------------------------- job builders

ACTION_STYLES = ["literal", "literal", "paraphrase", "paraphrase", "indirect", "filler", "asr-noise"]
ROUTE_STYLES = ["literal", "literal", "paraphrase", "paraphrase", "paraphrase", "indirect", "filler", "asr-noise"]
EXTRA_STYLES = ["paraphrase", "paraphrase", "indirect", "asr-noise", "filler"]
APP_STYLES = ["literal", "paraphrase", "asr-noise"]
APP_STYLES_ALT = ["filler", "paraphrase", "literal"]
SYS_STYLES = ["literal", "paraphrase", "indirect", "filler", "asr-noise"]


def action_prompt(ctx: Context, specs: list[dict], eq) -> str:
    have = ctx.by_id()
    parts = [f"SCREEN: {ctx.line()}"]
    if any(s["global"] for s in specs):
        parts[0] = ("SCREEN: any Mac screen (these apps and system actions are available everywhere; "
                    "do not assume which app is in front)")
    for s in specs:
        c = have[s["id"]]
        also = sorted(eq[c.id] - {c.id})
        p = [f"\nTARGET id={s['id']}\n  label: {c.render()}"]
        if c.kind == "menu":
            p.append(f"  menu path: {c.text}")
        if also:
            p.append("  also right: " + "; ".join(have[i].render() for i in also))
        nb = neighbours(ctx, c.id, eq)
        if nb:
            p.append("  near-miss neighbours (must NOT fit): " + "; ".join(have[i].render() for i in nb))
        p.append(f"  write {len(s['styles'])} commands with styles: " + ", ".join(s["styles"]))
        if s.get("round") == 2:
            p.append("  (second round: avoid the most obvious wordings; use other verbs, other frames, other situations)")
        if s.get("round") == 3:
            p.append("  (third round: unusual but real values: long titles, names with numbers, values that sound like "
                     "commands, values with words like open, close, delete, play, new, search)")
        if c.slots:
            p.append("  slots: " + ", ".join(c.slots) + " (at least 2 values with command-like words)")
        parts.append("\n".join(p))
    return "\n".join(parts) + "\n\nJSON only."


def _aliases(ctx: Context, specs: list[dict]) -> dict[str, str]:
    """Models often shorten "app:Steam" to "Steam" or copy the label: accept those."""
    have = ctx.by_id()
    out = {}
    for s in specs:
        c = have[s["id"]]
        for a in (c.id, c.id.split(":", 1)[1], c.text, c.render()):
            out[_akey(a)] = c.id
    return out


def _akey(a: str) -> str:
    k = re.sub(r"[^a-z0-9]", "", a.lower())
    for p in ("openapp", "app", "open", "sys", "system"):
        if k.startswith(p) and len(k) > len(p) + 2:
            k = k[len(p):]
            break
    return k


def canon_ids(obj, ctx: Context, specs: list[dict]):
    al = _aliases(ctx, specs)
    if isinstance(obj, dict) and isinstance(obj.get("actions"), list):
        for a in obj["actions"]:
            if isinstance(a, dict) and isinstance(a.get("id"), str):
                if a["id"] not in {sp["id"] for sp in specs}:
                    a["id"] = al.get(_akey(a["id"]), a["id"])
    return obj


def _action_validator(ctx: Context, specs: list[dict]):
    have = ctx.by_id()
    want = {s["id"]: s for s in specs}

    def v(obj):
        if not isinstance(obj, dict) or not isinstance(obj.get("actions"), list):
            return ['top level must be {"actions": [...]}']
        canon_ids(obj, ctx, specs)
        errs, got = [], set()
        for a in obj["actions"]:
            if not isinstance(a, dict) or a.get("id") not in want:
                errs.append(f"unknown action {str(a)[:60]}")
                continue
            got.add(a["id"])
            c = have[a["id"]]
            for cm in a.get("commands") or []:
                if not isinstance(cm, dict) or cm.get("style") not in C.PHRASINGS or not cm.get("text"):
                    errs.append(f"{a['id']}: bad command {str(cm)[:80]}")
                    continue
                t = C.norm_text(cm["text"])
                sl = cm.get("slots") or {}
                if set(sl) != set(c.slots):
                    errs.append(f"{a['id']}: '{t}' needs slots {c.slots}, got {sorted(sl)}")
                    continue
                for kk, vv in sl.items():
                    if not C.is_word_run(C.norm_text(str(vv)), t):
                        errs.append(f"{a['id']}: slot {kk}={vv!r} is not an exact run of words of '{t}'")
        missing = set(want) - got
        if missing:
            errs.append(f"missing actions {sorted(missing)}")
        return errs
    return v


def build_jobs(ctxs: dict[str, Context], inv: list[dict], scale: float = 1.0) -> list[dict]:
    keep = [r for r in inv if r["keep"]]
    dense, first = C.dense(ctxs), C.first_screen(ctxs)
    jobs = []
    # dense-screen actions, 6 per call
    for cid in dense:
        rs = [r for r in keep if r["screen"] == cid]
        specs = []
        for r in rs:
            st = ROUTE_STYLES if r["kind"] == "route" else ACTION_STYLES
            specs.append({"id": r["id"], "styles": st[:max(3, round(len(st) * scale))], "global": False})
        for i in range(0, len(specs), 6):
            jobs.append({"type": "action", "context_id": cid, "specs": specs[i:i + 6]})
        # a second, differently styled round for every action: more varied wording survives the check
        extra = [{"id": r["id"], "styles": (ROUTE_STYLES if r["kind"] == "route" else EXTRA_STYLES),
                  "global": False, "round": 2} for r in rs]
        # actions with free text are the hardest to pick (the text dominates the words): a third round
        extra += [{"id": r["id"], "styles": ROUTE_STYLES, "global": False, "round": 3} for r in rs if r["kind"] == "route"]
        for i in range(0, len(extra), 6):
            jobs.append({"type": "action", "context_id": cid, "specs": extra[i:i + 6], "round": 2})
    # apps and system actions: written once, against any screen's list (they are the same on all)
    apps = [r for r in keep if r["kind"] == "app"]
    for i in range(0, len(apps), 12):
        specs = [{"id": r["id"], "styles": (APP_STYLES if _h(r["id"]) % 2 else APP_STYLES_ALT), "global": True}
                 for r in apps[i:i + 12]]
        jobs.append({"type": "app", "context_id": first, "specs": specs})
    # extra openers for the dense apps: multi-step commands start with them
    op = ["literal", "literal", "paraphrase", "paraphrase", "filler", "filler", "asr-noise", "asr-noise", "literal",
          "paraphrase"]
    jobs.append({"type": "app", "context_id": first, "specs": [
        {"id": i, "styles": op, "global": True} for i in ("app:" + a for a in C.DENSE_APPS)
        if any(r["id"] == i for r in apps)]})
    syss = [r for r in keep if r["kind"] == "system"]
    for i in range(0, len(syss), 7):
        specs = [{"id": r["id"], "styles": SYS_STYLES, "global": True} for r in syss[i:i + 7]]
        jobs.append({"type": "system", "context_id": first, "specs": specs})
        specs2 = [dict(sp, round=2) for sp in specs]
        jobs.append({"type": "system", "context_id": first, "specs": specs2, "round": 2})
    # none / hand-off: app-specific ones on the dense screens, generic ones on all screens
    for cid in dense:
        for part in range(3):
            jobs.append({"type": "none", "context_id": cid, "n": 20, "part": part, "generic": False})
        for part in range(3):
            jobs.append({"type": "handoff", "context_id": cid, "n": 18, "part": part, "generic": False})
    for part in range(3):
        jobs.append({"type": "none", "context_id": first, "n": 20, "part": part, "generic": True})
    for part in range(4):
        jobs.append({"type": "handoff", "context_id": first, "n": 20, "part": part, "generic": True})
    return jobs


def screen_summary(ctx: Context) -> str:
    """Compact list for none/hand-off prompts: the app's own items in full, apps by name."""
    apps = [c.text for c in ctx.candidates if c.kind == "app"]
    own = [c.render() for c in ctx.candidates if c.kind not in ("app",) and not C.is_masked(c)]
    return (f"{ctx.line()}\nInstalled apps (the only apps that can be opened): {', '.join(apps)}\n"
            "Everything else on the list:\n" + "\n".join(own))


def job_key(job: dict) -> str:
    return hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()[:10]


def run_job(client, ctxs, eq_by, job) -> list[dict]:
    rows = _run_job(client, ctxs, eq_by, job)
    for r in rows:
        r["jobkey"] = job_key(job)
    return rows


def _run_job(client, ctxs, eq_by, job) -> list[dict]:
    m = C.model("writer")
    ctx = ctxs[job["context_id"]]
    rows = []
    if job["type"] in ("action", "app", "system"):
        eq = eq_by[ctx.id]
        obj = client.ask_json(m, WRITE_SYSTEM, action_prompt(ctx, job["specs"], eq), C.params("writer"),
                              validate=_action_validator(ctx, job["specs"]), stage="write", role="writer")
        canon_ids(obj, ctx, job["specs"])
        for a in obj["actions"]:
            for k, cm in enumerate(a.get("commands") or []):
                rows.append({"job": job["type"], "target": a["id"], "home": ctx.id, "style": cm["style"],
                             "text": C.norm_text(cm["text"]),
                             "slots": {kk: C.norm_text(str(vv)) for kk, vv in (cm.get("slots") or {}).items()},
                             "skip_reason": a.get("skip_reason", "")})
    else:
        generic = job["generic"]
        sysmsg = NONE_SYSTEM if job["type"] == "none" else HANDOFF_SYSTEM
        if generic:
            head = ("These requests must not depend on which app is in front: write them so they are "
                    + ("not doable from ANY Mac screen with the lists below (mostly apps that are not installed, "
                       "and system features not in the system list)" if job["type"] == "none"
                       else "hand-offs on any Mac screen (everyday computer tasks, files, mail, calendar, web, "
                            "messages, settings)") + ".\n")
            apps = [c.text for c in ctx.candidates if c.kind == "app"]
            sysl = [c.render() for c in ctx.candidates if c.kind in ("system", "route") and not c.app]
            listing = "Installed apps: " + ", ".join(apps) + "\nSystem actions and global actions:\n" + "\n".join(sysl)
        else:
            head = f"Screen: the {ctx.front_app} app is in front. Write requests about {ctx.front_app} and what is on this screen.\n"
            listing = screen_summary(ctx)
        prompt = (head + f"Batch {job['part'] + 1}: write {job['n']} requests, varied in kind and style "
                  "(about 30% literal, 35% paraphrase, 15% indirect, 10% filler, 10% asr-noise).\n\nLIST\n"
                  + listing + "\n\nJSON only.")

        def v(obj):
            if not isinstance(obj, dict) or not isinstance(obj.get("requests"), list):
                return ['top level must be {"requests": [...]}']
            return [f"bad request {str(r)[:60]}" for r in obj["requests"]
                    if not isinstance(r, dict) or r.get("style") not in C.PHRASINGS or not r.get("text")]
        obj = client.ask_json(m, sysmsg, prompt, C.params("writer"), validate=v, stage="write", role="writer")
        for r in obj["requests"]:
            rows.append({"job": job["type"] + ("-generic" if generic else ""), "target": "@" + job["type"],
                         "home": ctx.id, "style": r["style"], "text": C.norm_text(r["text"]), "slots": {},
                         "kind": r.get("kind", ""), "why_none": r.get("why_none", "")})
    return rows


def place(rows: list[dict], ctxs: dict[str, Context]) -> list[dict]:
    """Give every row its screen and gold. App, system and generic rows are spread
    over all screens (deterministically, never opening the app already in front)."""
    eq_by = {cid: C.equivalents(ctx) for cid, ctx in ctxs.items()}
    by_app = C.screen_by_app(ctxs)
    allc = sorted(ctxs)
    out = []
    for i, r in enumerate(rows):
        if r["job"] in ("app", "system") or r["job"].endswith("-generic"):
            opts = [c for c in allc if not (r["job"] == "app" and by_app.get(r["target"][4:]) == c)]
            cid = opts[_h(r["text"] + r["target"]) % len(opts)]
        else:
            cid = r["home"]
        if r["target"].startswith("@"):
            gt, intended = r["target"][1:], []
        else:
            gt, intended = "candidate", sorted(eq_by[cid][r["target"]])
        rid = f"w{_h(cid + '|' + r['target'] + '|' + r['text']):08x}"
        out.append(dict(r, id=rid, context_id=cid, gold_type=gt, intended=intended))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m kinglet.datagen.write")
    ap.add_argument("--inventory", default=os.path.join(C.WORK_DIR, "inventory.jsonl"))
    ap.add_argument("--out", default=os.path.join(C.WORK_DIR, "written.jsonl"))
    ap.add_argument("--scale", type=float, default=1.0, help="share of the styles per action to write (budget lever)")
    ap.add_argument("--only", choices=["action", "app", "system", "none", "handoff"])
    ap.add_argument("--limit", type=int, default=0, help="only the first N jobs (smoke runs)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    ctxs = C.load_screens()
    inv = C.read_jsonl(args.inventory)
    jobs = build_jobs(ctxs, inv, args.scale)
    if args.only:
        jobs = [j for j in jobs if j["type"] == args.only]
    if args.limit:
        jobs = jobs[:args.limit]
    client = make_client(root=C.CACHE_DIR, ledger_path=C.LEDGER, max_workers=args.workers)
    eq_by = {cid: C.equivalents(ctx) for cid, ctx in ctxs.items()}
    print(f"{len(jobs)} writer jobs, spend so far ${client.ledger.total():.3f}")
    try:
        res = client.map(lambda j: run_job(client, ctxs, eq_by, j), jobs)
    except BudgetExceeded as e:
        print(f"STOP: {e}", file=sys.stderr)
        raise SystemExit(2)
    rows, fails = [], 0
    for j, r in zip(jobs, res):
        if isinstance(r, Exception):
            fails += 1
            print(f"  job failed {j['type']} {j['context_id']}: {str(r)[:200]}", file=sys.stderr)
        else:
            rows += r
    rows = [r for r in rows if r["text"]]
    placed = place(rows, ctxs)
    # exact duplicates on the same screen and target collapse here
    uniq = {}
    for r in placed:
        uniq.setdefault(r["id"], r)
    C.write_jsonl(args.out, uniq.values())
    C.write_jsonl(os.path.join(C.WORK_DIR, "write_reasks.jsonl"), client.reask_log)
    print(f"wrote {len(uniq)} rows ({fails} failed jobs)", Counter(r["job"] for r in uniq.values()),
          "spend", round(client.ledger.total(), 4), client.stats)


if __name__ == "__main__":
    main()
