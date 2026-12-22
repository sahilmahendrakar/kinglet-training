"""Round 2: hard cases by design.

Every row written here carries a `category` (one of CATEGORIES) with a target share of the final set. The
examples in the prompts are made up; none is a test command. Seven kinds of case that a model trained on
round 1 gets wrong:

  slot-command-words   spoken text (a slot value) that contains command words or labels of
                       items on the same screen ("type close the window", a song named like
                       a menu item): gold is the slot action
  opposite-direction   both sides of a direction pair (bigger/smaller, louder/quieter,
                       next/previous, in/out, left/right), including complaints that imply
                       the direction
  near-sibling         items of one submenu (Sort By > Name/Kind/Size, Font > Bold/Italic,
                       Open With > Safari vs the Safari app), worded so only one fits
  negation-none        "un-" forms and reversals of items that exist, where the reverse is not
                       on the screen, and the state the screen is already in: gold none
  absent-none          apps that are not installed (also look-alikes of installed names) and
                       features this app does not have, worded with words of listed items:
                       gold none
  handoff              requests that need judgement, missing information or several unknown
                       steps; half of them sound like a destructive item on the screen
                       (words of a destructive item, but judgement needed): gold hand-off
  indirect-slot        slot actions asked for indirectly, with the spoken text still in the
                       request ("i could really go for some ..." -> Play <query>)

Plus `opener` (not a hard category): bare first steps that open or switch to an app
("open X", "switch to X", "go to X", "pull up X"), the first steps of multi-step commands.
"""
from __future__ import annotations

from collections import defaultdict

from kinglet.schema import Context
from . import common as C
from . import write as W
from .assemble import UNCLEAR_LEAVES

# category -> target share of all commands (the manifest reports the actual shares)
CATEGORIES = {
    "slot-command-words": 0.05,
    "opposite-direction": 0.04,
    "near-sibling": 0.04,
    "negation-none": 0.03,
    "absent-none": 0.04,
    "handoff": 0.04,
    "indirect-slot": 0.03,
}

SKIP_LEAVES = UNCLEAR_LEAVES

# Opposite pairs: found by a one-word swap of a direction word in two labels of one screen
# (OPPOSITE_WORDS), plus pairs across labels that mean the opposite effect.
OPPOSITE_WORDS = [("in", "out"), ("up", "down"), ("bigger", "smaller"), ("next", "previous"),
                  ("forward", "backward"), ("forward", "back"), ("left", "right"), ("upper", "lower"),
                  ("superscript", "subscript"), ("undo", "redo"), ("top", "bottom")]
EXTRA_PAIRS = [  # (app, a, b): different words, opposite effect
    ("Spotify", "menu:spotify.edit.undo", "menu:spotify.edit.redo"),
    ("Spotify", "menu:spotify.playback.volume_up", "menu:spotify.playback.volume_down"),
    ("Notes", "menu:notes.format.font.bigger", "menu:notes.view.zoom_out"),
    ("Notes", "menu:notes.view.zoom_in", "menu:notes.format.font.smaller"),
]

DESTRUCTIVE_WORDS = ("empty", "trash", "delete", "erase", "quit", "force", "log out", "restart", "shut",
                     "reset", "close all", "remove", "clear")

ROUTE_EXCLUDE = {"route:web.open"}       # web addresses made of command words are unrealistic


def opposite_pairs(ctxs: dict[str, Context]) -> list[tuple[str, str, str]]:
    out: set[tuple[str, str, str]] = set()
    opp = {frozenset(p) for p in OPPOSITE_WORDS}
    for cid in C.dense(ctxs):
        ctx = ctxs[cid]
        cs = [c for c in ctx.candidates if not C.is_masked(c) and c.kind in ("menu", "system", "element")
              and C.leaf(c) not in SKIP_LEAVES and "Services" not in c.text and "Quarters" not in c.text]
        lab = {c.id: C.norm_text(C.leaf(c)).split() for c in cs}
        eq = C.equivalents(ctx)
        for a in cs:
            for b in cs:
                if a.id >= b.id or b.id in eq[a.id]:
                    continue
                wa, wb = lab[a.id], lab[b.id]
                if len(wa) != len(wb):
                    continue
                d = [(x, y) for x, y in zip(wa, wb) if x != y]
                if len(d) == 1 and frozenset(d[0]) in opp:
                    if a.kind != b.kind:                       # menu item vs system key: same effect pairs only
                        continue
                    if "Move & Resize" in a.text and C.leaf(a) not in ("Left", "Right", "Top", "Bottom"):
                        continue                               # corners: one pair per screen is enough
                    out.add((cid,) + tuple(sorted((a.id, b.id))))
    by_app = C.screen_by_app(ctxs)
    for app, a, b in EXTRA_PAIRS:
        if app in by_app and {a, b} <= set(ctxs[by_app[app]].by_id()):
            out.add((by_app[app],) + tuple(sorted((a, b))))
    # system pairs once (they are the same on every screen)
    first = C.first_screen(ctxs)
    return sorted(p for p in out if not (p[1].startswith("sys:") and p[0] != first))


def sibling_groups(ctxs: dict[str, Context], inv: list[dict], size: int = 6) -> list[tuple[str, list[str]]]:
    keep = {(r["screen"], r["id"]) for r in inv if r["keep"]}
    out = []
    for cid in C.dense(ctxs):
        g: dict[str, list[str]] = defaultdict(list)
        for c in ctxs[cid].candidates:
            if (c.kind == "menu" and not C.is_masked(c) and (cid, c.id) in keep and "Services" not in c.text
                    and C.leaf(c) not in SKIP_LEAVES):
                g[C.parent(c)].append(c.id)
        for par, ids in sorted(g.items()):
            if len(ids) < 3:
                continue
            for i in range(0, len(ids), size):
                chunk = ids[i:i + size]
                if len(chunk) >= 2:
                    out.append((cid, chunk))
    return out


def dense_routes(ctxs: dict[str, Context]) -> list[tuple[str, str]]:
    return [(cid, c.id) for cid in C.dense(ctxs) for c in ctxs[cid].candidates
            if c.kind == "route" and c.id not in ROUTE_EXCLUDE]


# ---------------------------------------------------------------- prompts

HEAD = {
    "opposite-direction": (
        "HARD CASE: the targets below are OPPOSITE directions of each other (or of a listed neighbour). Write "
        "commands whose direction is unmistakable, and include complaints or wishes that imply the direction "
        "(\"its way too bright\" means darker, \"i cant read this\" means bigger). Half literal or paraphrase, half "
        "indirect. Never write a command that fits the opposite target."),
    "near-sibling": (
        "HARD CASE: the targets below are siblings in one menu, so they are easy to confuse. For each target write "
        "commands that fit it and NONE of its siblings: name what makes it different. Do not just read the label."),
    "slot-command-words": (
        "HARD CASE: the spoken text (the slot value) must itself contain command words or the words of items on "
        "this screen (for example text to type that says \"close the window\", a song called \"undo\", a file named "
        "\"new folder backup\", a search for \"empty trash settings\"). The request must still clearly be THIS "
        "action with that text. Realistic values: real song titles, note titles, sentences people dictate, file "
        "names. A web search must say google, the web or online. Items on this screen to borrow words from: {borrow}."),
    "indirect-slot": (
        "HARD CASE: ask for the action INDIRECTLY (a wish, a need, a plan, a reminder to self, a mood), but the spoken "
        "text for the slot must be in the request word for word (for a play action: a craving for an artist; for a "
        "new note: something to remember, said as a thought; for a file search: a file you lost). Use a different "
        "frame for every command; do not start two commands the same way. Ordinary realistic values here: the "
        "values do not need command-like words. Not a how-to question. It must still be exactly this one action."),
    "opener": (
        "Write BARE commands that only open or switch to this app, the way people start a longer request "
        "(\"open X\", \"switch to X\", \"go to X\", \"pull up X\", \"bring up X\", \"jump over to X\", \"get X up\", "
        "with and without a lead-in like \"okay so\", \"um\", \"alright\"). Nothing after the app name. Vary the verb."),
}

NEG_SYSTEM = """You write training data for a Mac voice command layer. A person says a short step and the Mac must pick the one right action from the screen's list, or say "none" when the request is complete and specific but NOTHING on the list does it.

HARD CASE, kind "negation": write requests that REVERSE or NEGATE an item that IS on the list, where the reverse is NOT on the list, so the right answer is none. Mix these kinds and tag each:
- un-form: the "un-" or reverse form of a listed item when only the forward item is listed (the list has "Archive X" and no "Unarchive X": "unarchive it"; "Mark as Read" and no "Mark as Unread": "mark that unread"; "Add X" and no "Remove X").
- opposite-state: a state-named item shows the current state (convention 9): if the list offers "Show X", X is hidden now, so "hide X" is none; if it offers "Exit Full Screen", "go full screen" is none.
- reverse-effect: the reverse of a one-way listed action that has no listed counterpart (a listed "Merge" but no "Split").
Rules: use the listed item's own words, so the request looks like it matches the item. NEVER use a toggle whose label covers both states ("Turn Wi-Fi on or off", "Mute or unmute", "Shuffle", "Repeat" are toggles: "unmute", "turn off shuffle" are NOT none). Check the list: if the reverse item exists anywhere on it, do not write it.

""" + W.STYLE_TEXT + """

Answer with JSON only: {"requests": [{"kind": "<kind>", "style": "<style>", "text": "<request>", "item": "<the listed label it negates>", "why_none": "<why no listed action does it>"}]}"""

ABSENT_SYSTEM = """You write training data for a Mac voice command layer. A person says a short step and the Mac must pick the one right action from the screen's list, or say "none" when the request is complete and specific but NOTHING on the list does it.

HARD CASE, kind "absent": requests for something that is not on this screen, worded so they LOOK like a listed item. Mix these kinds and tag each:
- lookalike-app: open or switch to an app that is NOT installed but whose name looks or sounds like an installed one, or shares a word with it (an installed app "X" vs a not-installed "X Pro" or "X Lite"; check the installed list).
- missing-app: open a well-known app that is not installed.
- missing-feature: one command this app plausibly could have but that is not on its list, using words of a listed item.
- other-app-feature: a feature of a different kind of app, using words of a listed item.
Rules: complete and specific (one action if it existed), never vague, never several steps. Do NOT write requests that a listed item, an equivalent, a search action or "type text" could do.

""" + W.STYLE_TEXT + """

Answer with JSON only: {"requests": [{"kind": "<kind>", "style": "<style>", "text": "<request>", "why_none": "<closest listed item and why it does not do it>"}]}"""

HANDOFF2_SYSTEM = """You write training data for a Mac voice command layer. A person says a request; a small fast model either does ONE listed action, or hands the request off to a bigger agent. Hand-off is for requests that need judgement, information the screen does not show, or several unknown steps. A request that one listed action fully does is NOT a hand-off.

HARD CASE. Mix these kinds and tag each:
- destructive-sounding: the words overlap a destructive item on the list (Empty Trash, Delete, Move to Trash, Force Quit, Quit, Log Out, Restart, Reset, Close All, Clear) but the request needs judgement or several steps, so pressing that item would be wrong ("toss the drafts i no longer need but keep anything from this week", "clear the old entries but leave the pinned ones").
- judgement: choose, decide, compare, summarise by meaning.
- information: needs content not on the list (what is inside files, notes, songs, history, the web).
- unknown-steps: several steps whose order or targets are not known yet, bulk or conditional work.
Multi-step is NOT two listed actions joined by "and" or "then" (those are split into steps elsewhere; do not write them). Check every request against the list: if one listed action (including a search action with the words as its query, "type text", opening one app) would fully do it, do not write it. About half must be destructive-sounding.

""" + W.STYLE_TEXT + """

Answer with JSON only: {"requests": [{"kind": "<kind>", "style": "<style>", "text": "<request>"}]}"""

SPECIAL_SYSTEMS = {"negation-none": NEG_SYSTEM, "absent-none": ABSENT_SYSTEM, "handoff": HANDOFF2_SYSTEM}
SPECIAL_GOLD = {"negation-none": "none", "absent-none": "none", "handoff": "handoff"}


# ---------------------------------------------------------------- jobs

def build_jobs(ctxs: dict[str, Context], inv: list[dict], scale: float = 1.0) -> list[dict]:
    """All hard-category writer jobs. `scale` shrinks the per-job counts."""
    jobs: list[dict] = []
    dense, first = C.dense(ctxs), C.first_screen(ctxs)

    def n(x):
        return max(2, round(x * scale))
    # candidate categories: action-style prompts with a category head
    for cid, a, b in opposite_pairs(ctxs):
        st = ["literal", "paraphrase", "indirect", "indirect", "paraphrase", "filler", "asr-noise"][:n(7)]
        jobs.append({"type": "action", "category": "opposite-direction", "context_id": cid,
                     "specs": [{"id": a, "styles": st, "global": False}, {"id": b, "styles": st, "global": False}]})
    for cid, ids in sibling_groups(ctxs, inv):
        jobs.append({"type": "action", "category": "near-sibling", "context_id": cid,
                     "specs": [{"id": i, "styles": ["literal", "paraphrase"][:n(2)], "global": False} for i in ids]})
    for rnd in (1, 2, 3, 4):
        for cid, rid in dense_routes(ctxs):
            if rnd <= 3:                      # slot-command-words: 3 rounds; indirect-slot: 4
                jobs.append({"type": "action", "category": "slot-command-words", "context_id": cid, "round": rnd,
                             "specs": [{"id": rid, "styles": ["literal", "paraphrase", "literal", "filler", "paraphrase",
                                                              "asr-noise", "literal", "paraphrase", "filler", "literal",
                                                              "paraphrase", "literal"][:n(12)], "global": False}]})
            # indirect: not web search (an indirect wish to know something reads as hand-off) and not
            # type text (an indirect wish to type reads as nonsense)
            if rid not in ("route:web.search", "route:type"):
                jobs.append({"type": "action", "category": "indirect-slot", "context_id": cid, "round": rnd,
                             "specs": [{"id": rid, "styles": ["indirect"] * n(12), "global": False}]})
    for app in sorted(c.front_app for c in ctxs.values()):
        if "app:" + app not in ctxs[first].by_id():
            continue
        jobs.append({"type": "action", "category": "opener", "context_id": first,
                     "specs": [{"id": "app:" + app, "styles": (["literal"] * 5 + ["filler"] * 4 + ["paraphrase"] * 3)[:n(12)],
                                "global": True}]})
    # special categories: request-style prompts
    for cid in dense:
        # the checks keep only about half of what is written in these three categories
        for part in range(9):
            jobs.append({"type": "special", "category": "negation-none", "context_id": cid, "n": n(15), "part": part})
        for part in range(7):
            jobs.append({"type": "special", "category": "absent-none", "context_id": cid, "n": n(15), "part": part})
        for part in range(5):
            jobs.append({"type": "special", "category": "handoff", "context_id": cid, "n": n(15), "part": part})
    for cid in sorted(ctxs):
        if cid in dense:
            continue
        jobs.append({"type": "special", "category": "absent-none", "context_id": cid, "n": n(15), "part": 0,
                     "apps_only": True})
        jobs.append({"type": "special", "category": "handoff", "context_id": cid, "n": n(10), "part": 0,
                     "generic": True})
    return jobs


def _borrow(ctx: Context, k: int = 25) -> str:
    leaves = []
    for c in ctx.candidates:
        if c.kind in ("menu", "element") and not C.is_masked(c) and "Services" not in c.text:
            lf = C.leaf(c)
            if lf not in leaves:
                leaves.append(lf)
    step = max(1, len(leaves) // k)
    return ", ".join(f'"{x}"' for x in leaves[::step][:k])


def _special_prompt(job: dict, ctx: Context) -> str:
    if job.get("generic"):
        head = (f"Screen: {ctx.front_app} is in front, but write requests that do not depend on it: everyday "
                "computer tasks (files, mail, calendar, web, messages, settings, music). ")
    elif job.get("apps_only"):
        head = (f"Screen: {ctx.front_app} is in front. Write only lookalike-app and missing-app requests "
                "(open or switch to an app that is not installed). ")
    else:
        head = f"Screen: the {ctx.front_app} app is in front. Write requests about {ctx.front_app} and this screen. "
    return (head + f"Batch {job['part'] + 1}: write {job['n']} requests, varied in kind and style "
            "(about 30% literal, 35% paraphrase, 15% indirect, 10% filler, 10% asr-noise).\n\nLIST\n"
            + W.screen_summary(ctx) + "\n\nJSON only.")


def run_job(client, ctxs: dict[str, Context], eq_by: dict, job: dict) -> list[dict]:
    m = C.model("writer")
    ctx = ctxs[job["context_id"]]
    cat = job["category"]
    rows = []
    if job["type"] == "action":
        eq = eq_by[ctx.id]
        head = HEAD[cat].replace("{borrow}", _borrow(ctx)) if cat in HEAD else ""
        prompt = head + "\n\n" + W.action_prompt(ctx, job["specs"], eq)
        if job.get("round", 1) >= 2:
            prompt += (f"\n(Batch {job['round']}: other verbs, other frames, other values than the obvious ones"
                       + ("; other situations again" if job["round"] > 2 else "") + ".)")
        obj = client.ask_json(m, W.WRITE_SYSTEM, prompt, C.params("writer"),
                              validate=W._action_validator(ctx, job["specs"]), stage="write-hard", role="writer")
        W.canon_ids(obj, ctx, job["specs"])
        for a in obj["actions"]:
            for cm in a.get("commands") or []:
                rows.append({"job": "app" if a["id"].startswith("app:") else "action", "category": cat,
                             "target": a["id"], "home": ctx.id, "style": cm["style"], "text": C.norm_text(cm["text"]),
                             "slots": {k: C.norm_text(str(v)) for k, v in (cm.get("slots") or {}).items()}})
    else:
        sysmsg = SPECIAL_SYSTEMS[cat]

        def v(obj):
            if not isinstance(obj, dict) or not isinstance(obj.get("requests"), list):
                return ['top level must be {"requests": [...]}']
            return [f"bad request {str(r)[:60]}" for r in obj["requests"]
                    if not isinstance(r, dict) or r.get("style") not in C.PHRASINGS or not r.get("text")]
        obj = client.ask_json(m, sysmsg, _special_prompt(job, ctx), C.params("writer"), validate=v,
                              stage="write-hard", role="writer")
        g = SPECIAL_GOLD[cat]
        for r in obj["requests"]:
            rows.append({"job": g + ("-generic" if job.get("generic") or job.get("apps_only") else ""),
                         "category": cat, "target": "@" + g, "home": ctx.id, "style": r["style"],
                         "text": C.norm_text(r["text"]), "slots": {}, "kind": r.get("kind", ""),
                         "why_none": r.get("why_none", ""), "item": r.get("item", "")})
    key = W.job_key(job)
    for r in rows:
        r["jobkey"] = key
    return rows


def place(rows: list[dict], ctxs: dict[str, Context]) -> list[dict]:
    """Screen and intended answer for every row. Openers go to a screen other than their
    app's own (deterministic spread); everything else stays on the screen it was written for."""
    eq_by = {cid: C.equivalents(ctx) for cid, ctx in ctxs.items()}
    by_app = C.screen_by_app(ctxs)
    allc = sorted(ctxs)
    out = []
    for r in rows:
        if r["category"] == "opener":
            opts = [c for c in allc if by_app.get(r["target"][4:]) != c]
            cid = opts[W._h(r["text"] + r["target"]) % len(opts)]
        else:
            cid = r["home"]
        if r["target"].startswith("@"):
            gt, intended = r["target"][1:], []
        else:
            gt, intended = "candidate", sorted(eq_by[cid][r["target"]])
        rid = f"h{W._h(cid + '|' + r['target'] + '|' + r['text'] + '|' + r['category']):08x}"
        out.append(dict(r, id=rid, context_id=cid, gold_type=gt, intended=intended))
    return out
