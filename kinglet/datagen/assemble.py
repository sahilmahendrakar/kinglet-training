"""Round 1: put the checked rows together as a training set.

  python -m kinglet.datagen.assemble         # work/checked.jsonl -> contexts.jsonl, commands.jsonl, manifest.json

  1. de-duplicate (exact, then token-set similarity >= 90 for the same action)
  2. remove leaks: any step or utterance with token-set similarity >= 90 to a step or
     utterance of the test sets (KINGLET_TEST_SETS) with the same intended action
  3. trailing-politeness variants that may fire early (tag "early"), only where safe
  4. multi-step commands composed of checked single steps; a step after "open X"
     runs in X's capture
  5. tags, ids, validate() with zero problems, manifest
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from collections import Counter, defaultdict

from rapidfuzz import fuzz, process

from kinglet.schema import Command, Context, Gold, Step, dump_jsonl, load_commands, load_contexts, validate
from . import common as C
from .teacher import Ledger

SIM = 90
POLITE = ["please", "for me", "real quick", "for me please", "thanks", "right now please"]
CONNECT = ["and", "then", "and then"]


# ---------------------------------------------------------------- keys

def action_key(row: dict) -> str:
    """What the row asks for: its target id, or the special answer."""
    return row["target"]


def gold_set(row: dict) -> set[str]:
    return set(row["accepted"]) if row["gold_type"] == "candidate" else {"@" + row["gold_type"]}


def dedupe(rows: list[dict], sim: int = SIM) -> tuple[list[dict], int]:
    """Drop exact and near duplicates (token-sort ratio >= sim: the same words with a small
    change, in any order) that ask for the same action. Token-set similarity is kept for
    leak removal, where a training row that only adds or drops words is still a leak.
    App and system rows are compared across screens; the rest within their screen."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in sorted(rows, key=lambda r: r["id"]):
        glob = r["job"] in ("app", "system") or r["gold_type"] != "candidate"
        groups[(action_key(r),) if glob else (r["context_id"], action_key(r))].append(r)
    out, dropped = [], 0
    for g in groups.values():
        kept_texts: list[str] = []
        for r in g:
            if kept_texts and process.extractOne(r["text"], kept_texts, scorer=fuzz.token_sort_ratio,
                                                 score_cutoff=sim):
                dropped += 1
                continue
            kept_texts.append(r["text"])
            out.append(r)
    return out, dropped


def cap(rows: list[dict], per_app: int = 3, per_system: int = 5, handoff: int = 130, none: int = 160,
        seed: int = 3) -> tuple[list[dict], int]:
    """Keep the mix: at most `per_app` commands per app, `per_system` per system
    action (styles taken round-robin so the kept ones vary), and at most `handoff` / `none`
    special rows (rows the checker agreed with first, then adjudicated ones)."""
    rng = random.Random(seed)
    out, groups = [], defaultdict(list)
    for r in sorted(rows, key=lambda r: r["id"]):
        if r["job"] in ("app", "system"):
            groups[r["target"]].append(r)
        elif r["gold_type"] in ("handoff", "none"):
            groups["@" + r["gold_type"]].append(r)
        else:
            out.append(r)
    for key, g in sorted(groups.items()):
        if key.startswith("@"):
            limit = handoff if key == "@handoff" else none
            rng.shuffle(g)
            g.sort(key=lambda r: r["verdict"] == "adjudicated")
            out += g[:limit]
            continue
        limit = per_app if key.startswith("app:") else per_system
        by_style = defaultdict(list)
        for r in g:
            by_style[r["style"]].append(r)
        picked = []
        while len(picked) < limit and any(by_style.values()):
            for st in sorted(by_style):
                if by_style[st] and len(picked) < limit:
                    picked.append(by_style[st].pop(0))
        out += picked
    return out, len(rows) - len(out)


# Compound window arrangements: writer and checker both misread what these items do, so their rows are
# dropped rather than trusted.
UNCLEAR_LEAVES = {"Left & Right", "Right & Left", "Top & Bottom", "Bottom & Top", "Left & Quarters",
                  "Right & Quarters", "Top & Quarters", "Bottom & Quarters", "Quarters"}
WEB_CUES = {"google", "web", "online", "internet", "browser", "bing", "duckduckgo", "website", "net"}


def convention_filter(rows: list[dict], ctxs) -> tuple[list[dict], list[dict]]:
    """Drop rows that break a written convention or target an item the models read
    unreliable: compound window arrangements (Left & Quarters ...), a bare search labelled
    as web search, a website "url" made of command words."""
    keep, out = [], []
    for r in rows:
        why = ""
        t = r["target"]
        if r["gold_type"] == "candidate":
            c = ctxs[r["context_id"]].by_id()[t]
            if c.kind == "menu" and "Move & Resize" in c.text and C.leaf(c) in UNCLEAR_LEAVES:
                why = "compound window arrangement: meaning unclear to writer and checker"
            elif t == "route:web.search" and not (set(r["text"].split()) & WEB_CUES) and "look up" not in r["text"]:
                why = "bare search labelled as web search (convention 2)"
            elif t == "route:web.open" and any(C.has_command_words(v) for v in r.get("slots", {}).values()):
                why = "website address made of command words (unrealistic)"
        if why:
            out.append(dict(r, filter_reason=why))
        else:
            keep.append(r)
    return keep, out


# ---------------------------------------------------------------- leaks

def load_test_items(set_dirs: list[str]) -> list[tuple[str, set[str]]]:
    """(text, gold ids) for every step text and every utterance of the test sets."""
    items = []
    for d in set_dirs:
        p = os.path.join(d, "commands.jsonl")
        if not os.path.exists(p):
            continue
        for cmd in load_commands(p):
            whole: set[str] = set()
            for s in cmd.steps:
                g = set(s.gold.candidate_ids) if s.gold.type == "candidate" else {"@" + s.gold.type}
                whole |= g
                items.append((C.norm_text(s.text), g))
                core = strip_connector(C.norm_text(s.text))
                if core != C.norm_text(s.text):
                    items.append((core, g))
            if len(cmd.steps) > 1:
                items.append((C.norm_text(cmd.utterance), whole))
    return items


def strip_connector(t: str) -> str:
    w = t.split()
    while w and w[0] in ("and", "then"):
        w = w[1:]
    return " ".join(w)


def is_leak(text: str, gold: set[str], test_items, sim: int = SIM) -> bool:
    texts = [t for t, g in test_items if g & gold]
    if not texts:
        return False
    return process.extractOne(text, texts, scorer=fuzz.token_set_ratio, score_cutoff=sim) is not None


def remove_leaks(rows: list[dict], test_items, sim: int = SIM) -> tuple[list[dict], list[dict]]:
    by_gold: dict[str, list[str]] = defaultdict(list)
    for t, g in test_items:
        for i in g:
            by_gold[i].append(t)
    keep, leaks = [], []
    for r in rows:
        g = gold_set(r)
        pool = sorted({t for i in g for t in by_gold.get(i, [])})
        if pool and process.extractOne(r["text"], pool, scorer=fuzz.token_set_ratio, score_cutoff=sim):
            leaks.append(r)
        else:
            keep.append(r)
    return keep, leaks


# ---------------------------------------------------------------- tags

def label_words(c) -> set[str]:
    return set(C.norm_text(C.leaf(c)).split())


def near_miss(ctx: Context, gold: list[str], eq) -> bool:
    """A close wrong candidate is on the screen: a sibling in the same submenu, or a
    label that shares most words with a gold label."""
    have = ctx.by_id()
    same = set().union(*(eq[g] for g in gold))
    for g in gold:
        a = have[g]
        la = C.norm_text(C.leaf(a))
        for c in ctx.candidates:
            if c.id in same or C.is_masked(c):
                continue
            if a.kind == "menu" and c.kind == "menu" and C.parent(a).count(">") >= 1 and C.parent(c) == C.parent(a):
                return True
            lc = C.norm_text(C.leaf(c))
            if la and lc and (fuzz.token_set_ratio(la, lc) >= 80 or
                              (min(len(la), len(lc)) >= 3 and fuzz.partial_ratio(la, lc) >= 90 and
                               (la in lc or lc in la))):
                return True
    return False


def step_tags(row: dict, ctx: Context, eq, multi: bool = False, early: bool = False) -> list[str]:
    have = ctx.by_id()
    if row["gold_type"] == "candidate":
        ids = ordered_gold(row)
        tags = [have[ids[0]].kind, row["style"]]
        if near_miss(ctx, ids, eq):
            tags.append("near-miss")
        if row.get("slots"):
            tags.append("slot")
            if any(C.has_command_words(v) for v in row["slots"].values()):
                tags.append("command-words-in-slot")
    else:
        tags = [row["gold_type"], row["style"]]
    if multi:
        tags.append("multi")
    if early:
        tags.append("early")
    if row["gold_type"] == "candidate" and have[ordered_gold(row)[0]].tier == "final":
        tags.append("final-tier")
    return tags


def ordered_gold(row: dict) -> list[str]:
    acc = list(row["accepted"])
    t = row["target"]
    return ([t] if t in acc else []) + sorted(i for i in acc if i != t)


# ---------------------------------------------------------------- early fire

def early_safe(row: dict, ctx: Context, eq) -> bool:
    """Acting after the core words is right only if no other candidate could still be
    meant by more words: no slots, not final tier, no unmasked candidate whose label
    contains all the gold label's words and more, and no masked item in the same menu."""
    if row["gold_type"] != "candidate" or row.get("slots") or row["style"] not in ("literal", "paraphrase"):
        return False
    have = ctx.by_id()
    ids = ordered_gold(row)
    if any(have[i].tier == "final" or have[i].kind == "route" for i in ids):
        return False
    same = set().union(*(eq[i] for i in ids))
    for i in ids:
        a = have[i]
        wa = label_words(a)
        for c in ctx.candidates:
            if c.id in same:
                continue
            if C.is_masked(c) and a.kind == "menu" and c.kind == "menu" and C.parent(c).split(" > ")[0] == C.parent(a).split(" > ")[0]:
                return False
            if not C.is_masked(c) and wa and wa < label_words(c):
                return False
    w = row["text"].split()
    # imperatives only: a politeness tail after a question or a statement of need reads wrong
    if w and w[0] in QUESTION_OR_NEED:
        return False
    return 2 <= len(w) <= 8 and w[-1] not in ("please", "now", "me", "quick", "thanks")


QUESTION_OR_NEED = set("what whats how where wheres why which who is are can could would will do does did "
                       "i im its my this that there theres".split())


def add_early(rows: list[dict], ctxs, eqs, share: float = 0.08, seed: int = 7) -> int:
    rng = random.Random(seed)
    cand = [r for r in rows if early_safe(r, ctxs[r["context_id"]], eqs[r["context_id"]])]
    rng.shuffle(cand)
    n = 0
    for r in cand[:int(len(rows) * share)]:
        core = r["text"]
        r["text"] = core + " " + rng.choice(POLITE)
        r["fire_at"] = len(core.split())
        r["early"] = True
        n += 1
    return n


# ---------------------------------------------------------------- multi-step

def compose_multi(rows: list[dict], ctxs, n_cross: int = 150, n_same: int = 45, n_three: int = 35,
                  seed: int = 11) -> list[list[dict]]:
    """Commands of 2 or 3 checked steps. Cross-app: "open X" (checked on some screen)
    then a step checked on X's capture. Same-screen: two steps on one dense screen."""
    rng = random.Random(seed)
    dense = C.dense(ctxs)
    by_app = C.screen_by_app(ctxs)
    ok_later = [r for r in rows if r["gold_type"] == "candidate" and r["style"] in ("literal", "paraphrase", "indirect")
                and not r.get("early") and r["text"].split()[0] not in ("hey", "um", "uh", "so", "ok", "okay")]
    later_by_ctx: dict[str, list[dict]] = defaultdict(list)
    for r in ok_later:
        if r["context_id"] in dense and r["job"] == "action":
            later_by_ctx[r["context_id"]].append(r)
    openers = [r for r in rows if r["job"] == "app" and r["gold_type"] == "candidate" and not r.get("early")
               and by_app.get(r["target"][4:]) in dense and r["style"] != "indirect"]
    rng.shuffle(openers)
    out: list[list[dict]] = []
    seen: set[tuple] = set()

    def pick(pool):
        return pool[rng.randrange(len(pool))]
    tries = 0
    while len(out) < n_cross + n_three and openers and tries < 20000:
        tries += 1
        o = openers[len(out) % len(openers)]
        dest = by_app[o["target"][4:]]
        if o["context_id"] == dest or not later_by_ctx[dest]:
            continue
        steps = [o, pick(later_by_ctx[dest])]
        if len(out) >= n_cross:
            third = pick(later_by_ctx[dest])
            if third["target"] == steps[1]["target"]:
                continue
            steps.append(third)
        key = tuple(s["id"] for s in steps)
        if key in seen:
            continue
        seen.add(key)
        out.append(steps)
    dense_rows = [r for cid in dense for r in later_by_ctx[cid]]
    tries, start = 0, len(out)
    while len(out) - start < n_same and dense_rows and tries < 20000:
        tries += 1
        a = pick(dense_rows)
        b = pick(later_by_ctx[a["context_id"]])
        if a["target"] == b["target"] or (a["id"], b["id"]) in seen:
            continue
        seen.add((a["id"], b["id"]))
        out.append([a, b])
    return out


# ---------------------------------------------------------------- build

def to_step(row: dict, ctx: Context, eq, text: str | None = None, multi=False) -> Step:
    t = text or row["text"]
    early = bool(row.get("early")) and not multi
    if row["gold_type"] == "candidate":
        gold = Gold("candidate", ordered_gold(row), dict(row.get("slots") or {}))
    else:
        gold = Gold(row["gold_type"])
    return Step(text=t, context_id=row["context_id"], gold=gold,
                fire_at=row.get("fire_at", 0) if early else 0,
                tags=step_tags(row, ctx, eq, multi=multi, early=early))


def build(rows: list[dict], ctxs: dict[str, Context], multis: list[list[dict]], seed: int = 5) -> list[Command]:
    rng = random.Random(seed)
    eqs = {cid: C.equivalents(c) for cid, c in ctxs.items()}
    cmds: list[Command] = []
    counter: Counter = Counter()
    for r in sorted(rows, key=lambda r: (r["context_id"], r["job"], r["target"], r["id"])):
        ctx = ctxs[r["context_id"]]
        app = C.short(ctx)
        counter[app] += 1
        cid = f"r1-{app}-{counter[app]:04d}"
        st = to_step(r, ctx, eqs[ctx.id])
        cmds.append(Command(id=cid, utterance=st.text, steps=[st], source=C.SOURCE, tags=[]))
    for k, combo in enumerate(multis, 1):
        steps = []
        for i, r in enumerate(combo):
            t = r["text"]
            if i > 0 and not t.startswith(("and ", "then ")):
                t = rng.choice(CONNECT) + " " + t
            steps.append(to_step(r, ctxs[r["context_id"]], eqs[r["context_id"]], text=t, multi=True))
        cmds.append(Command(id=f"r1-multi-{k:04d}", utterance=" ".join(s.text for s in steps),
                            steps=steps, source=C.SOURCE, tags=[]))
    return cmds


def house_checks(cmds: list[Command], ctxs: dict[str, Context]) -> list[str]:
    """The rules of this data on top of schema.validate."""
    errs = []
    dense = C.dense(ctxs)
    by_app = C.screen_by_app(ctxs)
    for cmd in cmds:
        for i, s in enumerate(cmd.steps):
            if s.text != C.norm_text(s.text):
                errs.append(f"{cmd.id}/s{i}: not lowercase without punctuation: {s.text!r}")
            for v in s.gold.slots.values():
                if not C.is_word_run(v, s.text):
                    errs.append(f"{cmd.id}/s{i}: slot {v!r} is not a run of whole words")
            have = ctxs[s.context_id].by_id()
            for g in s.gold.candidate_ids:
                if C.is_masked(have[g]):
                    errs.append(f"{cmd.id}/s{i}: masked gold {g}")
            if s.fire_at and (s.gold.slots or s.gold.type != "candidate"):
                errs.append(f"{cmd.id}/s{i}: early fire on a slot or special step")
            if "early" in s.tags and not s.fire_at:
                errs.append(f"{cmd.id}/s{i}: early tag without fire_at")
            if s.context_id not in dense and s.gold.type == "candidate" \
                    and have[s.gold.candidate_ids[0]].kind not in ("app", "system"):
                errs.append(f"{cmd.id}/s{i}: app-specific step on a screen that is not dense: {s.context_id}")
        for i in range(1, len(cmd.steps)):
            prev = cmd.steps[i - 1]
            if prev.gold.type == "candidate" and prev.gold.candidate_ids[0].startswith("app:"):
                app = prev.gold.candidate_ids[0][4:]
                dest = by_app.get(app)
                if dest and cmd.steps[i].context_id != dest:
                    errs.append(f"{cmd.id}/s{i}: step after opening {app} must run in its capture")
    return errs


def manifest(cmds, ctxs, inv, checked, rejects, stats, ledger_summary) -> dict:
    steps = [s for c in cmds for s in c.steps]
    singles = [c.steps[0] for c in cmds if len(c.steps) == 1 and c.steps[0].gold.type == "candidate"]
    coverage = {}
    for cid in C.dense(ctxs):
        kept = {r["id"] for r in inv if r["screen"] == cid and r["keep"]}
        hit = {i for s in singles if s.context_id == cid for i in s.gold.candidate_ids if i in kept}
        coverage[C.short(ctxs[cid])] = {"kept_actions": len(kept), "with_commands": len(hit),
                                        "without_commands": sorted(kept - hit)}
    by_style: dict[str, Counter] = defaultdict(Counter)
    for r in checked + rejects:
        by_style[r["style"]][r["verdict"]] += 1
    return {
        "source": C.SOURCE, "commands": len(cmds), "steps": len(steps),
        "decision_moments": sum(len(s.text.split()) for s in steps),
        "commands_by_steps": dict(Counter(len(c.steps) for c in cmds)),
        "steps_by_gold_type": dict(Counter(s.gold.type for s in steps)),
        "steps_by_tag": dict(Counter(t for s in steps for t in s.tags).most_common()),
        "steps_by_screen": dict(Counter(C.short(ctxs[s.context_id]) for s in steps)),
        "action_coverage": coverage,
        "check": {"written": len(checked) + len(rejects), "kept": len(checked), "rejected": len(rejects),
                  "widened": sum(1 for r in checked if r.get("widened")),
                  "verdicts_by_style": {k: dict(v) for k, v in sorted(by_style.items())}},
        "assembly": stats, "models": C.models(), "usage": ledger_summary,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m kinglet.datagen.assemble")
    ap.add_argument("--checked", default=os.path.join(C.WORK_DIR, "checked.jsonl"))
    ap.add_argument("--out", default=C.OUT_DIR)
    args = ap.parse_args(argv)
    ctxs = C.load_screens()
    eqs = {cid: C.equivalents(c) for cid, c in ctxs.items()}
    rows = C.read_jsonl(args.checked)
    stats: dict = {"checked_rows_in": len(rows)}
    rows = [r for r in rows if r["text"] and len(r["text"].split()) <= 30]
    rows, filtered = convention_filter(rows, ctxs)
    stats["convention_filter_removed"] = len(filtered)
    stats["convention_filter_reasons"] = dict(Counter(r["filter_reason"] for r in filtered))
    C.write_jsonl(os.path.join(C.WORK_DIR, "convention_filtered.jsonl"), filtered)
    rows, stats["near_duplicates_removed"] = dedupe(rows)
    test_items = load_test_items(C.TEST_SETS)
    rows, leaks = remove_leaks(rows, test_items)
    stats["leaks_removed"] = len(leaks)
    C.write_jsonl(os.path.join(C.WORK_DIR, "leaks_removed.jsonl"), leaks)
    rows, stats["capped_for_mix"] = cap(rows)
    stats["early_variants"] = add_early(rows, ctxs, eqs)
    # an early variant can itself come close to a test utterance: check again
    rows, leaks2 = remove_leaks(rows, test_items)
    stats["leaks_removed"] += len(leaks2)
    multis = compose_multi(rows, ctxs)
    # a composed utterance must not be near a test utterance either
    kept_m, mleaks = [], 0
    for m in multis:
        u = " ".join(r["text"] for r in m)
        if is_leak(u, set().union(*(gold_set(r) for r in m)), test_items):
            mleaks += 1
        else:
            kept_m.append(m)
    stats["leaks_removed"] += mleaks
    cmds = build(rows, ctxs, kept_m)
    problems = validate(cmds, ctxs) + house_checks(cmds, ctxs)
    stats["validate_problems"] = len(problems)
    os.makedirs(args.out, exist_ok=True)
    shutil.copyfile(C.SCREENS_FILE, os.path.join(args.out, "contexts.jsonl"))
    dump_jsonl(os.path.join(args.out, "commands.jsonl"), cmds)
    # read back through the public loaders
    back_c = load_contexts(os.path.join(args.out, "contexts.jsonl"))
    back = load_commands(os.path.join(args.out, "commands.jsonl"))
    problems += validate(back, back_c)
    man = manifest(back, back_c, C.read_jsonl(os.path.join(C.WORK_DIR, "inventory.jsonl")), C.read_jsonl(args.checked),
                   C.read_jsonl(os.path.join(C.OUT_DIR, "rejects.jsonl")), stats, Ledger(C.LEDGER, 0).summary())
    man["validate_problems"] = problems[:50]
    json.dump(man, open(os.path.join(args.out, "manifest.json"), "w"), indent=1)
    print(json.dumps({k: man[k] for k in ("commands", "steps", "decision_moments", "steps_by_gold_type",
                                          "steps_by_screen", "assembly")}, indent=1))
    if problems:
        print("PROBLEMS:", problems[:20])
        raise SystemExit(1)


if __name__ == "__main__":
    main()
