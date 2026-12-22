"""Which candidates are worth writing commands for.

  python -m kinglet.datagen.inventory        # -> data/train/round1/work/inventory.jsonl

Every candidate of every screen gets one row with keep true/false, the reason and
who decided ("rule:..." or "teacher"), so the decision can be audited.

Rules first (no teacher):
  * masked labels can never be targets;
  * app-specific candidates (menus, on-screen controls, routes) of screens outside
    KINGLET_DENSE_APPS wait for round 3;
  * an Apple menu item that is the same as a System action is covered by the system
    action's commands (it is still gold next to it);
  * of a group of equivalent candidates on one screen only one is written for (the
    others are gold with it).
Then the teacher marks candidates nobody would dictate (obscure Services items,
debug and troubleshooting menus, helper apps) with a reason.
"""
from __future__ import annotations

import argparse
import os
from collections import Counter

from . import common as C
from .teacher import make_client

INV_SYSTEM = """You help build training data for a Mac voice command layer: a person says a short command and the Mac does one action. You get a list of actions (one per line, "<id> = <label>"). Mark the actions that a real person would essentially never ask for by voice, for example developer profiling or tracing items in a Services submenu, debug or troubleshooting menus, internal helper apps that are not meant to be opened by hand, and items that only make sense with the mouse. Keep anything a normal or power user might plausibly say, even if rare.

Answer with JSON only: {"skip": [{"id": "<id>", "reason": "<short reason>"}]}  (an empty list if none)."""

INV_APPS_SYSTEM = """You help build training data for a Mac voice command layer. You get the list of apps installed on a Mac. Every app a person can open by hand stays in, however rarely it is used ("open console", "open disk utility" are fine). Mark ONLY apps that are not meant to be opened by a person at all: background helpers, URL handlers, agents.

Answer with JSON only: {"skip": [{"id": "<id>", "reason": "<short reason>"}]}  (an empty list if none)."""

PREFER = ("menu", "element", "route", "system", "app")   # representative of an equivalence group


def rule_rows(ctxs) -> list[dict]:
    rows = []
    seen_global: set[str] = set()
    dense_ids = C.dense(ctxs)
    for cid, ctx in ctxs.items():
        eq = C.equivalents(ctx)
        dense = cid in dense_ids
        for c in ctx.candidates:
            glob = c.kind in ("app", "system")
            if glob:
                if c.id in seen_global:
                    continue
                seen_global.add(c.id)
            row = {"screen": "*" if glob else cid, "id": c.id, "kind": c.kind, "app": c.app,
                   "line": C.render_line(c), "slots": list(c.slots), "keep": True, "reason": "", "decided_by": ""}
            group = eq[c.id] - {c.id}
            if C.is_masked(c):
                row.update(keep=False, reason="masked label", decided_by="rule:masked")
            elif not glob and not dense:
                row.update(keep=False, reason="no app-specific commands on this screen yet",
                           decided_by="rule:not-dense")
            elif c.id.startswith("menu:apple."):
                if any(g.startswith(("sys:", "app:")) for g in group):
                    row.update(keep=False, reason="same as a System action or app: covered by its commands",
                               decided_by="rule:equivalent")
            elif group and not glob:
                # keep one representative per group on this screen: menu before element; first id wins
                rep = sorted(eq[c.id], key=lambda i: (PREFER.index(ctx.by_id()[i].kind), i))[0]
                if rep.startswith(("sys:", "app:")):
                    if not c.id.startswith("menu:spotify.playback"):
                        row.update(keep=False, reason=f"same as {rep}: covered by its commands",
                                   decided_by="rule:equivalent")
                elif rep != c.id:
                    row.update(keep=False, reason=f"same as {rep}: written for once", decided_by="rule:equivalent")
            rows.append(row)
    return rows


def teacher_pass(client, rows: list[dict], ctxs) -> None:
    m = C.model("writer")
    groups: dict[str, list[dict]] = {}
    for r in rows:
        if r["keep"]:
            key = "*apps" if r["kind"] == "app" else ("*system" if r["kind"] == "system" else r["screen"])
            groups.setdefault(key, []).append(r)

    def one(item):
        key, rs = item
        ids = {r["id"] for r in rs}

        def val(obj):
            if not isinstance(obj, dict) or not isinstance(obj.get("skip"), list):
                return ['top level must be {"skip": [...]}']
            return [f"unknown id {s.get('id')!r}" for s in obj["skip"] if not isinstance(s, dict) or s.get("id") not in ids]
        head = "Installed apps" if key == "*apps" else ("System actions" if key == "*system"
                                                        else f"Actions on a {ctxs[key].front_app} screen")
        prompt = head + ":\n" + "\n".join(r["line"] for r in rs) + "\n\nJSON only."
        sysmsg = INV_APPS_SYSTEM if key == "*apps" else INV_SYSTEM
        return key, rs, client.ask_json(m, sysmsg, prompt, C.params("inventory"), validate=val,
                                        stage="inventory", role="writer")
    for res in client.map(one, sorted(groups.items())):
        if isinstance(res, Exception):
            raise res
        key, rs, obj = res
        for s in obj["skip"]:
            r = next(x for x in rs if x["id"] == s["id"])
            r.update(keep=False, reason="teacher: " + str(s.get("reason", ""))[:200], decided_by="teacher")
        for r in rs:
            if r["keep"]:
                r["decided_by"] = "teacher"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m kinglet.datagen.inventory")
    ap.add_argument("--out", default=os.path.join(C.WORK_DIR, "inventory.jsonl"))
    args = ap.parse_args(argv)
    ctxs = C.load_screens()
    rows = rule_rows(ctxs)
    client = make_client(root=C.CACHE_DIR, ledger_path=C.LEDGER)
    teacher_pass(client, rows, ctxs)
    C.write_jsonl(args.out, rows)
    print(Counter((r["screen"], r["keep"]) for r in rows))
    print(Counter(r["decided_by"] for r in rows if not r["keep"]))
    print("spend", round(client.ledger.total(), 4), client.stats)


if __name__ == "__main__":
    main()
