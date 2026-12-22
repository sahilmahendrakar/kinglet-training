"""Shared pieces: settings, screens, rendering, equivalences, text rules, the labelling conventions.

Settings (environment variables):
  KINGLET_SCREENS          contexts.jsonl with one captured screen per app (docs/data-format.md)
  KINGLET_DENSE_APPS       the apps rounds 1 and 2 write app-specific commands for, comma separated;
                           round 3 adds the other screens (default: Finder,Notes,Spotify)
  KINGLET_TEST_SETS        test set folders, colon separated: anything close to a test command is removed
  KINGLET_DATA             where the rounds are written (default: data/train)
  KINGLET_DATAGEN_MODELS   the model of each role: "writer=...,checker=...,checker2=...,complete=...,confirm=..."
  KINGLET_DATAGEN_PARAMS   optional JSON, role -> request parameters, on top of PARAMS below. "extra" is passed
                           to the model as is: {"writer": {"extra": {"<the model's reasoning setting>": "high"}}}
"""
from __future__ import annotations

import json
import os
import re
from typing import Iterable

from kinglet.schema import Candidate, Context, load_contexts

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCREENS_FILE = os.environ.get("KINGLET_SCREENS", os.path.join(ROOT, "data/screens/contexts.jsonl"))
DATA_DIR = os.environ.get("KINGLET_DATA", os.path.join(ROOT, "data/train"))
OUT_DIR = os.path.join(DATA_DIR, "round1")
WORK_DIR = os.path.join(OUT_DIR, "work")
CACHE_DIR = os.path.join(ROOT, ".cache/datagen")
LEDGER = os.path.join(WORK_DIR, "ledger.jsonl")
TEST_SETS = os.environ.get("KINGLET_TEST_SETS", os.path.join(ROOT, "data/test")).split(":")
SOURCE = "datagen-round1"
DENSE_APPS = [a.strip() for a in os.environ.get("KINGLET_DENSE_APPS", "Finder,Notes,Spotify").split(",")]

# writer    writes the commands (and marks actions nobody would dictate)
# checker   picks the action blind; smaller and cheaper is fine
# checker2  the same check, from a different model family than the writer (rounds 2 and 3)
# complete  proposes other candidates that would be just as right
# confirm   settles disagreements and proposed extra answers; the strongest of the five
ROLES = ("writer", "checker", "checker2", "complete", "confirm")
PARAMS = {
    "writer": {"temperature": 0.9, "max_tokens": 20000},
    "inventory": {"temperature": 0.0, "max_tokens": 12000},      # the writer model, marking actions
    "checker": {"temperature": 0.0, "max_tokens": 20000},
    "checker2": {"max_tokens": 16000},
    "complete": {"temperature": 0.0, "max_tokens": 20000},
    "confirm": {"max_tokens": 16000},
}


def models() -> dict[str, str]:
    out = {}
    for part in filter(None, os.environ.get("KINGLET_DATAGEN_MODELS", "").split(",")):
        role, model = part.split("=", 1)
        if role.strip() not in ROLES:
            raise SystemExit(f"KINGLET_DATAGEN_MODELS: unknown role {role.strip()!r}, use {', '.join(ROLES)}")
        out[role.strip()] = model.strip()
    return out


def model(role: str) -> str:
    m = models().get(role)
    if not m:
        raise SystemExit(f'no model for the {role!r} role: set KINGLET_DATAGEN_MODELS="{role}=<model id>,..."')
    return m


def params(role: str) -> dict:
    """Request parameters of a role. A parameter set to null is left out of the request."""
    p = {**PARAMS[role], **json.loads(os.environ.get("KINGLET_DATAGEN_PARAMS", "{}")).get(role, {})}
    return {k: v for k, v in p.items() if v is not None}


PHRASINGS = ("literal", "paraphrase", "indirect", "filler", "asr-noise")

# ---------------------------------------------------------------- screens

MASK_RE = re.compile(r"<[^>]+>")


def is_masked(c: Candidate) -> bool:
    return bool(MASK_RE.search(c.text))


def load_screens(path: str | None = None) -> dict[str, Context]:
    path = path or SCREENS_FILE
    if not os.path.exists(path):
        raise SystemExit(f"no screens at {path}: set KINGLET_SCREENS (see docs/data-format.md)")
    ctxs = load_contexts(path)
    if not dense(ctxs):
        raise SystemExit(f"{path} has no screen of {', '.join(DENSE_APPS)}: set KINGLET_DENSE_APPS")
    return ctxs


def dense(ctxs: dict[str, Context]) -> list[str]:
    """The screens that get app-specific commands, in DENSE_APPS order."""
    by_app = screen_by_app(ctxs)
    return [by_app[a] for a in DENSE_APPS if a in by_app]


def first_screen(ctxs: dict[str, Context]) -> str:
    """The screen used where any would do (apps and system actions are on every screen)."""
    return dense(ctxs)[0]


def short(ctx: Context) -> str:
    """The app name as it appears in command ids."""
    return re.sub(r"[^a-z0-9]+", "", ctx.front_app.lower())


def screen_by_app(ctxs: dict[str, Context]) -> dict[str, str]:
    return {c.front_app: cid for cid, c in ctxs.items()}


def render_line(c: Candidate) -> str:
    return f"{c.id} = {c.render()}"


def render_screen(ctx: Context) -> str:
    """The screen as the checker sees it: every candidate with a readable label.
    Masked labels are left out (they can never be an answer)."""
    lines = [ctx.line(), ""]
    lines += [render_line(c) for c in ctx.candidates if not is_masked(c)]
    return "\n".join(lines)


def leaf(c: Candidate) -> str:
    return c.text.split(" > ")[-1].replace("…", "").replace("...", "").strip()


def parent(c: Candidate) -> str:
    parts = c.text.split(" > ")
    return " > ".join(parts[:-1]) if c.kind == "menu" else ""


# ---------------------------------------------------------------- equivalences
# These ids do the same thing (convention 6 below), so all are right together. Ids that are not on a
# screen are ignored; add groups for your own apps.
STATIC_GROUPS = [
    ["sys:lock_screen", "menu:apple.lock_screen"],
    ["sys:sleep", "menu:apple.sleep"],
    ["sys:restart", "menu:apple.restart", "menu:apple.restart-2"],
    ["sys:shut_down", "menu:apple.shut_down", "menu:apple.shut_down-2"],
    ["sys:log_out", "menu:apple.log_out"],
    ["sys:force_quit", "menu:apple.force_quit"],
    ["app:System Settings", "sys:system_settings", "menu:apple.system_settings"],
    ["sys:mission_control", "app:Mission Control"],
    ["sys:screen_recording", "app:Screenshot"],
    ["sys:launchpad", "app:Apps"],
    ["app:System Information", "menu:apple.system_information"],
    ["app:App Store", "menu:apple.app_store"],
    ["sys:empty_trash", "menu:finder.finder.empty_trash", "menu:finder.finder.empty_trash-2"],
    ["sys:emoji_picker", "menu:finder.edit.emoji_symbols", "menu:notes.edit.emoji_symbols",
     "menu:spotify.edit.emoji_symbols", "menu:terminal.edit.emoji_symbols", "menu:obsidian.edit.emoji_symbols",
     "menu:preview.edit.emoji_symbols", "menu:messages.edit.emoji_symbols", "menu:aside.edit.emoji_symbols",
     "el:emoji_picker-1"],
    ["menu:spotify.playback.play", "sys:play_pause"],
    ["menu:spotify.playback.next", "sys:next_track"],
    ["menu:spotify.playback.previous", "sys:previous_track"],
    ["menu:spotify.playback.volume_up", "sys:volume_up"],
    ["menu:spotify.playback.volume_down", "sys:volume_down"],
    # toolbar buttons and their menu items
    ["el:icon_view-1", "menu:finder.view.as_icons"],
    ["el:list_view-1", "menu:finder.view.as_list"],
    ["el:column_view-1", "menu:finder.view.as_columns"],
    ["el:gallery_view-1", "menu:finder.view.as_gallery"],
    ["el:share-1", "menu:finder.file.share"],
    ["el:back-1", "menu:finder.go.back"],
    ["el:search_field-1", "menu:finder.file.find"],
    ["el:checklist-1", "menu:notes.format.checklist"],
    ["el:table-1", "menu:notes.format.table"],
    ["el:compose-1", "menu:messages.file.new_message"],
    ["el:search-1", "menu:messages.edit.find.find"],
    ["el:close_window-1", "menu:terminal.shell.close_window"],
]
# Ids whose meaning depends on the app in front: only group them where both exist.
WINDOW_BUTTONS = {"el:close_window-1": ["file.close_window", "file.close", "window.close"],
                  "el:minimize_window-1": ["window.minimize"]}


def equivalents(ctx: Context) -> dict[str, set[str]]:
    """id -> the set of ids on this screen that do exactly the same (including itself)."""
    have = ctx.by_id()
    groups: list[set[str]] = [set(g) & set(have) for g in STATIC_GROUPS]
    # the same label twice (a second shortcut for one item), e.g. "Enclosing Folder" x2
    seen: dict[tuple, set[str]] = {}
    for c in ctx.candidates:
        if is_masked(c):
            continue
        k = (c.kind, c.app, c.text.replace("…", "").replace("...", "").strip().lower())
        seen.setdefault(k, set()).add(c.id)
    groups += [g for g in seen.values() if len(g) > 1]
    app = ctx.front_app.lower()
    for el, suffixes in WINDOW_BUTTONS.items():
        if el in have:
            g = {el} | {f"menu:{app}.{s}" for s in suffixes if f"menu:{app}.{s}" in have}
            groups.append(g)
    out: dict[str, set[str]] = {c.id: {c.id} for c in ctx.candidates}
    changed = True
    while changed:                      # union overlapping groups
        changed = False
        for g in groups:
            if len(g) < 2:
                continue
            u = set().union(*(out[i] for i in g))
            for i in u:
                if out[i] != u:
                    out[i] = set(u)
                    changed = True
    return out


# ---------------------------------------------------------------- text rules

def norm_text(s: str) -> str:
    """Lowercase, no punctuation, single spaces: what a streaming recogniser emits."""
    s = s.lower().replace("’", "").replace("'", "")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return " ".join(s.split())


def is_word_run(value: str, text: str) -> bool:
    """The slot value is an exact run of whole words of the text."""
    v, t = value.split(), text.split()
    if not v:
        return False
    return any(t[i:i + len(v)] == v for i in range(len(t) - len(v) + 1))


COMMAND_WORDS = set("""open close quit search find play pause stop skip next previous delete remove new
save send show hide go back forward copy paste cut undo redo print share move rename duplicate lock
unlock mute zoom start run make turn switch sort view select clear empty restart sleep log out
repeat shuffle record export import minimize full screen tab window folder note file""".split())


def has_command_words(value: str) -> bool:
    return any(w in COMMAND_WORDS for w in value.split())


def read_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path) if l.strip()]


def write_jsonl(path: str, rows: Iterable[dict]) -> int:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    n = 0
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


# ---------------------------------------------------------------- the labelling conventions, as every prompt states them
CONVENTIONS = """Labelling conventions:
1. A step is right only for candidates that FULLY do it on this screen, as it is now. List every candidate that fully does it (equivalent answers are all right); never list one that only partly does it or does something else.
2. A bare "search for X" / "look for X" / "find X" means the search action of the app in front (search files in Finder, search notes in Notes, Spotify search in Spotify). A web search needs "google", "the web", "online" or similar. "Play X" in Spotify is the Play action with X as its slot.
3. Slot values: the exact words from the request, leaving out a leading "the", "some", "my" and words that only introduce the value ("called", "named", "saying", "note"). Words that are part of a name stay.
4. A standard folder that has its own Go menu item (Downloads, Documents, Desktop, Home, Applications, Utilities, Recents, iCloud Drive, AirDrop, Library, Network, Computer, Shared) is opened with that item; the "Go to folder" action is for other folders or paths.
5. "type ..." only types text. "send / text / message / tell ..." sends.
6. Equivalent answers are all right: a menu item and its toolbar button; an app's own playback or volume item and the system media or volume key; an Apple menu item and the matching System action (Lock Screen, Sleep, Restart, Shut Down, Log Out, Force Quit); System Settings as app, System action and Apple menu item; Mission Control as app and System action; the Screenshot app and the screenshot-tools System action; Launchpad and the "Apps" app; two menu items with the same label.
7. "open / switch to <installed app>" means that app (even in a browser), not a website.
8. "none" = the request is complete and specific, but no listed candidate does it (for example an app that is not installed, a menu command this app does not have, or an action on something not on the screen). "handoff" = the request needs judgement, information the screen does not show, or several actions. A request that one listed candidate fully does is never handoff. A request that is simply two or three listed actions said in a row ("do X and then Y") is not written as one step: commands like that are split into one step per action.
9. Toggles named by state are read from the label: an item "Show X" means X is hidden now, "Hide X" means X is shown now, "Enter Full Screen" means not full screen. A request for the state the screen is already in (hide X when the list only offers Show X) is none.
10. Labels like "<row>" or "<menu item>" are hidden for privacy and are never an answer."""
