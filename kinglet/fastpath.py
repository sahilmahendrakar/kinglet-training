"""The app-name fast path: "open spotify" opens Spotify at the word "spotify", with no model call.

The one hand-written rule in the system. It fires when the words of the step are exactly

    [lead words] <open verb> <app name>          "open spotify", "okay so go to notes"
    [lead words] <open verb> [the|my] <app name> app

where <app name> is the text of an app candidate on the current screen ("open the music" alone does
not fire: after an article more is coming, "app" or "folder"). Then that candidate is the answer at
once. Opening an app changes nothing, and if the person goes on ("open spotify settings") the rest is
decided as the next step on the app's screen. Everything else is decided by the models
(kinglet.system).
"""
from __future__ import annotations

import re
from typing import Iterable

VERBS: tuple[tuple[str, ...], ...] = tuple(tuple(v.split()) for v in (
    "open", "open up", "launch", "start", "start up", "switch to", "switch over to", "go to", "jump to",
    "bring up", "pull up", "fire up", "show", "show me"))
LEAD_WORDS = frozenset(("and", "then", "now", "next", "please", "ok", "okay", "hey", "um", "uh", "so", "also",
                        "can", "could", "would", "you"))
ARTICLES = frozenset(("the", "my"))
WHO = "rule:app"


def _norm(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9 ]", " ", text.lower()).split()


def app_hit(candidates: Iterable, words: Iterable[str]) -> str | None:
    """The id of the app candidate these heard words name with an open verb, else None."""
    ws = _norm(" ".join(words))
    i = 0
    while i < len(ws) and ws[i] in LEAD_WORDS:
        i += 1
    ws = ws[i:]
    rests = [ws[len(v):] for v in VERBS if tuple(ws[:len(v)]) == v and len(ws) > len(v)]
    if not rests:
        return None
    names = {}
    for c in candidates:
        if c.kind == "app":
            names.setdefault(tuple(_norm(c.text)), c.id)
    for rest in rests:
        if tuple(rest) in names:                        # "open spotify"
            return names[tuple(rest)]
        if rest[-1] == "app":                           # "open the spotify app": the article says more is coming
            r = rest[1:-1] if rest[0] in ARTICLES else rest[:-1]
            if tuple(r) in names:
                return names[tuple(r)]
    return None


def moments(commands, contexts) -> dict[str, str]:
    """moment id -> app candidate id, for every moment of these commands where the rule fires."""
    from .schema import expand
    out = {}
    for c in commands:
        for m in expand(c, contexts):
            hit = app_hit(m.context.candidates, m.pending.split())
            if hit is not None:
                out[m.id] = hit
    return out
