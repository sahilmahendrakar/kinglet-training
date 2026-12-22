"""No-model baseline: fuzzy string match between the heard words and each option.

It answers the question "how far do plain rules get?" and gives every learned
picker a floor to beat. It waits until the best match is clearly ahead.
"""
from __future__ import annotations

import re
from rapidfuzz import fuzz

from ..schema import Moment, NOT_YET, HANDOFF, NONE
from .base import Picker

_VERBS = r"^(please |can you |could you |and |then |now |go ahead and )*"
_HANDOFF_HINTS = ("figure out", "decide", "summarize", "summarise", "find the best", "compare",
                  "draft", "plan", "research", "which of", "clean up", "organize", "organise")


class RulesPicker(Picker):
    name = "rules"

    def __init__(self, fire: float = 80.0, margin: float = 8.0):
        self.fire, self.margin = fire, margin

    def score(self, moment: Moment) -> dict[str, float]:
        heard = re.sub(_VERBS, "", moment.pending.lower()).strip()
        scores: dict[str, float] = {}
        for c in moment.context.candidates:
            target = f"{c.text} {c.app}".lower() if c.kind != "app" else f"open {c.text}".lower()
            scores[c.id] = max(fuzz.token_set_ratio(heard, target),
                               fuzz.partial_ratio(heard, c.text.lower())) / 100.0
        ranked = sorted(scores.values(), reverse=True)
        top = ranked[0] * 100 if ranked else 0.0
        gap = (ranked[0] - ranked[1]) * 100 if len(ranked) > 1 else top
        confident = top >= self.fire and gap >= self.margin
        scores[NOT_YET] = 0.0 if confident else 1.01
        scores[HANDOFF] = 1.02 if any(h in moment.heard.lower() for h in _HANDOFF_HINTS) else 0.0
        scores[NONE] = 0.0
        return scores
