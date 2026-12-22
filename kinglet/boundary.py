"""When is the step being spoken known to be over?

  * at the end of speech (the speech recogniser says so; a typed command ends with Return),
  * when the next words are a connective: "and", "then", "after that".

At that moment waiting is no longer an answer, and the best other answer is taken (`no_wait_choice`),
with the scores of the step's last word. At a connective the decision comes one word late ("after that":
two), because only the next word shows that the step is over.

Only the words are read, never the step segmentation of the labels, so the signal also fires inside a step
that contains a connective ("go ahead and open mail"). A step that has heard nothing but connectives
yet ("and" of "and then play jazz") cannot be finished, so no boundary ends it.
"""
from __future__ import annotations

from .schema import HANDOFF, NONE

# "next" is left out on purpose: it is far more often part of a step ("skip to the next track") than the
# end of one.
LIVE_CONNECTIVES: tuple[tuple[str, ...], ...] = (("and",), ("then",), ("after", "that"))


def no_wait_choice(row: dict) -> str:
    """Best answer other than @not_yet, from a decision row (kinglet.evaluate). Ties go to the earlier of
    (candidate, hand off, none), the order of Moment.option_ids()."""
    fx = row.get("fixed") or {}
    opts = []
    if row.get("best_cand") is not None and row.get("best_cand_score") is not None:
        opts.append((row["best_cand_score"], row["best_cand"]))
    opts += [(fx[s], s) for s in (HANDOFF, NONE) if fx.get(s) is not None]
    if not opts:
        raise ValueError("no score for any answer other than wait")
    best = opts[0]
    for o in opts[1:]:
        if o[0] > best[0]:
            best = o
    return best[1]


def _norm(w: str) -> str:
    return w.strip().lower().strip(".,;:!?")


def connective_lag(words_after: list[str], connectives=LIVE_CONNECTIVES) -> int | None:
    """Words until the boundary is known (the connective's length) if the words that follow begin with a
    connective, else None."""
    ws = [_norm(w) for w in words_after]
    for c in connectives:
        if tuple(ws[:len(c)]) == c:
            return len(c)
    return None


def only_connectives(words: list[str], connectives=LIVE_CONNECTIVES) -> bool:
    """The words heard so far carry no content: nothing, or only connective words."""
    vocab = {w for c in connectives for w in c}
    return all(_norm(w) in vocab for w in words)


def boundary_moments(commands, connectives=LIVE_CONNECTIVES) -> dict[str, int]:
    """moment id -> words late, for every moment whose following words begin with a connective."""
    out = {}
    for c in commands:
        flat = [(si, k, w) for si, s in enumerate(c.steps) for k, w in enumerate(s.text.split(), 1)]
        for i, (si, k, _) in enumerate(flat[:-1]):
            if only_connectives(c.steps[si].text.split()[:k], connectives):
                continue
            lag = connective_lag([w for _, _, w in flat[i + 1:i + 3]], connectives)
            if lag:
                out[f"{c.id}/s{si}/w{k}"] = lag
    return out
