"""Kinglet word by word, as it runs while a person is talking.

    k = Streaming(gate, action, settings)
    k.begin(context)                       # a new step on a fresh screen
    for d in k.hear("open"): ...           # the decisions this word caused
    for d in k.end_of_speech(): ...        # the person stopped

`gate.score(context, pending)` returns the gate decision model's row (with its shortlist),
`action.score(context, pending, shortlist)` the action decision model's row. Every rule is
kinglet.system's, applied to one moment, so this and the offline rows agree.

The end of a step is known one word AFTER its last word: from end_of_speech(), or because the next words
are a connective (kinglet.boundary: "and", "then", "after that"). The moment before is then decided again
with the end known. A decision that ends the step (`terminal`) is a candidate, or hand-off / none where
the end is known. The caller then acts, reads the screen again and calls begin(); the words in
`Decision.carry` were heard after the boundary and must be heard again in the new step.

This version calls the action model inline. The app (github.com/sahilmahendrakar/opendive) has the
asynchronous one, which keeps listening while the action model is answering.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from . import system as S
from .boundary import LIVE_CONNECTIVES, _norm, connective_lag, only_connectives
from .confirm import gated
from .fastpath import WHO as FAST_WHO, app_hit
from .schema import HANDOFF, NONE, SPECIALS, Context

EAGERNESS = ("careful", "balanced", "eager")


@dataclass(frozen=True)
class Settings:
    theta: float                 # the gate opens when wait score - best candidate score <= theta
    tau: float                   # act now when log p(candidate) - log p(not yet) > tau
    floor: float | None          # end of step: a forced choice at or below this margin does nothing
    options: int = 16            # candidates the gate hands to the action model


def load_settings(path: str, eagerness: str = "eager", recall: str = "95", options: int = 16) -> Settings:
    """Thresholds written by scripts/fit_thresholds.py."""
    if eagerness not in EAGERNESS:
        raise ValueError(f"eagerness must be one of {EAGERNESS}, got {eagerness!r}")
    with open(path) as f:
        d = json.load(f)
    g = d["options"][str(options)]
    return Settings(float(g["theta"][recall]), float(g["tau"][recall][eagerness]), float(g["floor"]), options)


@dataclass
class Decision:
    answer: str                  # candidate id, @not_yet, @handoff or @none
    who: str                     # which part decided (kinglet.system.decide)
    terminal: bool               # this answer ends the step
    word_index: int              # words of the step heard at the decided moment
    pending: str                 # those words
    late: str | None = None      # None, or "connective" / "end_of_speech": decided after its moment
    confirm: bool = False        # irreversible: ask before acting (kinglet.confirm)
    asked: bool = False          # the action model was called for this moment
    carry: list[str] = field(default_factory=list)   # words to hear again in the next step

    @property
    def own(self) -> bool:
        """Acted on its own, while the person was still talking."""
        return self.late is None and self.answer not in SPECIALS


@dataclass
class _Moment:
    words: list[str]
    gate: dict
    fast: str | None
    action: dict | None = None
    decision: Decision | None = None


class Streaming:
    def __init__(self, gate, action, settings: Settings, connectives=LIVE_CONNECTIVES):
        self.gate, self.action, self.settings, self.connectives = gate, action, settings, connectives
        self.context: Context | None = None
        self._clear()

    def _clear(self) -> None:
        self.words: list[str] = []
        self.held: list[str] = []            # a possible connective ("after" of "after that")
        self.last: _Moment | None = None
        self.ended = False

    def begin(self, context: Context) -> None:
        self.context = context
        self._clear()

    def hear(self, word: str) -> list[Decision]:
        if self.context is None or self.ended:
            raise RuntimeError("call begin(context) first: the step has ended or never started")
        self.held.append(word)
        out: list[Decision] = []
        while self.held:
            lag = connective_lag(self.held, self.connectives)
            if lag is None and self._starts_connective():
                break                                        # "after": wait for the next word
            if lag is not None and not (self.last and only_connectives(self.last.words, self.connectives)):
                todo, self.held = self.held[:lag], self.held[lag:]
                late = self._end_known("connective")
                if late is not None:
                    out.append(late)
                    if self.ended:
                        late.carry, self.held = todo + self.held, []
                        return out
            else:
                todo = [self.held.pop(0)]
            for i, w in enumerate(todo):
                d = self._score(w)
                out.append(d)
                if self.ended:
                    d.carry, self.held = todo[i + 1:] + self.held, []
                    return out
        return out

    def end_of_speech(self) -> list[Decision]:
        if self.context is None or self.ended:
            return []
        out: list[Decision] = []
        words, self.held = self.held, []
        for i, w in enumerate(words):
            d = self._score(w)
            out.append(d)
            if self.ended:
                d.carry = words[i + 1:]
                return out
        late = self._end_known("end_of_speech")
        return out + ([late] if late is not None else [])

    # -- internals
    def _starts_connective(self) -> bool:
        ws = tuple(_norm(w) for w in self.held)
        return any(len(ws) < len(c) and c[:len(ws)] == ws for c in self.connectives)

    def _score(self, word: str) -> Decision:
        self.words.append(word)
        self.last = _Moment(list(self.words), self.gate.score(self.context, " ".join(self.words)),
                            app_hit(self.context.candidates, self.words))
        return self._decide(self.last, None)

    def _end_known(self, why: str) -> Decision | None:
        return self._decide(self.last, why) if self.last is not None else None

    def _decide(self, m: _Moment, late: str | None) -> Decision:
        st, end = self.settings, late is not None
        if m.fast is not None:
            answer, who = m.fast, FAST_WHO
        else:
            if m.action is None and S.needs_action_model(m.gate, theta=st.theta, end_here=end):
                m.action = self.action.score(self.context, " ".join(m.words), m.gate["shortlist"][:st.options])
            answer, who, _ = S.decide(m.gate, m.action or {}, theta=st.theta, tau=st.tau, end_here=end, floor=st.floor)
        tier = next((c.tier for c in self.context.candidates if c.id == answer), None)
        d = Decision(answer, who, terminal=answer not in SPECIALS or (end and answer in (HANDOFF, NONE)),
                     word_index=len(m.words), pending=" ".join(m.words), late=late,
                     confirm=gated({"choice": answer}, tier), asked=m.action is not None)
        m.decision = d
        self.ended = d.terminal
        return d
