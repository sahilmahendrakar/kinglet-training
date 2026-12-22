"""The data format: screens, spoken commands with their right answers, and the moments made from them.

Authoring format (what people and capture tools write)
------------------------------------------------------
contexts.jsonl   one Context per line: a snapshot of what the computer offers
                 at one instant (front app, window, and the full candidate pool).
commands.jsonl   one Command per line: something a person says or types, split
                 into steps. Each step points at the context it runs in and
                 names the right answer.

Evaluation format (what pickers see)
------------------------------------
A Command is expanded into Moments: one per word of each step, i.e. every
instant at which the system has to decide "act now, wait, hand off, or
nothing here fits". Pickers score the options of one Moment at a time.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Iterable, Iterator
import json

# Fixed answers that are always on the list, next to the candidates.
NOT_YET = "@not_yet"    # the step's words are not complete enough to act
HANDOFF = "@handoff"    # needs reasoning or many steps: give it to a bigger agent
NONE = "@none"          # complete, but nothing on the list does it
SPECIALS = (NOT_YET, HANDOFF, NONE)

SPECIAL_TEXT = {
    NOT_YET: "Wait: the instruction is not finished yet",
    HANDOFF: "Hand off: this needs planning or several steps, not one direct action",
    NONE: "None of these: the instruction is finished but no listed action does it",
}

KINDS = ("app", "system", "menu", "route", "element", "tab", "key")
TIERS = ("look", "change", "final")


@dataclass
class Candidate:
    """One thing the computer can do right now."""
    id: str                 # unique inside its context, e.g. "app:Spotify"
    kind: str               # one of KINDS
    text: str               # short human label, e.g. "Spotify" or "File > New Window"
    app: str = ""           # owning app, "" for system-wide
    detail: str = ""        # extra hint: role, shortcut, url, description
    tier: str = "change"    # reversibility tier, one of TIERS
    slots: list[str] = field(default_factory=list)  # free-text slots, e.g. ["query"]

    def render(self) -> str:
        """The single line of text a picker reads for this candidate."""
        head = {
            "app": "Open app", "system": "System", "menu": "Menu", "route": "Action",
            "element": "On screen", "tab": "Switch to tab", "key": "Press",
        }.get(self.kind, self.kind)
        s = f"{head}: {self.text}"
        if self.app and self.kind not in ("app",):
            s += f" [{self.app}]"
        if self.slots:
            s += " <" + ", ".join(self.slots) + ">"
        if self.detail:
            s += f" ({self.detail})"
        return s


@dataclass
class Context:
    id: str
    front_app: str
    window_title: str = ""
    focused: str = ""                 # focused element, e.g. "search field"
    candidates: list[Candidate] = field(default_factory=list)
    source: str = "draft"             # where the screen came from (free text)
    notes: str = ""

    def line(self) -> str:
        s = f"Front app: {self.front_app}"
        if self.window_title:
            s += f" | Window: {self.window_title}"
        if self.focused:
            s += f" | Focus: {self.focused}"
        return s

    def by_id(self) -> dict[str, Candidate]:
        return {c.id: c for c in self.candidates}


@dataclass
class Gold:
    type: str                                   # candidate | handoff | none
    candidate_ids: list[str] = field(default_factory=list)  # any of these is right
    slots: dict[str, str] = field(default_factory=dict)


@dataclass
class Step:
    text: str               # the words of this step, as spoken
    context_id: str
    gold: Gold
    # Earliest word count (1-based) at which acting is already right.
    # 0 means "only when all the step's words are in".
    fire_at: int = 0
    tags: list[str] = field(default_factory=list)
    # Optional act-or-wait moments before the last word: {word (1-based): [candidate ids]}. At
    # that word acting on one of these ids is as right as waiting, e.g. "open notes" inside
    # "open notes settings": opening Notes at word 2 is fine even though the step's answer is
    # Settings (a prefix collision; kinglet.datagen writes these into boundary_alternatives.jsonl).
    # Omitted from dumps when empty.
    also_at: dict[int, list[str]] = field(default_factory=dict)


@dataclass
class Command:
    id: str
    utterance: str
    steps: list[Step]
    source: str = "draft"             # where the command came from (free text)
    tags: list[str] = field(default_factory=list)


@dataclass
class Moment:
    """One decision instant handed to a picker."""
    id: str
    command_id: str
    step_index: int
    word_index: int         # words of this step heard so far (1-based)
    n_words: int            # words in the full step
    heard: str              # everything heard so far in the utterance
    pending: str            # words heard so far for the pending step
    context: Context
    gold_ids: list[str]     # acceptable option ids at this instant
    is_final: bool          # last word of the step
    step_gold: Gold
    tags: list[str] = field(default_factory=list)

    def option_ids(self) -> list[str]:
        return [c.id for c in self.context.candidates] + list(SPECIALS)


# ---------------------------------------------------------------- expansion

def expand(cmd: Command, contexts: dict[str, Context]) -> Iterator[Moment]:
    """Turn a command into one Moment per word of each step.

    Gold at each instant:
      * before `fire_at` (default: the last word): only NOT_YET. Acting on the
        right thing before the words identify it is a guess, so it is not
        counted as right.
      * from `fire_at` up to the word before last: the step's gold or NOT_YET.
      * at the last word: the step's gold only.
      * hand-off steps: HANDOFF is also accepted at every earlier word.
      * `also_at` (optional): at word k before the last, the listed ids are accepted as well,
        next to wait (act or wait is fine there).
    """
    heard_before = ""
    for si, step in enumerate(cmd.steps):
        ctx = contexts[step.context_id]
        words = step.text.split()
        n = len(words)
        fire_at = step.fire_at or n
        g = step.gold
        if g.type == "candidate":
            final_ids = list(g.candidate_ids)
        elif g.type == "handoff":
            final_ids = [HANDOFF]
        elif g.type == "none":
            final_ids = [NONE]
        else:
            raise ValueError(f"{cmd.id}: unknown gold type {g.type!r}")
        for k in range(1, n + 1):
            pending = " ".join(words[:k])
            if k == n:
                gold_ids = list(final_ids)
            elif k >= fire_at:
                gold_ids = list(final_ids) + [NOT_YET]
            else:
                gold_ids = [NOT_YET]
                if g.type == "handoff":
                    gold_ids.append(HANDOFF)
            if k < n and step.also_at.get(k):
                gold_ids += [x for x in step.also_at[k] if x not in gold_ids]
            yield Moment(
                id=f"{cmd.id}/s{si}/w{k}", command_id=cmd.id, step_index=si,
                word_index=k, n_words=n,
                heard=(heard_before + " " + pending).strip(), pending=pending,
                context=ctx, gold_ids=gold_ids, is_final=(k == n), step_gold=g,
                tags=list(cmd.tags) + list(step.tags),
            )
        heard_before = (heard_before + " " + step.text).strip()


# ---------------------------------------------------------------- file I/O

def _cand(d: dict[str, Any]) -> Candidate:
    return Candidate(**d)


def load_contexts(path: str) -> dict[str, Context]:
    out: dict[str, Context] = {}
    for d in _read_jsonl(path):
        d = dict(d)
        d["candidates"] = [_cand(c) for c in d.get("candidates", [])]
        ctx = Context(**d)
        if ctx.id in out:
            raise ValueError(f"duplicate context id {ctx.id}")
        out[ctx.id] = ctx
    return out


def _step(s: dict) -> Step:
    s = {**s, "gold": Gold(**s["gold"])}
    if "also_at" in s:
        s["also_at"] = {int(k): list(v) for k, v in (s["also_at"] or {}).items()}
    return Step(**s)


def load_commands(path: str) -> list[Command]:
    out = []
    for d in _read_jsonl(path):
        d = dict(d)
        d["steps"] = [_step(s) for s in d["steps"]]
        out.append(Command(**d))
    return out


def _plain(it: Any) -> Any:
    """asdict, without an empty Step.also_at."""
    if not hasattr(it, "__dataclass_fields__"):
        return it
    d = asdict(it)
    for s in d.get("steps", []) if isinstance(it, Command) else []:
        if not s.get("also_at"):
            s.pop("also_at", None)
    return d


def dump_jsonl(path: str, items: Iterable[Any]) -> None:
    with open(path, "w") as f:
        for it in items:
            f.write(json.dumps(_plain(it), ensure_ascii=False) + "\n")


def add_boundary_alternatives(commands: list[Command], rows: Iterable[dict]) -> int:
    """Fold boundary_alternatives.jsonl rows ({"moment_id": "<cmd>/s<i>/w<k>", "word": k,
    "also_acceptable": [ids]}) into Step.also_at, in place. Returns the number of rows used."""
    by = {c.id: c for c in commands}
    n = 0
    for r in rows:
        cid, s, w = r["moment_id"].rsplit("/", 2)
        step = by[cid].steps[int(s[1:])]
        k = int(w[1:])
        cur = step.also_at.setdefault(k, [])
        cur += [x for x in r["also_acceptable"] if x not in cur]
        n += 1
    return n


def _read_jsonl(path: str) -> Iterator[dict[str, Any]]:
    with open(path) as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{i}: {e}") from e


def validate(commands: list[Command], contexts: dict[str, Context]) -> list[str]:
    """Return a list of problems. Empty means the set is well formed."""
    errs: list[str] = []
    seen: set[str] = set()
    for ctx in contexts.values():
        ids = [c.id for c in ctx.candidates]
        if len(ids) != len(set(ids)):
            errs.append(f"context {ctx.id}: duplicate candidate ids")
        for c in ctx.candidates:
            if c.kind not in KINDS:
                errs.append(f"context {ctx.id}: {c.id} has unknown kind {c.kind!r}")
            if c.tier not in TIERS:
                errs.append(f"context {ctx.id}: {c.id} has unknown tier {c.tier!r}")
            if c.id in SPECIALS:
                errs.append(f"context {ctx.id}: candidate id {c.id} is reserved")
    for cmd in commands:
        if cmd.id in seen:
            errs.append(f"duplicate command id {cmd.id}")
        seen.add(cmd.id)
        joined = " ".join(s.text for s in cmd.steps)
        if joined.split() != cmd.utterance.split():
            errs.append(f"{cmd.id}: step texts do not add up to the utterance")
        for si, s in enumerate(cmd.steps):
            where = f"{cmd.id} step {si}"
            ctx = contexts.get(s.context_id)
            if ctx is None:
                errs.append(f"{where}: unknown context {s.context_id}")
                continue
            n = len(s.text.split())
            if not 0 <= s.fire_at <= n:
                errs.append(f"{where}: fire_at {s.fire_at} outside 0..{n}")
            if s.gold.type not in ("candidate", "handoff", "none"):
                errs.append(f"{where}: bad gold type {s.gold.type!r}")
            for k, ids in s.also_at.items():
                if not 1 <= k < n:
                    errs.append(f"{where}: also_at word {k} outside 1..{n - 1}")
                for cid in ids:
                    if cid not in ctx.by_id():
                        errs.append(f"{where}: also_at {cid} not in context {ctx.id}")
                    elif ctx.by_id()[cid].tier == "final":
                        errs.append(f"{where}: also_at must not offer a final-tier action ({cid})")
            if s.gold.type == "candidate":
                if not s.gold.candidate_ids:
                    errs.append(f"{where}: candidate gold without ids")
                have = ctx.by_id()
                for cid in s.gold.candidate_ids:
                    if cid not in have:
                        errs.append(f"{where}: gold {cid} not in context {ctx.id}")
                        continue
                    missing = set(have[cid].slots) ^ set(s.gold.slots)
                    if missing:
                        errs.append(f"{where}: slot mismatch for {cid}: {sorted(missing)}")
                    for v in s.gold.slots.values():
                        if v.lower() not in s.text.lower():
                            errs.append(f"{where}: slot value {v!r} is not in the step text")
                if s.gold.slots and s.fire_at not in (0, n):
                    errs.append(f"{where}: a step with slots can only fire at its last word")
            elif s.gold.candidate_ids or s.gold.slots:
                errs.append(f"{where}: {s.gold.type} gold must not carry ids or slots")
    return errs
