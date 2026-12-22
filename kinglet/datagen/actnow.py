"""The act-now rule: when a step's `fire_at` comes before its last word.

One written, deterministic rule, applied by code (not by a teacher model) to every step of
every training command:

    A candidate step is labelled act-or-wait from the first word k < n at which the words
    heard so far (words 1..k of the step) are, on their own, a complete command for one of
    the step's gold candidates, and for nothing else on the screen. Before that word it is
    wait; at the last word it is act (as `schema.expand` always does). Steps with slots,
    steps with a final-tier gold, hand-off and none steps are act only at the last word.

"A complete command for candidate c" is decided mechanically, by either test:

  (name test)    words 1..k = lead words + a spoken name of c ending at word k;
  (lexicon test) words 1..k, with leading filler and connectors removed, are exactly the
                 text of a checked one-step command on the same screen whose gold holds c.

Every term, as coded below:

* spoken names (`spoken_names`): the label normalised the way a recogniser writes it
  (menu items: the leaf, and "<app> <leaf>" for items of the app's own menu; apps: the
  app name; elements: the label; system actions: the short names in SYSTEM_NAMES).
  Articles are ignored. A one-word name that is a verb or a filler word ("open", "play",
  "off") is not a name: alone it does not say which candidate is meant.
* lead words: FILLER (hesitation, politeness, pronouns, "and", "then") plus the verbs that
  fit the candidate: OPEN_VERBS ("open", "switch to", "pull up", ...) for apps and Go-menu
  places, SET_VERBS ("turn on", "toggle", "hit", ...) for everything else. Negations,
  "close", "quit", "hide", "delete" and all content words are never lead words. A one-word
  name ("home", "notes") needs a lead verb unless it is a whole command alone
  (SELF_COMMANDS: "mute", "undo", "next", ...).
* lexicon: the checked one-step candidate commands of the round (no slots; not a lone frame
  verb), keyed by (screen, text without leading filler or connectors). The same text with
  two different answers on one screen counts as both.
* "for nothing else": no candidate outside the gold's equivalence group (plus the step's
  other gold ids) is complete at the same word k by either test.

So the label at word k depends only on the words heard up to k, the screen, the step's
gold and the fixed lexicon: the same heard words with the same gold get the same label in
every row, whatever follows them.

Prefix collisions. When words 1..k of a step are a complete command for a *different*
candidate (the step goes on: "open notes settings" is a complete command for the Notes app
at word 2, but its gold is Notes > Settings), acting on that shorter command at word k is
as right as waiting (act-or-wait). `fire_at` can only open the step's own gold, so these
moments stay wait-only in `commands.jsonl`; the step is tagged "prefix-collision" and the
alternative is written to `boundary_alternatives.jsonl` (moment id -> extra acceptable ids),
which the trainers fold in as `Step.also_at`. Final-tier candidates are never offered as
alternatives.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from kinglet.schema import Command, Context, Step
from . import common as C

ARTICLES = {"the", "a", "an"}

# A single word that, alone, does not pick a candidate: it needs an object.
FRAME_VERBS = set("""open close go show hide play find search select new view sort move turn switch launch
start make set add get pull bring put change use enter exit delete remove copy duplicate save run take
look quit""".split())

# Discourse filler: removed from the front of a text before the lexicon test.
DISCOURSE = set("""um uh uhm hmm er ah oh okay ok so well hey yo please pls can could would will you u just
quickly quick now right ahead and then lets let me us i id im need want wanna gonna maybe also kindly real""".split())
# Words that may come before a name without changing which candidate is meant.
FILLER = DISCOURSE | set("to like my this that it our for some again go".split())
# Verbs that may lead a name, by what the candidate does. "close", "quit", "hide", "delete" and
# negations are never lead words: they change the action.
OPEN_VERBS = set("open launch start run fire up switch over jump hop bring pull get show take into back go".split())
SET_VERBS = set("turn on off toggle switch enable disable activate put do hit click press".split())
# One-word names that are a whole command alone (others need a lead verb, e.g. "open home").
SELF_COMMANDS = set("""mute unmute pause next previous back forward undo redo paste cut print repeat shuffle
sleep restart minimize zoom refresh reload bold italic underline share rename lock unlock""".split())
NOT_A_NAME = FRAME_VERBS | FILLER | OPEN_VERBS | SET_VERBS

# Short spoken names of the system actions (their labels are descriptions, not names).
SYSTEM_NAMES = {
    "sys:volume_up": ["volume up"], "sys:volume_down": ["volume down"],
    "sys:mute": ["mute", "unmute", "mute sound"],
    "sys:brightness_up": ["brightness up", "screen brightness up"],
    "sys:brightness_down": ["brightness down", "screen brightness down"],
    "sys:keyboard_brightness_up": ["keyboard backlight up", "keyboard brightness up"],
    "sys:keyboard_brightness_down": ["keyboard backlight down", "keyboard brightness down"],
    "sys:dark_mode": ["dark mode", "light mode"], "sys:do_not_disturb": ["do not disturb"],
    "sys:night_shift": ["night shift"], "sys:wifi": ["wifi", "wi fi"], "sys:bluetooth": ["bluetooth"],
    "sys:airdrop": ["airdrop"], "sys:low_power_mode": ["low power mode"], "sys:stage_manager": ["stage manager"],
    "sys:play_pause": ["pause", "play pause"], "sys:next_track": ["next track", "next song"],
    "sys:previous_track": ["previous track", "previous song"],
    "sys:screenshot": ["screenshot"], "sys:screenshot_selection": ["screenshot of selection"],
    "sys:screenshot_window": ["screenshot of window", "screenshot of this window"],
    "sys:screen_recording": ["screen recording"], "sys:mission_control": ["mission control"],
    "sys:app_expose": ["app expose"], "sys:show_desktop": ["show desktop"], "sys:launchpad": ["launchpad"],
    "sys:spotlight": ["spotlight"], "sys:notification_center": ["notification center"],
    "sys:control_center": ["control center"], "sys:emoji_picker": ["emoji picker"],
    "sys:switch_app": ["previous app"], "sys:system_settings": ["system settings", "system preferences"],
    "sys:force_quit": ["force quit"], "sys:lock_screen": ["lock screen"],
    "sys:sleep_display": ["sleep display"], "sys:sleep": ["sleep"], "sys:screen_saver": ["screen saver"],
    "sys:empty_trash": ["empty trash"], "sys:eject_disks": ["eject disks", "eject all disks"],
    "sys:log_out": ["log out"], "sys:restart": ["restart"], "sys:shut_down": ["shut down"],
}


def _words(s: str) -> tuple[str, ...]:
    return tuple(w for w in C.norm_text(s.replace("&", " and ")).split() if w not in ARTICLES)


def spoken_names(c, ctx: Context) -> list[tuple[str, ...]]:
    """The candidate's names as word tuples (articles dropped). Masked labels have none."""
    return [n for n, _ in named(c, ctx)]


def named(c, ctx: Context) -> list[tuple[tuple[str, ...], set[str]]]:
    """(name, lead verbs) pairs. The "<app> <leaf>" name of an app-menu item ("notes
    settings") may also be led by an opening verb ("open notes settings")."""
    if C.is_masked(c):
        return []
    raw: list[tuple[str, set[str]]] = []
    base = lead_verbs(c)
    if c.kind == "system":
        raw = [(x, base) for x in SYSTEM_NAMES.get(c.id, [c.text])]
    elif c.kind == "menu":
        lf = C.leaf(c)
        raw = [(lf, base)]
        if "&" in lf:
            raw.append((lf.replace("&", " "), base))
        top = c.text.split(" > ")[0]
        if top.lower() == ctx.front_app.lower() and c.text.count(" > ") == 1:
            raw.append((f"{top} {lf}", base | OPEN_VERBS))
    else:                                                   # app, element, route, tab, key
        raw = [(c.text, base)]
    out: list[tuple[tuple[str, ...], set[str]]] = []
    for r, verbs in raw:
        w = _words(r)
        if not w or (len(w) == 1 and w[0] in NOT_A_NAME):
            continue
        if all(w != x for x, _ in out):
            out.append((w, verbs))
    return out


def lead_verbs(c) -> set[str]:
    if c.kind == "app" or (c.kind == "menu" and c.text.startswith("Go > ")):
        return OPEN_VERBS
    return SET_VERBS


def said_at(words: list[str], name: tuple[str, ...], verbs: set[str] = frozenset()) -> list[int]:
    """1-based word indexes k at which words[:k] = lead words + `name` (articles ignored).
    Lead words are FILLER or `verbs`; a one-word name also needs a lead verb unless it is a
    whole command alone (SELF_COMMANDS)."""
    kept = [(i, w) for i, w in enumerate(words) if w not in ARTICLES]
    seq = [w for _, w in kept]
    out = []
    m = len(name)
    for j in range(len(seq) - m + 1):
        if tuple(seq[j:j + m]) != name:
            continue
        lead = words[:kept[j][0]]
        if not all(w in FILLER or w in verbs or w in ARTICLES for w in lead):
            continue
        if m == 1 and name[0] not in SELF_COMMANDS and not any(w in verbs for w in lead):
            continue
        out.append(kept[j + m - 1][0] + 1)
    return out


def lexicon_key(text: str) -> str:
    """A command's text without leading discourse filler, connectors and articles."""
    w = C.norm_text(text).split()
    while w and (w[0] in DISCOURSE or w[0] in ARTICLES):
        w = w[1:]
    return " ".join(w)


Lexicon = dict[tuple[str, str], set[str]]


def build_lexicon(entries) -> Lexicon:
    """entries: (context_id, text, gold ids, has_slots). Only slot-free candidate commands;
    a key that is empty or one frame/filler word is skipped."""
    lex: Lexicon = {}
    for cid, text, ids, has_slots in entries:
        if has_slots or not ids:
            continue
        k = lexicon_key(text)
        if not k or (len(k.split()) == 1 and k in NOT_A_NAME):
            continue
        lex.setdefault((cid, k), set()).update(ids)
    return lex


@dataclass
class ScreenIndex:
    """Names of every candidate on one screen, plus the lexicon, for the rule."""
    ctx: Context
    eq: dict[str, set[str]]
    names: dict[str, list[tuple[tuple[str, ...], set[str]]]] = field(default_factory=dict)
    lexicon: Lexicon = field(default_factory=dict)

    @classmethod
    def build(cls, ctx: Context, eq: dict[str, set[str]] | None = None, lexicon: Lexicon | None = None) -> "ScreenIndex":
        eq = eq if eq is not None else C.equivalents(ctx)
        return cls(ctx=ctx, eq=eq, names={c.id: named(c, ctx) for c in ctx.candidates},
                   lexicon={k: v for k, v in (lexicon or {}).items() if k[0] == ctx.id})

    def complete_at(self, words: list[str]) -> dict[int, set[str]]:
        """word index k -> candidate ids for which words 1..k are a complete command."""
        out: dict[int, set[str]] = {}
        for cid, ns in self.names.items():
            for nm, verbs in ns:
                for k in said_at(words, nm, verbs):
                    out.setdefault(k, set()).add(cid)
        if self.lexicon:
            have = self.ctx.by_id()
            for k in range(1, len(words) + 1):
                ids = self.lexicon.get((self.ctx.id, lexicon_key(" ".join(words[:k]))))
                if ids:
                    out.setdefault(k, set()).update(i for i in ids if i in have)
        return out


@dataclass
class Decision:
    fire_at: int                                  # 0 = only at the last word
    reason: str                                   # why (or why not) early
    alternatives: dict[int, list[str]]            # word k -> other complete commands at k (prefix collisions)
    via: str = ""                                 # "name" | "lexicon" when early


def decide(text: str, gold_type: str, gold_ids: list[str], has_slots: bool, idx: ScreenIndex) -> Decision:
    words = text.split()
    n = len(words)
    have = idx.ctx.by_id()
    done = idx.complete_at(words)
    same: set[str] = set(gold_ids)
    for g in gold_ids:
        same |= idx.eq.get(g, {g})
    alts: dict[int, list[str]] = {}
    for k, ids in done.items():
        if k >= n:
            continue
        # never a final-tier alternative: acting early on an irreversible item is not offered
        other = sorted(i for i in ids - same if not have[i].slots and have[i].tier != "final")
        if other:
            alts[k] = other

    def before(k):
        return {kk: v for kk, v in alts.items() if kk < k}
    if gold_type != "candidate":
        return Decision(0, f"{gold_type} step", alts)
    if has_slots:
        return Decision(0, "slot step", alts)
    if any(have[g].tier == "final" for g in gold_ids if g in have):
        return Decision(0, "final tier", alts)
    ambiguous = False
    for k in sorted(done):
        if k >= n:
            break
        ids = done[k]
        if not ids & same:
            continue
        if ids - same:                  # complete for the gold and for something else: not this word
            ambiguous = True
            continue
        by_name = any(k in said_at(words, nm, v) for g in ids & same for nm, v in idx.names.get(g, []))
        return Decision(k, "complete command for the gold", before(k), via="name" if by_name else "lexicon")
    if ambiguous:
        return Decision(0, "ambiguous", alts)
    return Decision(0, "no complete command before the last word", alts)


def apply_step(step: Step, idx: ScreenIndex) -> tuple[Step, Decision]:
    d = decide(step.text, step.gold.type, list(step.gold.candidate_ids), bool(step.gold.slots), idx)
    tags = [t for t in step.tags if t not in ("early", "prefix-collision")]
    if d.fire_at:
        tags.append("early")
    if d.alternatives:
        tags.append("prefix-collision")
    return Step(text=step.text, context_id=step.context_id, gold=step.gold, fire_at=d.fire_at, tags=tags), d


def moment_labels(n: int, fire_at: int) -> list[str]:
    """Per word 1..n: "wait" | "act-or-wait" | "act", as schema.expand labels a candidate step."""
    f = fire_at or n
    return ["act" if k == n else ("act-or-wait" if k >= f else "wait") for k in range(1, n + 1)]


def lexicon_from_commands(cmds: list[Command]) -> Lexicon:
    return build_lexicon((c.steps[0].context_id, c.steps[0].text, c.steps[0].gold.candidate_ids,
                          bool(c.steps[0].gold.slots)) for c in cmds
                         if len(c.steps) == 1 and c.steps[0].gold.type == "candidate")


def relabel(cmds: list[Command], ctxs: dict[str, Context], lexicon: Lexicon | None = None) -> tuple[list[Command], dict, list[dict]]:
    """Apply the rule to every step. Returns the commands, a diff summary and the boundary
    alternatives (one row per prefix-collision moment)."""
    idxs = {cid: ScreenIndex.build(c, lexicon=lexicon) for cid, c in ctxs.items()}
    out: list[Command] = []
    diff: Counter = Counter()
    by_kind: Counter = Counter()
    reasons: Counter = Counter()
    alts_rows: list[dict] = []
    for cmd in cmds:
        steps = []
        for si, s in enumerate(cmd.steps):
            ns, d = apply_step(s, idxs[s.context_id])
            steps.append(ns)
            n = len(s.text.split())
            diff["steps"] += 1
            reasons[d.reason + (f" ({d.via})" if d.via else "")] += 1
            if ns.fire_at != s.fire_at:
                diff["steps_changed"] += 1
            kind = ctxs[s.context_id].by_id()[s.gold.candidate_ids[0]].kind if s.gold.type == "candidate" else s.gold.type
            before, after = moment_labels(n, s.fire_at), moment_labels(n, ns.fire_at)
            for a, b in zip(before, after):
                diff["moments"] += 1
                if s.gold.type == "candidate" and a != b:
                    diff[f"{a} -> {b}"] += 1
                    diff["moments_changed"] += 1
                    by_kind[f"{kind}: {a} -> {b}"] += 1
            for k, ids in sorted(d.alternatives.items()):
                alts_rows.append({"moment_id": f"{cmd.id}/s{si}/w{k}", "word": k,
                                  "heard": " ".join(s.text.split()[:k]), "label": after[k - 1]
                                  if s.gold.type == "candidate" else s.gold.type, "also_acceptable": ids})
                diff["prefix_collision_moments"] += 1
        out.append(Command(id=cmd.id, utterance=cmd.utterance, steps=steps, source=cmd.source, tags=list(cmd.tags)))
    summary = {**dict(diff), "by_kind": dict(sorted(by_kind.items())),
               "reasons": dict(reasons.most_common())}
    return out, summary, alts_rows
