"""The training data of both models: folders in, augmented batches out.

* load and combine training folders (each validated with schema.validate);
* refuse test folders and, unless allowed, screens that occur in a test set;
* deterministic train/dev split by command (optionally holding out whole contexts);
* leakage report: train utterances / step texts that also occur in the test sets;
* the batch plan: moments grouped by context, so a screen's options are encoded once
  per group, and the per-group augmentation (candidate dropout + shuffle, never gold).
"""
from __future__ import annotations

import dataclasses
import hashlib
import os
import random
import re
from collections import defaultdict
from dataclasses import dataclass, field

from ..schema import (Command, Context, Moment, SPECIALS, expand, load_commands, load_contexts,
                      validate)


# ---------------------------------------------------------------- loading

@dataclass
class Corpus:
    contexts: dict[str, Context]
    commands: list[Command]
    folders: list[str]


def load_folder(folder: str) -> Corpus:
    ctx = load_contexts(os.path.join(folder, "contexts.jsonl"))
    cmds = load_commands(os.path.join(folder, "commands.jsonl"))
    errs = validate(cmds, ctx)
    if errs:
        raise ValueError(f"{folder}: {len(errs)} validation problems, first: " + "; ".join(errs[:5]))
    return Corpus(ctx, cmds, [folder])


def combine(corpora: list[Corpus]) -> Corpus:
    """Union of several folders. Duplicate context or command ids are an error, not merged."""
    ctx: dict[str, Context] = {}
    cmds: list[Command] = []
    seen_cmd: dict[str, str] = {}
    folders: list[str] = []
    for c in corpora:
        f = c.folders[0] if c.folders else "?"
        for k, v in c.contexts.items():
            if k in ctx:
                raise ValueError(f"context id {k!r} occurs in two training folders (second: {f})")
            ctx[k] = v
        for cmd in c.commands:
            if cmd.id in seen_cmd:
                raise ValueError(f"command id {cmd.id!r} occurs in {seen_cmd[cmd.id]} and {f}")
            seen_cmd[cmd.id] = f
            cmds.append(cmd)
        folders += c.folders
    return Corpus(ctx, cmds, folders)


def _same_path(a: str, b: str) -> bool:
    ra, rb = os.path.realpath(a), os.path.realpath(b)
    return ra == rb or ra.startswith(rb + os.sep) or rb.startswith(ra + os.sep)


def guard_test_folders(train: list[str], test: list[str]) -> None:
    """Refuse to train on a folder that the config lists as test (or one inside / around it)."""
    if not train:
        raise ValueError("config data.train is empty")
    for t in train:
        for s in test:
            if _same_path(t, s):
                raise ValueError(f"refusing to train on {t!r}: it is listed as a test set ({s!r}) "
                                 f"in data.test")


def guard_test_contexts(train: Corpus, tests: list[Corpus], allow: bool) -> list[str]:
    """Context ids shared with a test set. Error unless explicitly allowed."""
    test_ids = {k for t in tests for k in t.contexts}
    shared = sorted(set(train.contexts) & test_ids)
    if shared and not allow:
        raise ValueError(f"{len(shared)} training contexts are test screens (e.g. {shared[:3]}); "
                         f"set data.allow_test_context_overlap: true only if that is intended")
    return shared


# ---------------------------------------------------------------- split

def _h(seed: int, key: str) -> str:
    return hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()


def split(commands: list[Command], contexts: dict[str, Context], dev_frac: float, seed: int,
          dev_context_frac: float = 0.0, dev_contexts: list[str] | None = None
          ) -> tuple[list[Command], list[Command], list[str]]:
    """Deterministic split by command. Returns (train, dev, held-out context ids).

    Order is by sha256(seed:id), so the assignment of a command does not depend on file
    order or on which other commands exist. Held-out contexts: every command with a step on
    one of them goes to dev, so no training moment ever runs on a held-out screen.
    """
    if not 0.0 <= dev_frac < 1.0 or not 0.0 <= dev_context_frac < 1.0:
        raise ValueError("dev_frac and dev_context_frac must be in [0, 1)")
    held = set(dev_contexts or [])
    unknown = held - set(contexts)
    if unknown:
        raise ValueError(f"data.dev_contexts names unknown contexts {sorted(unknown)}")
    if dev_context_frac > 0:
        order = sorted(contexts, key=lambda k: _h(seed, "ctx:" + k))
        held |= set(order[: max(1, round(dev_context_frac * len(order)))])
    dev_ids = {c.id for c in commands if any(s.context_id in held for s in c.steps)}
    rest = sorted((c for c in commands if c.id not in dev_ids), key=lambda c: _h(seed, c.id))
    n_dev = round(dev_frac * len(commands)) - len(dev_ids)
    dev_ids |= {c.id for c in rest[: max(0, n_dev)]}
    train = [c for c in commands if c.id not in dev_ids]
    dev = [c for c in commands if c.id in dev_ids]
    return train, dev, sorted(held)


def subsample(commands: list[Command], n: int, seed: int) -> list[Command]:
    """At most `n` commands, stratified by the screen of each command's first step.

    Each screen keeps a share proportional to its size (largest remainder, ties by screen
    id), at least one command per screen when n allows; within a screen the commands are
    taken in a fixed sha256(seed:sub:id) order, so with the same seed a smaller sample is
    contained in a larger one wherever the screen's quota does not shrink (the usual case;
    largest-remainder rounding can move one command between screens). Returned in input order.
    n <= 0 or n >= len(commands): all commands.
    """
    if n <= 0 or n >= len(commands):
        return list(commands)
    by: dict[str, list[Command]] = defaultdict(list)
    for c in commands:
        by[c.steps[0].context_id].append(c)
    total = len(commands)
    exact = {k: n * len(v) / total for k, v in by.items()}
    quota = {k: int(x) for k, x in exact.items()}
    for k in sorted(by, key=lambda k: (-(exact[k] - quota[k]), k))[: n - sum(quota.values())]:
        quota[k] += 1
    if n >= len(by):                    # every screen keeps at least one command
        for k in sorted(by):
            if quota[k] == 0:
                donor = max(sorted(by), key=lambda j: quota[j])
                quota[donor] -= 1
                quota[k] = 1
    keep = set()
    for k, v in by.items():
        order = sorted(v, key=lambda c: _h(seed, "sub:" + c.id))
        keep |= {c.id for c in order[: quota[k]]}
    return [c for c in commands if c.id in keep]


# ---------------------------------------------------------------- leakage

_TOK = re.compile(r"[a-z0-9']+")


def _norm_text(s: str) -> str:
    return " ".join(_TOK.findall(s.lower()))


def _tokset(s: str) -> frozenset[str]:
    return frozenset(_TOK.findall(s.lower()))


def leakage_report(train: list[Command], test: list[Command], threshold: float = 0.8,
                   max_examples: int = 50) -> dict:
    """Train texts (utterances and step texts) that also occur in a test set.

    exact: same text after lower-casing and dropping punctuation.
    near:  token-set Jaccard >= threshold (and not exact). Uses an inverted index, so it is
           exact (no sampling) and fast enough for ~1e5 training texts against a few hundred.
    """
    def texts(cmds):
        out = []
        for c in cmds:
            out.append(("utterance", c.id, c.utterance))
            if len(c.steps) > 1:
                out += [("step", f"{c.id}/s{i}", s.text) for i, s in enumerate(c.steps)]
        return out

    test_t = texts(test)
    exact_idx = defaultdict(list)
    for kind, tid, t in test_t:
        exact_idx[_norm_text(t)].append(tid)
    sets = [_tokset(t) for _, _, t in test_t]
    inv = defaultdict(list)
    for j, s in enumerate(sets):
        for w in s:
            inv[w].append(j)
    exact, near = [], []
    for kind, cid, t in texts(train):
        hit = exact_idx.get(_norm_text(t))
        if hit:
            exact.append({"kind": kind, "train": cid, "text": t, "test": hit[:5]})
            continue
        q = _tokset(t)
        shared = defaultdict(int)
        for w in q:
            for j in inv.get(w, ()):
                shared[j] += 1
        best = None
        for j, k in shared.items():
            jac = k / (len(q) + len(sets[j]) - k)
            if jac >= threshold and (best is None or jac > best[0]):
                best = (jac, j)
        if best:
            near.append({"kind": kind, "train": cid, "text": t, "test": test_t[best[1]][1],
                         "test_text": test_t[best[1]][2], "jaccard": round(best[0], 3)})
    n_utt = sum(1 for c in train)
    return {"threshold": threshold, "n_train_commands": n_utt, "n_test_texts": len(test_t),
            "exact": len(exact), "near": len(near),
            "exact_utterances": sum(1 for e in exact if e["kind"] == "utterance"),
            "near_utterances": sum(1 for e in near if e["kind"] == "utterance"),
            "exact_examples": exact[:max_examples], "near_examples": near[:max_examples]}


# ---------------------------------------------------------------- prepared data

@dataclass
class Prepared:
    contexts: dict[str, Context]
    train_cmds: list[Command]
    dev_cmds: list[Command]
    train_moments: list[Moment]
    dev_moments: list[Moment]
    held_contexts: list[str]
    leakage: dict
    test_context_overlap: list[str]
    folders: list[str]


def prepare(cfg: dict) -> Prepared:
    d = cfg["data"]
    guard_test_folders(d["train"], d["test"])
    corpus = combine([load_folder(f) for f in d["train"]])
    tests = [load_folder(f) for f in d["test"] if os.path.exists(os.path.join(f, "commands.jsonl"))]
    missing = [f for f in d["test"] if not os.path.exists(os.path.join(f, "commands.jsonl"))]
    if missing:
        raise ValueError(f"data.test folders not found: {missing}")
    overlap = guard_test_contexts(corpus, tests, d["allow_test_context_overlap"])
    train, dev, held = split(corpus.commands, corpus.contexts, d["dev_frac"], d["split_seed"],
                             d["dev_context_frac"], d["dev_contexts"])
    train = subsample(train, d["max_train_commands"], d["split_seed"])   # dev is unchanged
    if not train:
        raise ValueError("training split is empty")
    leak = leakage_report(train, [c for t in tests for c in t.commands], d["near_dup_threshold"])
    tm = [m for c in train for m in expand(c, corpus.contexts)]
    dm = [m for c in dev for m in expand(c, corpus.contexts)]
    return Prepared(corpus.contexts, train, dev, tm, dm, held, leak, overlap, corpus.folders)


# ---------------------------------------------------------------- batching

@dataclass
class Group:
    """One screen and some of its moments. Options are encoded once per group."""
    context_id: str
    moment_idx: list[int]


@dataclass
class View:
    """What a model sees for one group after augmentation."""
    context: Context                      # candidates possibly dropped / shuffled, state possibly reduced
    moments: list[Moment]                 # moments re-pointed at `context`
    option_ids: list[str] = field(default_factory=list)   # candidates in order, then SPECIALS


class BatchPlan:
    """Deterministic batches: step -> list of Groups. Same seed, same batches, also after resume.

    Each epoch: the moments of each context are shuffled and cut into groups of
    `moments_per_context`; the groups are shuffled and packed `contexts_per_batch` at a time.
    The number of batches per epoch depends only on the counts, so step -> (epoch, index)
    needs no state.
    """
    def __init__(self, moments: list[Moment], moments_per_context: int, contexts_per_batch: int,
                 seed: int, shuffle: bool = True):
        if moments_per_context < 1 or contexts_per_batch < 1:
            raise ValueError("moments_per_context and contexts_per_batch must be >= 1")
        self.moments, self.mpc, self.cpb, self.seed, self.shuffle = (
            moments, moments_per_context, contexts_per_batch, seed, shuffle)
        self.by_ctx: dict[str, list[int]] = defaultdict(list)
        for i, m in enumerate(moments):
            self.by_ctx[m.context.id].append(i)
        n_groups = sum(-(-len(v) // self.mpc) for v in self.by_ctx.values())
        self.batches_per_epoch = -(-n_groups // self.cpb)
        self._cache: tuple[int, list[list[Group]]] | None = None

    def epoch(self, e: int) -> list[list[Group]]:
        if self._cache and self._cache[0] == e:
            return self._cache[1]
        rng = random.Random(f"{self.seed}/epoch/{e}")
        groups = []
        for cid in sorted(self.by_ctx):
            idx = list(self.by_ctx[cid])
            if self.shuffle:
                rng.shuffle(idx)
            groups += [Group(cid, idx[i:i + self.mpc]) for i in range(0, len(idx), self.mpc)]
        if self.shuffle:
            rng.shuffle(groups)
        batches = [groups[i:i + self.cpb] for i in range(0, len(groups), self.cpb)]
        assert len(batches) == self.batches_per_epoch
        self._cache = (e, batches)
        return batches

    def batch(self, step: int) -> list[Group]:
        e, i = divmod(step, self.batches_per_epoch)
        return self.epoch(e)[i]

    def all_batches(self) -> list[list[Group]]:
        return self.epoch(0)


def gold_candidate_ids(moments: list[Moment]) -> set[str]:
    return {g for m in moments for g in m.gold_ids if g not in SPECIALS}


def make_view(ctx: Context, moments: list[Moment], rng: random.Random | None, aug: dict | None) -> View:
    """Augment one group: drop non-gold candidates, shuffle, maybe thin the state line.

    Gold candidates of every moment in the group are always kept. With rng=None or
    augmentation disabled the context is returned unchanged.
    """
    for m in moments:
        if m.context.id != ctx.id:
            raise ValueError(f"moment {m.id} is not on context {ctx.id}")
    cands = list(ctx.candidates)
    gold = gold_candidate_ids(moments)
    have = {c.id for c in cands}
    lost = gold - have
    if lost:
        raise ValueError(f"gold {sorted(lost)[:3]} not among the candidates of {ctx.id}")
    new_ctx = ctx
    if rng is not None and aug and aug.get("enabled"):
        keep_p = rng.uniform(aug["candidate_keep_min"], 1.0)
        cands = [c for c in cands if c.id in gold or rng.random() < keep_p]
        if aug.get("shuffle"):
            rng.shuffle(cands)
        win, foc = ctx.window_title, ctx.focused
        p = aug.get("state_drop_window_p", 0.0)
        if p and rng.random() < p:
            win = ""
        if p and rng.random() < p:
            foc = ""
        new_ctx = dataclasses.replace(ctx, candidates=cands, window_title=win, focused=foc)
    ms = [dataclasses.replace(m, context=new_ctx) for m in moments]
    return View(new_ctx, ms, [c.id for c in new_ctx.candidates] + list(SPECIALS))


def gold_mask_rows(view: View) -> list[list[bool]]:
    """Per moment, one bool per option of the view (candidates in view order, then SPECIALS)."""
    rows = []
    for m in view.moments:
        g = set(m.gold_ids)
        row = [o in g for o in view.option_ids]
        if not any(row):
            raise ValueError(f"moment {m.id}: no acceptable option is in the view")
        rows.append(row)
    return rows
