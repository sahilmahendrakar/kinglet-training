"""Scoring. One Decision per Moment in, one report dict out."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import statistics

from .schema import Moment, NOT_YET, SPECIALS


@dataclass
class Decision:
    moment: Moment
    choice: str          # option id with the top score
    seconds: float       # wall time of the picker call
    margin: float = 0.0  # top score minus runner-up
    detail: dict | None = None               # evaluate.score_detail: best candidate, fixed-answer scores, gold rank
    shortlist_has_gold: bool | None = None   # None: no candidate is gold at this moment

    @property
    def correct(self) -> bool:
        return self.choice in self.moment.gold_ids

    @property
    def fired(self) -> bool:
        return self.choice not in SPECIALS


def _rate(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def _pct(xs: list[float], p: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    i = min(len(xs) - 1, max(0, round(p * (len(xs) - 1))))
    return round(xs[i] * 1000, 2)


def report(decisions: list[Decision]) -> dict:
    """Headline numbers.

    step_right_first_time  at the last word of a step, the top answer is right.
                           
    wrong_fire_rate        share of "should wait" instants where the picker acted
                           on something that is not this step's answer. These
                           are the actions a person would have to undo.
    command_success        every step right at its last word AND no wrong fire
                           at any earlier instant of that command.
    early_right_rate       share of steps (without text slots) answered
                           correctly before their last word, and how many words
                           early on average.
    """
    by_cmd: dict[str, list[Decision]] = defaultdict(list)
    for d in decisions:
        by_cmd[d.moment.command_id].append(d)

    finals = [d for d in decisions if d.moment.is_final]
    waits = [d for d in decisions if not d.moment.is_final and NOT_YET in d.moment.gold_ids]
    wrong_fires = [d for d in waits if d.fired and not d.correct]

    by_type: dict[str, list[Decision]] = defaultdict(list)
    for d in finals:
        by_type[d.moment.step_gold.type].append(d)

    by_tag: dict[str, list[Decision]] = defaultdict(list)
    for d in finals:
        for t in d.moment.tags:
            by_tag[t].append(d)

    # confusion at the last word: what did it pick when it was wrong
    confusion: dict[str, int] = defaultdict(int)
    for d in finals:
        if not d.correct:
            got = d.choice if d.choice in SPECIALS else "wrong_candidate"
            confusion[f"{d.moment.step_gold.type}->{got}"] += 1

    cmd_ok = 0
    for ds in by_cmd.values():
        ok = all(d.correct for d in ds if d.moment.is_final)
        ok = ok and not any(d.fired and not d.correct for d in ds if not d.moment.is_final)
        cmd_ok += ok

    # earliness on steps that may act early (no slots, candidate gold)
    steps: dict[tuple[str, int], list[Decision]] = defaultdict(list)
    for d in decisions:
        steps[(d.moment.command_id, d.moment.step_index)].append(d)
    early_n = early_hit = 0
    words_early: list[int] = []
    for ds in steps.values():
        g = ds[0].moment.step_gold
        if g.type != "candidate" or g.slots or ds[0].moment.n_words < 2:
            continue
        early_n += 1
        ds = sorted(ds, key=lambda d: d.moment.word_index)
        first = next((d for d in ds if d.fired), None)
        if first and first.correct and not first.moment.is_final:
            early_hit += 1
            words_early.append(first.moment.n_words - first.moment.word_index)

    secs = [d.seconds for d in decisions]
    return {
        "n_commands": len(by_cmd),
        "n_steps": len(finals),
        "n_moments": len(decisions),
        "step_right_first_time": _rate(sum(d.correct for d in finals), len(finals)),
        "command_success": _rate(cmd_ok, len(by_cmd)),
        "wrong_fire_rate": _rate(len(wrong_fires), len(waits)),
        "moment_accuracy": _rate(sum(d.correct for d in decisions), len(decisions)),
        "early_right_rate": _rate(early_hit, early_n),
        "mean_words_early": round(statistics.mean(words_early), 2) if words_early else None,
        "final_by_gold_type": {k: {"n": len(v), "acc": _rate(sum(d.correct for d in v), len(v))}
                               for k, v in sorted(by_type.items())},
        "final_by_tag": {k: {"n": len(v), "acc": _rate(sum(d.correct for d in v), len(v))}
                         for k, v in sorted(by_tag.items())},
        "final_errors": dict(sorted(confusion.items(), key=lambda kv: -kv[1])),
        "latency_ms": {"p50": _pct(secs, 0.5), "p95": _pct(secs, 0.95),
                       "mean": round(statistics.mean(secs) * 1000, 2) if secs else None},
        "mean_options": round(statistics.mean(len(d.moment.option_ids()) for d in decisions), 1)
                        if decisions else None,
    }


# ---------------------------------------------------------------- latency by list size

OPTION_BUCKETS = ((1, 16), (17, 32), (33, 48), (49, 64), (65, 96), (97, 128), (129, 10**9))


def bucket_label(n: int) -> str:
    for lo, hi in OPTION_BUCKETS:
        if lo <= n <= hi:
            return f"{lo}-{hi}" if hi < 10**9 else f"{lo}+"
    return "0"


def latency_by_options(decisions: list[Decision]) -> dict:
    """p50 / p95 picker time (ms) per bucket of options shown (candidates + 3 fixed answers)."""
    by: dict[str, list[float]] = defaultdict(list)
    for d in decisions:
        by[bucket_label(len(d.moment.option_ids()))].append(d.seconds)
    order = [bucket_label(lo) for lo, _ in OPTION_BUCKETS]
    return {k: {"n": len(by[k]), "p50": _pct(by[k], 0.5), "p95": _pct(by[k], 0.95)}
            for k in order if by.get(k)}
