"""The labels, the thresholds and the word-by-word system, with an oracle in place of the two models."""
import math
import os

import pytest

from kinglet import boundary, confirm, end_to_end, fastpath, system
from kinglet.earliness import summary
from kinglet.schema import (HANDOFF, NONE, NOT_YET, Candidate, Command, Context, Gold, Step, expand, load_commands,
                            load_contexts, validate)
from kinglet.steps import step_infos
from kinglet.streaming import Settings, Streaming

SETS = ("examples/train", "examples/test")


def load(folder):
    return (load_commands(os.path.join(folder, "commands.jsonl")),
            load_contexts(os.path.join(folder, "contexts.jsonl")))


def load_train():
    """Without "open notes settings": there the app-name rule opens Notes first, which only the training
    set's boundary_alternatives.jsonl counts as right."""
    commands, contexts = load("examples/train")
    return [c for c in commands if c.utterance != "open notes settings"], contexts


@pytest.mark.parametrize("folder", SETS)
def test_examples_are_valid(folder):
    commands, contexts = load(folder)
    assert commands and validate(commands, contexts) == []


def screen():
    return Context("s", "Notes", "Notes", candidates=[
        Candidate("menu:pdf", "menu", "Export as PDF"), Candidate("menu:trash", "menu", "Delete Note", tier="final"),
        Candidate("app:notes", "app", "Notes"), Candidate("app:spotify", "app", "Spotify")])


def command(text, gold, fire_at=0, id="c"):
    kind = "candidate" if gold not in (NONE, HANDOFF) else {NONE: "none", HANDOFF: "handoff"}[gold]
    ids = [gold] if kind == "candidate" else []
    return Command(id, text, [Step(text, "s", Gold(kind, ids), fire_at)])


def test_one_moment_per_word_and_when_acting_is_right():
    c = command("export this to pdf for me", "menu:pdf", fire_at=4)
    got = [m.gold_ids for m in expand(c, {"s": screen()})]
    assert got[:3] == [[NOT_YET]] * 3                       # too early: waiting is the only right answer
    assert all(set(g) == {"menu:pdf", NOT_YET} for g in got[3:5])
    assert got[5] == ["menu:pdf"]                           # the last word: acting is the only right answer
    assert [m.gold_ids for m in expand(command("um thanks", NONE), {"s": screen()})] == [[NOT_YET], [NONE]]


@pytest.mark.parametrize("words,hit", [
    ("open spotify", "app:spotify"), ("okay so go to notes", "app:notes"), ("open the spotify app", "app:spotify"),
    ("open the spotify", None), ("open", None), ("open spotify settings", None), ("find spotify", None)])
def test_app_name_fast_path(words, hit):
    assert fastpath.app_hit(screen().candidates, words.split()) == hit


def test_connectives_end_a_step():
    assert boundary.connective_lag("and then play".split()) == 1
    assert boundary.connective_lag("after that play".split()) == 2
    assert boundary.connective_lag("after dinner".split()) is None
    c = Command("c", "zoom in and open notes", [Step("zoom in", "s", Gold("none"), 0),
                                                Step("and open notes", "s", Gold("candidate", ["app:notes"]), 0)])
    assert boundary.boundary_moments([c]) == {"c/s0/w2": 1}   # not after "and" itself: nothing was said yet


def row(cand, wait, best="menu:pdf", **kw):
    return {"best_cand": best, "best_cand_score": cand, "fixed": {NOT_YET: wait, NONE: 1e-7, HANDOFF: 1e-7}, **kw}


def test_decide():
    opens, closed, act = row(5.0, 6.0), row(1.0, 9.0), row(0.8, 0.1)
    kw = dict(theta=2.0, tau=0.0)
    assert system.decide(closed, act, end_here=False, **kw) == (NOT_YET, "gate", False)
    assert system.decide(opens, act, end_here=False, **kw)[0] == "menu:pdf"
    assert system.decide(opens, row(0.1, 0.8), end_here=False, **kw)[0] == NOT_YET
    assert system.decide(closed, row(0.1, 0.8), end_here=True, **kw)[0] == "menu:pdf"      # no waiting at the end
    assert system.decide(closed, row(1e-6, 0.98), end_here=True, floor=-5.0, **kw)[0] == NONE   # nearly all "not yet"


def test_irreversible_actions_ask_first():
    rows = [{"choice": "menu:trash", "ok": ok} for ok in (True, False)]
    right, wrong = confirm.apply_to_rows(rows, lambda r, c: "final")
    assert right["ok"] and right["gate"] == "confirmed"
    assert not wrong["ok"] and wrong["choice"] == confirm.CAUGHT


class Oracle:
    """Knows the labels: scores the right action high from the first word where it is right. `delay` holds
    it back to the last word."""

    def __init__(self, commands, contexts, delay=False):
        self.gold = {}
        for c in commands:
            for m in expand(c, contexts):
                gold = [g for g in m.gold_ids if g != NOT_YET]
                self.gold[(m.context.id, m.pending)] = gold[0] if gold and not (delay and not m.is_final) else NOT_YET
        self.calls = 0

    def score(self, context, pending, *shortlist):
        self.calls += 1
        gold = self.gold.get((context.id, pending), NOT_YET)
        fixed = {s: 0.9 if s == gold else 0.01 for s in (NOT_YET, NONE, HANDOFF)}
        cand = gold if gold not in fixed else context.candidates[0].id
        return {"best_cand": cand, "best_cand_score": 0.9 if cand == gold else 0.001, "fixed": fixed,
                "shortlist": [c.id for c in context.candidates][:16]}


def test_a_system_that_knows_the_answers_gets_every_command_right():
    commands, contexts = load_train()
    settings = Settings(theta=0.5, tau=0.0, floor=-3.0, options=16)
    early, per = end_to_end.evaluate(Oracle(commands, contexts), Oracle(commands, contexts), settings, commands, contexts)
    assert early["success"] + early["unknown"] == len(commands), {k: v for k, v in per.items() if v["outcome"] == "failure"}
    late, _ = end_to_end.evaluate(Oracle(commands, contexts, delay=True), Oracle(commands, contexts, delay=True), settings,
                                  commands, contexts)
    key = "acted_before_the_last_word_right"
    assert early["candidate_steps"][key] > late["candidate_steps"][key]
    assert early["candidate_steps"]["acted_before_the_pause_wrong"] == 0


def test_acts_mid_sentence_and_hears_the_rest_as_a_new_step():
    c, ctx = command("export this to pdf for me", "menu:pdf", fire_at=4), {"s": screen()}
    gate, action = Oracle([c], ctx), Oracle([c], ctx)
    k = Streaming(gate, action, Settings(theta=0.5, tau=0.0, floor=-3.0, options=16))
    k.begin(ctx["s"])
    said = [[d.answer for d in k.hear(w)] for w in "export this to pdf".split()]
    assert said == [[NOT_YET], [NOT_YET], [NOT_YET], ["menu:pdf"]]
    assert action.calls == 1                                 # the gate kept the larger model asleep until then
    out = end_to_end.run_command(k, c, ctx)
    assert out["outcome"] == "success" and out["fires"][0]["word"] == 4 and out["leftovers"][-1]["answer"] == NONE


def decision_rows(commands, contexts):
    """Gate and action rows of every moment: the action model is unsure one word early, on one command in five."""
    small, big = [], []
    for i, c in enumerate(commands):
        for m in expand(c, contexts):
            acts = any(g not in (NOT_YET, NONE, HANDOFF) for g in m.gold_ids)
            base = {"id": m.id, "command_id": c.id, "step_index": m.step_index, "word_index": m.word_index,
                    "final": m.is_final, "gold": m.gold_ids}
            gold = next((g for g in m.gold_ids if g != NOT_YET), None)
            best = gold if acts else m.context.candidates[0].id
            small.append({**base, **row(5.0 if acts else 1.0, 6.0, best)})
            p = 0.8 if acts else 0.6 if i % 5 == 0 else 0.05
            fixed = {NOT_YET: 1 - p, NONE: 0.0, HANDOFF: 0.0}
            if gold in (NONE, HANDOFF):
                p, fixed = 0.02, {**fixed, NOT_YET: 0.03, gold: 0.95}
            big.append({**base, "best_cand": best, "best_cand_score": p, "fixed": fixed})
    return small, big


def test_thresholds_are_fitted_to_a_budget_of_wrong_actions():
    commands, contexts = load_train()
    small, big = decision_rows(commands, contexts)
    steps = step_infos(commands, contexts)
    theta = system.fit_theta(small, 0.95)
    assert theta == 1.0 and system.gate_stats(small, theta)["recall"] == 1.0
    sweep = system.sweep_tau(small, big, steps, theta=math.inf)
    careful, loose = system.pick_tau(sweep, 0.0), system.pick_tau(sweep, 1.0)
    assert system.wrong_own(careful[1]) == 0 and careful[0] >= loose[0]
    assert careful[1]["own_right"] > 0
    own = system.rows(small, big, steps, theta=theta, tau=careful[0], own=True)
    assert summary(own)["own_wrong"] == 0
    full = system.score(small, big, commands, contexts, theta=theta, tau=careful[0], floor=None)
    assert full["before_any_end_signal"]["own_right"] >= careful[1]["own_right"]     # plus the app-name rule
