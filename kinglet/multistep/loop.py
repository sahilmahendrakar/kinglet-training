"""One practice run: read the screen, pick the next step toward the goal, act, repeat.

    loop = GoalLoop(capture, act, chooser)
    outcome = loop.run("turn on dark mode")

`capture() -> Context` reads the screen and `act(candidate, values) -> (ok, reason)` performs an action.
Both belong to the machine the tasks run on and are not part of this repository: OpenDive has them for a
Mac (https://github.com/sahilmahendrakar/opendive), and the tests use a pretend screen.

The chooser is the teacher (kinglet.multistep.teacher), Kinglet (`KingletChooser`) or both
(kinglet.multistep.dagger). They pick from the same options, so a run records only actions Kinglet can take.

A run ends when the chooser says done or stuck, at `max_steps` actions or `max_seconds`, after two failed
actions in a row, or when the same action is picked again on a screen that did not change. Actions that
can't be undone (tier "final") go through `ask` first, which says no unless you pass your own.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, replace

from ..schema import Candidate, Context
from . import prompt as P


@dataclass
class Choice:
    answer: str                       # candidate id, or P.WAIT / P.STUCK / P.DONE
    values: dict | None = None        # text for an action that takes it (None: `act` finds it in the goal)
    p: float | None = None            # the chooser's probability of its answer
    ms: float = 0.0
    who: str = ""                     # "kinglet" | "teacher"
    why: str = ""                     # the teacher's one-line reason
    label: dict | None = None         # DaggerChooser: the teacher's answer on this screen


@dataclass
class Step:
    context: Context                  # the screen the choice was made on, with the extra options
    shown: list[str]                  # candidate ids the chooser was shown, in screen order
    history: list[str]                # history before this step (what the chooser read)
    choice: Choice
    status: str = ""                  # ok | failed | wait | done | stuck | declined
    reason: str = ""


@dataclass
class Outcome:
    goal: str
    status: str                       # done | stuck | failed | declined | limit
    steps: list[Step]
    history: list[str]
    seconds: float
    text: str = ""

    @property
    def actions(self) -> int:
        return sum(1 for s in self.steps if not s.choice.answer.startswith("@"))


def _signature(ctx: Context) -> tuple:
    return tuple(c.render() for c in ctx.candidates if c.kind in ("element", "menu"))


class GoalLoop:
    def __init__(self, capture, act, chooser, *, ask=lambda candidate: False, runnable=None, max_steps: int = 12,
                 max_seconds: float = 90.0, max_waits: int = 3, settle_s: float = 0.6, sleep=time.sleep,
                 clock=time.monotonic):
        self.capture, self.act, self.chooser, self.ask, self.runnable = capture, act, chooser, ask, runnable
        self.max_steps, self.max_seconds, self.max_waits = max_steps, max_seconds, max_waits
        self.settle_s, self.sleep, self.clock = settle_s, sleep, clock

    def run(self, goal: str) -> Outcome:
        t0 = self.clock()
        history: list[str] = []
        steps: list[Step] = []
        waits = fails = 0
        last = None                                       # (answer, screen) of the last action that worked

        def end(status: str, text: str = "") -> Outcome:
            return Outcome(goal, status, steps, history, round(self.clock() - t0, 3), text)

        while True:
            if sum(1 for s in steps if not s.choice.answer.startswith("@")) >= self.max_steps:
                return end("limit", f"{self.max_steps} steps")
            if self.clock() - t0 > self.max_seconds:
                return end("limit", f"{self.max_seconds:.0f} s")
            ctx = P.with_keys(self.capture(), self.runnable)
            choice = self.chooser.choose(goal, history, ctx)
            step = Step(ctx, list(self.chooser.last_shown), list(history), choice)
            steps.append(step)
            if choice.answer == P.DONE:
                step.status = "done"
                return end("done", choice.why)
            if choice.answer == P.STUCK:
                step.status = "stuck"
                return end("stuck", choice.why)
            if choice.answer == P.WAIT:
                step.status = "wait"
                waits += 1
                if waits > self.max_waits:
                    return end("stuck", "the screen kept changing")
                self.sleep(self.settle_s)
                continue
            waits = 0
            cand = ctx.by_id()[choice.answer]
            here = (choice.answer, _signature(ctx))
            if last == here:
                step.status = "stuck"
                return end("stuck", f"repeated {cand.render()!r} on an unchanged screen")
            if cand.tier == "final" and not self.ask(cand):
                step.status = "declined"
                return end("declined", f"not confirmed: {cand.render()}")
            ok, step.reason = self.act(cand, choice.values)
            step.status = "ok" if ok else "failed"
            line = P.step_text(cand, choice.values)
            if ok:
                fails, last = 0, here
                history.append(line)
            else:                                         # the chooser sees the failure and gets one more look
                fails, last = fails + 1, None
                history.append(f"failed: {line} ({step.reason})")
                if fails >= 2:
                    return end("failed", step.reason)
            self.sleep(self.settle_s)


# ---------------------------------------------------------------- Kinglet as the chooser

def adapter_thinks(path: str | None) -> bool:
    """An adapter trained with goal.thought (its saved config.yaml says so)."""
    if not path or not os.path.exists(os.path.join(path, "config.yaml")):
        return False
    import yaml
    with open(os.path.join(path, "config.yaml")) as f:
        cfg = yaml.safe_load(f) or {}
    return bool((cfg.get("goal") or {}).get("thought"))


def write_thought(model, prompt: str, max_new: int = 32) -> str:
    """The action model reading left to right (greedy) after a thought prompt: one line, cleaned."""
    import torch
    tok = model.engine.tokenizer
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids[:, -1536:].to(model.device)
    stop = [tok.encode("\n", add_special_tokens=False)[-1]]
    if tok.eos_token_id is not None:
        stop.append(tok.eos_token_id)
    with torch.no_grad():
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new,
                             do_sample=False, eos_token_id=stop)
    return P.clean_thought(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).split("\n")[0])


class KingletChooser:
    """The gate cuts the list, the action model answers the goal question over what is left.

    Shown: the on-screen elements and keys (a goal's next click is usually one of them), every app, and the
    gate's top `k` of the rest for the goal's words. Past `max_shown` elements (a long open menu) the
    remaining ones are ranked with the rest.

    gate: kinglet.loaded.GateModel (None shows everything). action: kinglet.loaded.ActionModel with the
    multi-step adapter. think: write a one-line thought before each pick after the first
    (`adapter_thinks(path)`)."""

    def __init__(self, gate, action, *, k: int = 24, max_shown: int = 64, think: bool = False):
        self.gate, self.model = gate, action.picker.model
        self.k, self.max_shown, self.think = k, max_shown, think
        self.last_shown: list[str] = []

    def shortlist(self, goal: str, ctx: Context) -> list[str]:
        front = [c.id for c in ctx.candidates if c.kind in ("element", "key")]
        keep = set(front[:self.max_shown]) | {c.id for c in ctx.candidates if c.kind == "app"}
        rest: list[Candidate] = [c for c in ctx.candidates if c.id not in keep]
        if self.gate is None or not rest:
            keep |= {c.id for c in rest}
        else:
            keep |= set(self.gate.score(replace(ctx, candidates=rest), goal)["shortlist"][:self.k])
        return [c.id for c in ctx.candidates if c.id in keep]

    def choose(self, goal: str, history: list[str], ctx: Context) -> Choice:
        t = time.perf_counter()
        self.last_shown = self.shortlist(goal, ctx)
        keep = set(self.last_shown)
        state, question, opts = P.request(goal, history, replace(ctx, candidates=[c for c in ctx.candidates
                                                                                  if c.id in keep]))
        thought = ""
        if self.think and history:
            thought = write_thought(self.model, P.thought_prompt(state, list(question["criteria"])))
            state = P.with_thought(state, thought)
        out = self.model.system_one_batch([(state, {"pick": question})])[0]
        scores = P.scores_from(out["answers"]["pick"]["probabilities"], opts)
        best = max(scores, key=lambda i: scores[i])
        return Choice(best, None, scores[best], round((time.perf_counter() - t) * 1000, 1), "kinglet", thought)
