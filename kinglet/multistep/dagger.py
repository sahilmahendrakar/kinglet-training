"""Practice runs that correct Kinglet (DAgger): Kinglet does the task, the teacher labels every screen.

Imitating the teacher's own runs only shows screens the teacher reaches. Here Kinglet acts, makes its own
mistakes, and the teacher's answer on each screen it gets to is kept as that step's label
(kinglet.multistep.record.label_rows turns them into training rows).
"""
from __future__ import annotations

import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

from ..schema import Context
from . import prompt as P
from .loop import Choice


class DaggerChooser:
    """Both answer every screen. Kinglet's answer is acted on, except with probability `beta`, and whenever
    Kinglet would end the run (done or stuck) and the teacher disagrees: then the teacher's answer is acted
    on, so the run goes on past the mistake."""

    def __init__(self, student, teacher, beta: float = 0.3, seed: int = 0):
        self.student, self.teacher, self.beta = student, teacher, beta
        self.rng = random.Random(seed)
        self.last_shown: list[str] = []

    def choose(self, goal: str, history: list[str], ctx: Context) -> Choice:
        with ThreadPoolExecutor(2) as ex:
            fs = ex.submit(self.student.choose, goal, history, ctx)
            ft = ex.submit(self.teacher.choose, goal, history, ctx)
            s, t = fs.result(), ft.result()
        self.last_shown = list(self.student.last_shown)
        label = {"answer": t.answer, "values": t.values, "why": t.why, "student": s.answer, "student_p": s.p,
                 "agree": s.answer == t.answer}
        ends = s.answer in (P.DONE, P.STUCK) and t.answer != s.answer
        act = t if ends or self.rng.random() < self.beta else s
        return replace(act, label=label, ms=s.ms + t.ms)
