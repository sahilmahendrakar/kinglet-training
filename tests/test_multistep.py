"""Multi-step tasks: the loop, the practice runs, the corrections (DAgger) and the rows made from them."""
import json
import os
import subprocess
import sys
from dataclasses import replace

import pytest

from kinglet.action.model import make_base_picker
from kinglet.multistep import prompt as P
from kinglet.multistep import record as R
from kinglet.multistep.dagger import DaggerChooser
from kinglet.multistep.loop import Choice, GoalLoop, KingletChooser
from kinglet.multistep.teacher import TeacherChooser, parse
from kinglet.schema import Candidate, Context, load_contexts

# The shipped multi-step config on the example data, with a word-matching shortlist instead of a trained gate.
ON_EXAMPLES = ["base=d1-tiny", "init_adapter=", "shortlist.spec=fuzzy", "when.train_moments=", "when.dev_moments=",
               "data.train=[examples/train]", "data.test=[examples/test]", "data.dev_frac=0.2", "lora.r=4",
               "train.max_steps=6", "train.eval_every=3", "train.num_threads=1"]
GOAL = "open downloads and make a new folder"
DOWNLOADS, NEW_FOLDER = "menu:go.downloads", "menu:file.new_folder"


class FakeMac:
    """Two screens: the desktop, and Downloads once it is opened. `made` = the task is complete."""

    def __init__(self):
        self.folder, self.made, self.n = "Desktop", False, 0

    def capture(self):
        self.n += 1
        return Context(f"screen{self.n}", "Finder", self.folder, candidates=[
            Candidate(DOWNLOADS, "menu", "Go > Downloads"), Candidate(NEW_FOLDER, "menu", "File > New Folder"),
            Candidate("menu:trash", "menu", "Empty Trash", tier="final"),
            Candidate("el:files", "element", f"{self.folder} files" + (", untitled folder" if self.made else ""))])

    def act(self, cand, values):
        if cand.id == DOWNLOADS:
            self.folder = "Downloads"
        elif cand.id == NEW_FOLDER and self.folder == "Downloads":
            self.made = True
        else:
            return False, "nothing happened"
        return True, ""


class Script:
    """Answers in order, then `after`."""

    def __init__(self, *answers, after=P.DONE):
        self.answers, self.after, self.last_shown = list(answers), after, []

    def choose(self, goal, history, ctx):
        self.last_shown = [c.id for c in ctx.candidates]
        return Choice(self.answers.pop(0) if self.answers else self.after, why="because")


class Expert:
    """Looks at the screen instead of counting steps."""
    last_shown: list = []

    def choose(self, goal, history, ctx):
        self.last_shown = [c.id for c in ctx.candidates]
        made = any("untitled" in c.text for c in ctx.candidates)
        return Choice(P.DONE if made else NEW_FOLDER if ctx.window_title == "Downloads" else DOWNLOADS, why="because")


def run(chooser, mac=None, **kw):
    mac = mac or FakeMac()
    return GoalLoop(mac.capture, mac.act, chooser, sleep=lambda s: None, **kw).run(GOAL), mac


def test_loop_acts_until_done():
    out, mac = run(Script(DOWNLOADS, NEW_FOLDER))
    assert out.status == "done" and out.actions == 2 and mac.made and len(out.history) == 2


def test_loop_stops_instead_of_repeating_itself():
    assert run(Script(after="el:files"))[0].status == "failed"
    mac = FakeMac()
    mac.act = lambda cand, values: (True, "")                       # "works" but changes nothing
    assert run(Script(after=DOWNLOADS), mac)[0].status == "stuck"


def test_loop_asks_before_an_irreversible_action():
    assert run(Script("menu:trash"))[0].status == "declined"


def test_teacher_reply_is_read_strictly():
    ctx = FakeMac().capture()
    reply = lambda option: {"output": {"message": {"content": [
        {"toolUse": {"name": "choose", "input": {"option": option, "reason": "r"}}}]}}}
    assert parse(reply(DOWNLOADS), ctx).answer == DOWNLOADS
    assert parse(reply("menu:made.up"), ctx).answer == P.STUCK

    class Runtime:
        def converse(self, **request):
            assert GOAL in request["messages"][0]["content"][0]["text"]
            return reply(P.DONE)
    assert TeacherChooser(Runtime(), "some-model").choose(GOAL, [], ctx).answer == P.DONE


def test_corrections_label_every_screen_the_student_reaches():
    """The student stops too early. The teacher's answer is acted on there, and kept as the label."""
    out, mac = run(DaggerChooser(Script(DOWNLOADS, after=P.DONE), Expert(), beta=0.0))
    assert out.status == "done" and mac.made
    labels = [s.choice.label for s in out.steps]
    assert [x["answer"] for x in labels] == [DOWNLOADS, NEW_FOLDER, P.DONE]
    assert [x["agree"] for x in labels] == [True, False, True]


@pytest.fixture
def practice(tmp_path):
    rec = R.Recorder(str(tmp_path / "practice"))
    for i in range(6):
        teacher_run, _ = run(Expert())
        for s in teacher_run.steps:
            s.context = replace(s.context, id=f"t{i}-{s.context.id}")
        rec.write({"id": f"task{i}", "split": "train"}, "teacher", teacher_run, {"ok": i != 0})
        corrected, _ = run(DaggerChooser(Script(DOWNLOADS), Expert(), beta=0.0))
        for s in corrected.steps:
            s.context = replace(s.context, id=f"d{i}-{s.context.id}")
        rec.write({"id": f"task{i}", "split": "test" if i == 5 else "train"}, "dagger", corrected, {"ok": False})
    return rec.folder


def test_practice_runs_become_training_rows(practice):
    eps, ctxs = R.load(practice)
    taught = R.training_rows([e for e in eps if e["chooser"] == "teacher"], ctxs)
    assert len(taught) == 5 * 3 and {r["gold"] for r in taught} == {DOWNLOADS, NEW_FOLDER, P.DONE}   # one was rejected
    corrected = R.label_rows([e for e in eps if e["chooser"] == "dagger"], ctxs)
    assert len(corrected) == 6 * 3                                        # labels count whatever became of the run


def test_rows_script_keeps_tasks_apart_and_test_tasks_out(practice, tmp_path):
    out = str(tmp_path / "rows")
    r = subprocess.run([sys.executable, "scripts/multistep_rows.py", "--runs", practice, "--out", out, "--dev-every", "3"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    train, dev = ([json.loads(l) for l in open(os.path.join(out, f))] for f in ("rows.jsonl", "dev_rows.jsonl"))
    assert train and dev and not {x["task_id"] for x in train} & {x["task_id"] for x in dev}
    assert len(train) + len(dev) == 5 * 3 + 5 * 3                          # the test task's correction is left out


def test_rows_train_the_adapter(practice, tmp_path):
    from kinglet.action import train as T
    data, out = str(tmp_path / "rows"), str(tmp_path / "run")
    subprocess.run([sys.executable, "scripts/multistep_rows.py", "--runs", practice, "--out", data, "--dev-every", "3"],
                   check=True, capture_output=True)
    over = [f"goal.rows={data}/rows.jsonl", f"goal.dev_rows={data}/dev_rows.jsonl", f"goal.contexts={data}/contexts.jsonl"]
    metrics = T.train(T.load_config("configs/multistep.yaml", ON_EXAMPLES + over), out, log=lambda *a: None)
    dev = [json.loads(l) for l in open(os.path.join(out, "dev_metrics.jsonl"))]
    assert metrics["steps_done"] == 6 and "goal_dev_top1" in dev[-1]


def test_kinglet_picks_from_a_shortlist_of_the_screen():
    class Action:
        picker = make_base_picker("d1-tiny")
    Action.picker.load()

    class Gate:
        def score(self, ctx, words):
            return {"shortlist": [c.id for c in ctx.candidates]}
    ctx = P.with_keys(next(iter(load_contexts("examples/train/contexts.jsonl").values())))
    kinglet = KingletChooser(Gate(), Action, k=3)
    choice = kinglet.choose(GOAL, [], ctx)
    assert choice.answer in set(kinglet.last_shown) | set(P.FIXED)
    menus = [i for i in kinglet.last_shown if ctx.by_id()[i].kind not in ("element", "key", "app")]
    assert len(menus) == 3 < sum(c.kind not in ("element", "key", "app") for c in ctx.candidates)
