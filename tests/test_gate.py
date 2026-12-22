"""The gate decision model: its data, its loss and its training run, with a tiny random encoder."""
import json
import math
import os

import pytest
import torch

from kinglet.gate import config, data, losses
from kinglet.gate.checkpoint import build_from
from kinglet.gate.pickers import load_picker
from kinglet.gate.trainer import train
from kinglet.schema import NOT_YET, expand


def cfg(**train_over):
    c = config.load("configs/smoke/gate.yaml", ["device=cpu", "train.eval_every=10", "train.num_threads=1"])
    c["train"].update({"max_steps": 20, **train_over})
    return c


def test_shipped_config_resolves_and_typos_are_errors():
    c = config.load("configs/gate.yaml")
    assert (c["train"]["max_steps"], c["train"]["final_weight"], c["seed"]) == (8400, 3.0, 13)
    with pytest.raises(ValueError, match="unknown key"):
        config.load("configs/gate.yaml", ["train.max_stepz=5"])


def test_the_loss_accepts_any_right_answer():
    logits = torch.tensor([[2.0, 1.0, 0.0]])
    p = torch.softmax(logits, -1)[0]
    both = losses.multi_positive_nll(logits, torch.tensor([[True, True, False]]))
    assert both.item() == pytest.approx(-math.log(p[0] + p[1]), abs=1e-5)


def test_test_set_is_guarded(tmp_path):
    with pytest.raises(ValueError):
        data.guard_test_folders(["examples/train"], ["examples/train"])
    c = cfg()
    c["data"]["allow_test_context_overlap"] = False        # the example sets share their screens
    with pytest.raises(ValueError):
        data.prepare(c)


def test_split_is_by_command_and_repeatable():
    a, b = data.prepare(cfg()), data.prepare(cfg())
    ids = lambda cs: [c.id for c in cs]
    assert ids(a.train_cmds) == ids(b.train_cmds) and ids(a.dev_cmds) == ids(b.dev_cmds)
    assert a.dev_cmds and not set(ids(a.train_cmds)) & set(ids(a.dev_cmds))


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("gate") / "run")
    return out, train(cfg(max_steps=60, eval_every=20), out, log=lambda *a: None)


def test_training_learns_and_keeps_the_best_checkpoint(run):
    out, metrics = run
    rows = [json.loads(l) for l in open(os.path.join(out, "dev_metrics.jsonl"))]
    assert min(r["dev_loss"] for r in rows) < rows[0]["dev_loss"]            # step 0 is the untrained model
    assert metrics["best_value"] == pytest.approx(min(r["dev_loss"] for r in rows))


def test_saved_gate_scores_every_option(run):
    picker = load_picker("bienc", run[0])
    prepared = data.prepare(cfg())
    m = next(expand(prepared.dev_cmds[0], prepared.contexts))
    scores = picker.score(m)
    assert set(scores) == set(m.option_ids()) and NOT_YET in scores


def test_a_stopped_run_resumes_to_the_same_model(tmp_path):
    whole, parts = str(tmp_path / "whole"), str(tmp_path / "parts")
    train(cfg(), whole, log=lambda *a: None)

    def stop_before_the_last_checkpoint(line):
        if line.startswith('{"step": 20'):
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        train(cfg(), parts, log=stop_before_the_last_checkpoint)
    said = []
    train(cfg(), parts, log=said.append)
    assert any("resuming from step 10" in line for line in said)
    a, b = (build_from(os.path.join(d, "last"))[1].state_dict() for d in (whole, parts))
    assert all(torch.allclose(a[k], b[k], atol=1e-6) for k in a)
