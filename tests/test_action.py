"""The action decision model: which examples it learns from, its loss, and a LoRA run on a tiny stand-in."""
import json
import math
import os

import pytest
import torch

from kinglet.action import model as M
from kinglet.action import train as T
from kinglet.schema import HANDOFF, NONE, NOT_YET, expand, load_commands, load_contexts

COMMANDS = load_commands("examples/train/commands.jsonl")
CONTEXTS = load_contexts("examples/train/contexts.jsonl")
MOMENTS = {m.id: m for c in COMMANDS for m in expand(c, CONTEXTS)}


def cfg(**over):
    raw = {"base": "d1-tiny", "shortlist": {"spec": "fuzzy", "k": 6}, "when": {"early_act": "candidate"},
           "lora": {"r": 4, "alpha": 8},
           "data": {"train": ["examples/train"], "test": ["examples/test"], "dev_frac": 0.2,
                    "allow_test_context_overlap": True},
           "train": {"micro_batch": 4, "grad_accum": 2, "eval_every": 4, "max_steps": 8, "num_threads": 1, "lr": 1e-2}}
    for k, v in over.items():
        raw.setdefault(k, {}).update(v)
    return T.resolve(raw)


def example(m, not_yet="train"):
    picker = M.make_base_picker("d1-tiny")
    return M.build_example(picker, m, not_yet)


def answers(ex):
    return {i for ids, g in zip(ex.option_ids, ex.gold) if g for i in ids}


def test_shipped_configs_resolve_and_typos_are_errors():
    c = T.load_config("configs/action.yaml")
    assert (c["lora"]["r"], c["lora"]["alpha"], c["options"]["not_yet"], c["shortlist"]["k"]) == (16, 32, "train", 32)
    T.load_config("configs/multistep.yaml")
    with pytest.raises(ValueError, match="unknown key"):
        T.load_config("configs/action.yaml", ["lora.rank=8"])


def test_not_yet_is_an_answer_it_is_trained_on():
    first = next(m for m in MOMENTS.values() if m.word_index == 1 and m.gold_ids == [NOT_YET])
    ex = example(first)
    assert answers(ex) == {NOT_YET} and all(ex.in_loss)
    with pytest.raises(ValueError, match="no acceptable option"):           # before: nothing to learn at such a word
        M.example_loss(torch.zeros(len(ex.gold)), example(first, "mask"))


def test_acting_is_the_only_right_answer_once_the_words_are_clear():
    m = next(m for m in MOMENTS.values() if NOT_YET in m.gold_ids and len(m.gold_ids) > 1 and not m.is_final)
    assert NOT_YET in T.early_act(m, "either").gold_ids
    assert NOT_YET not in T.early_act(m, "candidate").gold_ids


def test_loss_is_the_probability_of_any_right_answer():
    m = next(m for m in MOMENTS.values() if m.is_final and len(m.gold_ids) > 1)
    ex = example(m)
    z = torch.randn(len(ex.gold))
    right = torch.softmax(z, 0)[torch.tensor(ex.gold)].sum().item()
    assert M.example_loss(z, ex).item() == pytest.approx(-math.log(right), abs=1e-5)


def test_the_gates_shortlist_always_keeps_the_answer_in_training():
    ms = [m for m in MOMENTS.values() if m.is_final and m.step_gold.type == "candidate"]
    for m, row in T.shortlist_moments(ms, "fuzzy", 2, "cpu", force_gold=True):
        assert set(m.gold_ids) & {c.id for c in m.context.candidates}
        assert {NOT_YET, HANDOFF, NONE} <= set(m.option_ids())


def test_training_changes_only_the_adapter_and_keeps_the_best(tmp_path):
    out = str(tmp_path / "run")
    metrics = T.train(cfg(), out, log=lambda *a: None)
    dev = [json.loads(l) for l in open(os.path.join(out, "dev_metrics.jsonl"))]
    assert min(r["dev_loss"] for r in dev) < dev[0]["dev_loss"]
    assert metrics["best_dev_loss"] == pytest.approx(min(r["dev_loss"] for r in dev))

    pm = M.PostTrainModel("d1-tiny")
    pm.load()
    pm.add_lora(4, 8, 0.0)
    trainable = [n for n, p in pm.model.named_parameters() if p.requires_grad]
    assert trainable and all("lora" in n for n in trainable)

    trained, base = M.load_posttrained_picker("d1-tiny", out), M.make_base_picker("d1-tiny")
    trained.load(), base.load()
    m = next(iter(MOMENTS.values()))
    a, b = trained.score(m), base.score(m)
    assert set(a) == set(m.option_ids()) and any(abs(a[i] - b[i]) > 1e-4 for i in a)


def test_a_stopped_run_resumes(tmp_path):
    out = str(tmp_path / "run")
    T.train(cfg(train={"max_steps": 4}), out, log=lambda *a: None)
    said = []
    T.train(cfg(), out, log=lambda *a: said.append(" ".join(map(str, a))))
    assert any("resum" in line for line in said)
    with pytest.raises(ValueError, match="different config"):
        T.train(cfg(lora={"r": 2, "alpha": 8}), out, log=lambda *a: None)
