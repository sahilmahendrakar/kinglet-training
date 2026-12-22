"""All three rounds of data generation on the example screens, with a scripted stand-in for the models."""
import json
import os
import subprocess
import sys

import pytest

from kinglet.datagen import common
from kinglet.schema import expand, load_commands, load_contexts, validate


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("datagen"))
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    r = subprocess.run([sys.executable, "-m", "tests.datagen_dry_run", out], cwd=root, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    return out


@pytest.mark.parametrize("name", ["round1", "round2", "round3"])
def test_each_round_writes_a_valid_training_set(data, name):
    commands = load_commands(f"{data}/{name}/commands.jsonl")
    contexts = load_contexts(f"{data}/{name}/contexts.jsonl")
    assert len(commands) > 200 and validate(commands, contexts) == []
    assert {s.gold.type for c in commands for s in c.steps} == {"candidate", "none", "handoff"}
    assert any(len(c.steps) > 1 for c in commands)
    assert sum(1 for c in commands for _ in expand(c, contexts)) > 5 * len(commands)      # one example per word


def test_nothing_from_the_test_set_gets_in(data):
    test = {c.utterance.lower() for c in load_commands("examples/test/commands.jsonl")}
    for name in ("round1", "round2", "round3"):
        assert not test & {c.utterance.lower() for c in load_commands(f"{data}/{name}/commands.jsonl")}


def test_rows_two_checkers_disagree_with_are_dropped(data):
    """Round 3 keeps a new row only if both checkers, asked blind, give the writer's answer."""
    dropped = {r["text"] for r in map(json.loads, open(f"{data}/round3/rejects.jsonl")) if r.get("stage") == "check2"}
    assert dropped
    assert not dropped & {c.utterance for c in load_commands(f"{data}/round3/commands.jsonl")}


def test_models_come_from_the_environment(monkeypatch):
    monkeypatch.delenv("KINGLET_DATAGEN_MODELS", raising=False)
    with pytest.raises(SystemExit, match="KINGLET_DATAGEN_MODELS"):
        common.model("writer")
    monkeypatch.setenv("KINGLET_DATAGEN_MODELS", "writer=some-model, checker=another")
    assert common.model("writer") == "some-model" and common.model("checker") == "another"
