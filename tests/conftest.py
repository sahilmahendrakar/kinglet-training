import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


@pytest.fixture(autouse=True)
def _repo(monkeypatch):
    """Paths in the tests are relative to the repository; both models read the pending words alone."""
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("KINGLET_QUERY", "heard")
