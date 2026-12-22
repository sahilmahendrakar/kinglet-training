"""Qwen/Qwen3.5-4B, zero-shot letter readout. Needs a GPU.

Qwen3.5-4B is the base model of Jeff-1.0-Qwen-4B, pinned here to the base revision in
that model's jeff_config.json, so this is the "Qwen3.5-4B, zero-shot letter readout"
row of the Jeff model card: the Jeff recipe before any training.
"""
from __future__ import annotations

from ._letters import LetterLLMPicker, LETTERS


class Qwen35_4BPicker(LetterLLMPicker):
    name = "qwen3.5-4b-letters"
    gpu_only = True
    license = "apache-2.0"
    context_tokens = 262144

    def __init__(self, repo: str = "Qwen/Qwen3.5-4B", device: str = "cpu",
                 revision: str | None = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
                 max_options: int = len(LETTERS)):
        super().__init__(repo, device, revision, max_options)
