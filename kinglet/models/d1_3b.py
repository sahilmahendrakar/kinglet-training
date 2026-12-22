"""LiquidAI/d1-3B: 3.1B decision model on LFM2.5-VL-3B. Needs a GPU.

Input, built by the model's own code: a chat turn with the state, "QUESTION:", the
question, "Options:" with one line per option ("A <text>", codes A..Z, then 00..99 past
26 options), "Reply with the option code only."; the answer is a softmax over the
option-code tokens at the first assistant position.
"""
from __future__ import annotations

from ._d1 import D1Picker


class D1ThreeBPicker(D1Picker):
    name = "d1-3b"
    gpu_only = True
    gpu_dtype = "bfloat16"          # as the model card loads it off-CPU
    context_tokens = 32768
    criteria_style = "description"

    def __init__(self, repo: str = "LiquidAI/d1-3B", device: str = "cpu",
                 revision: str | None = "05b80faf55536582ad5ffb2da7456f6a653acf71",
                 max_options: int | None = None):
        super().__init__(repo, device, revision, max_options)
