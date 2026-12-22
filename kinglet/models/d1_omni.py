"""LiquidAI/d1-omni-600M: 587M decision model on a bidirectional LFM2.5 encoder.

Input, built by the model's own code: <bos> <state> state <q> question, then per option
<opt> <mask> text </opt>, then <decide>; every option is scored at its <mask>.
The option block gets about 24 tokens per option, so an option text longer than
~21 tokens is cut by the model (our one-line options are mostly shorter).
"""
from __future__ import annotations

from ._d1 import D1Picker


class D1OmniPicker(D1Picker):
    name = "d1-omni-600m"
    gpu_dtype = "float16"           # card: float16 keeps the float32 answers, avoid bfloat16
    context_tokens = 16384
    criteria_style = "name"

    def __init__(self, repo: str = "LiquidAI/d1-omni-600M", device: str = "cpu",
                 revision: str | None = "02b55d7076f15129e59ab3f94783f32c4b088674",
                 max_options: int | None = None):
        super().__init__(repo, device, revision, max_options)
