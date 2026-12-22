"""LiquidAI/d1-2B: 1.9B decision model on LFM3-VL-2B, the base of Kinglet's action decision model.

Needs a GPU. Same System One API and the same option
rendering as d1-3B ("A <text>" lines, letter codes up to 26 options, number codes past
that). Its model code needs `transformers>=5.19`, `torchvision` and `pillow`.
"""
from __future__ import annotations

from ._d1 import D1Picker
from ._common import lenient_kernelized_func


class D1TwoBPicker(D1Picker):
    name = "d1-2b"
    gpu_only = True
    gpu_dtype = "bfloat16"          # as the model card loads it off-CPU
    context_tokens = 128000
    criteria_style = "description"

    def __init__(self, repo: str = "LiquidAI/d1-2B", device: str = "cpu",
                 revision: str | None = "8d1a2371d74692795ed438fef5c425f2978c80f0",
                 max_options: int | None = None):
        super().__init__(repo, device, revision, max_options)

    def load(self) -> None:
        # The pinned model code applies `use_kernelized_func` to a plain function, which the
        # `kernels` package that transformers 5.26 installs rejects at import (see _common).
        with lenient_kernelized_func():
            super().load()
