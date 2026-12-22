"""Liquid AI "d1" decision models, through their documented System One API.

    model.system_one_batch([(state, {name: {"type": "choice", "instructions": ..., "criteria": {...}}}), ...])

The model builds its own input from the state, the question and the options, reads it
in one forward pass and returns a probability per option; nothing is generated. The
adapter passes plain text and never touches the prompt, so each checkpoint gets exactly
the format it was trained on (its own `prompt.py`, loaded with trust_remote_code from a
pinned revision).

The cards give no maximum number of options and the context is long (16k tokens and
up), so by default the whole list goes into ONE question. `max_options` (fixed answers
included) switches to chunks merged on the fixed answers (see _common.merge_chunks),
for comparing the two.
"""
from __future__ import annotations

from ..schema import Moment
from .base import Picker, option_texts, instruction_text
from ._common import (QUESTION, N_FIXED, resolve_device, device_type, require_gpu,
                      count_params_m, plan_chunks, merge_chunks, log_probs)

LFM_LICENSE = ("LFM Open License v1.0 (Apache-style; commercial use only for entities "
               "under US$10M annual revenue)")


class D1Picker(Picker):
    name = "d1"
    calibrated = True               # the model's own calibrated softmax over the options
    gpu_only = False
    license = LFM_LICENSE
    gpu_dtype = "float16"           # what the model card recommends off-CPU
    context_tokens = 16384
    # How option texts go into `criteria` ({name: description}):
    #   "name"         {text: ""}        the model shows the name alone when it has no description
    #   "description"  {"optN": text}    the model shows the description alone
    criteria_style = "name"

    def __init__(self, repo: str, device: str = "cpu", revision: str | None = None,
                 max_options: int | None = None):
        self.repo, self.revision = repo, revision
        self.device = resolve_device(device)
        self.max_options = max_options
        self.load_dtype: str | None = None   # set before load() to override the dtype (kinglet.action)

    def load(self) -> None:
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModel
        if self.gpu_only:
            require_gpu(self.name, self.device)
        # Model code, weights and tokenizer all come from the one pinned snapshot.
        folder = snapshot_download(self.repo, revision=self.revision)
        self.dtype = self.load_dtype or ("float32" if device_type(self.device) == "cpu" else self.gpu_dtype)
        self.model = AutoModel.from_pretrained(folder, trust_remote_code=True,
                                               dtype=getattr(torch, self.dtype)).to(self.device).eval()

    def _criteria(self, texts: list[str]) -> dict[str, str]:
        if self.criteria_style == "name":
            return {t: "" for t in texts}
        return {f"opt{i}": t for i, t in enumerate(texts)}

    @staticmethod
    def option_lists(moment: Moment) -> tuple[list[tuple[str, str]], list[str], list[str]]:
        """(option id, text) for every option, the distinct candidate texts in list order, and
        the three fixed answers' texts. Identical texts are one option to the model; they share
        the score. kinglet.action builds its training prompts with this and `question`."""
        opts = option_texts(moment)
        cand = list(dict.fromkeys(t for _, t in opts[:-N_FIXED]))
        fixed = [t for _, t in opts[-N_FIXED:]]
        return opts, cand, fixed

    def question(self, texts: list[str]) -> dict:
        """The System One choice question over these option texts (candidates, then fixed answers)."""
        return {"type": "choice", "instructions": QUESTION, "criteria": self._criteria(texts)}

    def score(self, moment: Moment) -> dict[str, float]:
        opts, cand, fixed = self.option_lists(moment)
        chunks = plan_chunks(len(cand), self.max_options - N_FIXED if self.max_options else None)
        state = instruction_text(moment)
        requests = [(state, {"pick": self.question([cand[i] for i in chunk] + fixed)}) for chunk in chunks]
        outs = self.model.system_one_batch(requests)
        scores = []
        for (_, qs), out in zip(requests, outs):
            p = out["answers"]["pick"]["probabilities"]
            scores.append(log_probs([p[k] for k in qs["pick"]["criteria"]]))
        probs = merge_chunks(chunks, scores)
        by_text = dict(zip(cand + fixed, probs))
        return {oid: by_text[text] for oid, text in opts}

    def info(self) -> dict:
        return {"repo": self.repo, "revision": self.revision,
                "params_m": count_params_m(self.model), "license": self.license,
                "device": self.device, "dtype": self.dtype, "context_tokens": self.context_tokens,
                "max_options_per_pass": self.max_options, "gpu_only": self.gpu_only,
                "scoring": "listwise: the model's own softmax over the options, one pass"
                           + ("" if not self.max_options else "; chunks merged on the fixed answers")}
