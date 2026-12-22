"""Cross-encoder rerankers: one relevance score per (heard words, option) pair.

Untrained for this task. Each option is scored on its own, the model never sees the
rest of the list, so there is no limit on the number of options. The three fixed
answers are scored as passages like any other option (as in the embedding baseline).
All pairs of one moment go through the model in a single padded batch.
"""
from __future__ import annotations

from ..schema import Moment
from .base import Picker, option_texts, instruction_text
from ._common import resolve_device, count_params_m


class CrossEncoderPicker(Picker):
    name = "cross-encoder"
    calibrated = False          # raw relevance logits, not a distribution over the options
    gpu_only = False
    license = ""
    context_tokens = 512        # max tokens of one (query, option) pair

    def __init__(self, repo: str, device: str = "cpu", revision: str | None = None,
                 max_length: int | None = None):
        self.repo, self.revision = repo, revision
        self.device = resolve_device(device)
        self.max_length = max_length or self.context_tokens

    def load(self) -> None:
        import torch
        from sentence_transformers import CrossEncoder
        # Identity: keep the raw logit. The library default squashes it with a sigmoid,
        # which changes no ranking but flattens the margin between the top two.
        self.model = CrossEncoder(self.repo, device=self.device, revision=self.revision,
                                  max_length=self.max_length, activation_fn=torch.nn.Identity())
        self.model.eval()

    def score(self, moment: Moment) -> dict[str, float]:
        opts = option_texts(moment)
        query = instruction_text(moment)
        scores = self.model.predict([(query, text) for _, text in opts], batch_size=len(opts),
                                    show_progress_bar=False, convert_to_numpy=True)
        return {oid: float(s) for (oid, _), s in zip(opts, scores)}

    def info(self) -> dict:
        return {"repo": self.repo, "revision": self.revision,
                "params_m": count_params_m(self.model), "license": self.license,
                "device": self.device, "context_tokens": self.max_length,
                "scoring": "pointwise (query, option) relevance logit"}
