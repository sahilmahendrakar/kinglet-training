"""Sentence-embedding baseline: cosine similarity between the heard words and each option.

Untrained for this task. The three fixed answers are embedded like any other
option, so the model has to "choose" waiting on its own.
"""
from __future__ import annotations

from ..schema import Moment
from .base import Picker, option_texts, instruction_text
from ._common import resolve_device

DEFAULT_REPO = "sentence-transformers/all-MiniLM-L6-v2"


class EmbedPicker(Picker):
    name = "embed-minilm"

    def __init__(self, repo: str = DEFAULT_REPO, device: str = "cpu"):
        self.repo, self.device = repo, resolve_device(device)
        # Same name as the registry entry for the default model, so result files match `--models`.
        self.name = "embed-minilm" if repo == DEFAULT_REPO else "embed-" + repo.split("/")[-1]
        self._cache: dict[str, object] = {}

    def load(self) -> None:
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(self.repo, device=self.device)

    def _embed_options(self, moment: Moment):
        """Option embeddings, cached per option text.

        Per text, not per context: with a shortlist the picker sees a different subset of
        the same context at every moment, so the context id alone is not a valid key, and
        re-encoding the subset each time would count work that is done once.
        """
        import torch
        texts = [t for _, t in option_texts(moment)]
        new = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if new:
            embs = self.model.encode(new, normalize_embeddings=True, convert_to_tensor=True)
            self._cache.update(zip(new, embs))
        return torch.stack([self._cache[t] for t in texts])

    def warm(self, contexts) -> None:
        from ..schema import SPECIAL_TEXT
        texts = [c.render() for ctx in contexts for c in ctx.candidates] + list(SPECIAL_TEXT.values())
        new = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if new:
            embs = self.model.encode(new, normalize_embeddings=True, convert_to_tensor=True)
            self._cache.update(zip(new, embs))

    def score(self, moment: Moment) -> dict[str, float]:
        opts = self._embed_options(moment)   # cached per option text
        q = self.model.encode([instruction_text(moment)], normalize_embeddings=True,
                              convert_to_tensor=True)
        sims = (q @ opts.T)[0].tolist()
        return {oid: s for (oid, _), s in zip(option_texts(moment), sims)}

    def info(self) -> dict:
        n = sum(p.numel() for p in self.model.parameters())
        return {"repo": self.repo, "params_m": round(n / 1e6, 1), "device": self.device}
