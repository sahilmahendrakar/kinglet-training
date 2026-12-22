"""Alibaba-NLP/gte-reranker-modernbert-base: ModernBERT-base reranker (English)."""
from __future__ import annotations

from ._crossenc import CrossEncoderPicker


class GTEModernBertPicker(CrossEncoderPicker):
    name = "gte-reranker-modernbert"
    license = "apache-2.0"
    # The model reads up to 8192 tokens; our pairs are one line each, 512 is plenty and
    # keeps a stray long option from blowing up the batch.
    context_tokens = 512

    def __init__(self, repo: str = "Alibaba-NLP/gte-reranker-modernbert-base", device: str = "cpu",
                 revision: str | None = "f7481e6055501a30fb19d090657df9ec1f79ab2c",
                 max_length: int | None = None):
        super().__init__(repo, device, revision, max_length)
