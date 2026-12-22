"""BAAI/bge-reranker-v2-m3: multilingual XLM-RoBERTa-large reranker."""
from __future__ import annotations

from ._crossenc import CrossEncoderPicker


class BGEv2M3Picker(CrossEncoderPicker):
    name = "bge-reranker-v2-m3"
    license = "apache-2.0"
    context_tokens = 512        # the max_length the model card uses in its examples

    def __init__(self, repo: str = "BAAI/bge-reranker-v2-m3", device: str = "cpu",
                 revision: str | None = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
                 max_length: int | None = None):
        super().__init__(repo, device, revision, max_length)
