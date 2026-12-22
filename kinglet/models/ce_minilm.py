"""cross-encoder/ms-marco-MiniLM-L6-v2: the small MS MARCO reranker."""
from __future__ import annotations

from ._crossenc import CrossEncoderPicker


class CEMiniLMPicker(CrossEncoderPicker):
    name = "ce-minilm-l6"
    license = "apache-2.0"
    context_tokens = 512

    def __init__(self, repo: str = "cross-encoder/ms-marco-MiniLM-L6-v2", device: str = "cpu",
                 revision: str | None = "233902d25c440f23af6f7d6e94d2946bac0bee0a",
                 max_length: int | None = None):
        super().__init__(repo, device, revision, max_length)
