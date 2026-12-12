"""Cross-encoder reranking: a slower, more accurate second opinion on the top results.

The embedding model (a "bi-encoder") encodes the query and each chunk
separately, which is what makes searching millions of chunks fast, but the
query and the chunk never "see" each other. A cross-encoder reads the query
and one chunk together and outputs a relevance score, which is much more
accurate but too slow to run over a whole collection. So we use it only to
re-order the top candidates (e.g. 20) that hybrid search already found.

Default model: BAAI/bge-reranker-v2-m3 (Apache-2.0), multilingual, so a
German question and an English passage can be compared directly. About
2.2 GB on first download; set RERANK=false to skip it.
"""

from __future__ import annotations

from typing import Protocol


class Reranker(Protocol):
    def score(self, query: str, passages: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str, max_length: int = 512):
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        self.model = CrossEncoder(model_name, max_length=max_length)

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        scores = self.model.predict([(query, p) for p in passages])
        return [float(s) for s in scores]


def get_reranker(settings) -> Reranker | None:
    """The configured reranker, or None when RERANK=false."""
    if not settings.rerank:
        return None
    return CrossEncoderReranker(settings.reranker_model)
