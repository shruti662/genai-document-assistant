"""Retrieval: question -> the most relevant chunks, with scores.

Three knobs, all in settings and all measurable with `eval/run_eval.py`:
- top_k            how many chunks go to the LLM
- min_similarity   drop chunks whose cosine similarity is too low; if nothing is
                   left, the system abstains instead of answering from noise
- use_mmr          maximal marginal relevance: from a larger candidate pool,
                   pick chunks that are relevant AND different from the chunks
                   already picked, so near-duplicates don't waste the k slots
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from langchain_core.documents import Document
from langchain_core.vectorstores.utils import maximal_marginal_relevance

from app.rag.vector_store import DocumentIndex


@dataclass
class RetrievedChunk:
    document: Document
    score: float  # cosine similarity to the question, 1 = identical direction

    @property
    def label(self) -> str:
        page = self.document.metadata.get("page")
        return self.document.metadata["source"] + (f", p. {page}" if page else "")


def retrieve(
    index: DocumentIndex,
    question: str,
    k: int = 4,
    min_similarity: float = 0.0,
    doc_ids: list[str] | None = None,
    use_mmr: bool = False,
    mmr_lambda: float = 0.6,
) -> list[RetrievedChunk]:
    if not use_mmr:
        results = index.search(question, k=k, doc_ids=doc_ids)
        return [RetrievedChunk(d, s) for d, s in results if s >= min_similarity]

    candidates = [
        (d, s) for d, s in index.search(question, k=k * 4, doc_ids=doc_ids) if s >= min_similarity
    ]
    if len(candidates) <= k:
        return [RetrievedChunk(d, s) for d, s in candidates]
    # Re-embed the candidates to measure how similar they are to each other.
    query_vec = np.array(index.embeddings.embed_query(question))
    cand_vecs = index.embeddings.embed_documents([d.page_content for d, _ in candidates])
    picked = maximal_marginal_relevance(query_vec, cand_vecs, lambda_mult=mmr_lambda, k=k)
    return [RetrievedChunk(*candidates[i]) for i in picked]
