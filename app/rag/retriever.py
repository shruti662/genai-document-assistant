"""Retrieval: question -> the most relevant chunks, with scores.

Search modes (SEARCH_MODE), all measurable with `evaluation/`:
- exact    Ctrl+F: the literal phrase, case-insensitive (benchmark baseline)
- keyword  BM25 ranking over words (app/search/keyword.py): names, numbers, codes
- vector   embedding similarity: meaning, synonyms and other languages
- hybrid   keyword + vector, merged with Reciprocal Rank Fusion (app/search/fusion.py)

Hybrid weighting (keyword_weight): with equal weights, BM25 hurts cross-lingual
queries. A German question over English documents only matches names and
numbers, so BM25 pushes paragraphs that merely share a name above the right
answer (measured on XQuAD: German Recall@1 0.84 with vector alone, 0.66 with
equal-weight hybrid). By default (keyword_weight=None) the keyword ranking is
weighted by query-term coverage: the share of the query's words that exist in
the index at all. If fewer than half of the words exist (MIN_KEYWORD_COVERAGE),
the query is almost certainly in another language and the keyword ranking gets
weight 0. A small weight is not enough: RRF scores of neighbouring ranks differ
by tiny amounts, so even weight 0.25 let BM25 flip close calls (German Recall@1
only went from 0.66 to 0.70). On XQuAD every English question has coverage of
at least 0.6, so same-language queries are not affected.

Optional second stage (RERANK): a multilingual cross-encoder re-scores the top
candidates (app/search/rerank.py) and the best k are kept.

Other knobs:
- top_k            how many chunks are returned (and go to the LLM)
- min_similarity   vector hits below this cosine similarity are dropped. If no
                   vector hit is left in vector or hybrid mode, nothing is
                   returned, so the system abstains instead of answering from
                   noise (a keyword match on a common word is not enough).
- use_mmr          (vector mode without reranker) maximal marginal relevance:
                   pick chunks that are relevant AND different from each other,
                   so near-duplicates don't waste the k slots
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from langchain_core.documents import Document
from langchain_core.vectorstores.utils import maximal_marginal_relevance

from app.rag.vector_store import DocumentIndex
from app.search.fusion import reciprocal_rank_fusion
from app.search.keyword import exact_search
from app.search.rerank import Reranker

SearchMode = Literal["exact", "keyword", "vector", "hybrid"]
SEARCH_MODES: tuple[str, ...] = ("exact", "keyword", "vector", "hybrid")
MIN_KEYWORD_COVERAGE = 0.5  # below this, hybrid search ignores the keyword ranking


@dataclass
class RetrievedChunk:
    document: Document
    score: float  # final ranking score (meaning depends on the mode, higher = better)
    similarity: float | None = None  # cosine similarity to the question, if vector search saw it
    keyword_score: float | None = None  # BM25 score (or Ctrl+F match count in exact mode)
    rerank_score: float | None = None  # cross-encoder relevance, if reranking was used
    matched_terms: list[str] = field(default_factory=list)  # query words found in the chunk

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
    mode: SearchMode = "vector",
    reranker: Reranker | None = None,
    candidates: int = 20,
    keyword_weight: float | None = None,
) -> list[RetrievedChunk]:
    if mode not in SEARCH_MODES:
        raise ValueError(f"Unknown search mode '{mode}'. Use one of {SEARCH_MODES}")
    if mode == "vector" and reranker is None:
        return _vector_only(index, question, k, min_similarity, doc_ids, use_mmr, mmr_lambda)

    # A larger candidate pool than k gives fusion and reranking something to choose from.
    pool = max(k, candidates)
    allowed = index.chunk_ids_for(doc_ids)
    found: dict[str, RetrievedChunk] = {}
    ranked_lists: list[list[str]] = []

    if mode in ("vector", "hybrid"):
        vector_hits = [
            (d, s)
            for d, s in index.search(question, k=pool, doc_ids=doc_ids)
            if s >= min_similarity
        ]
        if not vector_hits:
            return []  # nothing is semantically close: abstain
        for doc, sim in vector_hits:
            found[doc.metadata["chunk_id"]] = RetrievedChunk(doc, sim, similarity=sim)
        ranked_lists.append([d.metadata["chunk_id"] for d, _ in vector_hits])

    if mode in ("keyword", "hybrid", "exact"):
        if mode == "exact":
            hits = exact_search(index.chunk_texts(doc_ids), question, k=pool)
        else:
            hits = index.keyword_index().search(question, k=pool, allowed=allowed)
        for h in hits:
            chunk = found.get(h.chunk_id) or RetrievedChunk(index.get_chunk(h.chunk_id), h.score)
            chunk.keyword_score, chunk.matched_terms = h.score, h.matched_terms
            found[h.chunk_id] = chunk
        ranked_lists.append([h.chunk_id for h in hits])

    if mode == "hybrid":
        if keyword_weight is None:
            keyword_weight = auto_keyword_weight(index.keyword_index().coverage(question))
        ranking = reciprocal_rank_fusion(ranked_lists, weights=[1.0, keyword_weight])
        for chunk_id, rrf in ranking:
            found[chunk_id].score = round(rrf, 6)
        ordered = [found[cid] for cid, _ in ranking]
    else:
        ordered = [found[cid] for cid in ranked_lists[0]]
        for c in ordered:
            c.score = c.similarity if mode == "vector" else c.keyword_score

    if reranker is not None and ordered:
        top = ordered[:pool]
        scores = reranker.score(question, [c.document.page_content for c in top])
        for c, s in zip(top, scores, strict=True):
            c.rerank_score = c.score = round(s, 4)
        ordered = sorted(top, key=lambda c: c.rerank_score, reverse=True)

    return ordered[:k]


def auto_keyword_weight(coverage: float) -> float:
    """Keyword weight in hybrid search from query-term coverage (see module docstring)."""
    return coverage if coverage >= MIN_KEYWORD_COVERAGE else 0.0


def _vector_only(
    index: DocumentIndex,
    question: str,
    k: int,
    min_similarity: float,
    doc_ids: list[str] | None,
    use_mmr: bool,
    mmr_lambda: float,
) -> list[RetrievedChunk]:
    if not use_mmr:
        results = index.search(question, k=k, doc_ids=doc_ids)
        return [RetrievedChunk(d, s, similarity=s) for d, s in results if s >= min_similarity]

    candidates = [
        (d, s) for d, s in index.search(question, k=k * 4, doc_ids=doc_ids) if s >= min_similarity
    ]
    if len(candidates) <= k:
        return [RetrievedChunk(d, s, similarity=s) for d, s in candidates]
    # Re-embed the candidates to measure how similar they are to each other.
    query_vec = np.array(index.embeddings.embed_query(question))
    cand_vecs = index.embeddings.embed_documents([d.page_content for d, _ in candidates])
    picked = maximal_marginal_relevance(query_vec, cand_vecs, lambda_mult=mmr_lambda, k=k)
    return [RetrievedChunk(*candidates[i], similarity=candidates[i][1]) for i in picked]
