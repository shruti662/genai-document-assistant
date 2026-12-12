"""Reciprocal Rank Fusion (RRF): merge ranked lists from different search methods.

BM25 scores (0..~20) and cosine similarities (-1..1) are on different scales,
so adding them directly would let one method dominate. RRF ignores the raw
scores and only uses each item's rank in each list:

    RRF(d) = sum over lists of  1 / (c + rank_in_list(d))      (rank starts at 1)

An item ranked high by several methods wins; an item found by only one method
still gets credit. c = 60 is the value from the original paper (Cormack,
Clarke & Buettcher, SIGIR 2009) and is the common default (Elasticsearch,
OpenSearch, Qdrant all use it).
"""

from __future__ import annotations

RRF_C = 60


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]], c: int = RRF_C
) -> list[tuple[str, float]]:
    """Fuse lists of ids (best first). Returns (id, rrf_score) sorted best first."""
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, item in enumerate(ranked, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (c + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
