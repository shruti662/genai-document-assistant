"""Keyword search: exact phrase matching (Ctrl+F) and BM25 ranking.

Ctrl+F (`exact_search`) only finds the literal phrase. It is the baseline the
benchmark compares against: precise, but it misses synonyms, other word forms
and other languages.

BM25 ranks every chunk by how well its words match the query words. It is the
classic search-engine formula (Robertson & Zaragoza, 2009) and still a strong
baseline. For a query with terms q1..qn and a chunk D:

    score(D) = sum over terms of  IDF(q) * tf(q, D) * (k1 + 1)
                                  -------------------------------------------
                                  tf(q, D) + k1 * (1 - b + b * |D| / avgdl)

- tf(q, D)   how often the term occurs in the chunk (more is better, but with
             diminishing returns controlled by k1)
- IDF(q)     rare terms count more than common ones: a match on "GDPR" says
             more than a match on "the". IDF = ln(1 + (N - df + 0.5) / (df + 0.5))
             where N is the number of chunks and df the chunks containing q.
- |D|/avgdl  long chunks are penalised a little (controlled by b), so a chunk
             doesn't win just by being long.

Keyword search is strong for names, numbers, codes and exact terms, which
embedding models handle poorly. It cannot match across languages or
synonyms; that is what the vector search is for. Hybrid search combines both.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from app.search.text import normalize, tokenize


@dataclass
class KeywordHit:
    chunk_id: str
    score: float
    matched_terms: list[str]


class BM25Index:
    def __init__(self, texts: dict[str, str], k1: float = 1.5, b: float = 0.75):
        """`texts` maps chunk_id -> chunk text."""
        self.k1, self.b = k1, b
        self.ids = list(texts)
        self.term_freqs: list[Counter] = [Counter(tokenize(texts[i])) for i in self.ids]
        self.lengths = [sum(tf.values()) for tf in self.term_freqs]
        self.avgdl = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        df: Counter = Counter()
        for tf in self.term_freqs:
            df.update(tf.keys())
        n = len(self.ids)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def informative(self, term: str) -> bool:
        """False for words that occur in more than half of the chunks ("the", "and", "der").

        They still count in the score (with a tiny IDF), but they are not reported
        as matched terms, so they are not highlighted. Tiny collections (< 4
        chunks) are too small to tell, so every term counts there.
        """
        n = len(self.ids)
        df = sum(1 for tf in self.term_freqs if term in tf)
        return n < 4 or df <= n / 2

    def coverage(self, query: str) -> float:
        """Share of the query's distinct words that occur anywhere in the indexed text.

        Close to 1 when the query is in the documents' language, close to 0 when
        it is in another language (e.g. a Hindi question over English
        documents), because then almost none of its words exist in the index.
        Hybrid search uses it as the weight of the keyword ranking.
        """
        terms = set(tokenize(query))
        if not terms:
            return 0.0
        return sum(t in self.idf for t in terms) / len(terms)

    def search(self, query: str, k: int = 10, allowed: set[str] | None = None) -> list[KeywordHit]:
        terms = list(dict.fromkeys(tokenize(query)))  # unique, keep order
        terms = [t for t in terms if t in self.idf]
        if not terms:
            return []
        hits = []
        for chunk_id, tf, length in zip(self.ids, self.term_freqs, self.lengths, strict=True):
            if allowed is not None and chunk_id not in allowed:
                continue
            matched = [t for t in terms if t in tf]
            if not matched:
                continue
            norm = self.k1 * (1 - self.b + self.b * length / (self.avgdl or 1))
            score = sum(self.idf[t] * tf[t] * (self.k1 + 1) / (tf[t] + norm) for t in matched)
            shown = [t for t in matched if self.informative(t)]
            hits.append(KeywordHit(chunk_id, round(score, 4), shown))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:k]


def exact_search(
    texts: dict[str, str], query: str, k: int = 10, allowed: set[str] | None = None
) -> list[KeywordHit]:
    """Ctrl+F: chunks that contain the whole query as a literal (case-insensitive) phrase.

    Ranked by number of occurrences. Used as the baseline in the benchmark.
    """
    needle = " ".join(normalize(query).split())
    if not needle:
        return []
    hits = []
    for chunk_id, text in texts.items():
        if allowed is not None and chunk_id not in allowed:
            continue
        count = " ".join(normalize(text).split()).count(needle)
        if count:
            hits.append(KeywordHit(chunk_id, float(count), [needle]))
    hits.sort(key=lambda h: h.score, reverse=True)
    return hits[:k]
