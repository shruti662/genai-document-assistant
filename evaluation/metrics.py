"""Metrics for the five checks: ingestion, retrieval, grounding, citations, abstention.

Retrieval is scored against labelled expectations: a question lists the
source file (and optionally page) where its answer lives. A retrieved chunk
"matches" when its source is expected and, if a page is given, its page too.
"""

from __future__ import annotations

import json
import re


def matches(meta: dict, expected: list[dict]) -> bool:
    for e in expected:
        if meta.get("source") != e["source"]:
            continue
        if e.get("page") is None or meta.get("page") == e["page"]:
            return True
    return False


def hit_at_k(retrieved: list[dict], expected: list[dict]) -> bool:
    """Did any of the retrieved chunks come from an expected source/page?"""
    return any(matches(m, expected) for m in retrieved)


def reciprocal_rank(retrieved: list[dict], expected: list[dict]) -> float:
    """1 / rank of the first relevant chunk (1.0 = the top chunk was relevant)."""
    for rank, m in enumerate(retrieved, start=1):
        if matches(m, expected):
            return 1.0 / rank
    return 0.0


def precision_at_k(retrieved: list[dict], expected: list[dict]) -> float:
    """Share of the retrieved chunks that come from an expected source/page."""
    if not retrieved:
        return 0.0
    return sum(matches(m, expected) for m in retrieved) / len(retrieved)


def source_coverage(retrieved: list[dict], expected: list[dict]) -> float:
    """For multi-document questions: share of expected sources that were retrieved."""
    if not expected:
        return 1.0
    return sum(any(matches(m, [e]) for m in retrieved) for e in expected) / len(expected)


def citation_accuracy(cited: list[dict], expected: list[dict]) -> float | None:
    """Share of cited passages that come from an expected source/page. None if nothing cited."""
    if not cited:
        return None
    return sum(matches(m, expected) for m in cited) / len(cited)


def key_facts_present(answer: str, facts: list[str]) -> bool | None:
    if not facts:
        return None
    return all(f.lower() in answer.lower() for f in facts)


def parse_judge(text: str) -> dict:
    """Parse the judge's JSON reply, tolerating code fences or extra text."""
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return {"supported": None, "unsupported_claims": [], "raw": text}
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {"supported": None, "unsupported_claims": [], "raw": text}
    return {
        "supported": bool(data.get("supported")),
        "unsupported_claims": list(data.get("unsupported_claims", [])),
    }


def mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None
