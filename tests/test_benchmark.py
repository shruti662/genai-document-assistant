"""The cross-lingual benchmark, run offline on a tiny XQuAD-shaped dataset."""

from evaluation.benchmark_xlingual import (
    build_dataset,
    build_index,
    render_report,
    run_benchmark,
    sample_ids,
    score,
)
from tests.fakes import KeywordEmbeddings


def _raw(paragraphs):
    """XQuAD-shaped data: one article, (context, [(qid, question)]) per paragraph."""
    return {
        "data": [
            {
                "title": "Sample",
                "paragraphs": [
                    {"context": ctx, "qas": [{"id": i, "question": q} for i, q in qas]}
                    for ctx, qas in paragraphs
                ],
            }
        ]
    }


RAW = {
    "en": _raw(
        [
            ("Remote work from another EU country is allowed for 20 days.", [("q1", "abroad EU")]),
            ("Passwords need MFA and a password manager.", [("q2", "password MFA")]),
        ]
    ),
    "de": _raw(
        [
            ("Arbeiten im EU-Ausland ist 20 Tage erlaubt.", [("q1", "Ausland Tage")]),
            ("Passwörter brauchen MFA.", [("q2", "Passwort MFA")]),
        ]
    ),
}


def test_dataset_aligns_questions_with_corpus_paragraphs():
    ds = build_dataset(RAW, corpus_lang="en")
    assert ds.paragraphs[0].startswith("Remote work")
    assert ds.gold == {"q1": 0, "q2": 1}
    assert ds.questions["de"]["q2"] == "Passwort MFA"
    assert sample_ids(ds, None) == ["q1", "q2"]
    assert sample_ids(ds, 1) == sample_ids(ds, 1)  # fixed seed: reproducible


def test_score_counts_ranks():
    s = score([1, 3, None, 12])
    assert s["recall@1"] == 0.25 and s["recall@5"] == 0.5
    assert abs(s["mrr@10"] - (1 + 1 / 3) / 4) < 1e-9


class FirstIsBest:
    def score(self, query, passages):
        return [float(-i) for i in range(len(passages))]


def test_run_benchmark_and_report(tmp_path):
    ds = build_dataset(RAW, corpus_lang="en")
    index = build_index(ds, KeywordEmbeddings(), tmp_path)
    methods = ["exact", "keyword", "vector", "hybrid", "hybrid+rerank"]
    rows = run_benchmark(ds, index, ["en", "de"], ["q1", "q2"], methods, reranker=FirstIsBest())
    assert len(rows) == 10
    by = {(r["language"], r["method"]): r for r in rows}
    assert by[("en", "keyword")]["recall@1"] == 1.0
    assert by[("en", "exact")]["recall@5"] == 0.0  # "abroad EU" is not a literal phrase
    assert by[("de", "keyword")]["recall@5"] == 0.5  # only "MFA" matches across languages

    report = render_report(
        {
            "timestamp": "t",
            "config": {
                "corpus_lang": "en",
                "paragraphs": 2,
                "questions_per_language": 2,
                "embedding_model": "fake",
                "reranker": None,
                "candidates": 20,
            },
            "rows": rows,
        }
    )
    assert "| de |" in report and "hybrid+rerank" in report
