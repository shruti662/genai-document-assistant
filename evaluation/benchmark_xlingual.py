"""Cross-lingual search benchmark: Ctrl+F vs BM25 vs vector vs hybrid vs hybrid + reranker.

    python -m evaluation.benchmark_xlingual                     # 6 languages, 200 questions each
    python -m evaluation.benchmark_xlingual --languages en de hi --max-questions 100
    python -m evaluation.benchmark_xlingual --corpus-lang de    # German passages, any query
    python -m evaluation.benchmark_xlingual --no-rerank         # skip the slow reranker

Data: XQuAD (Artetxe et al., 2020, https://github.com/google-deepmind/xquad,
CC BY-SA 4.0). 240 Wikipedia paragraphs and 1190 questions, professionally
translated into 11 languages. The questions are the same in every language,
so we can index the paragraphs in one language (English by default) and ask
the same question in German, Hindi, Chinese... and check whether the right
paragraph comes back. The files are downloaded on first use into data/xquad/
(not committed).

What is measured, per query language and search method:
- Recall@1 / Recall@5   the paragraph that answers the question is ranked
                        first / in the top 5
- MRR@10                mean of 1/rank of the right paragraph (0 if not in top 10)
- ms/query              average search time on this machine

Honest scope: the English questions come from SQuAD, whose annotators wrote
them while reading the paragraph, so they reuse its words; keyword search
looks very strong on English for that reason. The other languages are the
interesting part. XQuAD paragraphs are clean text, so this measures retrieval,
not PDF text extraction or OCR. The "Ctrl+F" baseline searches for the whole
question as one phrase, which is what a user typing a question into Ctrl+F
gets; it is expected to find almost nothing, which is the motivation for this
project, not a strawman tuned to lose. The question sample is a fixed random
sample (seed 0), the same for every language and method.
"""

from __future__ import annotations

import argparse
import json
import random
import ssl
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from langchain_core.documents import Document

from app.config import get_settings
from app.rag.embeddings import get_embeddings
from app.rag.retriever import retrieve
from app.rag.vector_store import DocumentIndex
from app.search.rerank import get_reranker

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "data" / "xquad"
XQUAD_URL = "https://raw.githubusercontent.com/google-deepmind/xquad/master/xquad.{lang}.json"
XQUAD_LANGUAGES = ["en", "ar", "de", "el", "es", "hi", "ro", "ru", "th", "tr", "vi", "zh"]
DEFAULT_LANGUAGES = ["en", "de", "es", "hi", "ar", "zh"]
METHODS = ["exact", "keyword", "vector", "hybrid-equal", "hybrid", "hybrid+rerank"]
# hybrid-equal: BM25 and vector with equal RRF weights (the first version).
# hybrid:       keyword weight from query-term coverage (the default, see app/rag/retriever.py).
DOC_ID = "xquad"


@dataclass
class Dataset:
    paragraphs: list[str]  # corpus, index = paragraph number
    titles: list[str]
    questions: dict[str, dict[str, str]]  # lang -> {question_id: question text}
    gold: dict[str, int]  # question_id -> paragraph number


def load_xquad(lang: str, cache_dir: Path = CACHE_DIR) -> dict:
    if lang not in XQUAD_LANGUAGES:
        raise ValueError(f"XQuAD has no '{lang}'. Available: {XQUAD_LANGUAGES}")
    path = cache_dir / f"xquad.{lang}.json"
    if not path.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        print(f"Downloading XQuAD ({lang}) ...")
        with urllib.request.urlopen(XQUAD_URL.format(lang=lang), context=_ssl_context()) as r:
            path.write_bytes(r.read())
    return json.loads(path.read_text(encoding="utf-8"))


def _ssl_context() -> ssl.SSLContext:
    # python.org installers on macOS ship without CA certificates; certifi's bundle
    # (installed with requests/httpx) avoids "CERTIFICATE_VERIFY_FAILED".
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def build_dataset(raw: dict[str, dict], corpus_lang: str) -> Dataset:
    """Paragraphs come from `corpus_lang`; questions from every language in `raw`.

    XQuAD files are aligned: same articles, paragraphs and question ids in the
    same order in every language.
    """
    paragraphs, titles, gold = [], [], {}
    for article in raw[corpus_lang]["data"]:
        for para in article["paragraphs"]:
            for qa in para["qas"]:
                gold[qa["id"]] = len(paragraphs)
            paragraphs.append(para["context"])
            titles.append(article["title"])
    questions = {
        lang: {
            qa["id"]: qa["question"]
            for article in data["data"]
            for para in article["paragraphs"]
            for qa in para["qas"]
        }
        for lang, data in raw.items()
    }
    return Dataset(paragraphs, titles, questions, gold)


def sample_ids(dataset: Dataset, n: int | None, seed: int = 0) -> list[str]:
    ids = sorted(dataset.gold)
    if n is None or n >= len(ids):
        return ids
    return sorted(random.Random(seed).sample(ids, n))


def build_index(dataset: Dataset, embeddings, storage: Path) -> DocumentIndex:
    index = DocumentIndex(embeddings, "faiss", storage)
    chunks = [
        Document(
            page_content=text,
            metadata={
                "source": title,
                "page": None,
                "doc_id": DOC_ID,
                "file_type": "txt",
                "chunk_index": i,
                "chunk_id": f"{DOC_ID}-{i}",
            },
        )
        for i, (text, title) in enumerate(zip(dataset.paragraphs, dataset.titles, strict=True))
    ]
    index.add_chunks(chunks)
    return index


def rank_of_gold(chunks, gold: int) -> int | None:
    target = f"{DOC_ID}-{gold}"
    for rank, c in enumerate(chunks, start=1):
        if c.document.metadata["chunk_id"] == target:
            return rank
    return None


def score(ranks: list[int | None]) -> dict:
    n = len(ranks) or 1
    return {
        "recall@1": sum(r == 1 for r in ranks) / n,
        "recall@5": sum(r is not None and r <= 5 for r in ranks) / n,
        "mrr@10": sum(1 / r for r in ranks if r is not None and r <= 10) / n,
    }


def run_benchmark(
    dataset: Dataset,
    index: DocumentIndex,
    languages: list[str],
    question_ids: list[str],
    methods: list[str],
    reranker=None,
    candidates: int = 20,
    k: int = 10,
) -> list[dict]:
    rows = []
    for lang in languages:
        for method in methods:
            mode = "hybrid" if method.startswith("hybrid") else method
            use_reranker = reranker if method == "hybrid+rerank" else None
            weight = 1.0 if method == "hybrid-equal" else None
            ranks, started = [], time.perf_counter()
            for qid in question_ids:
                chunks = retrieve(
                    index,
                    dataset.questions[lang][qid],
                    k=k,
                    mode=mode,
                    reranker=use_reranker,
                    candidates=candidates,
                    keyword_weight=weight,
                )
                ranks.append(rank_of_gold(chunks, dataset.gold[qid]))
            elapsed = time.perf_counter() - started
            rows.append(
                {
                    "language": lang,
                    "method": method,
                    "questions": len(question_ids),
                    **score(ranks),
                    "ms_per_query": 1000 * elapsed / max(len(question_ids), 1),
                }
            )
            r = rows[-1]
            print(
                f"  {lang:<3} {method:<14} R@1={r['recall@1']:.2f} R@5={r['recall@5']:.2f} "
                f"MRR@10={r['mrr@10']:.2f} ({r['ms_per_query']:.0f} ms/q)"
            )
    return rows


def render_report(res: dict) -> str:
    c, rows = res["config"], res["rows"]
    methods = list(dict.fromkeys(r["method"] for r in rows))
    languages = list(dict.fromkeys(r["language"] for r in rows))
    by = {(r["language"], r["method"]): r for r in rows}
    lines = [
        f"# Cross-lingual search benchmark ({res['timestamp']})",
        "",
        f"Corpus: {c['paragraphs']} XQuAD paragraphs in **{c['corpus_lang']}**. "
        f"{c['questions_per_language']} questions per language (fixed sample, seed 0). "
        f"Embeddings: `{c['embedding_model']}`. Reranker: `{c['reranker'] or 'none'}` "
        f"(top {c['candidates']} candidates).",
        "",
    ]
    for metric, title in [("recall@5", "Recall@5"), ("recall@1", "Recall@1"), ("mrr@10", "MRR@10")]:
        lines += [
            f"## {title}",
            "",
            "| Query language | " + " | ".join(methods) + " |",
            "| --- | " + " | ".join("---" for _ in methods) + " |",
        ]
        for lang in languages:
            cells = [f"{by[(lang, m)][metric]:.2f}" for m in methods]
            lines.append(f"| {lang} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += [
        "## Speed (ms per query, this machine)",
        "",
        "| Method | " + " | ".join(languages) + " |",
        "| --- | " + " | ".join("---" for _ in languages) + " |",
    ]
    for m in methods:
        cells = [f"{by[(lang, m)]['ms_per_query']:.0f}" for lang in languages]
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Data: XQuAD (Artetxe et al., 2020), CC BY-SA 4.0. Clean text paragraphs, so this "
        "measures retrieval only, not PDF extraction.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--languages", nargs="+", default=DEFAULT_LANGUAGES)
    parser.add_argument("--corpus-lang", default="en", help="language of the indexed paragraphs")
    parser.add_argument("--max-questions", type=int, default=200, help="per language; 0 = all")
    parser.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    parser.add_argument("--no-rerank", action="store_true", help="drop hybrid+rerank")
    parser.add_argument("--out", default=str(ROOT / "evaluation" / "results"))
    args = parser.parse_args(argv)

    settings = get_settings()
    methods = [m for m in args.methods if not (args.no_rerank and m == "hybrid+rerank")]
    reranker = None
    if "hybrid+rerank" in methods:
        reranker = get_reranker(settings.model_copy(update={"rerank": True}))

    langs = list(dict.fromkeys([args.corpus_lang, *args.languages]))
    dataset = build_dataset({lang: load_xquad(lang) for lang in langs}, args.corpus_lang)
    question_ids = sample_ids(dataset, args.max_questions or None)

    with tempfile.TemporaryDirectory() as tmp:
        print(f"Indexing {len(dataset.paragraphs)} paragraphs with {settings.embedding_model_name}")
        index = build_index(dataset, get_embeddings(settings), Path(tmp))
        rows = run_benchmark(
            dataset,
            index,
            args.languages,
            question_ids,
            methods,
            reranker=reranker,
            candidates=settings.rerank_candidates,
        )

    res = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "config": {
            "corpus_lang": args.corpus_lang,
            "paragraphs": len(dataset.paragraphs),
            "questions_per_language": len(question_ids),
            "embedding_model": settings.embedding_model_name,
            "reranker": settings.reranker_model if reranker else None,
            "candidates": settings.rerank_candidates,
        },
        "rows": rows,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    (out / f"xlingual-{stamp}.json").write_text(json.dumps(res, indent=2))
    report = out / f"xlingual-{stamp}.md"
    report.write_text(render_report(res))
    print(f"\nReport: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
