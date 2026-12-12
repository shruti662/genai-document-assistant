"""Evaluate the RAG pipeline on a labelled question set.

    python -m evaluation.run_eval                          # sample docs + golden questions
    python -m evaluation.run_eval --judge                  # also score grounding with an LLM judge
    python -m evaluation.run_eval --judge --sleep 7        # slower, stays within free-tier limits
    python -m evaluation.run_eval --retrieval-only         # no answer generation (cheapest)
    python -m evaluation.run_eval --docs my_paper.pdf --questions my_questions.jsonl

The question file is JSON Lines. Only "question" is required; the more you
label, the more is scored automatically:

    {"id": "q1", "question": "...", "answerable": true,
     "expected": [{"source": "my_paper.pdf", "page": 3}], "key_facts": ["94.6%"]}

Writes a Markdown report (with empty "your check" columns for manual review)
and the raw results as JSON to evaluation/results/.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from datetime import datetime
from pathlib import Path

from app.config import Settings, get_settings
from app.indexing import collect_files, ingest_file, open_index
from app.rag.chain import answer_question, format_context, load_prompt, message_text
from app.rag.llm import get_chat_model
from app.rag.retriever import retrieve
from app.search.rerank import get_reranker
from evaluation import metrics as m

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_QUESTIONS = ROOT / "evaluation" / "golden_samples.jsonl"
DEFAULT_DOCS = ROOT / "data" / "samples"


def load_questions(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for i, r in enumerate(rows, start=1):
        r.setdefault("id", f"q{i:02d}")
        r.setdefault("type", "unlabelled")
        r.setdefault("key_facts", [])
    return rows


def _meta(chunk) -> dict:
    md = chunk.document.metadata
    return {
        "source": md["source"],
        "page": md.get("page"),
        "chunk_id": md["chunk_id"],
        "similarity": None if chunk.similarity is None else round(chunk.similarity, 4),
        "score": round(chunk.score, 4),
        "text": chunk.document.page_content,
    }


def judge_grounding(llm, question: str, answer: str, chunks) -> dict:
    prompt = load_prompt("judge_grounding.md").format(
        context=format_context(chunks) or "(no passages)", question=question, answer=answer
    )
    return m.parse_judge(message_text(llm.invoke(prompt)))


def run(
    settings: Settings,
    docs: list[Path],
    questions: list[dict],
    *,
    top_k: int,
    generate: bool = True,
    judge: bool = False,
    embeddings=None,
    llm=None,
    sleep: float = 0.0,
) -> dict:
    index = open_index(settings, embeddings)
    reranker = get_reranker(settings)
    search = {
        "mode": settings.search_mode,
        "reranker": reranker,
        "candidates": settings.rerank_candidates,
        "keyword_weight": settings.hybrid_keyword_weight,
    }
    ingestion = [ingest_file(index, f, settings) for f in collect_files(docs)]
    doc_list = index.list_documents()
    if generate and llm is None:
        llm = get_chat_model(settings)

    rows = []
    for n, q in enumerate(questions):
        if sleep and n:
            time.sleep(sleep)  # stay under free-tier requests-per-minute limits
        labelled = "expected" in q
        expected = q.get("expected", [])
        started = time.perf_counter()
        if generate:
            result = answer_question(
                q["question"],
                index,
                llm,
                k=top_k,
                min_similarity=settings.min_similarity,
                use_mmr=settings.use_mmr,
                **search,
            )
            chunks, answer, found = result.chunks, result.answer, result.found
            cited_numbers, invalid = result.cited, result.invalid_citations
        else:
            chunks = retrieve(
                index, q["question"], k=top_k, min_similarity=settings.min_similarity, **search
            )
            answer, found, cited_numbers, invalid = None, None, [], []
        latency = time.perf_counter() - started

        retrieved = [_meta(c) for c in chunks]
        cited = [retrieved[n - 1] for n in cited_numbers]
        row = {
            "id": q["id"],
            "type": q["type"],
            "question": q["question"],
            "answerable": q.get("answerable"),
            "expected": expected if labelled else None,
            "retrieved": retrieved,
            "answer": answer,
            "found": found,
            "cited_numbers": cited_numbers,
            "invalid_citations": invalid,
            "latency_s": round(latency, 2),
        }
        if labelled and q.get("answerable", True):
            for r in retrieved:
                r["relevant"] = m.matches(r, expected)
            row |= {
                "hit": m.hit_at_k(retrieved, expected),
                "reciprocal_rank": m.reciprocal_rank(retrieved, expected),
                "precision": m.precision_at_k(retrieved, expected),
                "source_coverage": m.source_coverage(retrieved, expected),
                "citation_accuracy": m.citation_accuracy(cited, expected),
                "key_facts": m.key_facts_present(answer or "", q["key_facts"])
                if generate
                else None,
            }
        if generate and q.get("answerable") is not None:
            row["abstention_correct"] = found == q["answerable"]
        if judge and generate:
            row["grounding"] = judge_grounding(llm, q["question"], answer, chunks)
        rows.append(row)

    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "config": {
            "vector_store": settings.vector_store,
            "embedding_model": settings.embedding_model_name,
            "llm_provider": settings.llm_provider if generate else None,
            "chat_model": settings.chat_model_name if generate else None,
            "embedding_provider": settings.embedding_provider,
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "top_k": top_k,
            "min_similarity": settings.min_similarity,
            "use_mmr": settings.use_mmr,
            "search_mode": settings.search_mode,
            "reranker": settings.reranker_model if reranker else None,
        },
        "ingestion": ingestion,
        "documents": doc_list,
        "rows": rows,
        "summary": summarise(rows, doc_list),
    }


def summarise(rows: list[dict], doc_list: list[dict]) -> dict:
    scored = [r for r in rows if "hit" in r]
    multi = [r for r in scored if r["type"] == "multi-document"]
    answerable = [r for r in rows if r.get("answerable") is True and r.get("found") is not None]
    unanswerable = [r for r in rows if r.get("answerable") is False and r.get("found") is not None]
    judged = [r for r in rows if r.get("grounding", {}).get("supported") is not None]
    return {
        "documents": len(doc_list),
        "chunks": sum(d["chunks"] for d in doc_list),
        "questions": len(rows),
        "retrieval_scored": len(scored),
        "hit_rate": m.mean(r["hit"] for r in scored),
        "mrr": m.mean(r["reciprocal_rank"] for r in scored),
        "precision": m.mean(r["precision"] for r in scored),
        "multi_doc_coverage": m.mean(r["source_coverage"] for r in multi),
        "citation_accuracy": m.mean(r.get("citation_accuracy") for r in scored),
        "invalid_citations": sum(len(r["invalid_citations"]) for r in rows),
        "key_facts": m.mean(r.get("key_facts") for r in scored),
        "grounded": m.mean(r["grounding"]["supported"] for r in judged),
        "judged": len(judged),
        "abstained_correctly": sum(r["found"] is False for r in unanswerable),
        "unanswerable": len(unanswerable),
        "answered_when_answerable": sum(r["found"] is True for r in answerable),
        "answerable": len(answerable),
        "avg_latency_s": m.mean(r["latency_s"] for r in rows),
    }


def _pct(v) -> str:
    return "n/a" if v is None else f"{v:.0%}"


def _num(v) -> str:
    return "n/a" if v is None else f"{v:.2f}"


def render_report(res: dict) -> str:
    s, c = res["summary"], res["config"]
    k = c["top_k"]
    lines = [
        f"# Evaluation report ({res['timestamp']})",
        "",
        "**Configuration:** "
        + ", ".join(f"{key}={val}" for key, val in c.items() if val is not None),
        "",
        "## Summary",
        "",
        "| Check | What is measured | Result |",
        "| --- | --- | --- |",
        f"| Ingestion | Chunks indexed | {s['chunks']} chunks from {s['documents']} documents |",
        f"| Retrieval | Hit rate@{k} (answer's page in top {k}) | {_pct(s['hit_rate'])} "
        f"of {s['retrieval_scored']} labelled questions |",
        f"| Retrieval | MRR (1.0 = right passage ranked first) | {_num(s['mrr'])} |",
        f"| Retrieval | Precision@{k} (share of top {k} relevant) | {_pct(s['precision'])} |",
        f"| Retrieval | Multi-document coverage | {_pct(s['multi_doc_coverage'])} |",
        "| Grounding | Answers fully supported by passages (LLM judge) | "
        + (
            f"{_pct(s['grounded'])} of {s['judged']} judged"
            if s["judged"]
            else "not run (use --judge) / check manually below"
        )
        + " |",
        f"| Grounding | Expected key facts present in answer | {_pct(s['key_facts'])} |",
        f"| Citations | Cited passages from the expected source/page | "
        f"{_pct(s['citation_accuracy'])}; invalid citation numbers: {s['invalid_citations']} |",
        f"| Abstention | Unanswerable questions refused | "
        f"{s['abstained_correctly']} of {s['unanswerable']} |",
        f"| Abstention | Answerable questions answered (not refused) | "
        f"{s['answered_when_answerable']} of {s['answerable']} |",
        "",
        f"Average time per question: {s['avg_latency_s'] or 0:.2f} s",
        "",
        "## Ingestion",
        "",
        "| Document | Pages | Chunks |",
        "| --- | --- | --- |",
    ]
    for d in res["documents"]:
        lines.append(f"| {d['source']} | {d['pages'] or '-'} | {d['chunks']} |")

    lines += ["", "## Questions", ""]
    for r in res["rows"]:
        lines += [f"### {r['id']} ({r['type']}): {r['question']}", ""]
        if r["expected"]:
            exp = "; ".join(
                e["source"] + (f" p. {e['page']}" if e.get("page") else "") for e in r["expected"]
            )
            lines += [f"Expected source: {exp}", ""]
        if r["answer"] is not None:
            lines += [
                "**Answer:** " + r["answer"].replace("\n", " "),
                "",
                f"Found: {r['found']} · cited: {r['cited_numbers'] or 'none'}"
                + (
                    f" · INVALID citations: {r['invalid_citations']}"
                    if r["invalid_citations"]
                    else ""
                )
                + (
                    f" · grounded: {r['grounding']['supported']}"
                    + (
                        f" (unsupported: {'; '.join(r['grounding']['unsupported_claims'])})"
                        if r["grounding"]["unsupported_claims"]
                        else ""
                    )
                    if "grounding" in r
                    else ""
                ),
                "",
            ]
        if not r["retrieved"]:
            lines += ["_No passage was retrieved (nothing passed the similarity threshold)._", ""]
            continue
        lines += [
            "| # | Source | Page | Similarity | Score | Auto relevant | Your check: relevant? "
            "| Passage start |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for i, p in enumerate(r["retrieved"], start=1):
            auto = {True: "yes", False: "no"}.get(p.get("relevant"), "")
            sim = "-" if p["similarity"] is None else f"{p['similarity']:.3f}"
            start = " ".join(p["text"].split())[:90].replace("|", "/")
            lines.append(
                f"| {i} | {p['source']} | {p['page'] or '-'} | {sim} | {p['score']:.3f} | {auto} | "
                f"| {start}... |"
            )
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--docs", nargs="+", default=[str(DEFAULT_DOCS)])
    parser.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--retrieval-only", action="store_true", help="skip answer generation")
    parser.add_argument("--judge", action="store_true", help="score grounding with the LLM")
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.0,
        help="seconds to wait between questions (e.g. 7 for the Gemini free tier)",
    )
    parser.add_argument("--out", default=str(ROOT / "evaluation" / "results"))
    args = parser.parse_args(argv)

    base = get_settings()
    with tempfile.TemporaryDirectory() as tmp:
        # A fresh, temporary index so the evaluation never touches your real one.
        settings = base.model_copy(update={"storage_dir": Path(tmp)})
        res = run(
            settings,
            [Path(d) for d in args.docs],
            load_questions(Path(args.questions)),
            top_k=args.top_k,
            generate=not args.retrieval_only,
            judge=args.judge,
            sleep=args.sleep,
        )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    (out / f"report-{stamp}.md").write_text(render_report(res), encoding="utf-8")
    (out / f"results-{stamp}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    s = res["summary"]
    print(f"Chunks indexed: {s['chunks']} from {s['documents']} documents")
    print(f"Hit rate@{args.top_k}: {_pct(s['hit_rate'])}   MRR: {_num(s['mrr'])}")
    print(f"Abstention: {s['abstained_correctly']}/{s['unanswerable']} unanswerable refused")
    print(f"Report: {out / f'report-{stamp}.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
