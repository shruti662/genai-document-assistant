"""Command-line interface for the pipeline built so far.

python -m app.cli ingest data/samples           # load, chunk, embed, store
python -m app.cli list                          # show indexed documents
python -m app.cli search "remote work abroad"   # hybrid search (SEARCH_MODE) with sources
python -m app.cli search "Urlaub" --mode vector --no-rerank
python -m app.cli search "abroad" --preview previews   # PNGs of PDF hits, highlighted
python -m app.cli translate data/samples/remote_work_policy.pdf --to de
python -m app.cli delete <doc_id>
"""

from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

from app.config import get_settings
from app.indexing import collect_files, delete_original, ingest_file, open_index, original_file
from app.ingestion.loaders import UnsupportedFileTypeError
from app.rag.embeddings import MissingAPIKeyError
from app.rag.retriever import SEARCH_MODES, retrieve
from app.search.rerank import get_reranker


def _source_label(metadata: dict) -> str:
    page = metadata.get("page")
    return f"{metadata['source']}" + (f", p. {page}" if page else "")


def cmd_ingest(index, settings, args) -> int:
    files = collect_files(args.paths)
    if not files:
        print("No supported files found.")
        return 1
    for f in files:
        try:
            r = ingest_file(index, f, settings, ocr_languages=args.ocr_lang)
        except (UnsupportedFileTypeError, FileNotFoundError) as e:
            print(f"  skipped  {f}: {e}")
            continue
        ocr = f", {r['ocr_pages']} pages via OCR" if r.get("ocr_pages") else ""
        print(f"  {r['status']:<16} {r['source']}  ({r['chunks']} chunks{ocr})")
    return 0


def cmd_list(index, settings, args) -> int:
    docs = index.list_documents()
    if not docs:
        print("The index is empty. Run: python -m app.cli ingest data/samples")
        return 0
    print(f"{'doc_id':<18} {'chunks':>6} {'pages':>5}  source")
    for d in docs:
        print(f"{d['doc_id']:<18} {d['chunks']:>6} {d['pages'] or '-':>5}  {d['source']}")
    return 0


def _scores(chunk) -> str:
    parts = []
    if chunk.similarity is not None:
        parts.append(f"similarity={chunk.similarity:.3f}")
    if chunk.keyword_score is not None:
        parts.append(f"keyword={chunk.keyword_score:.2f}")
    if chunk.rerank_score is not None:
        parts.append(f"rerank={chunk.rerank_score:.3f}")
    return "  ".join(parts)


def cmd_search(index, settings, args) -> int:
    mode = args.mode or settings.search_mode
    reranker = None if args.no_rerank else get_reranker(settings)
    results = retrieve(
        index,
        args.query,
        k=args.k or settings.top_k,
        doc_ids=args.doc or None,
        mode=mode,
        reranker=reranker,
        candidates=settings.rerank_candidates,
        keyword_weight=settings.hybrid_keyword_weight,
    )
    if not results:
        print("No results. Is the index empty?")
        return 0
    print(f"mode={mode}  rerank={'on' if reranker else 'off'}")
    for rank, chunk in enumerate(results, start=1):
        print(f"\n[{rank}] {_source_label(chunk.document.metadata)}   {_scores(chunk)}")
        print(textwrap.indent(textwrap.shorten(chunk.document.page_content, 400), "    "))
        if args.preview:
            saved = _save_preview(index, settings, chunk, rank, args.query, Path(args.preview))
            if saved:
                print(f"    preview: {saved}")
    return 0


def _save_preview(index, settings, chunk, rank: int, query: str, out_dir: Path) -> Path | None:
    from app.highlight import embedding_scorer, find_highlights, render_page

    md = chunk.document.metadata
    path = original_file(settings, md["doc_id"])
    if md.get("page") is None or path is None or path.suffix != ".pdf":
        return None
    scorer = embedding_scorer(index.embeddings)
    h = find_highlights(
        path, md["page"], chunk.document.page_content, chunk.matched_terms, query, scorer
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{rank:02d}-{Path(md['source']).stem}-p{md['page']}.png"
    target.write_bytes(render_page(path, h, md["page"]))
    return target


def cmd_delete(index, settings, args) -> int:
    ok = index.delete_document(args.doc_id)
    if ok:
        delete_original(settings, args.doc_id)
    print("Deleted." if ok else f"No document with id {args.doc_id}.")
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m app.cli", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="index files or folders")
    p.add_argument("paths", nargs="+")
    p.add_argument("--ocr-lang", help="Tesseract languages for scanned pages, e.g. eng+deu")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("list", help="list indexed documents")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("search", help="search indexed chunks (any language)")
    p.add_argument("query")
    p.add_argument("--mode", choices=SEARCH_MODES, help="default: SEARCH_MODE setting")
    p.add_argument("--no-rerank", action="store_true", help="skip the cross-encoder reranker")
    p.add_argument("--preview", metavar="DIR", help="save highlighted PNGs of PDF hits here")
    p.add_argument("-k", type=int, default=None, help="number of chunks (default: TOP_K)")
    p.add_argument("--doc", action="append", help="restrict to a doc_id (repeatable)")
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("translate", help="translate a PDF, keeping its layout")
    p.add_argument("pdf")
    p.add_argument("--to", required=True, help="target language code, e.g. de, fr, es, zh")
    p.add_argument("--source", default="en", help="source language code (default: en)")
    p.add_argument("-o", "--output", help="output file (default: translated/<name>.<to>.pdf)")

    p = sub.add_parser("delete", help="remove a document from the index")
    p.add_argument("doc_id")
    p.set_defaults(func=cmd_delete)
    return parser


def cmd_translate(settings, args, translator=None) -> int:
    from app.indexing import fonts_dir
    from app.rag.llm import get_chat_model
    from app.translate.pipeline import translate_pdf
    from app.translate.render import UnsupportedLanguageError
    from app.translate.translator import LLMTranslator

    src = Path(args.pdf)
    dst = Path(args.output or Path("translated") / f"{src.stem}.{args.to}.pdf")
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        translator = translator or LLMTranslator(get_chat_model(settings))
        report = translate_pdf(src, dst, args.to, translator, fonts_dir(settings), args.source)
    except (MissingAPIKeyError, UnsupportedLanguageError, FileNotFoundError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    print(
        f"Translated {report.translated_pages}/{report.pages} pages, {report.blocks} text blocks "
        f"into '{args.to}' in {report.seconds}s -> {dst}"
    )
    if report.translated_pages < report.pages:
        print("  Pages without a text layer (scans) were left as they are.")
    if report.shrunk_pages:
        print(f"  {report.shrunk_pages} page(s) use a smaller font so the longer text fits.")
    if report.overflow_pages:
        print(f"  {report.overflow_pages} page(s) still overflow; check them.")
    return 0


def main(argv: list[str] | None = None, embeddings=None, translator=None) -> int:
    args = build_parser().parse_args(argv)
    settings = get_settings()
    if args.command == "translate":  # needs no search index
        return cmd_translate(settings, args, translator)
    try:
        index = open_index(settings, embeddings)
    except MissingAPIKeyError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    return args.func(index, settings, args)


if __name__ == "__main__":
    sys.exit(main())
