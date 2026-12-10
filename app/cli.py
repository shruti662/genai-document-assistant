"""Command-line interface for the pipeline built so far.

    python -m app.cli ingest data/samples           # load, chunk, embed, store
    python -m app.cli list                          # show indexed documents
    python -m app.cli search "remote work abroad"   # semantic search with sources
    python -m app.cli delete <doc_id>

Answer generation (`ask`) is added in week 2 on top of `search`.
"""

from __future__ import annotations

import argparse
import sys
import textwrap

from app.config import get_settings
from app.indexing import collect_files, ingest_file, open_index
from app.ingestion.loaders import UnsupportedFileTypeError
from app.rag.embeddings import MissingAPIKeyError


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
            r = ingest_file(index, f, settings)
        except (UnsupportedFileTypeError, FileNotFoundError) as e:
            print(f"  skipped  {f}: {e}")
            continue
        print(f"  {r['status']:<16} {r['source']}  ({r['chunks']} chunks)")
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


def cmd_search(index, settings, args) -> int:
    results = index.search(args.query, k=args.k or settings.top_k, doc_ids=args.doc or None)
    if not results:
        print("No results. Is the index empty?")
        return 0
    for rank, (doc, score) in enumerate(results, start=1):
        print(f"\n[{rank}] {_source_label(doc.metadata)}   similarity={score:.3f}")
        print(textwrap.indent(textwrap.shorten(doc.page_content, 400), "    "))
    return 0


def cmd_delete(index, settings, args) -> int:
    ok = index.delete_document(args.doc_id)
    print("Deleted." if ok else f"No document with id {args.doc_id}.")
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m app.cli", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="index files or folders")
    p.add_argument("paths", nargs="+")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("list", help="list indexed documents")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("search", help="semantic search over indexed chunks")
    p.add_argument("query")
    p.add_argument("-k", type=int, default=None, help="number of chunks (default: TOP_K)")
    p.add_argument("--doc", action="append", help="restrict to a doc_id (repeatable)")
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("delete", help="remove a document from the index")
    p.add_argument("doc_id")
    p.set_defaults(func=cmd_delete)
    return parser


def main(argv: list[str] | None = None, embeddings=None) -> int:
    args = build_parser().parse_args(argv)
    settings = get_settings()
    try:
        index = open_index(settings, embeddings)
    except MissingAPIKeyError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    return args.func(index, settings, args)


if __name__ == "__main__":
    sys.exit(main())
