"""The tools the agent can call.

Each tool is a plain Python function with a docstring and typed arguments.
LangChain turns them into tool (function) schemas that the model sees, so the
docstrings are written for the model: they say WHEN to use the tool.

Grounding: every passage a tool shows the model gets a source id (S1, S2, ...)
from the conversation's SourceBook. The final answer cites those ids, and the
API builds the source list from the SourceBook, never from the model's text,
so the agent cannot invent a file name or a page number.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_core.tools import BaseTool, tool

from app.config import Settings
from app.indexing import original_file
from app.rag.retriever import retrieve
from app.rag.vector_store import DocumentIndex
from app.search.rerank import Reranker
from app.translate.render import COMPLEX_SCRIPTS

MAX_PASSAGE_CHARS = 800  # per passage shown to the model (keeps the free-tier prompts small)
MAX_PAGE_CHARS = 4000


@dataclass
class Source:
    id: str  # "S1", "S2", ...
    document: Document


@dataclass
class SourceBook:
    """Every passage the tools have shown the model in one conversation, with a stable id."""

    sources: dict[str, Source] = field(default_factory=dict)
    _by_chunk: dict[str, str] = field(default_factory=dict)
    downloads: list[dict] = field(default_factory=list)  # links made during the current request

    def add(self, doc: Document) -> str:
        key = doc.metadata["chunk_id"]
        if key not in self._by_chunk:
            sid = f"S{len(self.sources) + 1}"
            self._by_chunk[key] = sid
            self.sources[sid] = Source(sid, doc)
        return self._by_chunk[key]


def _location(doc: Document) -> str:
    page = doc.metadata.get("page")
    return f"{doc.metadata.get('source')}" + (f", page {page}" if page is not None else "")


def _shorten(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " ..."


def build_tools(
    index: DocumentIndex,
    settings: Settings,
    book: SourceBook,
    reranker: Reranker | None = None,
) -> list[BaseTool]:
    """Tools bound to one index and one conversation's SourceBook."""

    def resolve(document: str) -> str | None:
        """Accept a document id or a file name (models often use the name)."""
        if document in index.manifest:
            return document
        wanted = document.strip().lower()
        for doc_id, entry in index.manifest.items():
            name = str(entry["source"]).lower()
            if wanted in (name, name.rsplit(".", 1)[0]) or doc_id.startswith(wanted):
                return doc_id
        return None

    def search(query: str, doc_ids: list[str] | None, k: int) -> list[Document]:
        chunks = retrieve(
            index,
            query,
            k=k,
            min_similarity=settings.min_similarity,
            doc_ids=doc_ids,
            mode=settings.search_mode,
            reranker=reranker,
            candidates=settings.rerank_candidates,
            keyword_weight=settings.hybrid_keyword_weight,
        )
        return [c.document for c in chunks]

    def show(docs: list[Document]) -> str:
        return "\n\n".join(
            f"[{book.add(d)}] {_location(d)}\n{_shorten(d.page_content, MAX_PASSAGE_CHARS)}"
            for d in docs
        )

    @tool
    def list_documents() -> str:
        """List the documents in the library: id, file name and number of pages.
        Call this first when you don't know which documents exist."""
        docs = index.list_documents()
        if not docs:
            return "The library is empty. The user has to upload documents first."
        return "\n".join(
            f"- id={d['doc_id']} | {d['source']} | "
            + (f"{d['pages']} pages" if d["pages"] else d["file_type"] or "text")
            for d in docs
        )

    @tool
    def search_documents(query: str, documents: list[str] | None = None, top_k: int = 5) -> str:
        """Search the documents by meaning and keywords, in any language.
        Returns the best matching passages with source ids. `documents` optionally limits
        the search to some document ids or file names."""
        doc_ids = None
        if documents:
            doc_ids = [d for d in map(resolve, documents) if d]
            if not doc_ids:
                return f"No document matches {documents}. Call list_documents to see the ids."
        docs = search(query, doc_ids, max(1, min(top_k, 10)))
        return show(docs) if docs else "No matching passages found. Try other words."

    @tool
    def read_page(document: str, page: int) -> str:
        """Read the full text of one page of a document (document id or file name, page number
        starting at 1). Use it when a search passage is cut off or you need its surroundings."""
        doc_id = resolve(document)
        if doc_id is None:
            return f"Unknown document '{document}'. Call list_documents to see the ids."
        chunks = sorted(
            (index.get_chunk(cid) for cid in index.manifest[doc_id]["chunk_ids"]),
            key=lambda d: d.metadata.get("chunk_index", 0),
        )
        on_page = [d for d in chunks if d.metadata.get("page") == page]
        if not on_page:
            pages = sorted({d.metadata.get("page") for d in chunks if d.metadata.get("page")})
            return f"Page {page} has no text. Pages with text: {pages or 'none (not a PDF)'}."
        # chunks overlap a little; the overlap is harmless for reading
        text = "\n".join(d.page_content for d in on_page)
        page_doc = Document(
            page_content=text,
            metadata={**on_page[0].metadata, "chunk_id": f"{doc_id}-page-{page}"},
        )
        sid = book.add(page_doc)
        return f"[{sid}] {_location(page_doc)}\n{_shorten(text, MAX_PAGE_CHARS)}"

    @tool
    def compare_documents(question: str, documents: list[str]) -> str:
        """Compare two or more documents on one question: searches each document separately
        and lists the best passages per document, so differences are easy to see."""
        resolved = [(d, resolve(d)) for d in documents]
        unknown = [d for d, r in resolved if r is None]
        if unknown:
            return f"Unknown documents {unknown}. Call list_documents to see the ids."
        doc_ids = list(dict.fromkeys(r for _, r in resolved))
        if len(doc_ids) < 2:
            return "Give at least two different documents to compare."
        parts = []
        for doc_id in doc_ids:
            name = index.manifest[doc_id]["source"]
            docs = search(question, [doc_id], 3)
            parts.append(f"=== {name} ===\n" + (show(docs) if docs else "Nothing relevant found."))
        return "\n\n".join(parts)

    @tool
    def translate_document(document: str, target_language: str) -> str:
        """Make a download link for a translated copy of a whole PDF, with the layout kept.
        target_language is a language code such as de, fr, es, it, zh, ja.
        The translation is made when the user opens the link (it can take a minute)."""
        doc_id = resolve(document)
        if doc_id is None:
            return f"Unknown document '{document}'. Call list_documents to see the ids."
        path = original_file(settings, doc_id)
        if path is None or path.suffix.lower() != ".pdf":
            return "Only PDF documents can be translated as files."
        lang = target_language.strip().lower()
        if not lang.isalpha() or not 2 <= len(lang) <= 3:
            return "Use a language code such as de, fr or es."
        if lang in COMPLEX_SCRIPTS:
            return f"Translating PDFs into '{lang}' is not supported yet."
        name = index.manifest[doc_id]["source"]
        url = f"/documents/{doc_id}/translation?target={lang}"
        book.downloads.append({"label": f"{name} ({lang})", "url": url})
        return f"Download link for {name} in '{lang}': {url}"

    return [list_documents, search_documents, read_page, compare_documents, translate_document]
