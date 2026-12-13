"""Glue between ingestion and the vector store, shared by the CLI and (later) the API."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from langchain_core.embeddings import Embeddings

from app.config import Settings
from app.ingestion.chunking import split_documents
from app.ingestion.loaders import SUPPORTED_EXTENSIONS, load_document
from app.ingestion.ocr import OcrConfig, ocr_sidecar, save_words
from app.rag.embeddings import get_embeddings
from app.rag.vector_store import DocumentIndex


def index_dir(settings: Settings) -> Path:
    """One index folder per embedding model: vectors from different models can't be mixed."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", settings.embedding_model_name).strip("-").lower()
    return Path(settings.storage_dir) / f"{settings.embedding_provider}-{slug}"


def originals_dir(settings: Settings) -> Path:
    """Uploaded files are kept here (named by doc_id) so search hits can be shown on the page."""
    return Path(settings.storage_dir) / "files"


def fonts_dir(settings: Settings) -> Path:
    """Fonts downloaded for translated PDFs."""
    return Path(settings.storage_dir) / "fonts"


def translations_dir(settings: Settings) -> Path:
    return Path(settings.storage_dir) / "translations"


def original_file(settings: Settings, doc_id: str) -> Path | None:
    matches = sorted(
        p for p in originals_dir(settings).glob(f"{doc_id}.*") if not p.name.endswith(".ocr.json")
    )
    return matches[0] if matches else None


def delete_original(settings: Settings, doc_id: str) -> None:
    path = original_file(settings, doc_id)
    if path is not None:
        ocr_sidecar(path).unlink(missing_ok=True)
        path.unlink(missing_ok=True)


def ocr_config(settings: Settings, languages: str | None = None) -> OcrConfig | None:
    if not settings.ocr_enabled:
        return None
    return OcrConfig(languages=languages or settings.ocr_languages, dpi=settings.ocr_dpi)


def open_index(settings: Settings, embeddings: Embeddings | None = None) -> DocumentIndex:
    return DocumentIndex(
        embeddings or get_embeddings(settings),
        settings.vector_store,
        index_dir(settings),
        qdrant_url=settings.qdrant_url,
    )


def collect_files(paths: list[str | Path]) -> list[Path]:
    files: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            files.extend(
                sorted(f for f in p.rglob("*") if f.suffix.lower() in SUPPORTED_EXTENSIONS)
            )
        else:
            files.append(p)
    return files


def ingest_file(
    index: DocumentIndex,
    path: Path,
    settings: Settings,
    display_name: str | None = None,
    ocr_languages: str | None = None,
) -> dict:
    """Load, chunk and index one file. Returns a short report for the caller."""
    ocr_words: dict[int, list[dict]] = {}
    pages = load_document(
        path,
        display_name=display_name,
        ocr=ocr_config(settings, ocr_languages),
        ocr_words=ocr_words,
    )
    if not pages:
        return {
            "source": display_name or path.name,
            "status": "empty",
            "chunks": 0,
            "pages": 0,
            "ocr_pages": 0,
        }
    chunks = split_documents(pages, settings.chunk_size, settings.chunk_overlap)
    added = index.add_chunks(chunks)
    doc_id = pages[0].metadata["doc_id"]
    target = originals_dir(settings) / f"{doc_id}{path.suffix.lower()}"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    if ocr_words:
        save_words(ocr_sidecar(target), ocr_words)
    return {
        "source": pages[0].metadata["source"],
        "doc_id": doc_id,
        "status": "indexed" if added else "already indexed",
        "chunks": added.get(doc_id, 0),
        "pages": len(pages),  # pages with extractable text (1 for TXT/MD/DOCX)
        "ocr_pages": sum(bool(p.metadata.get("ocr")) for p in pages),
    }
