"""Document loading: files on disk -> LangChain `Document` objects.

Each returned Document holds the text of one page (PDF) or one whole file
(TXT, MD, DOCX) plus metadata that travels with it all the way to the final
answer, which is what makes cited, sourced answers possible:

    source     file name shown to the user, e.g. "handbook.pdf"
    page       1-based page number (PDFs), None for other formats
    doc_id     stable id derived from the file's bytes (SHA-256 prefix),
               so re-uploading the same file never indexes it twice
    file_type  "pdf", "docx", "txt" or "md"
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader, TextLoader
from langchain_core.documents import Document

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


class UnsupportedFileTypeError(ValueError):
    """Raised for file types the assistant cannot read."""


def compute_doc_id(path: Path) -> str:
    """Return a short, stable id for a file based on its content."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return digest[:16]


def clean_text(text: str) -> str:
    """Normalise whitespace that PDF/DOCX extraction typically leaves behind."""
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)  # runs of spaces/tabs -> one space
    text = re.sub(r" *\n *", "\n", text)  # trim spaces around line breaks
    text = re.sub(r"\n{3,}", "\n\n", text)  # keep paragraph breaks, drop extra blank lines
    return text.strip()


def _raw_documents(path: Path) -> list[Document]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return PyPDFLoader(str(path)).load()  # one Document per page
    if suffix == ".docx":
        return Docx2txtLoader(str(path)).load()
    if suffix in {".txt", ".md"}:
        return TextLoader(str(path), encoding="utf-8", autodetect_encoding=True).load()
    raise UnsupportedFileTypeError(
        f"Unsupported file type '{suffix}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
    )


def load_document(path: str | Path, display_name: str | None = None) -> list[Document]:
    """Load one file and return cleaned, non-empty Documents with metadata.

    `display_name` lets the API keep the user's original upload name even
    when the file was saved under a temporary path.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)

    doc_id = compute_doc_id(path)
    file_type = path.suffix.lower().lstrip(".")
    source = display_name or path.name

    documents: list[Document] = []
    for raw in _raw_documents(path):
        text = clean_text(raw.page_content)
        if not text:  # scanned/blank pages have no extractable text
            continue
        page = raw.metadata.get("page")
        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": source,
                    "page": page + 1 if isinstance(page, int) else None,
                    "doc_id": doc_id,
                    "file_type": file_type,
                },
            )
        )
    return documents


def load_directory(directory: str | Path) -> list[Document]:
    """Load every supported file in a directory (recursively), sorted by path."""
    directory = Path(directory)
    files = sorted(
        p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    documents: list[Document] = []
    for file in files:
        documents.extend(load_document(file))
    return documents
