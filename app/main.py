"""FastAPI application: upload documents, ask questions, get cited answers.

Run:  uvicorn app.main:app --reload     then open http://localhost:8000/docs
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, UploadFile, status
from langchain_core.language_models import BaseChatModel

from app.config import Settings, get_settings
from app.indexing import ingest_file, open_index
from app.ingestion.loaders import SUPPORTED_EXTENSIONS
from app.rag.chain import answer_question
from app.rag.embeddings import MissingAPIKeyError
from app.rag.llm import get_chat_model
from app.rag.vector_store import DocumentIndex
from app.schemas import (
    DocumentInfo,
    DocumentUploadResponse,
    QueryRequest,
    QueryResponse,
    Source,
)

MAX_UPLOAD_BYTES = 25 * 1024 * 1024

app = FastAPI(
    title="GenAI Document Assistant",
    description=(
        "Retrieval-augmented generation over your own documents. Upload PDF, DOCX, TXT or "
        "Markdown files, then ask questions and get answers that cite file and page."
    ),
    version="0.2.0",
)


@dataclass
class Services:
    settings: Settings
    index: DocumentIndex
    llm: BaseChatModel


@lru_cache
def _build_services() -> Services:
    settings = get_settings()
    return Services(settings, open_index(settings), get_chat_model(settings))


def get_services() -> Services:
    try:
        return _build_services()
    except MissingAPIKeyError as e:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(e)) from e


ServicesDep = Annotated[Services, Depends(get_services)]


@app.get("/health", tags=["system"])
def health(settings: Annotated[Settings, Depends(get_settings)]) -> dict:
    return {
        "status": "ok",
        "vector_store": settings.vector_store,
        "embedding_model": settings.embedding_model_name,
        "llm_provider": settings.llm_provider,
        "chat_model": settings.chat_model_name,
        "embedding_provider": settings.embedding_provider,
    }


@app.post(
    "/documents",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["documents"],
)
async def upload_document(file: UploadFile, services: ServicesDep) -> DocumentUploadResponse:
    filename = Path(file.filename or "upload").name
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            f"Unsupported file type '{suffix}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}",
        )
    content = await file.read()
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, "File larger than 25 MB")

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"upload{suffix}"
        path.write_bytes(content)
        report = ingest_file(services.index, path, services.settings, display_name=filename)

    if report["status"] == "empty":
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "No extractable text found. Scanned PDFs need OCR, which is not supported yet.",
        )
    return DocumentUploadResponse(
        document_id=report["doc_id"],
        filename=report["source"],
        status=report["status"],
        pages_processed=report["pages"],
        chunks_indexed=report["chunks"],
    )


@app.get("/documents", response_model=list[DocumentInfo], tags=["documents"])
def list_documents(services: ServicesDep) -> list[DocumentInfo]:
    return [
        DocumentInfo(
            document_id=d["doc_id"],
            filename=d["source"],
            file_type=d["file_type"],
            pages=d["pages"],
            chunks=d["chunks"],
        )
        for d in services.index.list_documents()
    ]


@app.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["documents"])
def delete_document(document_id: str, services: ServicesDep) -> None:
    if not services.index.delete_document(document_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found")


@app.post("/query", response_model=QueryResponse, tags=["question answering"])
def query(request: QueryRequest, services: ServicesDep) -> QueryResponse:
    s = services.settings
    try:
        result = answer_question(
            request.question,
            services.index,
            services.llm,
            k=request.top_k or s.top_k,
            min_similarity=s.min_similarity
            if request.min_similarity is None
            else request.min_similarity,
            doc_ids=request.document_ids,
            history=[t.model_dump() for t in request.history] if request.history else None,
            use_mmr=s.use_mmr,
        )
    except Exception as e:  # provider errors: invalid key, retired model, quota exceeded
        raise HTTPException(
            status.HTTP_502_BAD_GATEWAY,
            f"The {s.llm_provider} model '{s.chat_model_name}' returned an error: {e}",
        ) from e
    sources = [
        Source(
            number=i,
            filename=c.document.metadata["source"],
            page=c.document.metadata.get("page"),
            document_id=c.document.metadata["doc_id"],
            chunk_id=c.document.metadata["chunk_id"],
            similarity=round(c.score, 4),
            cited=i in result.cited,
            text=c.document.page_content,
        )
        for i, c in enumerate(result.chunks, start=1)
    ]
    return QueryResponse(
        question=result.question,
        search_query=result.search_query or result.question,
        answer=result.answer,
        found=result.found,
        sources=sources,
        model=s.chat_model_name,
    )
