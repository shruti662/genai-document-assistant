"""FastAPI application: upload documents, ask questions, get cited answers.

Run:  uvicorn app.main:app --reload     then open http://localhost:8000/docs
"""

from __future__ import annotations

import json
import logging
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Annotated
from urllib.parse import urlencode

from fastapi import Depends, FastAPI, HTTPException, Query, Response, UploadFile, status
from fastapi.responses import FileResponse
from langchain_core.language_models import BaseChatModel

from app.agent.graph import DocumentAgent
from app.config import Settings, get_settings
from app.highlight import embedding_scorer, find_highlights, render_page
from app.indexing import (
    delete_original,
    fonts_dir,
    ingest_file,
    open_index,
    original_file,
    translations_dir,
)
from app.ingestion.loaders import SUPPORTED_EXTENSIONS
from app.rag.chain import answer_question
from app.rag.embeddings import MissingAPIKeyError
from app.rag.llm import get_chat_model
from app.rag.retriever import retrieve
from app.rag.vector_store import DocumentIndex
from app.schemas import (
    AgentDownload,
    AgentRequest,
    AgentResponse,
    AgentSource,
    AgentStepOut,
    DocumentInfo,
    DocumentUploadResponse,
    PageHighlights,
    QueryRequest,
    QueryResponse,
    SearchHit,
    SearchRequest,
    SearchResponse,
    Source,
)
from app.search.rerank import Reranker, get_reranker
from app.translate.render import RENDER_VERSION

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
log = logging.getLogger(__name__)

app = FastAPI(
    title="GenAI Document Assistant",
    description=(
        "Multilingual search and question answering over your own documents. Upload PDF, "
        "DOCX, TXT or Markdown files, search them in any language (keyword + meaning, "
        "reranked), and ask questions to get answers that cite file and page."
    ),
    version="0.6.0",
)


@dataclass
class Services:
    settings: Settings
    index: DocumentIndex
    llm: BaseChatModel
    reranker: Reranker | None = None
    agent: DocumentAgent | None = None  # created on first use (keeps conversation memory)

    def get_agent(self) -> DocumentAgent:
        if self.agent is None:
            self.agent = DocumentAgent(self.index, self.llm, self.settings, self.reranker)
        return self.agent


@lru_cache
def _build_services() -> Services:
    settings = get_settings()
    index = open_index(settings)
    seed_index(index, settings)
    return Services(settings, index, get_chat_model(settings), get_reranker(settings))


def seed_index(index: DocumentIndex, settings: Settings) -> int:
    """Index the files in SEED_DIR if the index is still empty (a fresh demo container)."""
    folder = settings.seed_dir
    if not folder or index.manifest or not Path(folder).is_dir():
        return 0
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in SUPPORTED_EXTENSIONS)
    for path in files:
        try:
            ingest_file(index, path, settings)
        except Exception:  # a broken sample must not stop the app
            logging.getLogger(__name__).exception("Could not index %s", path)
    return len(files)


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
        "search_mode": settings.search_mode,
        "reranker": settings.reranker_model if settings.rerank else None,
    }


@app.post(
    "/documents",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["documents"],
)
async def upload_document(
    file: UploadFile,
    services: ServicesDep,
    ocr_languages: Annotated[
        str | None,
        Query(description="Tesseract languages for scanned pages, e.g. eng+deu (default: setting)"),
    ] = None,
) -> DocumentUploadResponse:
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
        report = ingest_file(
            services.index,
            path,
            services.settings,
            display_name=filename,
            ocr_languages=ocr_languages,
        )

    if report["status"] == "empty":
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "No extractable text found. For scanned PDFs, install Tesseract "
            "(Mac: brew install tesseract tesseract-lang) and keep OCR_ENABLED=true.",
        )
    return DocumentUploadResponse(
        document_id=report["doc_id"],
        filename=report["source"],
        status=report["status"],
        pages_processed=report["pages"],
        chunks_indexed=report["chunks"],
        ocr_pages=report["ocr_pages"],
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
    delete_original(services.settings, document_id)


def _stored_pdf(services: Services, document_id: str):
    path = original_file(services.settings, document_id)
    if path is None or path.suffix != ".pdf":
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No stored PDF for this document")
    return path


@app.get("/documents/{document_id}/file", tags=["documents"])
def download_document(document_id: str, services: ServicesDep) -> FileResponse:
    """The original uploaded file."""
    path = original_file(services.settings, document_id)
    if path is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "File not found (uploaded before 0.4?)")
    name = services.index.manifest.get(document_id, {}).get("source", path.name)
    return FileResponse(path, filename=name)


@app.get(
    "/documents/{document_id}/pages/{page}/preview",
    tags=["documents"],
    responses={200: {"content": {"image/png": {}}}},
    response_class=Response,
)
def page_preview(
    document_id: str,
    page: int,
    services: ServicesDep,
    chunk_id: str | None = None,
    terms: Annotated[list[str] | None, Query()] = None,
    query: str | None = None,
    scale: Annotated[float, Query(gt=0, le=4)] = 2.0,
) -> Response:
    """A PDF page as PNG, with a search hit's passage (and matched words) highlighted."""
    path = _stored_pdf(services, document_id)
    highlights = None
    if chunk_id:
        if chunk_id not in services.index.chunks:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Chunk not found")
        text = services.index.chunks[chunk_id]["text"]
        try:
            highlights = find_highlights(
                path, page, text, terms, query, embedding_scorer(services.index.embeddings)
            )
        except ValueError as e:
            raise HTTPException(status.HTTP_404_NOT_FOUND, str(e)) from e
    try:
        png = render_page(path, highlights, page, scale=scale)
    except ValueError as e:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(e)) from e
    return Response(png, media_type="image/png")


def _highlights_for(
    services: Services, chunk, query: str
) -> tuple[PageHighlights | None, str | None]:
    md = chunk.document.metadata
    page, doc_id = md.get("page"), md["doc_id"]
    path = original_file(services.settings, doc_id)
    if page is None or path is None or path.suffix != ".pdf":
        return None, None
    try:
        h = find_highlights(
            path,
            page,
            chunk.document.page_content,
            chunk.matched_terms,
            query,
            embedding_scorer(services.index.embeddings),
        )
    except Exception:  # a broken page must never break the search itself
        log.exception("Could not locate %s on page %s", md["chunk_id"], page)
        return None, None
    params = {"chunk_id": md["chunk_id"], "terms": chunk.matched_terms, "query": query}
    url = f"/documents/{doc_id}/pages/{page}/preview?{urlencode(params, doseq=True)}"
    return PageHighlights(**h.to_dict()), url


@app.post("/search", response_model=SearchResponse, tags=["search"])
def search(request: SearchRequest, services: ServicesDep) -> SearchResponse:
    """Find passages in any language, like Ctrl+F that understands meaning. No LLM call."""
    s = services.settings
    mode = request.mode or s.search_mode
    use_rerank = s.rerank if request.rerank is None else request.rerank
    if use_rerank and services.reranker is None:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, "The reranker is disabled (RERANK=false in .env)."
        )
    chunks = retrieve(
        services.index,
        request.query,
        k=request.top_k or s.top_k,
        min_similarity=request.min_similarity,
        doc_ids=request.document_ids,
        mode=mode,
        reranker=services.reranker if use_rerank else None,
        candidates=s.rerank_candidates,
        keyword_weight=s.hybrid_keyword_weight,
    )
    located = [
        _highlights_for(services, c, request.query) if request.highlight else (None, None)
        for c in chunks
    ]
    hits = [
        SearchHit(
            rank=i,
            filename=c.document.metadata["source"],
            page=c.document.metadata.get("page"),
            document_id=c.document.metadata["doc_id"],
            chunk_id=c.document.metadata["chunk_id"],
            score=c.score,
            similarity=c.similarity,
            keyword_score=c.keyword_score,
            rerank_score=c.rerank_score,
            matched_terms=c.matched_terms,
            text=c.document.page_content,
            highlights=located[i - 1][0],
            preview_url=located[i - 1][1],
        )
        for i, c in enumerate(chunks, start=1)
    ]
    return SearchResponse(query=request.query, mode=mode, reranked=use_rerank, hits=hits)


def _translate(services: Services, src: Path, dst: Path, target: str, source: str) -> dict:
    from app.translate.pipeline import translate_pdf
    from app.translate.render import UnsupportedLanguageError
    from app.translate.translator import LLMTranslator

    try:
        report = translate_pdf(
            src, dst, target, LLMTranslator(services.llm), fonts_dir(services.settings), source
        )
    except UnsupportedLanguageError as e:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(e)) from e
    except Exception as e:  # provider errors: invalid key, quota, retired model
        dst.unlink(missing_ok=True)
        raise HTTPException(
            status.HTTP_502_BAD_GATEWAY, f"Translation failed: {type(e).__name__}: {e}"
        ) from e
    return report.to_dict()


TargetLang = Annotated[str, Query(min_length=2, max_length=10, description="e.g. de, fr, es, zh")]
SourceLang = Annotated[str, Query(min_length=2, max_length=10)]


@app.post(
    "/translate",
    tags=["translation"],
    response_class=FileResponse,
    responses={200: {"content": {"application/pdf": {}}}},
)
async def translate_upload(
    file: UploadFile, services: ServicesDep, target: TargetLang, source: SourceLang = "en"
) -> FileResponse:
    """Translate an uploaded PDF and download it with the layout kept (nothing is indexed)."""
    filename = Path(file.filename or "document.pdf").name
    if Path(filename).suffix.lower() != ".pdf":
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Only PDF files can be translated"
        )
    content = await file.read()
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, "File larger than 25 MB")
    out_dir = translations_dir(services.settings) / "uploads"
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "upload.pdf"
        src.write_bytes(content)
        dst = out_dir / f"{Path(filename).stem}.{target}.pdf"
        report = _translate(services, src, dst, target, source)
    return FileResponse(
        dst,
        media_type="application/pdf",
        filename=dst.name,
        headers={"X-Translation-Report": json.dumps(report)},
    )


@app.get(
    "/documents/{document_id}/translation",
    tags=["translation"],
    response_class=FileResponse,
    responses={200: {"content": {"application/pdf": {}}}},
)
def translate_document(
    document_id: str, services: ServicesDep, target: TargetLang, source: SourceLang = "en"
) -> FileResponse:
    """An indexed PDF translated into `target`, layout kept (cached after the first time)."""
    src = _stored_pdf(services, document_id)
    name = Path(services.index.manifest.get(document_id, {}).get("source", src.name)).stem
    dst = translations_dir(services.settings) / f"{document_id}.{target}.v{RENDER_VERSION}.pdf"
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        _translate(services, src, dst, target, source)
    return FileResponse(dst, media_type="application/pdf", filename=f"{name}.{target}.pdf")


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
            mode=s.search_mode,
            reranker=services.reranker,
            candidates=s.rerank_candidates,
            keyword_weight=s.hybrid_keyword_weight,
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
            similarity=c.similarity,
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


@app.post("/agent", response_model=AgentResponse, tags=["agent"])
def agent(request: AgentRequest, services: ServicesDep) -> AgentResponse:
    """Give the document agent a task. It decides which tools to call (list, search, read a
    page, compare, translate), in a loop, and answers with cited sources and its steps."""
    s = services.settings
    try:
        result = services.get_agent().run(request.message, request.conversation_id)
    except Exception as e:  # provider errors: invalid key, retired model, quota exceeded
        log.exception("Agent run failed")
        raise HTTPException(
            status.HTTP_502_BAD_GATEWAY,
            f"The {s.llm_provider} model '{s.chat_model_name}' returned an error: {e}",
        ) from e
    return AgentResponse(
        conversation_id=result.conversation_id,
        answer=result.answer,
        steps=[AgentStepOut(**vars(step)) for step in result.steps],
        sources=[
            AgentSource(
                id=sid,
                filename=doc.metadata["source"],
                page=doc.metadata.get("page"),
                document_id=doc.metadata["doc_id"],
                chunk_id=doc.metadata["chunk_id"],
                text=doc.page_content,
                cited=cited,
            )
            for sid, doc, cited in result.sources
        ],
        downloads=[AgentDownload(**d) for d in result.downloads],
        hit_step_limit=result.hit_step_limit,
        model=s.chat_model_name,
    )


# The web interface (web/, built with `npm run build`) is served from the same origin as the
# API, so one container runs everything. Mounted last: API routes above take precedence.
WEB_DIST = Path(__file__).resolve().parent.parent / "web" / "dist"
if WEB_DIST.is_dir():
    from fastapi.staticfiles import StaticFiles

    app.mount("/", StaticFiles(directory=WEB_DIST, html=True), name="web")
