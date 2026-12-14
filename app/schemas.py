"""Request and response models. FastAPI uses them for validation and for the Swagger docs."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class DocumentUploadResponse(BaseModel):
    document_id: str = Field(description="Content hash of the file; the same file gets the same id")
    filename: str
    status: Literal["indexed", "already indexed"]
    pages_processed: int = Field(description="Pages with extractable text (1 for TXT/MD/DOCX)")
    chunks_indexed: int = Field(description="New chunks stored (0 if already indexed)")
    ocr_pages: int = Field(default=0, description="Scanned pages whose text was read with OCR")


class DocumentInfo(BaseModel):
    document_id: str
    filename: str
    file_type: str | None
    pages: int | None
    chunks: int


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20, description="Default: TOP_K setting")
    document_ids: list[str] | None = Field(
        default=None, description="Only search these documents (e.g. to compare two papers)"
    )
    history: list[ChatTurn] | None = Field(
        default=None, description="Earlier turns, used to understand follow-up questions"
    )
    min_similarity: float | None = Field(default=None, ge=-1, le=1)

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "question": "How many days per year can I work from another EU country?",
                    "top_k": 5,
                }
            ]
        }
    }


class Source(BaseModel):
    number: int = Field(description="The [n] used in the answer")
    filename: str
    page: int | None
    document_id: str
    chunk_id: str
    similarity: float | None = Field(
        description="Cosine similarity between question and passage (None: keyword-only hit)"
    )
    cited: bool = Field(description="Whether the answer actually cites this passage")
    text: str


SearchModeName = Literal["exact", "keyword", "vector", "hybrid"]


class SearchRequest(BaseModel):
    query: str = Field(
        min_length=1, max_length=2000, description="Words or a question, any language"
    )
    top_k: int | None = Field(default=None, ge=1, le=50, description="Default: TOP_K setting")
    mode: SearchModeName | None = Field(default=None, description="Default: SEARCH_MODE setting")
    rerank: bool | None = Field(default=None, description="Default: RERANK setting")
    document_ids: list[str] | None = Field(default=None, description="Only search these documents")
    min_similarity: float = Field(
        default=0.0, ge=-1, le=1, description="Drop vector hits below this cosine similarity"
    )
    highlight: bool = Field(
        default=True, description="Locate each PDF hit on its page (boxes in PDF points)"
    )

    model_config = {
        "json_schema_extra": {
            "examples": [{"query": "Wie viele Tage darf ich im Ausland arbeiten?", "top_k": 5}]
        }
    }


class HighlightBox(BaseModel):
    x0: float
    top: float
    x1: float
    bottom: float


class PageHighlights(BaseModel):
    page: int
    width: float = Field(
        description="Page width in PDF points (scale boxes by render width / width)"
    )
    height: float
    passage: list[HighlightBox] = Field(description="One box per line of the matched passage")
    focus: list[HighlightBox] = Field(
        description="Lines of the sentences that best match the query (strong highlight)"
    )
    terms: list[HighlightBox] = Field(description="Boxes of query words found in the passage")
    focus_text: list[str] = Field(description="The sentences that best match the query")


class SearchHit(BaseModel):
    rank: int
    filename: str
    page: int | None
    document_id: str
    chunk_id: str
    score: float = Field(description="Final ranking score (higher = better; scale depends on mode)")
    similarity: float | None = Field(description="Cosine similarity (vector search)")
    keyword_score: float | None = Field(description="BM25 score, or match count in exact mode")
    rerank_score: float | None = Field(description="Cross-encoder relevance, if reranked")
    matched_terms: list[str] = Field(description="Query words found literally in the passage")
    text: str
    highlights: PageHighlights | None = Field(
        default=None, description="Where the passage is on the PDF page (PDF hits only)"
    )
    preview_url: str | None = Field(
        default=None, description="PNG of the page with the passage highlighted (PDF hits only)"
    )


class SearchResponse(BaseModel):
    query: str
    mode: SearchModeName
    reranked: bool
    hits: list[SearchHit]


class QueryResponse(BaseModel):
    question: str
    search_query: str = Field(description="Standalone question used for retrieval")
    answer: str
    found: bool = Field(description="False when the system abstained (answer not in documents)")
    sources: list[Source]
    model: str


class AgentRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000, description="A question or a task")
    conversation_id: str | None = Field(
        default=None,
        max_length=64,
        description="Send the id from the previous response to continue a conversation",
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "message": "Compare the remote work and security policies on passwords, "
                    "then translate the remote work policy into German."
                }
            ]
        }
    }


class AgentStepOut(BaseModel):
    thought: str = Field(description="What the agent said it would do (may be empty)")
    tool: str = Field(description="The tool it chose")
    args: dict = Field(description="The arguments it chose for the tool")
    observation: str = Field(description="What the tool returned (shortened)")


class AgentSource(BaseModel):
    id: str = Field(description="The [S1], [S2], ... used in the answer")
    filename: str
    page: int | None
    document_id: str
    chunk_id: str
    text: str
    cited: bool = Field(description="Whether the answer actually cites this source")


class AgentDownload(BaseModel):
    label: str
    url: str


class AgentResponse(BaseModel):
    conversation_id: str
    answer: str
    steps: list[AgentStepOut] = Field(description="Tool calls in the order the agent made them")
    sources: list[AgentSource]
    downloads: list[AgentDownload]
    hit_step_limit: bool = Field(description="True when the agent ran out of tool steps")
    model: str
