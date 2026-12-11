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
    similarity: float = Field(description="Cosine similarity between question and passage")
    cited: bool = Field(description="Whether the answer actually cites this passage")
    text: str


class QueryResponse(BaseModel):
    question: str
    search_query: str = Field(description="Standalone question used for retrieval")
    answer: str
    found: bool = Field(description="False when the system abstained (answer not in documents)")
    sources: list[Source]
    model: str
