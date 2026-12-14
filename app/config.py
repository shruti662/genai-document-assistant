"""Application settings.

All tunable values (models, chunking, retrieval, storage) are read from
environment variables or a local `.env` file, so experiments never require
code changes. See `.env.example` for the full list.
"""

from functools import lru_cache
from pathlib import Path
from typing import ClassVar, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Providers. The free setup is the default: Gemini free tier for answers and a local
    # open-source embedding model (no API calls, no cost, works offline).
    llm_provider: Literal["gemini", "openai"] = "gemini"
    embedding_provider: Literal["local", "openai", "gemini"] = "local"

    # API keys (only the ones for the chosen providers are needed)
    google_api_key: str | None = None
    openai_api_key: str | None = None

    # Models. Empty = the provider's default below.
    chat_model: str | None = None
    embedding_model: str | None = None
    chat_temperature: float | None = None  # None = model default (some models only allow default)

    DEFAULT_CHAT_MODELS: ClassVar[dict[str, str]] = {
        "gemini": "gemini-3.5-flash-lite",
        "openai": "gpt-6-luna",
    }
    DEFAULT_EMBEDDING_MODELS: ClassVar[dict[str, str]] = {
        # Multilingual (~100 languages): a question in one language finds passages in another.
        "local": "intfloat/multilingual-e5-small",
        "openai": "text-embedding-3-small",
        # Gemini API, free tier: no model download, so it fits small (512 MB) free servers
        "gemini": "gemini-embedding-001",
    }

    # Chunking
    chunk_size: int = Field(default=1000, gt=0)
    chunk_overlap: int = Field(default=150, ge=0)

    # Retrieval
    top_k: int = Field(default=4, gt=0)
    # Chunks below this cosine similarity are ignored. If nothing passes, the API answers
    # "not found" without calling the LLM. Tune with the evaluation script.
    min_similarity: float = Field(default=0.2, ge=-1, le=1)
    use_mmr: bool = False  # diversify the top-k with maximal marginal relevance
    # exact (Ctrl+F) | keyword (BM25) | vector (embeddings) | hybrid (BM25 + vector, fused)
    search_mode: Literal["exact", "keyword", "vector", "hybrid"] = "hybrid"
    # Weight of the keyword ranking in hybrid search. Empty = automatic: query-term
    # coverage, or 0 when under half of the query's words occur in the documents.
    hybrid_keyword_weight: float | None = Field(default=None, ge=0)
    rerank: bool = True  # re-score the top candidates with a multilingual cross-encoder
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_candidates: int = Field(default=20, gt=0)  # how many candidates the reranker sees

    # Agent (POST /agent): the most tool rounds per request. Each round is one LLM call,
    # so this caps cost and free-tier rate-limit use, and stops endless loops.
    agent_max_steps: int = Field(default=6, ge=1, le=15)

    # OCR for scanned PDF pages (needs the Tesseract program, see app/ingestion/ocr.py)
    ocr_enabled: bool = True
    ocr_languages: str = "eng+deu"  # Tesseract language codes joined by "+"
    ocr_dpi: int = Field(default=300, ge=72, le=600)

    # Vector store
    vector_store: Literal["faiss", "chroma", "qdrant"] = "faiss"
    storage_dir: Path = Path("storage")
    qdrant_url: str | None = None  # e.g. http://localhost:6333; empty = embedded local mode
    # Index these files when the index is empty (used by the public demo: data/samples)
    seed_dir: Path | None = None

    @field_validator("chunk_overlap")
    @classmethod
    def overlap_smaller_than_chunk(cls, v: int, info):
        size = info.data.get("chunk_size", 1000)
        if v >= size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        return v

    @property
    def chat_model_name(self) -> str:
        return self.chat_model or self.DEFAULT_CHAT_MODELS[self.llm_provider]

    @property
    def embedding_model_name(self) -> str:
        return self.embedding_model or self.DEFAULT_EMBEDDING_MODELS[self.embedding_provider]


@lru_cache
def get_settings() -> Settings:
    return Settings()
