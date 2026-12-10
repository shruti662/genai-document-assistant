"""Application settings.

All tunable values (models, chunking, retrieval, storage) are read from
environment variables or a local `.env` file, so experiments never require
code changes. See `.env.example` for the full list.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # OpenAI
    openai_api_key: str | None = None
    embedding_model: str = "text-embedding-3-small"
    chat_model: str | None = None  # used from week 2 (answer generation)

    # Chunking
    chunk_size: int = Field(default=1000, gt=0)
    chunk_overlap: int = Field(default=150, ge=0)

    # Retrieval
    top_k: int = Field(default=4, gt=0)

    # Vector store
    vector_store: Literal["faiss", "chroma", "qdrant"] = "faiss"
    storage_dir: Path = Path("storage")
    qdrant_url: str | None = None  # e.g. http://localhost:6333; empty = embedded local mode

    @field_validator("chunk_overlap")
    @classmethod
    def overlap_smaller_than_chunk(cls, v: int, info):
        size = info.data.get("chunk_size", 1000)
        if v >= size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        return v


@lru_cache
def get_settings() -> Settings:
    return Settings()
