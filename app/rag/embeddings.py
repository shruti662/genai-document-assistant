"""Embedding model setup.

An embedding model maps a piece of text to a vector of numbers so that
texts with similar meaning end up close to each other. The SAME model must be
used for the document chunks (at indexing time) and for the user's question
(at query time); vectors from different models are not comparable.
"""

from __future__ import annotations

from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings

from app.config import Settings


class MissingAPIKeyError(RuntimeError):
    """Raised when an OpenAI call is needed but no key is configured."""


def get_embeddings(settings: Settings) -> Embeddings:
    if not settings.openai_api_key or settings.openai_api_key == "your-api-key-here":
        raise MissingAPIKeyError(
            "OPENAI_API_KEY is not set. Copy .env.example to .env and add your key."
        )
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.openai_api_key,
        chunk_size=100,  # texts per API request when embedding many chunks
    )
