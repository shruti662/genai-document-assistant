"""Embedding model setup.

An embedding model maps a piece of text to a vector of numbers so that
texts with similar meaning end up close to each other. The SAME model must be
used for the document chunks (at indexing time) and for the user's question
(at query time); vectors from different models are not comparable, which is
why each embedding model gets its own index folder (see app/indexing.py).

Providers (EMBEDDING_PROVIDER):
- local   open-source sentence-transformers model running on your machine.
          Free, no rate limits, works offline. Default: BAAI/bge-small-en-v1.5
          (384 dimensions, ~130 MB download on first use).
- openai  OpenAI embeddings API (paid). Default: text-embedding-3-small.
"""

from __future__ import annotations

from langchain_core.embeddings import Embeddings

from app.config import Settings

# BGE models were trained with this instruction in front of search queries
# (not in front of passages); adding it improves retrieval.
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class MissingAPIKeyError(RuntimeError):
    """Raised when a provider needs an API key that is not configured."""


def require_key(value: str | None, name: str) -> str:
    if not value or value.startswith("your-"):
        raise MissingAPIKeyError(f"{name} is not set. Copy .env.example to .env and add your key.")
    return value


def get_embeddings(settings: Settings) -> Embeddings:
    model = settings.embedding_model_name
    if settings.embedding_provider == "local":
        from langchain_huggingface import HuggingFaceEmbeddings

        query_kwargs = {"normalize_embeddings": True}
        if "bge" in model.lower():
            query_kwargs["prompt"] = BGE_QUERY_INSTRUCTION
        return HuggingFaceEmbeddings(
            model_name=model,
            encode_kwargs={"normalize_embeddings": True},  # unit vectors -> cosine similarity
            query_encode_kwargs=query_kwargs,
        )

    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(
        model=model,
        api_key=require_key(settings.openai_api_key, "OPENAI_API_KEY"),
        chunk_size=100,  # texts per API request when embedding many chunks
    )
