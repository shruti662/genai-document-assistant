"""Embedding model setup.

An embedding model maps a piece of text to a vector of numbers so that
texts with similar meaning end up close to each other. The SAME model must be
used for the document chunks (at indexing time) and for the user's question
(at query time); vectors from different models are not comparable, which is
why each embedding model gets its own index folder (see app/indexing.py).

Providers (EMBEDDING_PROVIDER):
- local   open-source sentence-transformers model running on your machine.
          Free, no rate limits, works offline. Default:
          intfloat/multilingual-e5-small (MIT license, ~100 languages,
          384 dimensions, ~470 MB download on first use). Because it was
          trained on many languages at once, "Urlaub" (German) and
          "vacation" (English) get similar vectors: a question in one
          language finds passages in another (cross-lingual search).
          Larger options: intfloat/multilingual-e5-base, BAAI/bge-m3.
          English-only option: BAAI/bge-small-en-v1.5.
- openai  OpenAI embeddings API (paid). Default: text-embedding-3-small.
- gemini  Gemini embeddings API (free tier, multilingual). Default:
          gemini-embedding-001, cut to 768 dimensions and re-normalised. Needs no
          PyTorch and no model download, so it is what the free public demo uses
          on a 512 MB server. Document text is sent to Google.
"""

from __future__ import annotations

from langchain_core.embeddings import Embeddings

from app.config import Settings

# BGE models were trained with this instruction in front of search queries
# (not in front of passages); adding it improves retrieval.
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
# E5 models were trained with "query: " / "passage: " in front of every text and
# perform noticeably worse without them.
E5_QUERY_PREFIX = "query: "
E5_PASSAGE_PREFIX = "passage: "


def model_prompts(model: str) -> tuple[str | None, str | None]:
    """(query prefix, passage prefix) that a model family expects, if any."""
    name = model.lower()
    if "e5" in name:
        return E5_QUERY_PREFIX, E5_PASSAGE_PREFIX
    if "bge" in name and "m3" not in name:  # bge-m3 needs no instruction
        return BGE_QUERY_INSTRUCTION, None
    return None, None


class MissingAPIKeyError(RuntimeError):
    """Raised when a provider needs an API key that is not configured."""


def require_key(value: str | None, name: str) -> str:
    if not value or value.startswith("your-"):
        raise MissingAPIKeyError(f"{name} is not set. Copy .env.example to .env and add your key.")
    return value


class GeminiEmbeddings(Embeddings):
    """Gemini embeddings with the right task type for each side of the search, scaled to
    length 1 so dot product = cosine similarity (shortened Gemini vectors are not)."""

    def __init__(self, inner):
        self.inner = inner

    @staticmethod
    def _unit(vector: list[float]) -> list[float]:
        norm = sum(x * x for x in vector) ** 0.5 or 1.0
        return [x / norm for x in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self.inner.embed_documents(texts, task_type="RETRIEVAL_DOCUMENT")
        return [self._unit(v) for v in vectors]

    def embed_query(self, text: str) -> list[float]:
        return self._unit(self.inner.embed_query(text, task_type="RETRIEVAL_QUERY"))


def get_embeddings(settings: Settings) -> Embeddings:
    model = settings.embedding_model_name
    if settings.embedding_provider == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GeminiEmbeddings(
            GoogleGenerativeAIEmbeddings(
                model=model if "/" in model else f"models/{model}",
                google_api_key=require_key(settings.google_api_key, "GOOGLE_API_KEY"),
                output_dimensionality=768,
            )
        )
    if settings.embedding_provider == "local":
        from langchain_huggingface import HuggingFaceEmbeddings

        query_prefix, passage_prefix = model_prompts(model)
        encode_kwargs = {"normalize_embeddings": True}  # unit vectors -> cosine similarity
        query_kwargs = {"normalize_embeddings": True}
        if passage_prefix:
            encode_kwargs["prompt"] = passage_prefix
        if query_prefix:
            query_kwargs["prompt"] = query_prefix
        return HuggingFaceEmbeddings(
            model_name=model,
            encode_kwargs=encode_kwargs,
            query_encode_kwargs=query_kwargs,
        )

    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(
        model=model,
        api_key=require_key(settings.openai_api_key, "OPENAI_API_KEY"),
        chunk_size=100,  # texts per API request when embedding many chunks
    )
