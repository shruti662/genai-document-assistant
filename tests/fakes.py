"""Offline test doubles for the embedding model and the chat model."""

from langchain_core.embeddings import Embeddings


class KeywordEmbeddings(Embeddings):
    """Offline stand-in for OpenAI embeddings: a bag-of-words vector over a
    fixed vocabulary. Similar wording -> similar vectors, so retrieval can be
    tested deterministically without an API key or network access."""

    VOCAB = [
        "remote", "abroad", "eu", "core", "hours", "allowance", "equipment",
        "password", "mfa", "phishing", "incident", "data", "ai",
        "faiss", "chromadb", "metadata", "hit", "rate", "index",
    ]  # fmt: skip

    def _embed(self, text: str, is_query: bool = False) -> list[float]:
        words = text.lower().replace(".", " ").replace(",", " ").split()
        vec = [float(sum(w.startswith(v) for w in words)) for v in self.VOCAB]
        # Two extra "off-topic" dimensions (one for questions, one for passages): text with
        # no vocabulary words gets its own direction instead of a zero vector, so an
        # off-topic question is dissimilar (cosine 0) to every passage.
        unknown = 0.0 if any(vec) else 1.0
        vec += [unknown, 0.0] if is_query else [0.0, unknown]
        norm = sum(x * x for x in vec) ** 0.5 or 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts):
        return [self._embed(t) for t in texts]

    def embed_query(self, text):
        return self._embed(text, is_query=True)


class RecordingChatModel:
    """Minimal stand-in for a LangChain chat model.

    Returns queued replies in order and records every prompt it receives, so
    tests can check what the LLM was shown (e.g. that context was numbered).
    """

    def __init__(self, replies: list[str]):
        self.replies = list(replies)
        self.calls: list = []

    def invoke(self, messages):
        from langchain_core.messages import AIMessage

        self.calls.append(messages)
        return AIMessage(self.replies.pop(0) if self.replies else "")
