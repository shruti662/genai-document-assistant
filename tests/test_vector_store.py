import pytest
from langchain_core.embeddings import Embeddings

from app.ingestion.chunking import split_documents
from app.ingestion.loaders import load_directory
from app.rag.vector_store import DocumentIndex


class KeywordEmbeddings(Embeddings):
    """Offline stand-in for OpenAI embeddings: a bag-of-words vector over a
    fixed vocabulary. Similar wording -> similar vectors, so retrieval can be
    tested deterministically without an API key or network access."""

    VOCAB = [
        "remote", "abroad", "eu", "core", "hours", "allowance", "equipment",
        "password", "mfa", "phishing", "incident", "data", "ai",
        "faiss", "chromadb", "metadata", "hit", "rate", "index",
    ]  # fmt: skip

    def _embed(self, text: str) -> list[float]:
        words = text.lower().replace(".", " ").replace(",", " ").split()
        vec = [float(sum(w.startswith(v) for w in words)) for v in self.VOCAB]
        norm = sum(x * x for x in vec) ** 0.5 or 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts):
        return [self._embed(t) for t in texts]

    def embed_query(self, text):
        return self._embed(text)


@pytest.fixture
def chunks(samples_dir):
    return split_documents(load_directory(samples_dir), chunk_size=500, chunk_overlap=50)


BACKENDS = ["faiss", "chroma", "qdrant"]


@pytest.fixture(params=BACKENDS)
def index(request, tmp_path):
    idx = DocumentIndex(KeywordEmbeddings(), request.param, tmp_path)
    yield idx
    idx.close()


def test_add_and_list_documents(index, chunks):
    added = index.add_chunks(chunks)
    assert len(added) == 3
    docs = {d["source"]: d for d in index.list_documents()}
    assert docs["remote_work_policy.pdf"]["pages"] == 2
    assert docs["it_security_guidelines.md"]["pages"] is None
    assert sum(d["chunks"] for d in docs.values()) == len(chunks)


def test_same_documents_are_not_indexed_twice(index, chunks):
    index.add_chunks(chunks)
    assert index.add_chunks(chunks) == {}
    assert sum(d["chunks"] for d in index.list_documents()) == len(chunks)


def test_search_finds_relevant_source_with_page(index, chunks):
    index.add_chunks(chunks)
    results = index.search("How many days can I work remotely from abroad in the EU?", k=2)
    top_doc, top_score = results[0]
    assert top_doc.metadata["source"] == "remote_work_policy.pdf"
    assert top_doc.metadata["page"] == 2
    assert 0 < top_score <= 1.0001


def test_search_can_be_restricted_to_documents(index, chunks):
    index.add_chunks(chunks)
    notes_id = next(
        d["doc_id"] for d in index.list_documents() if d["source"].startswith("vector_search")
    )
    results = index.search("password MFA phishing", k=3, doc_ids=[notes_id])
    assert results
    assert {d.metadata["doc_id"] for d, _ in results} == {notes_id}


def test_delete_document_removes_its_chunks(index, chunks):
    index.add_chunks(chunks)
    sec_id = next(d["doc_id"] for d in index.list_documents() if d["source"].endswith(".md"))
    assert index.delete_document(sec_id)
    assert not index.delete_document(sec_id)
    results = index.search("password MFA phishing incident", k=5)
    assert all(d.metadata["doc_id"] != sec_id for d, _ in results)


def test_index_persists_between_instances(tmp_path, chunks):
    for backend in BACKENDS:
        first = DocumentIndex(KeywordEmbeddings(), backend, tmp_path)
        first.add_chunks(chunks)
        first.close()
        reopened = DocumentIndex(KeywordEmbeddings(), backend, tmp_path)
        assert len(reopened.list_documents()) == 3
        assert reopened.search("FAISS ChromaDB metadata", k=1)
        reopened.close()


def test_empty_index_returns_no_results(index):
    assert index.search("anything") == []


def test_both_backends_return_the_same_cosine_scores(tmp_path, chunks):
    query = "remote work core hours and equipment allowance"
    scores = {}
    for backend in BACKENDS:
        index = DocumentIndex(KeywordEmbeddings(), backend, tmp_path)
        index.add_chunks(chunks)
        doc, score = index.search(query, k=1)[0]
        index.close()
        scores[backend] = (doc.metadata["chunk_id"], round(score, 3))
    # Only the top hit is compared: ChromaDB uses approximate (HNSW) search,
    # so lower-ranked results may legitimately differ from exact FAISS search.
    assert scores["faiss"] == scores["chroma"] == scores["qdrant"]
