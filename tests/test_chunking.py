from langchain_core.documents import Document

from app.ingestion.chunking import split_documents
from app.ingestion.loaders import load_directory


def _doc(text: str, doc_id: str = "abc", page: int | None = 1) -> Document:
    return Document(page_content=text, metadata={"source": "x.pdf", "page": page, "doc_id": doc_id})


def test_chunks_respect_size_limit():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    chunks = split_documents([_doc(text)], chunk_size=300, chunk_overlap=50)
    assert len(chunks) > 1
    assert all(len(c.page_content) <= 300 for c in chunks)


def test_consecutive_chunks_overlap():
    text = " ".join(f"word{i}" for i in range(400))
    chunks = split_documents([_doc(text)], chunk_size=200, chunk_overlap=60)
    first_tail = chunks[0].page_content.split()[-3:]
    assert all(w in chunks[1].page_content for w in first_tail)


def test_metadata_is_kept_and_ids_are_unique():
    docs = [_doc("a " * 600, doc_id="d1", page=1), _doc("b " * 600, doc_id="d1", page=2)]
    chunks = split_documents(docs, chunk_size=200, chunk_overlap=20)
    ids = [c.metadata["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids))
    assert [c.metadata["chunk_index"] for c in chunks] == list(range(len(chunks)))
    assert {c.metadata["page"] for c in chunks} == {1, 2}
    assert all(c.metadata["source"] == "x.pdf" for c in chunks)


def test_short_text_stays_one_chunk():
    chunks = split_documents([_doc("Short text.")], chunk_size=1000, chunk_overlap=150)
    assert len(chunks) == 1
    assert chunks[0].metadata["chunk_id"] == "abc-0"


def test_samples_split_with_default_settings(samples_dir):
    chunks = split_documents(load_directory(samples_dir))
    assert len(chunks) >= 6
    assert all(c.page_content.strip() for c in chunks)
