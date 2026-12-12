import pytest

from app.ingestion.chunking import split_documents
from app.ingestion.loaders import load_directory
from app.rag.chain import (
    NOT_FOUND,
    answer_question,
    extract_citations,
    format_context,
    message_text,
)
from app.rag.retriever import retrieve
from app.rag.vector_store import DocumentIndex
from tests.fakes import KeywordEmbeddings, RecordingChatModel


@pytest.fixture
def index(samples_dir, tmp_path):
    idx = DocumentIndex(KeywordEmbeddings(), "faiss", tmp_path)
    idx.add_chunks(split_documents(load_directory(samples_dir), 500, 50))
    return idx


def test_extract_citations_separates_valid_and_invalid():
    assert extract_citations("A [1]. B [3][2]. C [7].", n_passages=3) == ([1, 2, 3], [7])


def test_context_is_numbered_with_source_and_page(index):
    chunks = retrieve(index, "work from abroad EU", k=2)
    context = format_context(chunks)
    assert context.startswith("[1] (remote_work_policy.pdf, p. 2)")
    assert "[2] (" in context


def test_answer_uses_retrieved_context_and_reports_citations(index):
    llm = RecordingChatModel(["Up to 20 working days per year [1]."])
    result = answer_question("How long can I work from abroad in the EU?", index, llm, k=3)
    assert result.found
    assert result.cited == [1]
    assert result.chunks[0].document.metadata["page"] == 2
    system, user = llm.calls[0]
    assert "ONLY the numbered context passages" in system.content
    assert "[1] (remote_work_policy.pdf, p. 2)" in user.content


def test_retrieval_gate_abstains_without_calling_llm(index):
    llm = RecordingChatModel(["should not be used"])
    result = answer_question("What is the capital of France?", index, llm, min_similarity=0.3)
    assert not result.found
    assert result.answer == NOT_FOUND
    assert llm.calls == []


def test_model_abstention_is_detected(index):
    llm = RecordingChatModel([NOT_FOUND])
    result = answer_question("remote work salary bonus", index, llm, min_similarity=0.0)
    assert not result.found


def test_follow_up_question_is_rewritten_before_retrieval(index):
    llm = RecordingChatModel(
        ["How many days can I work remotely from another EU country?", "20 days [1]."]
    )
    history = [
        {"role": "user", "content": "What does the remote work policy say?"},
        {"role": "assistant", "content": "It covers eligibility, core hours and abroad rules."},
    ]
    result = answer_question("And from abroad?", index, llm, history=history)
    assert result.search_query.startswith("How many days")
    assert "Latest question: And from abroad?" in llm.calls[0][0].content
    assert result.chunks[0].document.metadata["page"] == 2


def test_mmr_returns_k_distinct_chunks(index):
    chunks = retrieve(index, "remote work equipment allowance core hours", k=3, use_mmr=True)
    ids = [c.document.metadata["chunk_id"] for c in chunks]
    assert len(ids) == 3 == len(set(ids))


def test_document_filter_limits_sources(index):
    notes_id = next(d["doc_id"] for d in index.list_documents() if d["source"].endswith(".txt"))
    llm = RecordingChatModel(["FAISS is a library [1]."])
    result = answer_question(
        "FAISS ChromaDB index", index, llm, doc_ids=[notes_id], min_similarity=0.0
    )
    assert {c.document.metadata["doc_id"] for c in result.chunks} == {notes_id}


def test_message_text_keeps_only_text_blocks():
    from langchain_core.messages import AIMessage

    gemini_style = AIMessage(
        content=[
            {"type": "thinking", "thinking": "internal"},
            {"type": "text", "text": "Python and C++ [3]", "extras": {"signature": "abc"}},
            {"type": "text", "text": "[4]."},
        ]
    )
    assert message_text(gemini_style) == "Python and C++ [3][4]."
    assert message_text(AIMessage(content="  plain answer [1]  ")) == "plain answer [1]"


def test_answer_from_content_blocks_is_clean_and_citations_are_found(index):
    class BlockLLM:
        def invoke(self, messages):
            from langchain_core.messages import AIMessage

            return AIMessage(
                content=[{"type": "text", "text": "20 days [1].", "extras": {"signature": "x"}}]
            )

    result = answer_question("How long can I work from abroad in the EU?", index, BlockLLM())
    assert result.answer == "20 days [1]."
    assert result.cited == [1]
