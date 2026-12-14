import pytest

from app.agent.graph import DocumentAgent, recent_window, tool_rounds
from app.agent.tools import SourceBook, build_tools
from app.config import Settings
from app.indexing import ingest_file
from app.rag.vector_store import DocumentIndex
from tests.fakes import KeywordEmbeddings, ScriptedToolModel


@pytest.fixture
def settings(tmp_path):
    return Settings(
        _env_file=None,
        storage_dir=tmp_path,
        chunk_size=500,
        chunk_overlap=50,
        rerank=False,
        ocr_enabled=False,
        agent_max_steps=3,
    )


@pytest.fixture
def index(settings, samples_dir, tmp_path):
    idx = DocumentIndex(KeywordEmbeddings(), "faiss", tmp_path / "index")
    for path in sorted(samples_dir.iterdir()):
        ingest_file(idx, path, settings)
    return idx


@pytest.fixture
def tools(index, settings):
    book = SourceBook()
    return {t.name: t for t in build_tools(index, settings, book)}, book


def doc_id(index, name):
    return next(d for d, e in index.manifest.items() if e["source"] == name)


# ------------------------------------------------------------------- tools
def test_list_documents_shows_ids_and_names(tools, index):
    out = tools[0]["list_documents"].invoke({})
    assert "remote_work_policy.pdf" in out and "2 pages" in out
    assert doc_id(index, "remote_work_policy.pdf") in out


def test_search_numbers_sources_once_per_passage(tools):
    t, book = tools
    first = t["search_documents"].invoke({"query": "work from abroad EU"})
    assert first.startswith("[S1] ")
    again = t["search_documents"].invoke({"query": "work from abroad EU"})
    assert again.startswith("[S1] ")  # same passage keeps its id
    assert len(book.sources) == first.count("[S")


def test_search_accepts_file_names_as_document_filter(tools):
    out = tools[0]["search_documents"].invoke(
        {"query": "password mfa", "documents": ["it_security_guidelines.md"]}
    )
    assert "it_security_guidelines.md" in out and "remote_work_policy" not in out
    assert "No document matches" in tools[0]["search_documents"].invoke(
        {"query": "x", "documents": ["nope.pdf"]}
    )


def test_read_page_returns_the_whole_page(tools):
    t, book = tools
    out = t["read_page"].invoke({"document": "remote_work_policy.pdf", "page": 2})
    assert out.startswith("[S1] remote_work_policy.pdf, page 2")
    assert "Page 9 has no text" in t["read_page"].invoke(
        {"document": "remote_work_policy", "page": 9}
    )


def test_compare_lists_results_per_document(tools):
    out = tools[0]["compare_documents"].invoke(
        {
            "question": "remote work equipment",
            "documents": ["remote_work_policy.pdf", "it_security_guidelines.md"],
        }
    )
    assert "=== remote_work_policy.pdf ===" in out
    assert "=== it_security_guidelines.md ===" in out
    assert "at least two" in tools[0]["compare_documents"].invoke(
        {"question": "x", "documents": ["remote_work_policy.pdf"]}
    )


def test_translate_returns_a_link_and_refuses_unsupported_cases(tools, index):
    t, book = tools
    out = t["translate_document"].invoke(
        {"document": "remote_work_policy.pdf", "target_language": "DE"}
    )
    pdf_id = doc_id(index, "remote_work_policy.pdf")
    assert f"/documents/{pdf_id}/translation?target=de" in out
    assert book.downloads[0]["url"].endswith("target=de")
    assert "not supported" in t["translate_document"].invoke(
        {"document": "remote_work_policy.pdf", "target_language": "hi"}
    )
    assert "Only PDF" in t["translate_document"].invoke(
        {"document": "it_security_guidelines.md", "target_language": "de"}
    )


# ------------------------------------------------------------------- the loop
def test_agent_calls_tools_then_answers_with_checked_citations(index, settings):
    llm = ScriptedToolModel(
        [
            [("list_documents", {})],
            [("search_documents", {"query": "work from abroad EU"})],
            "You can work abroad in the EU for 20 days [S1]. Also [S99].",
        ]
    )
    result = DocumentAgent(index, llm, settings).run("How long can I work abroad?")

    assert [s.tool for s in result.steps] == ["list_documents", "search_documents"]
    assert "remote_work_policy.pdf" in result.steps[0].observation
    assert result.steps[1].args == {"query": "work from abroad EU"}
    assert result.answer.startswith("You can work abroad")
    assert result.invalid_citations == ["S99"]
    cited = [(sid, doc.metadata["source"]) for sid, doc, c in result.sources if c]
    assert cited == [("S1", "remote_work_policy.pdf")]
    assert not result.hit_step_limit
    # the model saw the tool results: the last call contains a ToolMessage with [S1]
    assert "[S1]" in llm.calls[-1][0][-1].content


def test_step_limit_forces_an_answer_without_tools(index, settings):
    search = [("search_documents", {"query": "password"})]
    llm = ScriptedToolModel([search] * 10, after_limit="Here is what I found [S1].")
    result = DocumentAgent(index, llm, settings).run("Loop forever")

    assert len(result.steps) == settings.agent_max_steps
    assert llm.calls[-1][1] == "none"  # last call could not use tools
    assert result.answer == "Here is what I found [S1]."
    assert result.hit_step_limit


def test_conversation_memory_keeps_messages_and_source_ids(index, settings):
    llm = ScriptedToolModel(
        [
            [("search_documents", {"query": "work from abroad EU"})],
            "20 days [S1].",
            "As I said, 20 days [S1].",  # follow-up answered from memory, no tool
        ]
    )
    agent = DocumentAgent(index, llm, settings)
    first = agent.run("How long can I work abroad?")
    second = agent.run("Say that again", first.conversation_id)

    assert second.conversation_id == first.conversation_id
    assert second.steps == []
    texts = [m.content for m in llm.calls[-1][0]]
    assert "How long can I work abroad?" in texts and "Say that again" in texts
    assert [sid for sid, _, cited in second.sources if cited] == ["S1"]

    other = agent.run("New chat")
    assert other.conversation_id != first.conversation_id
    assert "How long can I work abroad?" not in [m.content for m in llm.calls[-1][0]]


def test_tool_errors_are_returned_to_the_model_instead_of_crashing(index, settings):
    llm = ScriptedToolModel([[("read_page", {"document": "remote_work_policy.pdf"})], "Sorry."])
    result = DocumentAgent(index, llm, settings).run("Read it")
    assert "error" in result.steps[0].observation.lower()
    assert result.answer == "Sorry."


def test_helpers_count_rounds_and_keep_whole_turns():
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    call = AIMessage("", tool_calls=[{"name": "x", "args": {}, "id": "1"}])
    msgs = [HumanMessage("a"), call, ToolMessage("r", tool_call_id="1"), AIMessage("ok")]
    assert tool_rounds(msgs + [HumanMessage("b")]) == 0
    assert tool_rounds(msgs[:3]) == 1
    many = msgs * 6
    window = recent_window(many, turns=2)
    assert isinstance(window[0], HumanMessage) and len(window) == 8
