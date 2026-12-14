import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import Services, app, get_services
from app.rag.vector_store import DocumentIndex
from tests.fakes import KeywordEmbeddings, RecordingChatModel


@pytest.fixture
def services(tmp_path):
    settings = Settings(
        _env_file=None,
        openai_api_key="test",
        vector_store="qdrant",
        storage_dir=tmp_path,
        chunk_size=500,
        chunk_overlap=50,
        min_similarity=0.2,
        rerank=False,
    )
    index = DocumentIndex(KeywordEmbeddings(), "qdrant", tmp_path)
    svc = Services(settings, index, RecordingChatModel([]))
    app.dependency_overrides[get_services] = lambda: svc
    yield svc
    app.dependency_overrides.clear()
    index.close()


@pytest.fixture
def client(services):
    return TestClient(app)


def upload(client, path):
    with open(path, "rb") as f:
        return client.post("/documents", files={"file": (path.name, f)})


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_upload_pdf_reports_pages_and_chunks(client, samples_dir):
    r = upload(client, samples_dir / "remote_work_policy.pdf")
    assert r.status_code == 201
    body = r.json()
    assert body["filename"] == "remote_work_policy.pdf"
    assert body["pages_processed"] == 2
    assert body["chunks_indexed"] >= 2
    assert body["status"] == "indexed"

    again = upload(client, samples_dir / "remote_work_policy.pdf").json()
    assert again["status"] == "already indexed" and again["chunks_indexed"] == 0


def test_unsupported_and_empty_files_are_rejected(client, tmp_path):
    png = tmp_path / "x.png"
    png.write_bytes(b"\x89PNG")
    assert upload(client, png).status_code == 415
    empty = tmp_path / "empty.txt"
    empty.write_text("  ")
    assert upload(client, empty).status_code == 422


def test_query_returns_answer_with_cited_sources(client, services, samples_dir):
    for f in samples_dir.iterdir():
        upload(client, f)
    services.llm.replies = ["Up to 20 working days per calendar year [1]."]
    r = client.post("/query", json={"question": "Can I work from abroad in the EU?", "top_k": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["found"] is True
    first = body["sources"][0]
    assert (first["filename"], first["page"], first["number"], first["cited"]) == (
        "remote_work_policy.pdf",
        2,
        1,
        True,
    )
    assert all(not s["cited"] for s in body["sources"][1:])


def test_query_abstains_when_nothing_relevant(client, services, samples_dir):
    upload(client, samples_dir / "remote_work_policy.pdf")
    r = client.post("/query", json={"question": "Who won the football world cup?"})
    body = r.json()
    assert body["found"] is False
    assert body["sources"] == []
    assert services.llm.calls == []


def test_list_and_delete_documents(client, samples_dir):
    doc_id = upload(client, samples_dir / "it_security_guidelines.md").json()["document_id"]
    assert [d["document_id"] for d in client.get("/documents").json()] == [doc_id]
    assert client.delete(f"/documents/{doc_id}").status_code == 204
    assert client.delete(f"/documents/{doc_id}").status_code == 404
    assert client.get("/documents").json() == []


def test_missing_api_key_returns_503(tmp_path, monkeypatch):
    from app import main
    from app.config import get_settings

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("EMBEDDING_PROVIDER", "openai")  # avoids loading a local model in tests
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    get_settings.cache_clear()
    main._build_services.cache_clear()
    r = TestClient(app).get("/documents")
    assert r.status_code == 503
    assert "GOOGLE_API_KEY" in r.json()["detail"]
    get_settings.cache_clear()
    main._build_services.cache_clear()


def test_llm_provider_error_returns_502_with_message(client, services, samples_dir):
    upload(client, samples_dir / "remote_work_policy.pdf")

    class FailingLLM:
        def invoke(self, messages):
            raise RuntimeError("404 NOT_FOUND: model is no longer available")

    services.llm = FailingLLM()
    r = client.post("/query", json={"question": "Can I work from abroad in the EU?"})
    assert r.status_code == 502
    assert "no longer available" in r.json()["detail"]


def test_search_endpoint_returns_ranked_hits_with_scores(client, samples_dir):
    upload(client, samples_dir / "remote_work_policy.pdf")
    upload(client, samples_dir / "it_security_guidelines.md")
    r = client.post("/search", json={"query": "work from abroad EU", "top_k": 3, "rerank": False})
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "hybrid" and body["reranked"] is False
    top = body["hits"][0]
    assert top["rank"] == 1 and top["filename"] == "remote_work_policy.pdf"
    assert top["page"] == 2 and "abroad" in top["matched_terms"]

    r = client.post("/search", json={"query": "MFA", "mode": "exact", "rerank": False})
    assert {h["filename"] for h in r.json()["hits"]} == {"it_security_guidelines.md"}


def test_search_with_disabled_reranker_is_a_clear_error(client):
    r = client.post("/search", json={"query": "anything", "rerank": True})
    assert r.status_code == 400 and "RERANK" in r.json()["detail"]


def test_search_hits_in_pdfs_come_with_highlights_and_a_preview(client, samples_dir):
    doc_id = upload(client, samples_dir / "remote_work_policy.pdf").json()["document_id"]
    upload(client, samples_dir / "it_security_guidelines.md")
    r = client.post("/search", json={"query": "work from abroad EU", "top_k": 20, "rerank": False})
    hits = r.json()["hits"]
    pdf_hit = next(h for h in hits if h["filename"] == "remote_work_policy.pdf")
    md_hit = next(h for h in hits if h["filename"] == "it_security_guidelines.md")
    assert pdf_hit["highlights"]["passage"] and pdf_hit["highlights"]["width"] > 0
    assert md_hit["highlights"] is None and md_hit["preview_url"] is None

    preview = client.get(pdf_hit["preview_url"])
    assert preview.status_code == 200 and preview.headers["content-type"] == "image/png"
    assert client.get(f"/documents/{doc_id}/file").content[:4] == b"%PDF"
    assert client.get(f"/documents/{doc_id}/pages/99/preview").status_code == 404

    client.delete(f"/documents/{doc_id}")
    assert client.get(f"/documents/{doc_id}/file").status_code == 404


def test_seed_index_fills_an_empty_index_once(services, samples_dir):
    from app.main import seed_index

    settings = services.settings.model_copy(update={"seed_dir": samples_dir})
    assert seed_index(services.index, settings) == 3
    assert len(services.index.manifest) == 3
    assert seed_index(services.index, settings) == 0  # not empty any more


def test_agent_endpoint_returns_answer_steps_and_sources(client, services, samples_dir):
    from tests.fakes import ScriptedToolModel

    upload(client, samples_dir / "remote_work_policy.pdf")
    services.llm = ScriptedToolModel(
        [
            [("search_documents", {"query": "work from abroad EU"})],
            [
                (
                    "translate_document",
                    {"document": "remote_work_policy.pdf", "target_language": "de"},
                )
            ],
            "Up to 20 days [S1]. German copy: see the link.",
        ]
    )
    r = client.post("/agent", json={"message": "How long abroad? Also translate it to German."})
    assert r.status_code == 200
    body = r.json()
    assert [s["tool"] for s in body["steps"]] == ["search_documents", "translate_document"]
    assert body["sources"][0]["id"] == "S1" and body["sources"][0]["cited"]
    assert body["sources"][0]["filename"] == "remote_work_policy.pdf"
    assert body["downloads"][0]["url"].endswith("target=de")

    follow = client.post(
        "/agent", json={"message": "Thanks", "conversation_id": body["conversation_id"]}
    )
    assert follow.json()["conversation_id"] == body["conversation_id"]
