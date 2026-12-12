import pytest

from app import cli
from app.config import get_settings
from tests.fakes import KeywordEmbeddings


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # no .env here, storage goes to tmp_path
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("RERANK", "false")  # the real reranker is a 2 GB download
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def run(argv, capsys):
    code = cli.main(argv, embeddings=KeywordEmbeddings())
    return code, capsys.readouterr().out


def test_ingest_list_search_delete(samples_dir, capsys):
    code, out = run(["ingest", str(samples_dir)], capsys)
    assert code == 0 and out.count("indexed") == 3

    code, out = run(["ingest", str(samples_dir)], capsys)
    assert out.count("already indexed") == 3

    code, out = run(["list"], capsys)
    assert "remote_work_policy.pdf" in out

    code, out = run(["search", "work from abroad in the EU", "-k", "1"], capsys)
    assert "remote_work_policy.pdf, p. 2" in out

    code, out = run(["list"], capsys)
    doc_id = next(line.split()[0] for line in out.splitlines() if line.endswith(".pdf"))
    code, out = run(["delete", doc_id], capsys)
    assert code == 0 and "Deleted" in out


def test_missing_api_key_gives_clear_error(capsys, monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "openai")
    get_settings.cache_clear()
    code = cli.main(["list"])
    assert code == 2
    assert "OPENAI_API_KEY" in capsys.readouterr().err
