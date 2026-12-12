import pytest

from app.config import Settings
from app.indexing import index_dir
from app.rag import embeddings as emb
from app.rag.embeddings import MissingAPIKeyError, get_embeddings
from app.rag.llm import get_chat_model


def settings(**kw) -> Settings:
    return Settings(_env_file=None, **kw)


def test_free_setup_is_the_default():
    s = settings()
    assert (s.llm_provider, s.embedding_provider) == ("gemini", "local")
    assert s.chat_model_name == "gemini-3.5-flash-lite"
    assert s.embedding_model_name == "intfloat/multilingual-e5-small"
    assert (s.search_mode, s.rerank) == ("hybrid", True)


def test_model_override_wins_over_provider_default():
    s = settings(llm_provider="openai", chat_model="my-model")
    assert s.chat_model_name == "my-model"


def test_each_embedding_model_gets_its_own_index_folder(tmp_path):
    local = index_dir(settings(storage_dir=tmp_path))
    openai = index_dir(settings(storage_dir=tmp_path, embedding_provider="openai"))
    assert local != openai
    assert local.name == "local-intfloat-multilingual-e5-small"


def _capture_hf(monkeypatch) -> dict:
    captured = {}

    class FakeHF:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    import langchain_huggingface

    monkeypatch.setattr(langchain_huggingface, "HuggingFaceEmbeddings", FakeHF)
    return captured


def test_e5_embeddings_get_query_and_passage_prefixes(monkeypatch):
    captured = _capture_hf(monkeypatch)
    get_embeddings(settings())
    assert captured["model_name"] == "intfloat/multilingual-e5-small"
    assert captured["encode_kwargs"] == {"normalize_embeddings": True, "prompt": "passage: "}
    assert captured["query_encode_kwargs"] == {"normalize_embeddings": True, "prompt": "query: "}


def test_bge_embeddings_get_query_instruction_only(monkeypatch):
    captured = _capture_hf(monkeypatch)
    get_embeddings(settings(embedding_model="BAAI/bge-small-en-v1.5"))
    assert captured["encode_kwargs"] == {"normalize_embeddings": True}
    assert captured["query_encode_kwargs"]["prompt"] == emb.BGE_QUERY_INSTRUCTION
    assert emb.model_prompts("BAAI/bge-m3") == (None, None)


def test_gemini_chat_model_is_created_with_key():
    llm = get_chat_model(settings(google_api_key="test-key"))
    assert type(llm).__name__ == "ChatGoogleGenerativeAI"
    assert llm.model.endswith("gemini-3.5-flash-lite")


def test_missing_keys_raise_clear_errors():
    with pytest.raises(MissingAPIKeyError, match="GOOGLE_API_KEY"):
        get_chat_model(settings())
    with pytest.raises(MissingAPIKeyError, match="OPENAI_API_KEY"):
        get_embeddings(settings(embedding_provider="openai"))
    with pytest.raises(MissingAPIKeyError, match="GOOGLE_API_KEY"):
        get_chat_model(settings(google_api_key="your-google-api-key"))
