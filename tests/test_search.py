"""Keyword search, fusion, search modes and reranking, all offline."""

import pytest

from app.ingestion.chunking import split_documents
from app.ingestion.loaders import load_directory
from app.rag.retriever import retrieve
from app.rag.vector_store import DocumentIndex
from app.search.fusion import reciprocal_rank_fusion
from app.search.keyword import BM25Index, exact_search
from app.search.text import tokenize
from tests.fakes import KeywordEmbeddings


def test_tokenize_handles_many_scripts():
    assert tokenize("Remote-Work Policy, 2026!") == ["remote", "work", "policy", "2026"]
    assert tokenize("STRASSE Straße") == ["strasse", "strasse"]  # casefold
    assert tokenize("Привет, мир") == ["привет", "мир"]
    # Hindi vowel signs are combining marks and must stay inside the word
    assert tokenize("नमस्ते दुनिया") == ["नमस्ते", "दुनिया"]
    assert tokenize("東京大学") == ["東京", "京大", "大学"]  # no spaces: bigrams
    assert tokenize("AI東京") == ["ai", "東京"]  # split at script change
    assert tokenize("ｆｕｌｌ") == ["full"]  # NFKC: full-width -> ASCII


TEXTS = {
    "a": "Employees may work from another EU country for up to 30 days per year.",
    "b": "Passwords must be rotated. Use MFA for every login.",
    "c": "The equipment allowance is 500 EUR. Work from home is allowed two days per week.",
}


def test_bm25_ranks_rare_terms_higher_and_reports_matches():
    hits = BM25Index(TEXTS).search("MFA login")
    assert [h.chunk_id for h in hits] == ["b"]
    assert hits[0].matched_terms == ["mfa", "login"]

    hits = BM25Index(TEXTS).search("work from EU country")
    assert hits[0].chunk_id == "a"  # matches the rare terms "eu" and "country"
    assert {h.chunk_id for h in hits} == {"a", "c"}


def test_bm25_respects_allowed_ids_and_unknown_terms():
    index = BM25Index(TEXTS)
    assert [h.chunk_id for h in index.search("work", allowed={"c"})] == ["c"]
    assert index.search("blockchain") == []
    assert BM25Index({}).search("anything") == []


def test_bm25_works_without_spaces():
    index = BM25Index({"jp": "東京大学の研究", "en": "University of Tokyo"})
    assert index.search("東京")[0].chunk_id == "jp"


def test_exact_search_is_ctrl_f():
    hits = exact_search(TEXTS, "work  FROM")  # case and spacing ignored
    assert {h.chunk_id for h in hits} == {"a", "c"}
    assert exact_search(TEXTS, "work abroad") == []  # no literal match


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion([["x", "y", "z"], ["y", "x"]])
    assert [i for i, _ in fused][:2] in (["x", "y"], ["y", "x"])
    assert dict(fused)["z"] < dict(fused)["y"]
    assert reciprocal_rank_fusion([["a"], ["b", "a"]])[0][0] == "a"


@pytest.fixture
def index(samples_dir, tmp_path):
    idx = DocumentIndex(KeywordEmbeddings(), "faiss", tmp_path)
    idx.add_chunks(split_documents(load_directory(samples_dir), 500, 50))
    return idx


@pytest.mark.parametrize("mode", ["exact", "keyword", "vector", "hybrid"])
def test_every_mode_finds_the_remote_work_page(index, mode):
    query = "abroad" if mode == "exact" else "work from abroad EU"
    chunks = retrieve(index, query, k=3, mode=mode)
    assert chunks, mode
    assert chunks[0].document.metadata["source"] == "remote_work_policy.pdf"
    scores = [c.score for c in chunks]
    assert scores == sorted(scores, reverse=True)


def test_hybrid_combines_both_signals(index):
    chunks = retrieve(index, "work from abroad EU", k=5, mode="hybrid")
    top = chunks[0]
    assert top.similarity is not None and top.keyword_score is not None
    assert "abroad" in top.matched_terms


def test_hybrid_abstains_when_nothing_is_semantically_close(index):
    # "the" appears everywhere, but no vector hit passes the threshold -> abstain
    assert retrieve(index, "the capital of France", k=3, mode="hybrid", min_similarity=0.3) == []


def test_document_filter_applies_to_keyword_search(index):
    doc_id = next(
        d["doc_id"] for d in index.list_documents() if d["source"] == "it_security_guidelines.md"
    )
    chunks = retrieve(index, "work from abroad EU", k=5, mode="keyword", doc_ids=[doc_id])
    assert all(c.document.metadata["doc_id"] == doc_id for c in chunks)


class ReverseLengthReranker:
    """Fake cross-encoder: prefers shorter passages, so we can see it re-order results."""

    def __init__(self):
        self.calls = []

    def score(self, query, passages):
        self.calls.append((query, len(passages)))
        return [1.0 / len(p) for p in passages]


def test_reranker_reorders_the_candidate_pool(index):
    reranker = ReverseLengthReranker()
    chunks = retrieve(
        index, "work from abroad EU", k=3, mode="hybrid", reranker=reranker, candidates=6
    )
    assert reranker.calls and reranker.calls[0][1] <= 6
    lengths = [len(c.document.page_content) for c in chunks]
    assert lengths == sorted(lengths)
    assert all(c.rerank_score == c.score for c in chunks)


def test_keyword_index_follows_deletes(index):
    doc = index.list_documents()[0]
    before = len(index.chunk_texts())
    index.delete_document(doc["doc_id"])
    assert len(index.chunk_texts()) == before - doc["chunks"]
    assert len(index.keyword_index().ids) == before - doc["chunks"]


def test_chunk_texts_survive_reopening(index, tmp_path):
    reopened = DocumentIndex(KeywordEmbeddings(), "faiss", tmp_path)
    assert reopened.chunk_texts() == index.chunk_texts()
    assert retrieve(reopened, "MFA", k=1, mode="keyword")


def test_coverage_is_high_for_the_documents_language_and_low_for_others():
    index = BM25Index(TEXTS)
    assert index.coverage("work from another EU country") == 1.0
    assert index.coverage("Arbeiten im EU Ausland") == 0.25  # only "eu" exists in the index
    assert index.coverage("दूसरे देश से काम") == 0.0
    assert index.coverage("!!!") == 0.0


def test_weighted_rrf_can_silence_a_list():
    lists = [["v1", "v2"], ["k1", "v2"]]
    assert reciprocal_rank_fusion(lists, weights=[1.0, 0.0])[0][0] == "v1"
    equal = dict(reciprocal_rank_fusion(lists))
    assert equal["k1"] == equal["v1"]  # rank 1 in one list each


def test_hybrid_keyword_weight_zero_equals_vector_order(index):
    query = "work from abroad EU"
    vector = retrieve(index, query, k=5, mode="vector")
    hybrid = retrieve(index, query, k=5, mode="hybrid", keyword_weight=0.0)
    vector_ids = [c.document.metadata["chunk_id"] for c in vector]
    assert [c.document.metadata["chunk_id"] for c in hybrid][: len(vector_ids)] == vector_ids


def test_auto_keyword_weight_ignores_other_language_queries():
    from app.rag.retriever import auto_keyword_weight

    assert auto_keyword_weight(0.96) == 0.96
    assert auto_keyword_weight(0.5) == 0.5
    assert auto_keyword_weight(0.25) == 0.0


def test_common_words_are_not_reported_as_matches():
    texts = {str(i): f"the policy item {i}" for i in range(6)}
    texts["x"] = "the hotel costs 120 euros"
    hit = BM25Index(texts).search("the hotel")[0]
    assert hit.chunk_id == "x" and hit.matched_terms == ["hotel"]
