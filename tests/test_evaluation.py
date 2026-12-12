from app.config import Settings
from evaluation import metrics as m
from evaluation.run_eval import DEFAULT_QUESTIONS, load_questions, render_report, run
from tests.fakes import KeywordEmbeddings, RecordingChatModel

EXPECTED = [{"source": "a.pdf", "page": 2}, {"source": "b.md"}]


def test_matching_respects_page_when_given():
    assert m.matches({"source": "a.pdf", "page": 2}, EXPECTED)
    assert not m.matches({"source": "a.pdf", "page": 1}, EXPECTED)
    assert m.matches({"source": "b.md", "page": None}, EXPECTED)


def test_ranking_metrics():
    retrieved = [{"source": "x.txt"}, {"source": "a.pdf", "page": 2}, {"source": "b.md"}]
    assert m.hit_at_k(retrieved, EXPECTED)
    assert m.reciprocal_rank(retrieved, EXPECTED) == 0.5
    assert m.precision_at_k(retrieved, EXPECTED) == 2 / 3
    assert m.source_coverage(retrieved[:2], EXPECTED) == 0.5
    assert m.citation_accuracy([], EXPECTED) is None


def test_parse_judge_tolerates_code_fences():
    text = '```json\n{"supported": false, "unsupported_claims": ["x"]}\n```'
    assert m.parse_judge(text) == {"supported": False, "unsupported_claims": ["x"]}
    assert m.parse_judge("not json")["supported"] is None


def test_full_run_on_samples_produces_report(samples_dir, tmp_path):
    settings = Settings(
        _env_file=None,
        storage_dir=tmp_path,
        vector_store="faiss",
        min_similarity=0.2,
        rerank=False,
    )
    questions = load_questions(DEFAULT_QUESTIONS)
    llm = RecordingChatModel(["Answer [1]."] * 100)
    res = run(
        settings,
        [samples_dir],
        questions,
        top_k=5,
        embeddings=KeywordEmbeddings(),
        llm=llm,
    )
    s = res["summary"]
    assert s["documents"] == 3 and s["chunks"] > 0
    assert s["questions"] == len(questions)
    assert 0 <= s["hit_rate"] <= 1
    report = render_report(res)
    assert "| Ingestion | Chunks indexed |" in report
    assert "Your check: relevant?" in report
