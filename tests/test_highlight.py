"""Locating search hits on PDF pages and rendering highlighted previews."""

import pytest

from app.highlight import Box, find_highlights, locate_passage, merge_lines, render_page
from app.ingestion.chunking import split_documents
from app.ingestion.loaders import load_document


@pytest.fixture
def pdf(samples_dir):
    return samples_dir / "remote_work_policy.pdf"


def _words(text):
    return [{"text": w} for w in text.split()]


def test_locate_passage_tolerates_extraction_differences():
    words = _words("Intro text here. Remote-work from another EU country is allowed. Next part")
    span = locate_passage(words, "remote work from another EU country is allowed")
    assert [words[i]["text"] for i in span] == [
        "Remote-work", "from", "another", "EU", "country", "is", "allowed.",
    ]  # fmt: skip
    assert locate_passage(words, "completely different words here") is None
    assert locate_passage([], "anything") is None


def test_merge_lines_makes_one_box_per_line():
    boxes = [Box(10, 100, 40, 110), Box(45, 100.5, 80, 110), Box(10, 120, 50, 130)]
    assert merge_lines(boxes) == [Box(10, 100, 80, 110), Box(10, 120, 50, 130)]


def test_every_chunk_of_the_sample_pdf_is_found_on_its_page(pdf):
    for chunk in split_documents(load_document(pdf), 300, 50):
        h = find_highlights(pdf, chunk.metadata["page"], chunk.page_content)
        assert h.passage, chunk.metadata["chunk_id"]
        assert all(
            0 <= b.x0 < b.x1 <= h.width and 0 <= b.top < b.bottom <= h.height for b in h.passage
        )


def test_matched_terms_get_their_own_boxes(pdf):
    chunk = next(
        c for c in split_documents(load_document(pdf), 1000, 100) if "abroad" in c.page_content
    )
    h = find_highlights(pdf, chunk.metadata["page"], chunk.page_content, ["abroad", "eu"])
    assert len(h.terms) >= 2
    assert h.to_dict()["page"] == 2


def test_missing_page_is_a_clear_error(pdf):
    with pytest.raises(ValueError, match="does not exist"):
        find_highlights(pdf, 99, "text")


def test_render_page_returns_png(pdf):
    png = render_page(pdf, find_highlights(pdf, 2, "Working from abroad", ["abroad"]), 2, scale=1)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"


def test_split_sentences_keeps_numbered_headings_together():
    from app.highlight import split_sentences

    text = "Title\n5. Working from abroad. Allowed for 20 days. Not outside the EU!\n6. Security."
    assert split_sentences(text) == [
        "Title", "5. Working from abroad. Allowed for 20 days.", "Not outside the EU!",
        "6. Security.",
    ]  # fmt: skip
    assert split_sentences("第一句。第二句。") == ["第一句。", "第二句。"]


def test_pick_focus_takes_the_best_and_close_runners_up():
    from app.highlight import pick_focus

    assert pick_focus([0.80, 0.90, 0.89, 0.70]) == [1, 2]
    assert pick_focus([0.9, 0.9, 0.9, 0.9, 0.9]) == [0, 1, 2]  # at most MAX_FOCUS
    assert pick_focus([]) == []


def test_focus_narrows_a_whole_page_hit_to_the_answer(pdf):
    from app.highlight import embedding_scorer
    from tests.fakes import KeywordEmbeddings

    page_text = " ".join(c.page_content for c in load_document(pdf) if c.metadata["page"] == 2)
    h = find_highlights(
        pdf, 2, page_text, query="work from abroad EU", scorer=embedding_scorer(KeywordEmbeddings())
    )
    assert h.focus and len(h.focus) < len(h.passage)
    assert any("abroad" in s or "EU" in s for s in h.focus_text)
    assert not any("Security" in s for s in h.focus_text)
