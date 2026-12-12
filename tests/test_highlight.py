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
