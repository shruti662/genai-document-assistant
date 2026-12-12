"""OCR of scanned pages. Tests that run Tesseract are skipped when it is not installed."""

from pathlib import Path

import pytest

from app.config import Settings
from app.highlight import find_highlights
from app.indexing import ingest_file, original_file
from app.ingestion.loaders import load_document
from app.ingestion.ocr import OcrConfig, _from_tesseract, tesseract_available
from app.rag.retriever import retrieve
from app.rag.vector_store import DocumentIndex
from tests.fakes import KeywordEmbeddings

SCAN = Path(__file__).resolve().parent.parent / "data" / "scanned" / "travel_policy_scan_de.pdf"
needs_tesseract = pytest.mark.skipif(not tesseract_available(), reason="Tesseract not installed")


def test_tesseract_output_becomes_lines_paragraphs_and_point_boxes():
    data = {
        "text": ["Hello", "world", "", "speck", "Next"],
        "conf": [96, 91, -1, 5, 88],
        "block_num": [1, 1, 1, 1, 2],
        "par_num": [1, 1, 1, 1, 1],
        "line_num": [1, 1, 1, 1, 1],
        "left": [100, 400, 0, 50, 100],
        "top": [200, 200, 0, 50, 500],
        "width": [250, 250, 0, 5, 200],
        "height": [50, 50, 0, 5, 50],
    }
    page = _from_tesseract(data, scale=300 / 72, languages="eng")
    assert page.text == "Hello world\n\nNext"  # low-confidence "speck" dropped
    assert page.words[0] == {"text": "Hello", "x0": 24.0, "top": 48.0, "x1": 84.0, "bottom": 60.0}
    assert page.confidence == pytest.approx((96 + 91 + 88) / 3, abs=0.1)


def test_scanned_page_without_ocr_is_skipped():
    assert load_document(SCAN) == []


@needs_tesseract
def test_scanned_german_page_is_read_and_searchable(tmp_path):
    words: dict = {}
    pages = load_document(SCAN, ocr=OcrConfig(languages="deu"), ocr_words=words)
    assert len(pages) == 1 and pages[0].metadata["ocr"] is True
    text = pages[0].page_content
    assert "Reisekostenrichtlinie" in text and "120 Euro" in text
    assert words[1] and {"text", "x0", "top", "x1", "bottom"} <= set(words[1][0])


@needs_tesseract
def test_ingested_scan_can_be_found_and_highlighted(tmp_path):
    settings = Settings(_env_file=None, storage_dir=tmp_path, ocr_languages="deu", rerank=False)
    index = DocumentIndex(KeywordEmbeddings(), "faiss", tmp_path)
    report = ingest_file(index, SCAN, settings)
    assert report["ocr_pages"] == 1 and report["chunks"] >= 1

    hit = retrieve(index, "Hotelkosten pro Nacht", k=1, mode="keyword")[0]
    assert hit.document.metadata["page"] == 1
    pdf = original_file(settings, report["doc_id"])
    h = find_highlights(pdf, 1, hit.document.page_content, hit.matched_terms)
    assert h.passage and h.terms  # boxes come from the saved OCR words
