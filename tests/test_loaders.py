import zipfile
from pathlib import Path

import pytest

from app.ingestion.loaders import (
    UnsupportedFileTypeError,
    clean_text,
    compute_doc_id,
    load_directory,
    load_document,
)


def _write_minimal_docx(path: Path, paragraphs: list[str]) -> None:
    """Create a tiny but valid .docx file without extra dependencies."""
    body = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{body}</w:body></w:document>"
    )
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/word/document.xml" ContentType="application/'
            'vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>',
        )
        z.writestr("word/document.xml", document_xml)


def test_clean_text_collapses_whitespace():
    raw = "Hello   world \n\n\n\n  next\tline  "
    assert clean_text(raw) == "Hello world\n\nnext line"


def test_pdf_has_one_document_per_page_with_1_based_pages(samples_dir):
    docs = load_document(samples_dir / "remote_work_policy.pdf")
    assert [d.metadata["page"] for d in docs] == [1, 2]
    assert all(d.metadata["source"] == "remote_work_policy.pdf" for d in docs)
    assert "core hours" in docs[0].page_content.lower()


def test_text_and_markdown_have_no_page(samples_dir):
    for name in ["it_security_guidelines.md", "vector_search_engineering_notes.txt"]:
        docs = load_document(samples_dir / name)
        assert len(docs) == 1
        assert docs[0].metadata["page"] is None


def test_docx_is_loaded(tmp_path):
    path = tmp_path / "notes.docx"
    _write_minimal_docx(path, ["First paragraph.", "Second paragraph."])
    docs = load_document(path)
    assert "Second paragraph." in docs[0].page_content
    assert docs[0].metadata["file_type"] == "docx"


def test_doc_id_depends_on_content_not_name(tmp_path):
    a, b, c = tmp_path / "a.txt", tmp_path / "b.txt", tmp_path / "c.txt"
    a.write_text("same content")
    b.write_text("same content")
    c.write_text("other content")
    assert compute_doc_id(a) == compute_doc_id(b)
    assert compute_doc_id(a) != compute_doc_id(c)


def test_display_name_overrides_file_name(tmp_path):
    path = tmp_path / "tmp123.txt"
    path.write_text("content")
    docs = load_document(path, display_name="report.txt")
    assert docs[0].metadata["source"] == "report.txt"


def test_empty_file_returns_no_documents(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("   \n\n ")
    assert load_document(path) == []


def test_unsupported_type_raises(tmp_path):
    path = tmp_path / "image.png"
    path.write_bytes(b"\x89PNG")
    with pytest.raises(UnsupportedFileTypeError):
        load_document(path)


def test_load_directory_reads_all_samples(samples_dir):
    sources = {d.metadata["source"] for d in load_directory(samples_dir)}
    assert sources == {
        "it_security_guidelines.md",
        "remote_work_policy.pdf",
        "vector_search_engineering_notes.txt",
    }
