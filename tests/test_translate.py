import json
import re

import pdfplumber
import pytest
from fastapi.testclient import TestClient

from app import cli
from app.config import Settings
from app.main import Services, app, get_services
from app.rag.vector_store import DocumentIndex
from app.translate import render
from app.translate.layout import blocks_from_words, extract_blocks
from app.translate.pipeline import translate_pdf
from app.translate.render import UnsupportedLanguageError, get_fonts
from app.translate.translator import LLMTranslator, batches, parse_json_array
from tests.fakes import KeywordEmbeddings


@pytest.fixture(autouse=True)
def offline_fonts(monkeypatch):
    """No font downloads in tests: fall back to the built-in Helvetica."""
    monkeypatch.setattr(render, "_download_font", lambda name, font_dir: None)
    monkeypatch.setattr(render, "_cjk_fonts", lambda name, font_dir: None)


class FakeTranslator:
    """Marks every text so the output PDF shows what was translated."""

    def __init__(self):
        self.calls = []

    def translate(self, texts, target, source="en"):
        self.calls.append((list(texts), target, source))
        return [f"[{target}] {t}" for t in texts]


class EchoLLM:
    """A chat model that 'translates' the JSON array in the prompt by prefixing each item."""

    def __init__(self, broken_first: bool = False):
        self.prompts = []
        self.broken_first = broken_first

    def invoke(self, prompt):
        from langchain_core.messages import AIMessage

        self.prompts.append(prompt)
        if self.broken_first and len(self.prompts) == 1:
            return AIMessage("Sure! Here is the translation:")
        texts = json.loads(prompt[prompt.rindex("Texts:") + len("Texts:") :])
        return AIMessage("```json\n" + json.dumps([f"DE {t}" for t in texts]) + "\n```")


def page_text(path, page=0) -> str:
    with pdfplumber.open(path) as pdf:
        return pdf.pages[page].extract_text() or ""


# ------------------------------------------------------------- layout
def word(text, x0, top, size=10.0, font="Helvetica"):
    return {
        "text": text,
        "x0": x0,
        "x1": x0 + len(text) * size * 0.5,
        "top": top,
        "bottom": top + size,
        "size": size,
        "fontname": font,
    }


def test_blocks_split_on_gaps_headings_and_list_items():
    words = [
        word("Title", 50, 50, size=16, font="Helvetica-Bold"),
        word("First", 50, 80),
        word("line", 80, 80),
        word("second", 50, 92),
        word("line", 90, 92),
        word("1.", 50, 130),
        word("Item", 65, 130),
        word("2.", 50, 142),
        word("Next", 65, 142),
    ]
    blocks = blocks_from_words(words, page=1)
    assert [b.text for b in blocks] == ["Title", "First line second line", "1. Item", "2. Next"]
    assert blocks[0].bold and not blocks[1].bold
    assert blocks[0].font_size == pytest.approx(16)


def test_extract_blocks_from_sample_pdf(samples_dir):
    pages, sizes = extract_blocks(samples_dir / "remote_work_policy.pdf")
    assert len(pages) == len(sizes) == 2
    assert all(pages)
    text = " ".join(b.text for b in pages[0])
    assert "Remote Work Policy" in text


# ------------------------------------------------------------- translator
def test_batches_respect_item_and_character_limits():
    texts = ["a" * 10] * 5 + ["b" * 50]
    groups = list(batches(texts, max_items=2, max_chars=40))
    assert [i for g in groups for i in g] == list(range(6))
    assert all(len(g) <= 2 for g in groups)
    assert [5] in groups  # an item longer than the limit still gets its own batch


def test_parse_json_array_checks_shape():
    assert parse_json_array('```json\n["a", "b"]\n```', 2) == ["a", "b"]
    assert parse_json_array('["a"]', 2) is None
    assert parse_json_array("not json", 1) is None


def test_llm_translator_keeps_order_and_retries_bad_replies():
    llm = EchoLLM(broken_first=True)
    out = LLMTranslator(llm).translate(["Hello", "World"], "de")
    assert out == ["DE Hello", "DE World"]
    assert "German" in llm.prompts[0]
    assert len(llm.prompts) == 3  # one failed batch, then one call per item


# ------------------------------------------------------------- rendering
def test_translate_pdf_replaces_text_and_keeps_pages(samples_dir, tmp_path):
    src = samples_dir / "remote_work_policy.pdf"
    dst = tmp_path / "out.pdf"
    translator = FakeTranslator()
    report = translate_pdf(src, dst, "de", translator, tmp_path / "fonts")

    assert report.pages == report.translated_pages == 2
    assert report.blocks == len(translator.calls[0][0])
    assert report.overflow_pages == 0
    original, translated = page_text(src), page_text(dst)
    assert translated.count("[de]") >= 3
    # the original text layer is gone: every line on the page comes from the translation
    lines = [line for line in translated.splitlines() if line.strip()]
    assert lines and all(re.search(r"\[de\]|\w", line) for line in lines)
    assert "Remote Work Policy" in original
    first_block = translated.split("[de]")[0].strip()
    assert first_block == ""  # nothing of the original precedes the first translated block
    with pdfplumber.open(src) as a, pdfplumber.open(dst) as b:
        assert [(p.width, p.height) for p in a.pages] == [(p.width, p.height) for p in b.pages]


def test_complex_scripts_are_refused_before_any_work(tmp_path):
    with pytest.raises(UnsupportedLanguageError):
        get_fonts("ar", tmp_path)
    assert get_fonts("zh", tmp_path).cjk
    assert get_fonts("de", tmp_path).regular == "Helvetica"  # offline fallback


# ------------------------------------------------------------- CLI and API
def test_cli_translate(samples_dir, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "policy.de.pdf"
    src = str(samples_dir / "remote_work_policy.pdf")
    code = cli.main(["translate", src, "--to", "de", "-o", str(out)], translator=FakeTranslator())
    assert code == 0
    assert "Translated 2/2 pages" in capsys.readouterr().out
    assert "[de]" in page_text(out)

    code = cli.main(["translate", src, "--to", "hi"], translator=FakeTranslator())
    assert code == 2
    assert "not supported" in capsys.readouterr().err


@pytest.fixture
def client(tmp_path):
    settings = Settings(
        _env_file=None, openai_api_key="test", vector_store="qdrant", storage_dir=tmp_path,
        rerank=False,
    )  # fmt: skip
    index = DocumentIndex(KeywordEmbeddings(), "qdrant", tmp_path)
    app.dependency_overrides[get_services] = lambda: Services(settings, index, EchoLLM())
    yield TestClient(app)
    app.dependency_overrides.clear()
    index.close()


def test_api_translate_upload_and_indexed_document(client, samples_dir, tmp_path):
    pdf = samples_dir / "remote_work_policy.pdf"
    with pdf.open("rb") as f:
        r = client.post("/translate?target=de", files={"file": (pdf.name, f)})
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/pdf"
    assert json.loads(r.headers["x-translation-report"])["translated_pages"] == 2
    out = tmp_path / "translated.pdf"
    out.write_bytes(r.content)
    assert "DE " in page_text(out)

    with pdf.open("rb") as f:
        doc_id = client.post("/documents", files={"file": (pdf.name, f)}).json()["document_id"]
    r = client.get(f"/documents/{doc_id}/translation?target=de")
    assert r.status_code == 200
    assert "remote_work_policy.de.pdf" in r.headers["content-disposition"]
    assert client.get(f"/documents/{doc_id}/translation?target=ar").status_code == 422
    assert client.get("/documents/nope/translation?target=de").status_code == 404


def test_short_line_followed_by_longer_one_is_a_hard_break():
    words = [
        word("Trips:", 60, 100),
        word("42", 95, 100),
        word("Average", 60, 112),
        word("cost:", 100, 112),
        word("380", 130, 112),
        word("EUR", 150, 112),
    ]
    assert [b.text for b in blocks_from_words(words, 1)] == ["Trips: 42", "Average cost: 380 EUR"]


def test_one_line_blocks_grow_only_up_to_a_box_edge(tmp_path):
    from reportlab.pdfgen.canvas import Canvas

    pdf = tmp_path / "box.pdf"
    c = Canvas(str(pdf), pagesize=(400, 300))
    c.rect(40, 150, 150, 100)  # a box from x=40 to x=190
    c.setFont("Helvetica", 10)
    c.drawString(50, 230, "Key figures")
    c.drawString(50, 100, "Outside the box")
    c.save()
    inside, outside = extract_blocks(pdf)[0][0]
    assert inside.max_x1 < 190 < outside.max_x1


def test_cjk_wrap_keeps_latin_words_and_punctuation_rules():
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont

    from app.translate.render import wrap

    pdfmetrics.registerFont(UnicodeCIDFont("HeiseiKakuGo-W5"))
    text = "規程：Northwind Analytics GmbH の従業員は週3日まで勤務できます。"
    lines = wrap(text, "HeiseiKakuGo-W5", 10, 60, cjk=True)
    assert "".join(lines).replace(" ", "") == text.replace(" ", "")
    words = " ".join(lines).split()
    assert {"Northwind", "Analytics", "GmbH"} <= set(words)  # never split inside a word
    assert not any(line[0] in "。、：" for line in lines)  # no line starts with punctuation
