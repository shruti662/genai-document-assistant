"""OCR for scanned PDF pages, with Tesseract (Apache-2.0, ~100 languages).

A scanned page is a picture: it has no text layer, so pypdf extracts nothing
and the page could not be searched. For such pages we:

1. render the page to an image with pypdfium2 (at OCR_DPI, 300 by default:
   Tesseract is most accurate when letters are about 20 to 30 pixels high),
2. run Tesseract with the configured languages (OCR_LANGUAGES, e.g. "eng+deu";
   Tesseract needs to know which scripts and dictionaries to expect),
3. rebuild the text line by line and paragraph by paragraph from Tesseract's
   word list, dropping words with very low confidence (usually specks of dirt),
4. keep each word's bounding box, converted from image pixels back to PDF
   points. They are saved next to the original file (`<doc_id>.ocr.json`) so
   search hits on scanned pages can be highlighted like any other page.

Tesseract is a separate program: `brew install tesseract tesseract-lang` on a
Mac, `apt install tesseract-ocr tesseract-ocr-deu ...` on Linux. Without it,
scanned pages are skipped with a warning and everything else keeps working.
"""

from __future__ import annotations

import json
import logging
import shutil
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

log = logging.getLogger(__name__)

MIN_TEXT_CHARS = 20  # pages with less extractable text than this are treated as scanned
MIN_CONFIDENCE = 30  # Tesseract word confidence (0-100) below which a word is dropped


@dataclass
class OcrConfig:
    languages: str = "eng"  # Tesseract codes joined by "+", e.g. "eng+deu+hin"
    dpi: int = 300


@dataclass
class OcrPage:
    text: str
    words: list[dict] = field(default_factory=list)  # text, x0, top, x1, bottom in PDF points
    confidence: float = 0.0  # mean word confidence, 0-100
    languages: str = ""


def tesseract_available() -> bool:
    return shutil.which("tesseract") is not None


@lru_cache
def installed_languages() -> frozenset[str]:
    import pytesseract

    return frozenset(pytesseract.get_languages(config=""))


def usable_languages(requested: str) -> str:
    """The requested languages that are installed (falls back to English)."""
    wanted = [code for code in requested.split("+") if code]
    available = installed_languages()
    usable = [code for code in wanted if code in available]
    missing = sorted(set(wanted) - set(usable))
    if missing:
        log.warning("Tesseract languages not installed, skipped: %s", ", ".join(missing))
    return "+".join(usable) or "eng"


def ocr_page(pdf_path: str | Path, page: int, config: OcrConfig) -> OcrPage:
    """OCR one page (1-based) of a PDF."""
    import pypdfium2 as pdfium
    import pytesseract

    scale = config.dpi / 72  # PDF points are 1/72 inch
    pdf = pdfium.PdfDocument(str(pdf_path))
    try:
        image = pdf[page - 1].render(scale=scale, grayscale=True).to_pil()
    finally:
        pdf.close()
    languages = usable_languages(config.languages)
    data = pytesseract.image_to_data(image, lang=languages, output_type=pytesseract.Output.DICT)
    return _from_tesseract(data, scale, languages)


def _from_tesseract(data: dict, scale: float, languages: str) -> OcrPage:
    words, confidences = [], []
    lines: dict[tuple[int, int, int], list[str]] = {}
    for i, text in enumerate(data["text"]):
        text = (text or "").strip()
        conf = float(data["conf"][i])
        if not text or conf < MIN_CONFIDENCE:
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        lines.setdefault(key, []).append(text)
        left, top = data["left"][i], data["top"][i]
        words.append(
            {
                "text": text,
                "x0": round(left / scale, 2),
                "top": round(top / scale, 2),
                "x1": round((left + data["width"][i]) / scale, 2),
                "bottom": round((top + data["height"][i]) / scale, 2),
            }
        )
        confidences.append(conf)

    parts, previous = [], None
    for (block, par, _line), line_words in lines.items():
        if previous is not None and (block, par) != previous:
            parts.append("")  # blank line between paragraphs
        parts.append(" ".join(line_words))
        previous = (block, par)
    mean = sum(confidences) / len(confidences) if confidences else 0.0
    return OcrPage("\n".join(parts), words, round(mean, 1), languages)


def ocr_sidecar(original: Path) -> Path:
    """Where OCR word boxes for a stored file live: files/<doc_id>.ocr.json."""
    return original.with_name(f"{original.stem}.ocr.json")


def save_words(path: Path, pages: dict[int, list[dict]]) -> None:
    path.write_text(json.dumps({str(k): v for k, v in pages.items()}), encoding="utf-8")


def load_words(path: Path, page: int) -> list[dict]:
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8")).get(str(page), [])
