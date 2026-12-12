"""Find where a search hit sits on its PDF page, as rectangles to highlight.

A search hit is a chunk of text plus a page number. To show it on the page we
need coordinates, which plain text extraction throws away. pdfplumber gives
every word on the page with its bounding box (in PDF points, origin top-left),
so the job is to find the chunk's words among the page's words:

1. Tokenise both with the same tokenizer as keyword search (app/search/text.py),
   so case, Unicode forms and punctuation don't matter.
2. Align the two token sequences with difflib's SequenceMatcher (longest
   matching blocks, in order). The two texts come from different extractors
   (pypdf for indexing, pdfplumber here), so they can differ slightly in
   spacing or hyphenation; alignment tolerates that where exact string search
   would fail.
3. The passage is the span from the first to the last aligned word. Words on
   the same line are merged into one rectangle per line.
4. Query words that BM25 matched (`matched_terms`) get their own, stronger
   highlight inside the passage.

Limitations: words are located as pdfplumber sees them, so right-to-left
scripts and complex layouts (multi-column, tables) can make the alignment fail;
then no boxes are returned and the hit is still shown with its page number.
Scanned pages have no words until OCR is added.
"""

from __future__ import annotations

import io
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

from app.search.text import tokenize

MIN_BLOCK = 3  # ignore aligned runs shorter than this (common words matching by chance)


@dataclass
class Box:
    x0: float
    top: float
    x1: float
    bottom: float

    def rounded(self) -> Box:
        return Box(*(round(v, 2) for v in (self.x0, self.top, self.x1, self.bottom)))


@dataclass
class PageHighlights:
    page: int  # 1-based
    width: float  # page size in PDF points, to scale boxes to any rendering size
    height: float
    passage: list[Box] = field(default_factory=list)  # one box per line of the passage
    terms: list[Box] = field(default_factory=list)  # one box per matched query word

    def to_dict(self) -> dict:
        return asdict(self)


def _page_words(pdf_path: Path, page: int) -> tuple[list[dict], float, float]:
    import pdfplumber

    with pdfplumber.open(str(pdf_path)) as pdf:
        if not 1 <= page <= len(pdf.pages):
            raise ValueError(f"Page {page} does not exist (the PDF has {len(pdf.pages)} pages)")
        p = pdf.pages[page - 1]
        return p.extract_words(use_text_flow=True), float(p.width), float(p.height)


def locate_passage(words: list[dict], passage: str) -> range | None:
    """Indices (a contiguous range) of the page words that make up the passage."""
    page_tokens, owner = [], []  # owner[i] = index of the word that token i came from
    for i, w in enumerate(words):
        for t in tokenize(w["text"]):
            page_tokens.append(t)
            owner.append(i)
    passage_tokens = tokenize(passage)
    if not page_tokens or not passage_tokens:
        return None
    matcher = SequenceMatcher(None, page_tokens, passage_tokens, autojunk=False)
    min_block = min(MIN_BLOCK, len(passage_tokens))
    blocks = [b for b in matcher.get_matching_blocks() if b.size >= min_block]
    if not blocks:
        return None
    first, last = blocks[0].a, blocks[-1].a + blocks[-1].size - 1
    return range(owner[first], owner[last] + 1)


def merge_lines(boxes: list[Box], tolerance: float = 3.0) -> list[Box]:
    """Merge word boxes that sit on the same line into one box per line."""
    lines: list[Box] = []
    for b in boxes:
        last = lines[-1] if lines else None
        if last and abs(b.top - last.top) <= tolerance and b.x0 >= last.x0:
            last.x1 = max(last.x1, b.x1)
            last.top, last.bottom = min(last.top, b.top), max(last.bottom, b.bottom)
        else:
            lines.append(Box(b.x0, b.top, b.x1, b.bottom))
    return [line.rounded() for line in lines]


def find_highlights(
    pdf_path: str | Path, page: int, passage: str, terms: list[str] | None = None
) -> PageHighlights:
    words, width, height = _page_words(Path(pdf_path), page)
    result = PageHighlights(page, round(width, 2), round(height, 2))
    span = locate_passage(words, passage)
    if span is None:
        return result
    span_words = [words[i] for i in span]
    result.passage = merge_lines([Box(w["x0"], w["top"], w["x1"], w["bottom"]) for w in span_words])
    wanted = set(tokenize(" ".join(terms or [])))
    if wanted:
        result.terms = [
            Box(w["x0"], w["top"], w["x1"], w["bottom"]).rounded()
            for w in span_words
            if wanted & set(tokenize(w["text"]))
        ]
    return result


def render_page(
    pdf_path: str | Path, highlights: PageHighlights | None, page: int, scale: float = 2.0
) -> bytes:
    """Render one page as PNG with the highlights drawn on top."""
    import pypdfium2 as pdfium
    from PIL import Image, ImageDraw

    pdf = pdfium.PdfDocument(str(pdf_path))
    try:
        if not 1 <= page <= len(pdf):
            raise ValueError(f"Page {page} does not exist (the PDF has {len(pdf)} pages)")
        image = pdf[page - 1].render(scale=scale).to_pil().convert("RGBA")
    finally:
        pdf.close()
    if highlights:
        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        pad = 1.5
        for b in highlights.passage:
            draw.rectangle(
                [(b.x0 - pad) * scale, (b.top - pad) * scale, (b.x1 + pad) * scale,
                 (b.bottom + pad) * scale],
                fill=(255, 230, 0, 70),
            )  # fmt: skip
        for b in highlights.terms:
            draw.rectangle(
                [b.x0 * scale, b.top * scale, b.x1 * scale, b.bottom * scale],
                fill=(255, 140, 0, 110),
                outline=(220, 90, 0, 255),
                width=2,
            )
        image = Image.alpha_composite(image, overlay)
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()
