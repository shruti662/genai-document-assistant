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
4. A chunk can be a whole page, so highlighting all of it doesn't point at
   the answer. The passage is split into sentences and each sentence is
   scored against the query with the same multilingual embedding model used
   for search (so a German query finds the right English sentence). The best
   sentence, plus close runners-up (up to MAX_FOCUS), is the "focus" and gets
   the strong highlight; the rest of the passage gets a faint one.
5. Query words that BM25 matched (`matched_terms`) get their own box.

Limitations: words are located as pdfplumber sees them, so right-to-left
scripts and complex layouts (multi-column, tables) can make the alignment fail;
then no boxes are returned and the hit is still shown with its page number.
Scanned pages have no words of their own; for them the word boxes saved by
OCR (app/ingestion/ocr.py) are used.
"""

from __future__ import annotations

import io
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

from app.search.text import tokenize

MIN_BLOCK = 3  # ignore aligned runs shorter than this (common words matching by chance)
MAX_FOCUS = 3  # at most this many sentences get the strong highlight
FOCUS_MARGIN = 0.03  # runners-up within this cosine distance of the best sentence are included

# (query, sentences) -> one relevance score per sentence, higher = better
SentenceScorer = Callable[[str, list[str]], list[float]]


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
    focus: list[Box] = field(default_factory=list)  # lines of the best-matching sentences
    terms: list[Box] = field(default_factory=list)  # one box per matched query word
    focus_text: list[str] = field(default_factory=list)  # the best-matching sentences

    def to_dict(self) -> dict:
        return asdict(self)


def _page_words(pdf_path: Path, page: int) -> tuple[list[dict], float, float]:
    import pdfplumber

    from app.ingestion.ocr import load_words, ocr_sidecar

    with pdfplumber.open(str(pdf_path)) as pdf:
        if not 1 <= page <= len(pdf.pages):
            raise ValueError(f"Page {page} does not exist (the PDF has {len(pdf.pages)} pages)")
        p = pdf.pages[page - 1]
        words = p.extract_words(use_text_flow=True)
        if not words:  # scanned page: use the word boxes saved by OCR, if any
            words = load_words(ocr_sidecar(Path(pdf_path)), page)
        return words, float(p.width), float(p.height)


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


_SENTENCE_END = re.compile(r"(?<=[.!?।؟])\s+|(?<=[。！？])\s*|\n{2,}")
_BREAK_BEFORE_ITEM = re.compile(r"\n(?=\(?[0-9ivxIVX]{1,4}[.)]\s|[-•*]\s)")
_NUMBERING = re.compile(r"^\(?[0-9ivxIVX]{1,4}[.)]")  # "5." or "iv)" starts a heading
HEADING_MAX_TOKENS = 6


def split_sentences(text: str) -> list[str]:
    """Split text into sentences for any script.

    A numbered heading ("5. Working from abroad.") is kept together with the
    sentence after it, because the heading alone says little and the answer is
    usually the sentence that follows.
    """
    # PDF text has a line break at the end of every printed line, which is not a
    # sentence end. Keep breaks only before numbered items and at blank lines.
    text = _BREAK_BEFORE_ITEM.sub("\n\n", text)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    sentences: list[str] = []
    for part in _SENTENCE_END.split(text):
        part = part.strip()
        if not part:
            continue
        last = sentences[-1] if sentences else ""
        if last and _NUMBERING.match(last) and len(tokenize(last)) <= HEADING_MAX_TOKENS:
            sentences[-1] = f"{last} {part}"
        else:
            sentences.append(part)
    return sentences


def embedding_scorer(embeddings) -> SentenceScorer:
    """Score sentences by cosine similarity to the query with a LangChain embeddings model."""

    def score(query: str, sentences: list[str]) -> list[float]:
        q = np.array(embeddings.embed_query(query), dtype=float)
        s = np.array(embeddings.embed_documents(sentences), dtype=float)
        norms = np.linalg.norm(s, axis=1) * (np.linalg.norm(q) or 1.0)
        return list(s @ q / np.where(norms == 0, 1.0, norms))

    return score


def pick_focus(scores: list[float]) -> list[int]:
    """Indices of the best sentence and close runners-up (at most MAX_FOCUS), in text order."""
    if not scores:
        return []
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    best = scores[order[0]]
    picked = [i for i in order[:MAX_FOCUS] if scores[i] >= best - FOCUS_MARGIN]
    return sorted(picked)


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


def _box(w: dict) -> Box:
    return Box(w["x0"], w["top"], w["x1"], w["bottom"])


def find_highlights(
    pdf_path: str | Path,
    page: int,
    passage: str,
    terms: list[str] | None = None,
    query: str | None = None,
    scorer: SentenceScorer | None = None,
) -> PageHighlights:
    """Boxes for the passage on its page.

    With `query` and `scorer`, the best-matching sentences become the focus.
    """
    words, width, height = _page_words(Path(pdf_path), page)
    result = PageHighlights(page, round(width, 2), round(height, 2))
    span = locate_passage(words, passage)
    if span is None:
        return result
    span_words = [words[i] for i in span]
    result.passage = merge_lines([_box(w) for w in span_words])

    focus_words: list[dict] = []
    if query and scorer:
        sentences = split_sentences(passage)
        if len(sentences) > 1:
            for i in pick_focus(scorer(query, sentences)):
                sub = locate_passage(span_words, sentences[i])
                if sub is not None:
                    focus_words.extend(span_words[j] for j in sub)
                    result.focus_text.append(sentences[i])
            result.focus = merge_lines([_box(w) for w in focus_words])
        else:
            result.focus, result.focus_text = list(result.passage), sentences

    wanted = set(tokenize(" ".join(terms or [])))
    if wanted:
        # Only inside the focus when there is one, so the page doesn't fill with boxes.
        scope = focus_words if focus_words else span_words
        result.terms = [_box(w).rounded() for w in scope if wanted & set(tokenize(w["text"]))]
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
        # faint passage when there is a focus, otherwise the passage is the highlight
        passage_alpha = 28 if highlights.focus else 70
        for boxes, fill in (
            (highlights.passage, (255, 230, 0, passage_alpha)),
            (highlights.focus, (255, 215, 0, 110)),
        ):
            for b in boxes:
                draw.rectangle(
                    [(b.x0 - pad) * scale, (b.top - pad) * scale, (b.x1 + pad) * scale,
                     (b.bottom + pad) * scale],
                    fill=fill,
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
