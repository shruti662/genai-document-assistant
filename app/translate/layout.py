"""Page layout: group a PDF page's words into text blocks (paragraphs) with position and style.

Translating word by word or line by line gives poor translations, because a
sentence often runs over several lines. So the words that pdfplumber finds are
grouped into lines (same baseline) and the lines into blocks (paragraphs):

- a new block starts when the vertical gap to the previous line is larger
  than about half a line, when the font size changes, or when the line starts
  at a clearly different x position (a new column or an indented item);
- a numbered item ("5. ...") always starts a new block.

Each block keeps its bounding box, font size, bold flag and colour, which is
what the renderer needs to put the translation back in the same place.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

_ITEM_START = re.compile(r"^(\(?[0-9ivxIVX]{1,4}[.)]|[-•*–])$")


@dataclass
class Line:
    words: list[dict]

    @property
    def text(self) -> str:
        return " ".join(w["text"] for w in self.words)

    @property
    def x0(self) -> float:
        return min(w["x0"] for w in self.words)

    @property
    def x1(self) -> float:
        return max(w["x1"] for w in self.words)

    @property
    def top(self) -> float:
        return min(w["top"] for w in self.words)

    @property
    def bottom(self) -> float:
        return max(w["bottom"] for w in self.words)

    @property
    def size(self) -> float:
        sizes = sorted(round(w.get("size", self.bottom - self.top), 1) for w in self.words)
        return sizes[len(sizes) // 2]


@dataclass
class TextBlock:
    page: int  # 1-based
    x0: float
    top: float
    x1: float
    bottom: float
    text: str
    font_size: float
    bold: bool = False
    color: tuple[float, float, float] = (0.0, 0.0, 0.0)
    lines: int = 1
    line_pitch: float | None = None  # distance between baselines of consecutive lines
    max_x1: float | None = None  # how far right a one-line block may grow (box edge, column)
    translation: str | None = field(default=None, compare=False)

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.bottom - self.top


def _group_lines(words: list[dict], tolerance: float = 2.0) -> list[Line]:
    lines: list[Line] = []
    for w in sorted(words, key=lambda w: (round(w["top"]), w["x0"])):
        if lines and abs(w["top"] - lines[-1].top) <= tolerance and w["x0"] >= lines[-1].x0:
            lines[-1].words.append(w)
        else:
            lines.append(Line([w]))
    for line in lines:
        line.words.sort(key=lambda w: w["x0"])
    return lines


def _starts_new_block(prev: Line, line: Line) -> bool:
    gap = line.top - prev.bottom
    if gap > 0.6 * prev.size:
        return True
    if abs(line.size - prev.size) > 0.5:
        return True
    if abs(line.x0 - prev.x0) > 2 * prev.size and line.x0 > prev.x1:
        return True  # a new column to the right
    first_word = line.words[0]["x1"] - line.words[0]["x0"]
    if prev.x1 + 0.3 * prev.size + first_word < line.x1 - 1:
        return True  # the next line's first word would have fit: a hard line break
    return bool(_ITEM_START.match(line.words[0]["text"]))


def _color(word: dict) -> tuple[float, float, float]:
    c = word.get("non_stroking_color")
    if isinstance(c, (list, tuple)):
        if len(c) == 1:
            return (float(c[0]),) * 3
        if len(c) == 3:
            return tuple(float(v) for v in c)  # type: ignore[return-value]
        if len(c) == 4:  # CMYK -> RGB
            cy, m, y, k = (float(v) for v in c)
            return ((1 - cy) * (1 - k), (1 - m) * (1 - k), (1 - y) * (1 - k))
    return (0.0, 0.0, 0.0)


def blocks_from_words(words: list[dict], page: int) -> list[TextBlock]:
    lines = _group_lines(words)
    groups: list[list[Line]] = []
    for line in lines:
        if groups and not _starts_new_block(groups[-1][-1], line):
            groups[-1].append(line)
        else:
            groups.append([line])
    blocks = []
    for group in groups:
        first = group[0].words[0]
        text = " ".join(line.text for line in group)
        text = re.sub(r"(\w)- (\w)", r"\1-\2", text)  # "remote-\nwork" -> "remote-work"
        blocks.append(
            TextBlock(
                page=page,
                x0=min(line.x0 for line in group),
                top=min(line.top for line in group),
                x1=max(line.x1 for line in group),
                bottom=max(line.bottom for line in group),
                text=text,
                font_size=group[0].size,
                bold="bold" in str(first.get("fontname", "")).lower(),
                color=_color(first),
                lines=len(group),
                line_pitch=(group[-1].top - group[0].top) / (len(group) - 1)
                if len(group) > 1
                else None,
            )
        )
    return blocks


def set_growth_limits(blocks: list[TextBlock], edges: list[dict], page_width: float) -> None:
    """For each block, the x position it may grow to: the nearest vertical line or box edge,
    or block, to its right on the same height, else the page's right margin."""
    left_margin = min((b.x0 for b in blocks), default=36.0)
    page_limit = page_width - max(left_margin, 24.0)
    for block in blocks:
        limit = page_limit
        for e in edges:
            if e["x0"] > block.x1 - 1 and e["top"] < block.bottom and e["bottom"] > block.top:
                limit = min(limit, e["x0"] - 0.6 * block.font_size)
        for other in blocks:
            if other.x0 > block.x1 and other.top < block.bottom and other.bottom > block.top:
                limit = min(limit, other.x0 - block.font_size)
        block.max_x1 = max(limit, block.x1)


def extract_blocks(pdf_path: str | Path) -> tuple[list[list[TextBlock]], list[tuple[float, float]]]:
    """Text blocks per page, and each page's (width, height) in PDF points."""
    import pdfplumber

    pages, sizes = [], []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for number, page in enumerate(pdf.pages, start=1):
            words = page.extract_words(
                extra_attrs=["fontname", "size", "non_stroking_color"], use_text_flow=True
            )
            blocks = blocks_from_words(words, number)
            set_growth_limits(blocks, page.vertical_edges, float(page.width))
            pages.append(blocks)
            sizes.append((float(page.width), float(page.height)))
    return pages, sizes
