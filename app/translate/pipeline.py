"""PDF in, translated PDF out: extract blocks -> translate -> rebuild the pages."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path

from app.translate.layout import extract_blocks
from app.translate.render import get_fonts, render_translated
from app.translate.translator import Translator


@dataclass
class TranslationReport:
    target: str
    pages: int
    translated_pages: int  # pages with a text layer (scanned pages are left as they are)
    blocks: int
    characters: int
    shrunk_pages: int  # pages drawn smaller than the original to fit
    overflow_pages: int  # pages whose text still ran past the bottom at the minimum size
    seconds: float

    def to_dict(self) -> dict:
        return asdict(self)


def translate_pdf(
    src: str | Path,
    dst: str | Path,
    target: str,
    translator: Translator,
    font_dir: str | Path,
    source: str = "en",
) -> TranslationReport:
    started = time.perf_counter()
    fonts = get_fonts(target, Path(font_dir))  # fails fast for unsupported scripts
    pages, sizes = extract_blocks(src)
    blocks = [b for page in pages for b in page]
    texts = [b.text for b in blocks]
    for block, translated in zip(blocks, translator.translate(texts, target, source), strict=True):
        block.translation = translated
    render = render_translated(src, dst, pages, sizes, fonts)
    return TranslationReport(
        target=target,
        pages=render.pages,
        translated_pages=render.translated_pages,
        blocks=len(blocks),
        characters=sum(map(len, texts)),
        shrunk_pages=render.shrunk,
        overflow_pages=render.overflow,
        seconds=round(time.perf_counter() - started, 1),
    )
