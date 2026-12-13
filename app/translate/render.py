"""Rebuild a PDF with translated text in place of the original text.

For every page that has a text layer:

1. Remove the original text. A PDF page is a list of drawing instructions
   (its "content stream"); text is drawn between the BT ("begin text") and ET
   ("end text") operators. We drop exactly those parts, in the page and in any
   form XObjects it uses, so images, lines, tables, backgrounds and links stay
   untouched.
2. Draw each translated block into the box where the original block was, with
   reportlab, in the original size, weight and colour. Translations are often
   longer (German about 30%), so text wraps at the original block width and a
   block that needs more lines pushes the blocks below it down, keeping the
   original gaps. Only if the page then overflows is the text shrunk, by one
   factor for the whole page (down to MIN_SCALE) so sizes stay consistent.
3. Lay the new text over the cleaned page (pypdf `merge_page`).

Fonts: Noto Sans (SIL Open Font License, downloaded once from the Noto
project) covers Latin, Cyrillic, Greek and Vietnamese; Chinese, Japanese and
Korean use Noto Sans SC / JP / KR (also OFL, from the Google Fonts repository).
All fonts are embedded (as subsets), so the PDF looks the same in every viewer.
The CJK fonts are variable fonts whose default weight is Thin, so a Regular
(400) and a Bold (700) instance are cut from them once with fontTools and
cached. If a download fails, the PDF standard CJK fonts are used instead; those
are not embedded, and some viewers show them as blank. Scripts that need
complex shaping (Arabic, Hebrew, Devanagari, Thai...) are not supported yet:
reportlab draws glyphs one by one and can't join letters correctly.
"""

from __future__ import annotations

import io
import logging
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from app.translate.layout import TextBlock

log = logging.getLogger(__name__)

NOTO_URL = (
    "https://raw.githubusercontent.com/notofonts/notofonts.github.io/main/"
    "fonts/NotoSans/hinted/ttf/{name}.ttf"
)
CJK_FONTS = {"zh": "STSong-Light", "ja": "HeiseiKakuGo-W5", "ko": "HYGothic-Medium"}
CJK_NOTO = {"zh": "NotoSansSC", "ja": "NotoSansJP", "ko": "NotoSansKR"}
CJK_URL = "https://raw.githubusercontent.com/google/fonts/main/ofl/{folder}/{name}%5Bwght%5D.ttf"
COMPLEX_SCRIPTS = {"ar", "fa", "ur", "he", "hi", "mr", "ne", "bn", "pa", "gu", "ta", "te",
                   "kn", "ml", "si", "th", "lo", "km", "my"}  # fmt: skip
RENDER_VERSION = 2  # bump when output changes, so cached translations are redone
MIN_SCALE = 0.6  # never shrink below 60% of the original font size
LEADING = 1.22  # line height as a multiple of the font size


class UnsupportedLanguageError(ValueError):
    pass


@dataclass
class Fonts:
    regular: str
    bold: str
    cjk: bool = False


@dataclass
class RenderReport:
    pages: int = 0
    translated_pages: int = 0
    blocks: int = 0
    shrunk: int = 0  # pages whose text was drawn smaller than the original
    overflow: int = 0  # pages whose text ran past the bottom even at the minimum size


def _download_font(name: str, font_dir: Path) -> Path | None:
    path = font_dir / f"{name}.ttf"
    if path.exists():
        return path
    try:
        font_dir.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(NOTO_URL.format(name=name), timeout=30) as r:
            path.write_bytes(r.read())
        return path
    except OSError as e:
        log.warning("Could not download font %s: %s", name, e)
        return None


def _cjk_fonts(name: str, font_dir: Path) -> tuple[Path, Path] | None:
    """Regular and Bold static fonts cut from the Noto Sans CJK variable font (cached)."""
    regular, bold = font_dir / f"{name}-Regular.ttf", font_dir / f"{name}-Bold.ttf"
    if regular.exists() and bold.exists():
        return regular, bold
    variable = font_dir / f"{name}-Variable.ttf"
    try:
        from fontTools.ttLib import TTFont as FontFile
        from fontTools.varLib.instancer import instantiateVariableFont

        font_dir.mkdir(parents=True, exist_ok=True)
        if not variable.exists():
            url = CJK_URL.format(folder=name.lower(), name=name)
            log.info("Downloading %s (about 10-18 MB, once)", name)
            with urllib.request.urlopen(url, timeout=120) as r:
                variable.write_bytes(r.read())
        for path, weight, style in ((regular, 400, "Regular"), (bold, 700, "Bold")):
            if not path.exists():
                font = instantiateVariableFont(FontFile(variable), {"wght": weight})
                # the instances keep the variable font's names ("... Thin"); give each its own
                # name, or PDF viewers treat Regular and Bold as one font
                names = font["name"]
                names.setName(style, 2, 3, 1, 0x409)
                names.setName(f"{name} {style}", 4, 3, 1, 0x409)
                names.setName(f"{name}-{style}", 6, 3, 1, 0x409)
                font.save(path)
        variable.unlink(missing_ok=True)
        return regular, bold
    except Exception as e:  # offline, or a broken download
        log.warning("Could not prepare font %s: %s", name, e)
        variable.unlink(missing_ok=True)
        return None


def get_fonts(target: str, font_dir: Path) -> Fonts:
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont
    from reportlab.pdfbase.ttfonts import TTFont

    lang = target.lower().split("-")[0]
    if lang in COMPLEX_SCRIPTS:
        raise UnsupportedLanguageError(
            f"Translating into '{target}' is not supported yet: its script needs text shaping "
            "(joined letters), which the PDF writer used here can't do."
        )
    if lang in CJK_NOTO:
        name = CJK_NOTO[lang]
        paths = _cjk_fonts(name, font_dir)
        if paths:
            pdfmetrics.registerFont(TTFont(name, str(paths[0])))
            pdfmetrics.registerFont(TTFont(f"{name}-Bold", str(paths[1])))
            return Fonts(name, f"{name}-Bold", cjk=True)
        name = CJK_FONTS[lang]
        pdfmetrics.registerFont(UnicodeCIDFont(name))
        return Fonts(name, name, cjk=True)
    regular, bold = (
        _download_font("NotoSans-Regular", font_dir),
        _download_font("NotoSans-Bold", font_dir),
    )
    if regular and bold:
        pdfmetrics.registerFont(TTFont("NotoSans", str(regular)))
        pdfmetrics.registerFont(TTFont("NotoSans-Bold", str(bold)))
        return Fonts("NotoSans", "NotoSans-Bold")
    return Fonts("Helvetica", "Helvetica-Bold")  # fallback: Western European characters only


# ------------------------------------------------------------- removing text
def _strip_text(stream_obj, pdf) -> object:
    """A content stream without its text objects (BT ... ET)."""
    from pypdf.generic import ContentStream

    content = ContentStream(stream_obj, pdf)
    kept, in_text = [], False
    for operands, operator in content.operations:
        if operator == b"BT":
            in_text = True
        elif operator == b"ET":
            in_text = False
        elif not in_text:
            kept.append((operands, operator))
    content.operations = kept
    return content


def _strip_forms(resources, pdf, seen: set[int]) -> None:
    """Remove text from form XObjects (reusable drawings such as headers and footers)."""
    xobjects = resources.get("/XObject") if resources else None
    if not xobjects:
        return
    xobjects = xobjects.get_object()
    for key in list(xobjects.keys()):
        obj = xobjects[key].get_object()
        if obj.get("/Subtype") != "/Form" or id(obj) in seen:
            continue
        seen.add(id(obj))
        try:
            obj.set_data(_strip_text(obj, pdf).get_data())
        except Exception as e:  # unusual encodings: leave this form as it is
            log.warning("Could not remove text from form %s: %s", key, e)
        _strip_forms(obj.get("/Resources"), pdf, seen)


def remove_text(page, pdf) -> None:
    contents = page.get_contents()
    if contents is not None:
        page.replace_contents(_strip_text(contents, pdf))
    _strip_forms(page.get("/Resources"), pdf, set())


# ------------------------------------------------------------- drawing text
# CJK text can break between any two characters, but not before closing punctuation
# (kinsoku rule); runs of Latin letters and digits inside it stay whole.
_CJK_TOKENS = re.compile(
    r"[^\s\u2e80-\u9fff\uac00-\ud7af\uf900-\ufaff\uff00-\uffef\u3000-\u303f]+|\s+|."
)
_NO_LINE_START = set(
    "、。，．・：；！？）」』】〉》〕ー～ぁぃぅぇぉっゃゅょァィゥェォッャュョ,.:;!?)]%"
)


def _tokens(text: str, cjk: bool) -> list[str]:
    if not cjk:
        return text.split()
    return _CJK_TOKENS.findall(text)


def wrap(text: str, font: str, size: float, width: float, cjk: bool) -> list[str]:
    from reportlab.pdfbase.pdfmetrics import stringWidth

    sep = "" if cjk else " "
    lines: list[str] = []
    current = ""
    for piece in _tokens(text, cjk):
        if cjk and piece.isspace():
            if current:
                current += " "
            continue
        candidate = f"{current}{sep}{piece}" if current else piece
        fits = stringWidth(candidate, font, size) <= width
        if fits or not current or (cjk and piece[0] in _NO_LINE_START):
            current = candidate
        else:
            lines.append(current.rstrip())
            current = piece
    if current.strip():
        lines.append(current.rstrip())
    return lines


def leading(block: TextBlock) -> float:
    """Line height as a multiple of the font size, copied from the original block if possible."""
    if block.line_pitch and block.font_size:
        return min(2.0, max(1.0, block.line_pitch / block.font_size))
    return LEADING


@dataclass
class Placed:
    block: TextBlock
    top: float  # where the block is drawn (may be lower than the original)
    bottom: float
    size: float
    lines: list[str]


def _overlaps(a: TextBlock, b: TextBlock) -> bool:
    return a.x0 < b.x1 and b.x0 < a.x1


def layout_page(
    blocks: list[TextBlock], size: tuple[float, float], fonts: Fonts, scale: float
) -> list[Placed]:
    """Place blocks top to bottom. A block that grew pushes the blocks below it down,
    keeping the original gap between them (the column "reflows")."""
    page_w, _ = size
    left_margin = min((b.x0 for b in blocks), default=36.0)
    page_limit = page_w - max(left_margin, 24.0)
    placed: list[Placed] = []
    for block in sorted(blocks, key=lambda b: (b.top, b.x0)):
        text = block.translation if block.translation is not None else block.text
        if not text.strip():
            continue
        font = fonts.bold if block.bold else fonts.regular
        font_size = block.font_size * scale
        right = block.max_x1 if block.max_x1 is not None else page_limit
        width = max(block.width, right - block.x0) if block.lines == 1 else block.width
        lines = wrap(text, font, font_size, width, fonts.cjk)
        height = (len(lines) - 1) * font_size * leading(block) + font_size
        top = block.top
        for p in placed:
            gap = block.top - p.block.bottom
            if _overlaps(p.block, block) and gap > -1:
                top = max(top, p.bottom + max(gap, 0.3 * font_size))
        placed.append(Placed(block, top, top + height, font_size, lines))
    return placed


def draw_page(canvas, blocks: list[TextBlock], size: tuple[float, float], fonts: Fonts, report):
    """Draw translated blocks. If the reflowed text runs past the bottom of the page, the
    whole page is shrunk step by step (one factor per page keeps the sizes consistent)."""
    page_h = size[1]
    limit = max(page_h - 30, max((b.bottom for b in blocks), default=0.0))
    scale = 1.0
    placed = layout_page(blocks, size, fonts, scale)
    while placed and max(p.bottom for p in placed) > limit and scale > MIN_SCALE:
        scale = max(MIN_SCALE, scale * 0.95)
        placed = layout_page(blocks, size, fonts, scale)

    report.overflow += bool(placed) and max(p.bottom for p in placed) > limit
    report.shrunk += scale < 1.0
    for p in placed:
        report.blocks += 1
        font = fonts.bold if p.block.bold else fonts.regular
        canvas.setFillColorRGB(*p.block.color)
        canvas.setFont(font, p.size)
        y = page_h - p.top - p.size * 0.82  # baseline of the first line
        for line in p.lines:
            canvas.drawString(p.block.x0, y, line)
            y -= p.size * leading(p.block)


def render_translated(
    src: str | Path,
    dst: str | Path,
    pages_blocks: list[list[TextBlock]],
    sizes: list[tuple[float, float]],
    fonts: Fonts,
) -> RenderReport:
    from pypdf import PdfReader, PdfWriter
    from reportlab.pdfgen.canvas import Canvas

    reader = PdfReader(str(src))
    writer = PdfWriter(clone_from=reader)
    report = RenderReport(pages=len(writer.pages))
    for page, blocks, size in zip(writer.pages, pages_blocks, sizes, strict=True):
        if not blocks:  # scanned or empty page: left as it is
            continue
        remove_text(page, writer)
        buf = io.BytesIO()
        canvas = Canvas(buf, pagesize=size)
        draw_page(canvas, blocks, size, fonts, report)
        canvas.save()
        overlay = PdfReader(io.BytesIO(buf.getvalue())).pages[0]
        page.merge_page(overlay)
        report.translated_pages += 1
    with open(dst, "wb") as f:
        writer.write(f)
    return report
