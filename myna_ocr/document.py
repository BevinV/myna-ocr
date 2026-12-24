"""A page's result: its text segments, its blocks (layout regions) in reading order, and HTML.

Segments come from the text layer (textlines.Segment) or from OCR (lines found by the detector and
read by the recognizer); both carry text, a box in page pixels, a size (font size, or line height for
OCR) and word boxes.  Blocks group segments: a label, the union box, and the segments in reading
order.  Block labels: text, heading, page_furniture, list, caption, footnote, equation, code, table,
form, figure.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

@dataclass
class Seg:
    text: str
    box: np.ndarray                 # [4] page pixels (ink)
    size: float                     # font size / line height, pixels
    bold: float = 0.0
    quarter: int = 0
    words: list = field(default_factory=list)   # [(box [4], text)]
    source: str = "text"            # "text" (text layer) or "ocr"
    conf: float = 1.0
    line: int = -1                  # text line id: segments of one printed line share it
    chars: list = field(default_factory=list)   # text layer: per word, its character ids (Chars)
    wloose: list = field(default_factory=list)  # text layer: per word, its loose (font) box [4]
    wspaced: list | None = None     # OCR lines with Han / kana: the space-split words (`words` holds one per character)
    hw: bool = False                # 2026-11-25: OCR line whose text came (mostly) from the handwriting reader H_rec
    alt: tuple | None = None        # 2026-11-25: (text, words) of L's own reading when H_rec replaced it
    alt_conf: float = 0.0           # 2026-11-26: L's own confidence for that reading
    wg: str | None = None           # 11-29: WordGraph's own label for this segment (its words' summed class scores)


@dataclass
class Block:
    label: str
    segs: list[int]                 # indices into Page.segs, in reading order
    box: np.ndarray
    html: str | None = None         # set for blocks rendered specially (tables)


@dataclass
class Page:
    width: int
    height: int
    segs: list[Seg]
    blocks: list[Block]
    source: str                     # "text", "ocr" or "hybrid"
    rotation: int = 0               # degrees the page image was turned to read it upright
    timings: dict = field(default_factory=dict)
    html: str = ""
    dpi: float = 0.0                # pixels per inch of the page image its boxes are in (0: unknown)
    marks: list = field(default_factory=list)   # 12-14: shrike spans (strike / underline) found on this page
    shrike_raw: object = None   # 12-14: pdfium's raw per-char answers (unturned, unrotated pages), reused by _marks
    math_boxes: object = None   # 12-14: tight boxes (pixels) of the layer's math-font glyphs, for the marks filter

    @property
    def markdown(self) -> str:
        """12-22: this page as Markdown (headings '#', lists, tables kept as HTML, $..$ math kept; see markdown.py)."""
        from .markdown import html_to_markdown
        return html_to_markdown(self.html)


def union(boxes) -> np.ndarray:
    """The box [x0, y0, x1, y1] covering all `boxes`."""
    b = np.asarray(boxes, np.float32).reshape(-1, 4)
    return np.array([b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()], np.float32)
