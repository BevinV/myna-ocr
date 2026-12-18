"""Word boxes from your own OCR or parser, for scanned pages.

On a scanned page shrike needs to know where the words are. By default it runs Tesseract itself; if your parser
already read the page and can give text with boxes, pass those instead: no second OCR, and the marked text is exactly
your parser's text, so every mark finds its place in your parser's Markdown.

    words = shrike.words.from_liteparse(json.load(open("doc.json")))     # `lit parse --format json` output
    words = shrike.words.from_items(items, unit="pt")                    # any parser: see from_items
    spans = shrike.detect("doc.pdf", words=words)

Items may be single words or whole lines; lines are split into words using the gaps in the page image.
They are only used inside the parts of a page that shrike reads by OCR (scans); pages with a usable text layer are
always read from the PDF itself.
"""
from __future__ import annotations

import json


def to_points(bbox, page=0, unit="pt", origin="top", page_sizes=None, dpi=None):
    """(x0, y0, x1, y1) in PDF points, y down, from a box in the given unit / origin (see from_items)."""
    x0, y0, x1, y1 = (float(v) for v in bbox)
    if unit == "px":
        k = 72.0 / float(dpi)
        x0, y0, x1, y1 = x0 * k, y0 * k, x1 * k, y1 * k
    elif unit == "norm":
        W, H = page_sizes[page]
        x0, y0, x1, y1 = x0 * W, y0 * H, x1 * W, y1 * H
    if origin == "bottom":
        H = page_sizes[page][1]
        y0, y1 = H - y1, H - y0
    return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)


def from_items(items, unit="pt", origin="top", page_sizes=None, dpi=None):
    """{page index (0-based): [dict(text, x0, y0, x1, y1)]} in PDF points, y down, from a list of items.

    Each item: dict(page=0-based index, text=str, bbox=[x0, y0, x1, y1]).
      unit    "pt" (PDF points), "px" (pixels at `dpi`), or "norm" (0..1 of the page; needs page_sizes)
      origin  "top" (y grows downwards, as in images) or "bottom" (PDF user space; needs page_sizes)
      page_sizes  {page: (width, height)} in points, needed for "norm" and for origin "bottom"
    """
    out = {}
    for it in items:
        text = (it.get("text") or "").strip()
        if not text:
            continue
        p = int(it.get("page", 0))
        x0, y0, x1, y1 = to_points(it["bbox"], p, unit, origin, page_sizes, dpi)
        out.setdefault(p, []).append(dict(text=text, x0=x0, y0=y0, x1=x1, y1=y1))
    return out


def from_liteparse(doc):
    """From LiteParse's `lit parse --format json` output (pages[].text_items with x, y, width, height in points)."""
    items = []
    for i, pg in enumerate(doc.get("pages", [])):
        p = int(pg.get("page", i + 1)) - 1 if "page" in pg else i
        for t in pg.get("text_items") or pg.get("textItems") or []:
            x, y, w, h = float(t["x"]), float(t["y"]), float(t["width"]), float(t["height"])
            items.append(dict(page=p, text=t.get("text", ""), bbox=[x, y, x + w, y + h]))
    return from_items(items)


def from_tesseract(data, page=0, dpi=300, min_conf=0):
    """From pytesseract.image_to_data(..., output_type=Output.DICT) on a page rendered at `dpi`."""
    items = []
    for i, t in enumerate(data["text"]):
        if (t or "").strip() and float(data["conf"][i]) >= min_conf:
            x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
            items.append(dict(page=page, text=t, bbox=[x, y, x + w, y + h]))
    return from_items(items, unit="px", dpi=dpi)


def load(path):
    """Read a words file: LiteParse JSON, or a JSON list of items as in from_items (points, y down)."""
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    if isinstance(doc, dict) and "pages" in doc:
        return from_liteparse(doc)
    if isinstance(doc, list):
        return from_items(doc)
    raise ValueError(f"{path}: expected LiteParse JSON or a list of {{page, text, bbox}} items")
