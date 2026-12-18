"""Strikeout and underline spans for a whole PDF.

    import shrike
    spans = shrike.detect("contract.pdf")            # every page
    md = shrike.mark_markdown(parser_markdown, spans)

Each page is read from its text layer where that works, and by OCR where it does not:
  text   words from the PDF text layer, strokes from its vector drawing (no OCR, fast)
  image  scanned regions: a page with no usable text (none, or a broken font encoding), or any large image on the page
         with (almost) no visible PDF text over it, e.g. a scan under a stamped header or a scanned insert. Such a
         region is rendered, strokes are found in its pixels and words come from Tesseract (needs the [scan] extra and
         tesseract). Regions without any stroke are not OCR'd: nothing on them can be marked.
"""
from __future__ import annotations

import os
from functools import lru_cache

import pypdfium2 as pdfium

from .apply import context, runs
from .extract import extract_page
from .features import page_features
from .model import Model
from .textcheck import text_layer_broken

DEFAULT_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "shrike.json")
MIN_REGION = 0.10          # an image must cover at least this share of the page to be read as a scan
MAX_TEXT_COVER = 0.03      # ... and visible PDF words may cover at most this share of it


@lru_cache(maxsize=4)
def load_model(path: str | None = None) -> Model:
    return Model.load(path or DEFAULT_MODEL)


def _inside(box, x, y):
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def scan_regions(page):
    """Boxes (page points, y down) of the parts of an extract_page() result to read by OCR."""
    W, H = page["wh"]
    if page["n_visible_chars"] < 20 or text_layer_broken(page["words"]):
        return [(0.0, 0.0, W, H)]
    vis = [w for w in page["words"] if not w.get("invisible")]
    out = []
    for x0, y0, x1, y1 in page["images"]:
        x0, y0, x1, y1 = max(x0, 0.0), max(y0, 0.0), min(x1, W), min(y1, H)
        area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
        if area < MIN_REGION * W * H:
            continue
        text = sum(max(0.0, min(w["x1"], x1) - max(w["x0"], x0)) * max(0.0, min(w["y1"], y1) - max(w["y0"], y0))
                   for w in vis)
        if text <= MAX_TEXT_COVER * area:
            out.append((x0, y0, x1, y1))
    return out


def page_words(pdf_path, index, mode="auto", dpi=200, lang="eng", items=None, raw=None):
    """(words, rules, (W, H), regions) for one page: text-layer words and vector strokes outside the scanned regions,
    OCR words (img=1) and pixel strokes inside them. mode "text" never OCRs; "image" reads the whole page by OCR.
    `items`: this page's words or lines from your own OCR / parser (dicts text, x0, y0, x1, y1 in page points, y down;
    see words.py), used inside the scanned regions instead of running Tesseract."""
    if mode == "text" and raw is not None and "rules" in raw and not raw["rules"]:
        # 12-14 (Myna): no stroke on the page -> no word has a candidate rule (*_present == 0) -> nothing can be marked
        return [], [], (raw["W"], raw["H"]), []
    page = extract_page(pdf_path, index, raw=raw)
    W, H = page["wh"]
    regions = {"auto": scan_regions, "text": lambda p: [], "image": lambda p: [(0.0, 0.0, W, H)]}[mode](page)

    def outside(o):
        cx, cy = (o["x0"] + o["x1"]) / 2, (o["y0"] + o["y1"]) / 2
        return not any(_inside(b, cx, cy) for b in regions)

    words = [w for w in page["words"] if outside(w)]
    rules = [r for r in page["rules"] if outside(r)]
    if regions:
        from .scan import page_from_image, render   # opencv + pytesseract, only for scans
        img, _ = render(pdf_path, index, dpi)
        s = dpi / 72.0
        for k, (x0, y0, x1, y1) in enumerate(regions):
            crop = img[int(y0 * s):int(round(y1 * s)), int(x0 * s):int(round(x1 * s))]
            if crop.size == 0:
                continue
            mine = None
            if items is not None:
                mine = [dict(it, x0=it["x0"] - x0, x1=it["x1"] - x0, y0=it["y0"] - y0, y1=it["y1"] - y0) for it in items
                        if _inside((x0, y0, x1, y1), (it["x0"] + it["x1"]) / 2, (it["y0"] + it["y1"]) / 2)]
            ws, rs = page_from_image(crop, (x1 - x0, y1 - y0), dpi, lang=lang, skip_ocr_without_rules=True, items=mine)
            for o in ws + rs:
                o["x0"] += x0; o["x1"] += x0; o["y0"] += y0; o["y1"] += y0
            for w in ws:
                w["line"] = (k + 1) * 1_000_000 + w["line"]
            words += ws
            rules += rs
    return words, rules, (W, H), regions


IMAGE_EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".gif")


def as_pdf(src, default_dpi=200):
    """A PDF path or bytes for `src`: PDFs pass through; image files become an in-memory PDF, one page per frame,
    each page the image's size at its own dpi (default_dpi when it has none)."""
    if not (isinstance(src, (str, os.PathLike)) and str(src).lower().endswith(IMAGE_EXT)):
        return src
    import io
    from PIL import Image, ImageSequence
    out = pdfium.PdfDocument.new()
    with Image.open(src) as im:
        for frame in ImageSequence.Iterator(im):
            fr = frame.convert("RGB")
            dpi = float((frame.info.get("dpi") or (default_dpi,))[0] or default_dpi)
            if dpi < 30:
                dpi = default_dpi
            W, H = fr.width * 72.0 / dpi, fr.height * 72.0 / dpi
            page = out.new_page(W, H)
            obj = pdfium.PdfImage.new(out)
            obj.set_bitmap(pdfium.PdfBitmap.from_pil(fr))
            obj.set_matrix(pdfium.PdfMatrix().scale(W, H))
            page.insert_obj(obj)
            page.gen_content()
    buf = io.BytesIO()
    out.save(buf)
    return buf.getvalue()


def page_mode(pdf_path, index):
    """'image' if any part of the page would be read by OCR, else 'text'."""
    page = extract_page(pdf_path, index)
    return "image" if scan_regions(page) else "text"


def detect(pdf_path, pages=None, model=None, mode="auto", dpi=200, lang="eng", words=None, raw=None):
    """Spans for the given 0-based page indices (default: all pages).

    `words`: optional {page index: [items]} from your own OCR or parser (see shrike.words), used on scanned
    pages instead of shrike's own Tesseract. Pages missing from it fall back to Tesseract.

    pdf_path may also be an image file (PNG, JPEG, TIFF incl. multi-page, ...), read as a scanned page.

    Returns a list of dicts: page (0-based), kind ("strike" or "underline"), text, bbox [x0, y0, x1, y1] in PDF
    points from the top-left corner (for images: pixels * 72 / the image's dpi, 200 if it has none), words (each
    word's text and bbox), source ("text" or "image"), left / right context words (used to find the right
    occurrence when marking Markdown) and glue_left / glue_right (the span is joined to the neighbouring text without a
    space, e.g. a struck "101" in "103101").
    """
    model = model if isinstance(model, Model) else load_model(model)
    pdf_path = as_pdf(pdf_path)
    doc = pdfium.PdfDocument(pdf_path)
    n = len(doc)
    doc.close()
    bad = [i for i in (pages or []) if not 0 <= i < n]
    if bad:
        raise ValueError(f"page index {bad[0]} out of range: the document has {n} page(s), numbered 0-{n - 1}")
    out = []
    for index in (range(n) if pages is None else pages):
        page_items = None if words is None else words.get(index)
        wl, rules, wh, _ = page_words(pdf_path, index, mode, dpi, lang, items=page_items,
                                      raw=None if raw is None else raw.get(index))
        out += _page_spans(index, wl, rules, wh, model)
    return out


def detect_image(img, wh, index, model=None, items=None, dpi=200, lang="eng"):
    """12-14 (Myna): spans for a page image already in memory (RGB, rendered at `dpi`), read as one scanned region:
    what detect() does for an image file, without the image -> PDF -> render round trip.  `wh`: the page size in points."""
    from .scan import page_from_image
    model = model if isinstance(model, Model) else load_model(model)
    wl, rules = page_from_image(img, wh, dpi, lang=lang, skip_ocr_without_rules=True, items=items)
    for w in wl:
        w["line"] = 1_000_000 + w["line"]   # region 0 of a whole-page scan, as page_words numbers it
    return _page_spans(index, wl, rules, wh, model)


def _page_spans(index, wl, rules, wh, model):
    out = []
    if wl:
        preds = model.predict(page_features(wl, rules, wh))
        for kind, run in runs(wl, preds):
                ws = [wl[j] for j in run]
                left, right = context(wl, run)
                out.append(dict(page=index, kind="strike" if kind == "strike" else "underline",
                                text=" ".join(w["text"] for w in ws),
                                bbox=[round(min(w["x0"] for w in ws), 2), round(min(w["y0"] for w in ws), 2),
                                      round(max(w["x1"] for w in ws), 2), round(max(w["y1"] for w in ws), 2)],
                                source="image" if ws[0].get("img") else "text", left=left, right=right,
                                glue_left=bool(ws[0].get("glue_left")), glue_right=bool(ws[-1].get("glue_right")),
                                words=[dict(text=w["text"], bbox=[round(w["x0"], 2), round(w["y0"], 2), round(w["x1"], 2),
                                                                  round(w["y1"], 2)]) for w in ws]))
    return out
