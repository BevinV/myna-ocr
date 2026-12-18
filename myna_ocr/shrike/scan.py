"""Image path: words and candidate rules from a page IMAGE (scans, or pages without a usable text layer).

    img = render(pdf_path, index, dpi)                     # RGB uint8 array (pypdfium2)
    rules = image_rules(img, scale, text_h_px)             # thin horizontal strokes found by morphology
    words = ocr_words(img, scale)                          # Tesseract word boxes (or pass a parser's own)
    line_box(words)                                        # give every word its line's vertical extent

All outputs use the same units and conventions as extract.py (page points, y down), so features.py and the model
apply unchanged. `scale` is pixels per point (dpi / 72).
"""
from __future__ import annotations

import os

import cv2
import numpy as np


def render(pdf_path, index=0, dpi=200):
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(pdf_path)
    try:
        page = doc[index]
        img = page.render(scale=dpi / 72.0).to_numpy()
        W, H = page.get_size()
    finally:
        doc.close()
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[:, :, :3]
    if img.ndim == 3:                     # pypdfium2 renders BGR(A): make it RGB
        img = img[:, :, ::-1].copy()
    return img, (W, H)


def _ink(gray):
    """Binary ink mask (255 = ink) by Otsu, robust to background shading via a light background normalisation."""
    bg = cv2.medianBlur(gray, 31) if min(gray.shape) > 64 else gray
    norm = cv2.divide(gray, np.maximum(bg, 1), scale=255)
    _, m = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return m


def image_rules(img, scale, text_h_px=None, return_mask=False, ink=None):
    """Long thin horizontal strokes. Kernel length ~ 0.9 x the text height, so letters (even T, E, dashes) vanish
    while a strike or underline over a short word survives."""
    if ink is None:   # 12-14: the caller may pass the page's ink mask (computed once per page)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
        ink = _ink(gray)
    if text_h_px is None:
        text_h_px = _text_height(ink)
    k = max(12, int(round(0.9 * text_h_px)))
    lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)))
    # join tiny gaps from scan dropout, without bridging words
    lines = cv2.morphologyEx(lines, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, k // 6), 1)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(lines, connectivity=8)
    out = []
    kept = np.zeros(n, np.uint8)   # 12-14: one lookup at the end (lab == i over the whole page per stroke was O(strokes x pixels))
    max_thick = max(3, int(round(0.3 * text_h_px)))
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if w < k or h > max_thick:
            continue
        ys, xs = np.nonzero(lab[y:y + h, x:x + w] == i)
        thick = max(1.0, area / max(w, 1))
        cy = y + float(ys.mean()) if len(ys) else y + h / 2
        if img.ndim == 3:
            col = tuple(int(v) for v in np.median(img[y:y + h, x:x + w][lab[y:y + h, x:x + w] == i], axis=0))
        else:
            col = (0, 0, 0)
        out.append(dict(x0=x / scale, x1=(x + w) / scale, y0=(cy - thick / 2) / scale, y1=(cy + thick / 2) / scale,
                        thick=thick / scale, color=_snap(col), kind="image", dash=0))
        kept[i] = 255
    if not return_mask:
        return out
    return out, kept[lab]


def erase(img, mask, ink=None, stem_px=8):
    """The page with the given strokes painted out (background colour), for OCR: a strike or underline joins the
    letters it crosses and turns words into one garbage token. Where a letter stem crosses the stroke (ink right
    above and right below it), the stroke pixels are kept, so letters are not cut in half."""
    m = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    out = img.copy()
    bg = np.median(img.reshape(-1, img.shape[-1]) if img.ndim == 3 else img.reshape(-1), axis=0)
    if ink is not None:
        free = cv2.bitwise_and(ink, cv2.bitwise_not(m))
        d = stem_px                                    # > stroke thickness + dilation at 200 dpi
        up = cv2.dilate(free, np.ones((d + 1, 1), np.uint8), anchor=(0, d))
        down = cv2.dilate(free, np.ones((d + 1, 1), np.uint8), anchor=(0, 0))
        stem = (up > 0) & (down > 0)
        m = np.where(stem, 0, m).astype(np.uint8)
    out[m > 0] = bg
    return out


def page_from_image(img, wh, dpi, lang="eng", skip_ocr_without_rules=False, items=None):
    """Words and rules for a page image: strokes first, then words from the page with the strokes erased.
    Words come from Tesseract, or from `items` (text + box in points relative to this image, from the caller's own
    OCR or parser: see words.py). With skip_ocr_without_rules, an image with no candidate stroke returns no words
    (nothing on it can be marked)."""
    scale = dpi / 72.0
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
    ink = _ink(gray)   # 12-14: once per page (image_rules and erase used to compute it twice)
    rules, mask = image_rules(img, scale, return_mask=True, ink=ink)
    if skip_ocr_without_rules and not rules:
        return [], []
    clean = erase(img, mask, ink)
    if items is not None:
        return words_from_items(items, clean, scale), rules
    return ocr_words(clean, scale, lang=lang, strokes=rules if STROKE_CONF is not None else None), rules


def words_from_items(items, img, scale):
    """Word dicts (as ocr_words gives them) from someone else's OCR: items are dict(text, x0, y0, x1, y1) in points
    relative to `img` (which should have the strokes erased). Lines are split into words at the gaps in the ink
    nearest to where the words should end; every word box is then fitted to its ink, and words are grouped into
    lines, so boxes from any OCR look alike to the model."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
    ink = _ink(gray) > 0
    Hp, Wp = ink.shape
    words = []
    for n, it in enumerate(items):
        toks = it["text"].split()
        if not toks:
            continue
        x0, x1 = max(0, int(it["x0"] * scale)), min(Wp, int(round(it["x1"] * scale)))
        y0, y1 = max(0, int(it["y0"] * scale)), min(Hp, int(round(it["y1"] * scale)))
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        for tok, (a, b) in zip(toks, _split_columns(ink[y0:y1, x0:x1], toks)):
            wx0, wx1 = x0 + a, x0 + b
            ty0, ty1 = _ink_band(ink[:, wx0:wx1], y0, y1)
            words.append(dict(text=tok, x0=wx0 / scale, x1=wx1 / scale, y0=ty0 / scale, y1=ty1 / scale,
                              size=(ty1 - ty0) / scale, color=_word_color(img[ty0:ty1, wx0:wx1]), chars=[], line=0,
                              link=False, img=1, _item=n if len(toks) > 1 else None))
    _assign_lines(words)
    for w in words:
        w.pop("_item", None)
    return line_box(words)


def _ink_band(cols, y0, y1):
    """Rows (top, bottom) of a word's own ink: the densest run of inked rows inside the OCR box (boxes are often a
    line pitch tall and catch the neighbouring lines' ascenders and descenders), grown outwards while the rows next to
    it are still inked (tight boxes clip descenders), by at most a quarter of the box height."""
    rows = cols[y0:y1].sum(axis=1)
    on = rows > 0
    runs, i, n = [], 0, len(on)
    while i < n:
        if on[i]:
            j = i
            while j < n and (on[j] or (j + 1 < n and on[j + 1])):     # bridge one-row gaps
                j += 1
            runs.append((i, j, int(rows[i:j].sum())))
            i = j
        else:
            i += 1
    if not runs:
        return y0, y1
    a, b, _ = max(runs, key=lambda r: r[2])
    top, bot = y0 + a, y0 + b
    lim = max(1, (y1 - y0) // 4)
    H = cols.shape[0]
    k = 0
    while top > 0 and k < lim and cols[top - 1].any():
        top -= 1; k += 1
    k = 0
    while bot < H and k < lim and cols[bot].any():
        bot += 1; k += 1
    return top, bot


def _split_columns(box, toks):
    """Pixel column ranges [(a, b)] of each token inside a line box (bool ink array): every expected word boundary
    (from the letter counts) snaps to the nearest gap in the ink, if one is close; each range is then trimmed to ink."""
    w = box.shape[1]
    if len(toks) == 1:
        return [_trim(box, 0, w)]
    col = box.any(axis=0)
    gaps, i = [], 0
    while i < w:
        if not col[i]:
            j = i
            while j < w and not col[j]:
                j += 1
            if i > 0 and j < w:
                gaps.append(((i + j) / 2.0, j - i))
            i = j
        else:
            i += 1
    total = sum(len(t) for t in toks) + len(toks) - 1
    cw = w / max(total, 1)
    cuts, acc, used = [], 0, set()
    for t in toks[:-1]:
        acc += len(t) + 0.5
        want = acc * cw
        acc += 0.5
        near = [(abs(c - want), k) for k, (c, n) in enumerate(gaps) if k not in used and n >= 2 and abs(c - want) <= 2.0 * cw]
        if near:
            k = min(near)[1]; used.add(k); cuts.append(int(gaps[k][0]))
        else:
            cuts.append(int(want))
    cuts = sorted(cuts)
    bounds = [0] + cuts + [w]
    return [_trim(box, bounds[k], bounds[k + 1]) for k in range(len(toks))]


def _trim(box, a, b):
    cols = np.nonzero(box[:, a:b].any(axis=0))[0]
    return (a + int(cols[0]), a + int(cols[-1]) + 1) if cols.size else (a, max(b, a + 1))


def _assign_lines(words):
    """Line ids by vertical position: a word joins a line whose centre is within half a line height of its own.
    Words split from one OCR line item stay on one line."""
    lines, by_item = [], {}          # lines: [centre, height, id]
    for w in sorted(words, key=lambda w: ((w["y0"] + w["y1"]) / 2, w["x0"])):
        cy, h = (w["y0"] + w["y1"]) / 2, w["y1"] - w["y0"]
        if w.get("_item") is not None and w["_item"] in by_item:
            w["line"] = by_item[w["_item"]]; continue
        best = None
        for ln in lines[-6:]:
            if abs(ln[0] - cy) <= 0.5 * max(ln[1], h) and (best is None or abs(ln[0] - cy) < abs(best[0] - cy)):
                best = ln
        if best is None:
            best = [cy, h, len(lines)]; lines.append(best)
        w["line"] = best[2]
        if w.get("_item") is not None:
            by_item[w["_item"]] = best[2]


def _snap(rgb):
    """Scanned colours are noisy: dark greys become black, so 'coloured' means really coloured."""
    r, g, b = rgb
    if max(rgb) - min(rgb) < 50:
        v = 0 if max(rgb) < 140 else max(rgb)
        return (v, v, v)
    return (r, g, b)


def _text_height(ink):
    """Median height of character-sized components (pixels)."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    hs = [h for x, y, w, h, a in stats[1:] if 4 <= h <= 200 and w <= 3 * h and a >= 6]
    return float(np.median(hs)) * 1.15 if hs else 20.0


# lowest Tesseract confidence kept for a word a stroke runs through or under ("off" = treat it like any word)
_SC = os.environ.get("SHRIKE_STROKE_CONF", "0")
STROKE_CONF = None if _SC == "off" else float(_SC)


def _on_stroke(x, y, w, h, strokes, scale):
    """True when a stroke (rule in points) runs through or under the box (pixels) over at least half its width."""
    for r in strokes:
        rx0, rx1, ry = r["x0"] * scale, r["x1"] * scale, (r["y0"] + r["y1"]) / 2 * scale
        if y - 0.1 * h <= ry <= y + 1.3 * h and min(rx1, x + w) - max(rx0, x) >= 0.5 * w:
            return True
    return False


def ocr_words(img, scale, lang="eng", min_conf=20, strokes=None):
    """Tesseract words with boxes (page points); line ids from Tesseract's block/paragraph/line numbers.
    Words under min_conf are dropped, except (with strokes given) words a stroke runs through or under: struck
    words read badly even with the stroke erased, and are the ones that matter here."""
    import pytesseract
    d = pytesseract.image_to_data(img, lang=lang, output_type=pytesseract.Output.DICT, config="--psm 3")
    words, ids = [], {}
    for i, t in enumerate(d["text"]):
        t = (t or "").strip()
        conf = float(d["conf"][i])
        if not t or conf < 0:
            continue
        if conf < min_conf and not (strokes and conf >= STROKE_CONF and
                                    _on_stroke(d["left"][i], d["top"][i], d["width"][i], d["height"][i], strokes, scale)):
            continue
        key = (d["block_num"][i], d["par_num"][i], d["line_num"][i])
        lid = ids.setdefault(key, len(ids))
        x, y, w, h = d["left"][i], d["top"][i], d["width"][i], d["height"][i]
        crop = img[y:y + h, x:x + w]
        words.append(dict(text=t, x0=x / scale, x1=(x + w) / scale, y0=y / scale, y1=(y + h) / scale,
                          size=h / scale, color=_word_color(crop), chars=[], line=lid, link=False, img=1))
    return line_box(words)


def _word_color(crop):
    if crop.size == 0 or crop.ndim != 3:
        return (0, 0, 0)
    g = crop.mean(axis=2)
    m = g < np.percentile(g, 30)
    return _snap(tuple(int(v) for v in np.median(crop[m], axis=0))) if m.any() else (0, 0, 0)


def line_box(words):
    """Give each word the vertical extent of its whole line (like a font's loose box in the text-layer path), so
    rule positions are measured on the same scale for short and tall words."""
    by = {}
    for w in words:
        by.setdefault(w["line"], []).append(w)
    for ws in by.values():
        hs = sorted(w["y1"] - w["y0"] for w in ws)
        h = hs[len(hs) // 2]
        top = min(w["y0"] for w in ws)
        bot = max(w["y1"] for w in ws)
        bot = min(bot, top + 1.6 * h)     # an underline merged into a word box must not stretch the line
        for w in ws:
            w["y0"], w["y1"], w["size"] = top, bot, bot - top
    return words
