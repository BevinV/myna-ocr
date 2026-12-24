"""PDF pages: render to grayscale and read the text layer's characters, both in the same pixel frame.

The pixel frame is the rendered page as a viewer shows it (the page's /Rotate applied), at `dpi`.
Character boxes are mapped into it with pdfium's own page-to-device mapping (FPDF_PageToDevice, the
same transform the renderer uses), so a box sits on its glyph's ink whatever the page rotation.

Per character we keep:
  text       the character (surrogate pairs joined; pdfium's line-break hyphen mark \x02 -> soft
             hyphen U+00AD, removed when lines are joined)
  loose      the font box: from the baseline origin, 0.8 x size above and 0.25 x size below, the
             glyph's ink along the text (pdfium's FPDFText_GetLooseCharBox where the origin is
             unknown): one band per size and baseline, for grouping lines
  tight      the glyph box (FPDFText_GetCharBox): where the ink is
  size       the font size in pixels: pdfium's size (the Tf operand) times the text matrix's scale
             (pdfium's size alone leaves the matrix out)
  quarter    the character's direction in quarter turns on the rendered page (0 = left to right,
             1 = top to bottom, 2 = upside down, 3 = bottom to top); -1 when not a quarter turn
  generated  pdfium inserted it (a space or line break the content stream does not have)
  weight     font weight (400 regular, 700 bold; -1 unknown)
  invisible  not seen on the page: drawn in an invisible render mode (an OCR layer over a scan),
             off the page, or with no contrast under its glyph box (hidden or covered text)
  font       the font's base name without a subset prefix ("CMMI10", "NimbusRomNo9L-Regu")
  flags      the font descriptor flags (PDF 32000 table 123: fixed pitch 1, serif 2, symbolic 4,
             script 8, italic 64, ...)
  origin     the baseline origin in pixels (NaN where pdfium has none)
  fill       the fill colour as 0xRRGGBB (-1 unknown)

Per page, `rules`: thin path (or tiny image) objects lying horizontally on the rendered page (fraction
bars, overlines, radical bars, table rules) as pixel boxes, and `rule_fill` their fill colours
(0xRRGGBB, -1 none); `vrules` / `vrule_fill` the vertical ones, which become horizontal when the page
is turned a quarter (turn()).
"""
from __future__ import annotations

import ctypes
import functools
import math
import os
import re
import unicodedata
from dataclasses import dataclass, field

import numpy as np
import pypdfium2 as pdfium
import pypdfium2.raw as R

# TeX and other math fonts by base name (also used by mathread and pipeline)
_MATH_FONT = re.compile(r"(?i)(cmmi|cmsy|cmex|msbm|msam|eufm|rsfs|eusm|math|txmi|txsy|txex|pxmi|pxsys?|pxex|"
                        r"rtxmi|ntxmi|newtxmi|newpxmi|stixtwomath|mi\d*$|sy\d*$|ex\d*$)")

# Han characters some Chinese PDF producers spell with radical code points (Kangxi radicals U+2F00-2FD5, CJK
# radicals supplement U+2E80-2EFF) are read as the ideographs they print: NFKC, plus this table for the
# simplified-form radicals NFKC leaves alone.
_RAD = {0x2EA0: "\u6c11", 0x2EC4: "\u897f", 0x2EC5: "\u89c1", 0x2EC8: "\u8ba0", 0x2EC9: "\u8d1d", 0x2ECB: "\u8f66",
        0x2ED3: "\u957f", 0x2ED4: "\u95e8", 0x2ED8: "\u9752", 0x2EDA: "\u9875", 0x2EDB: "\u98ce", 0x2EDC: "\u98de",
        0x2EDD: "\u98df", 0x2EE0: "\u9963", 0x2EE2: "\u9a6c", 0x2EE4: "\u9b3c", 0x2EE5: "\u9c7c", 0x2EE6: "\u9e1f",
        0x2EE8: "\u9ea6", 0x2EE9: "\u9ec4", 0x2EEC: "\u9f50", 0x2EEE: "\u9f7f", 0x2EF0: "\u9f99"}


def _rad(c: str) -> str:
    o = ord(c)
    if o in _RAD:
        return _RAD[o]
    n = unicodedata.normalize("NFKC", c)
    return n if len(n) == 1 else c


INVISIBLE_MODE = 3  # PDF text render mode 3: neither fill nor stroke


@dataclass
class Chars:
    text: list[str]
    loose: np.ndarray      # [N, 4] float32 x0, y0, x1, y1 pixels
    tight: np.ndarray      # [N, 4]
    size: np.ndarray       # [N] float32 pixels
    quarter: np.ndarray    # [N] int8
    generated: np.ndarray  # [N] bool
    weight: np.ndarray     # [N] int16
    invisible: np.ndarray  # [N] bool
    unmapped: int = 0      # characters pdfium could not map to Unicode
    unmapped_math: int = 0  # ... of them in a TeX math font (CMEX / CMSY big operators, delimiters: what the math reader reads)
    font: list[str] = field(default_factory=list)
    flags: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))
    origin: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.float32))
    fill: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))

    def __len__(self) -> int:
        return len(self.text)


@dataclass
class PdfPage:
    gray: np.ndarray        # [H, W] uint8, 255 = paper
    scale: float            # pixels per PDF point
    chars: Chars
    rotation: int           # the page's /Rotate in degrees
    image_area: float = 0.0  # share of the page covered by image objects
    image_box: tuple | None = None  # union box of the image objects (page pixels), None without images
    image_boxes: list = field(default_factory=list)   # 11-29: each image object's box (page pixels), for reading order
    meta: dict = field(default_factory=dict)
    rules: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), np.float32))
    rule_fill: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))
    vrules: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), np.float32))
    vrule_fill: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))
    turned: int = 0         # quarter turns counter-clockwise applied by turn() (0 = as rendered)
    checkboxes: list = field(default_factory=list)   # 12-14: [x0, y0, x1, y1, state] (pixels; state True / False / None)


def _affine(page, width: int, height: int) -> np.ndarray:
    """[2, 3] matrix taking PDF page points to pixels of a width x height render (rotate 0, so the
    page's /Rotate applies as in rendering), fitted from pdfium's own mapping of three points."""
    dx, dy = ctypes.c_int(), ctypes.c_int()
    src = [(0.0, 0.0), (1000.0, 0.0), (0.0, 1000.0)]
    dst = []
    for x, y in src:
        ok = R.FPDF_PageToDevice(page.raw, 0, 0, width, height, 0, x, y, ctypes.byref(dx), ctypes.byref(dy))
        if not ok:
            raise RuntimeError("FPDF_PageToDevice failed")
        dst.append((dx.value, dy.value))
    # FPDF_PageToDevice rounds to whole pixels: the offset is good to half a pixel, and the scale, taken
    # from points 1000 pt apart, to 0.001 pixel per point.
    (x0, y0), (x1, y1), (x2, y2) = dst
    return np.array([[(x1 - x0) / 1000.0, (x2 - x0) / 1000.0, x0], [(y1 - y0) / 1000.0, (y2 - y0) / 1000.0, y0]])


def _quarter(dx: float, dy: float) -> int:
    """A direction on the rendered page (y down) as quarter turns clockwise from left-to-right, or
    -1 when it is not within 10 degrees of one."""
    ang = math.degrees(math.atan2(dy, dx)) % 360.0
    q = int(round(ang / 90.0)) % 4
    off = abs(((ang - 90.0 * q) + 180.0) % 360.0 - 180.0)
    return q if off <= 10.0 else -1


_OBJ_CACHE: dict = {}   # (id(page), page handle) -> [(obj, kind, l, b, r, t)]; cleared by load_page
_OBJ_KINDS = (R.FPDF_PAGEOBJ_TEXT, R.FPDF_PAGEOBJ_PATH, R.FPDF_PAGEOBJ_IMAGE)


def _objects(page, A: np.ndarray, kinds: tuple):
    """(object, type, px, py) for each page object of one of the given types that has bounds: px / py the
    pixel coordinates of its bounding box's four corners."""
    key = (id(page), ctypes.cast(page.raw, ctypes.c_void_p).value)
    objs = _OBJ_CACHE.get(key)
    if objs is None:   # one walk per page for every caller (2026-11-25): text, path and image objects with bounds
        objs = []
        l, b, r, t = (ctypes.c_float() for _ in range(4))
        for i in range(R.FPDFPage_CountObjects(page.raw)):
            obj = R.FPDFPage_GetObject(page.raw, i)
            kind = R.FPDFPageObj_GetType(obj)
            if kind not in _OBJ_KINDS:
                continue
            if not R.FPDFPageObj_GetBounds(obj, ctypes.byref(l), ctypes.byref(b), ctypes.byref(r), ctypes.byref(t)):
                continue
            objs.append((obj, kind, l.value, b.value, r.value, t.value))
        _OBJ_CACHE.clear(); _OBJ_CACHE[key] = objs
    sel = [o for o in objs if o[1] in kinds]
    if not sel:
        return
    # 11-30 night: every selected object's corners transformed at once (the same float64 values element by element)
    xs = np.array([[lv, rv, lv, rv] for _, _, lv, bv, rv, tv in sel])
    ys = np.array([[bv, bv, tv, tv] for _, _, lv, bv, rv, tv in sel])
    PX = A[0, 0] * xs + A[0, 1] * ys + A[0, 2]
    PY = A[1, 0] * xs + A[1, 1] * ys + A[1, 2]
    for k, (obj, kind, _, _, _, _) in enumerate(sel):
        yield obj, kind, PX[k], PY[k]


def _invisible_rects(page, A: np.ndarray) -> np.ndarray:
    """Boxes (pixels) of the page's text objects drawn in the invisible render mode."""
    out = [[px.min(), py.min(), px.max(), py.max()] for obj, _, px, py in _objects(page, A, (R.FPDF_PAGEOBJ_TEXT,))
           if R.FPDFTextObj_GetTextRenderMode(obj) == INVISIBLE_MODE]
    return np.array(out, np.float32).reshape(-1, 4)


NESTED_IMAGES = os.environ.get("MYNA_NESTED_IMAGES", "1") == "1"
BLANK_TRUST = os.environ.get("MYNA_BLANK_TRUST", "1") == "1"   # 12-14: see load_page   # 12-14: images inside Form XObjects count too


def _nested_images(page, A: np.ndarray):
    """12-14: (None, kind, px, py) for image objects inside Form XObjects (a scan wrapped in a form: the page looked
    image-free, so only its 40-char stamp was read).  Each form's matrix maps its children to the parent space."""
    out = []
    l, b, r, t = (ctypes.c_float() for _ in range(4))

    def walk(obj, M, depth):
        n = R.FPDFFormObj_CountObjects(obj)
        for k in range(n):
            ch = R.FPDFFormObj_GetObject(obj, k)
            kind = R.FPDFPageObj_GetType(ch)
            if kind == R.FPDF_PAGEOBJ_FORM and depth < 6:
                m = R.FS_MATRIX()
                if R.FPDFPageObj_GetMatrix(ch, ctypes.byref(m)):
                    inner = np.array([[m.a, m.c, m.e], [m.b, m.d, m.f], [0, 0, 1]], np.float64)
                    walk(ch, M @ inner, depth + 1)
                continue
            if kind != R.FPDF_PAGEOBJ_IMAGE:
                continue
            if not R.FPDFPageObj_GetBounds(ch, ctypes.byref(l), ctypes.byref(b), ctypes.byref(r), ctypes.byref(t)):
                continue
            xs = np.array([l.value, r.value, l.value, r.value]); ys = np.array([b.value, b.value, t.value, t.value])
            X = M[0, 0] * xs + M[0, 1] * ys + M[0, 2]; Y = M[1, 0] * xs + M[1, 1] * ys + M[1, 2]
            out.append((None, kind, A[0, 0] * X + A[0, 1] * Y + A[0, 2], A[1, 0] * X + A[1, 1] * Y + A[1, 2]))

    for i in range(R.FPDFPage_CountObjects(page.raw)):
        obj = R.FPDFPage_GetObject(page.raw, i)
        if R.FPDFPageObj_GetType(obj) != R.FPDF_PAGEOBJ_FORM:
            continue
        m = R.FS_MATRIX()
        if R.FPDFPageObj_GetMatrix(obj, ctypes.byref(m)):
            walk(obj, np.array([[m.a, m.c, m.e], [m.b, m.d, m.f], [0, 0, 1]], np.float64), 1)
    return out


CHECKBOXES = os.environ.get("MYNA_CHECKBOXES", "1") == "1"   # 12-14: form check boxes (vector squares, widgets)


def _annot_str(a, key: bytes) -> str:
    n = R.FPDFAnnot_GetStringValue(a, key, None, 0)
    if n <= 2:
        return ""
    buf = (ctypes.c_ushort * (n // 2 + 1))()
    R.FPDFAnnot_GetStringValue(a, key, buf, n)
    return bytes(memoryview(buf).cast("B"))[: n - 2].decode("utf-16-le", "replace")


def _diagonal(obj, A: np.ndarray) -> bool:
    """A path with at least one clearly diagonal segment (an X or a tick; a nested rectangle or a fill has none)."""
    n = R.FPDFPath_CountSegments(obj)
    if n < 2 or n > 64:
        return False
    x, y = ctypes.c_float(), ctypes.c_float()
    pts = []
    for k in range(n):
        seg = R.FPDFPath_GetPathSegment(obj, k)
        if not seg or not R.FPDFPathSegment_GetPoint(seg, ctypes.byref(x), ctypes.byref(y)):
            return False
        pts.append((R.FPDFPathSegment_GetType(seg), x.value, y.value))
    for (t0, xa, ya), (t1, xb, yb) in zip(pts, pts[1:]):
        if t1 != R.FPDF_SEGMENT_LINETO:
            continue   # moves, and Bezier curves (a radio circle's control points look diagonal)
        dx, dy = abs(xb - xa), abs(yb - ya)
        if dx > 0.25 * max(dx, dy, 1e-6) * 2 and dy > 0.25 * max(dx, dy, 1e-6) * 2 and max(dx, dy) > 1.0:
            return True
    return False


def _checkboxes(page, A: np.ndarray, scale: float) -> list:
    """12-14: check boxes in page pixels, [x0, y0, x1, y1, state]:
    - checkbox / radio widgets (an /AS appearance state; state = AS is not 'Off'), as filled-in fillable forms keep them;
    - stroked square paths 4.5-18 pt a side (state True when another path lies inside: a drawn X or tick, else None).
    Squares under a widget are dropped (the widget's state counts)."""
    out = []
    for k in range(R.FPDFPage_GetAnnotCount(page.raw)):
        a = R.FPDFPage_GetAnnot(page.raw, k)
        try:
            if R.FPDFAnnot_GetSubtype(a) != R.FPDF_ANNOT_WIDGET or not R.FPDFAnnot_HasKey(a, b"AS"):
                continue
            r = R.FS_RECTF()
            if not R.FPDFAnnot_GetRect(a, ctypes.byref(r)):
                continue
            w, h = abs(r.right - r.left), abs(r.top - r.bottom)
            if not (3 <= w <= 24 and 3 <= h <= 24 and 0.5 <= w / max(h, 0.1) <= 2.0):
                continue
            xs = np.array([r.left, r.right, r.left, r.right]); ys = np.array([r.bottom, r.bottom, r.top, r.top])
            PX = A[0, 0] * xs + A[0, 1] * ys + A[0, 2]; PY = A[1, 0] * xs + A[1, 1] * ys + A[1, 2]
            out.append([float(PX.min()), float(PY.min()), float(PX.max()), float(PY.max()), _annot_str(a, b"AS") not in ("", "Off")])
        finally:
            R.FPDFPage_CloseAnnot(a)
    widgets = len(out)
    paths = []
    fm, st = ctypes.c_int(), ctypes.c_int()
    for obj, _, px, py in _objects(page, A, (R.FPDF_PAGEOBJ_PATH,)):
        paths.append((obj, float(px.min()), float(py.min()), float(px.max()), float(py.max())))
    lo, hi = 4.5 * scale, 18.0 * scale
    for obj, x0, y0, x1, y1 in paths:
        w, h = x1 - x0, y1 - y0
        if not (lo <= w <= hi and lo <= h <= hi and 0.75 <= w / max(h, 0.1) <= 1.33):
            continue
        if not R.FPDFPath_GetDrawMode(obj, ctypes.byref(fm), ctypes.byref(st)) or not st.value:
            continue   # filled-only squares are bullets / solid marks, not boxes
        if any(min(x1, b[2]) - max(x0, b[0]) > 0.5 * w and min(y1, b[3]) - max(y0, b[1]) > 0.5 * h for b in out[:widgets]):
            continue
        inner = any(o is not obj and q0 > x0 + 0.5 and q2 < x1 - 0.5 and r0 > y0 + 0.5 and r2 < y1 - 0.5
                    and (q2 - q0) > 0.3 * w and (r2 - r0) > 0.3 * h and _diagonal(o, A)
                    for o, q0, r0, q2, r2 in paths)   # a drawn X / tick: a path inside with a diagonal stroke
        if any(min(x1, b[2]) - max(x0, b[0]) > 0.5 * w and min(y1, b[3]) - max(y0, b[1]) > 0.5 * h for b in out[widgets:]):
            continue   # the same box drawn twice (fill + stroke, or a border pair)
        out.append([x0, y0, x1, y1, True if inner else None])
    return out


def _scan_like(px, py, w: int, h: int, chars) -> bool:
    """12-14: a nested image that reads as a scan: >= 10 % of the page with visible layer text over <= 3 % of it (a scan
    wrapped in a form).  Decorative / photo images nested in forms on text pages are left out (they turned text pages
    hybrid: OCR of text inside pictures and extra figure boxes cost PB2 layout -0.3)."""
    x0, x1 = float(np.clip(px.min(), 0, w)), float(np.clip(px.max(), 0, w))
    y0, y1 = float(np.clip(py.min(), 0, h)), float(np.clip(py.max(), 0, h))
    area = (x1 - x0) * (y1 - y0)
    if area < 0.10 * w * h:
        return False
    if chars is None or not len(chars):
        return True
    t = chars.tight
    vis = ~chars.invisible
    ix = np.clip(np.minimum(t[:, 2], x1) - np.maximum(t[:, 0], x0), 0, None)
    iy = np.clip(np.minimum(t[:, 3], y1) - np.maximum(t[:, 1], y0), 0, None)
    return float((ix * iy)[vis].sum()) <= 0.03 * area


def _images(page, A: np.ndarray, w: int, h: int, boxes: list | None = None, chars=None) -> tuple[float, tuple | None]:
    """Image objects: the share of the rendered page they cover (their union, on a coarse grid), and their
    union box (x0, y0, x1, y1) in page pixels clipped to the page (None without images)."""
    grid = np.zeros((64, 64), bool)
    box = None
    objs = list(_objects(page, A, (R.FPDF_PAGEOBJ_IMAGE,)))
    if NESTED_IMAGES:
        nest = _nested_images(page, A)
        if nest:   # tiles of one scan are judged together: their union box
            PX = np.concatenate([o[2] for o in nest]); PY = np.concatenate([o[3] for o in nest])
            if _scan_like(PX, PY, w, h, chars):
                objs += nest
    for _, _, px, py in objs:
        x0, x1 = (np.clip([px.min(), px.max()], 0, w) / max(w, 1) * 64).astype(int)
        y0, y1 = (np.clip([py.min(), py.max()], 0, h) / max(h, 1) * 64).astype(int)
        grid[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)] = True
        bb = (float(np.clip(px.min(), 0, w)), float(np.clip(py.min(), 0, h)), float(np.clip(px.max(), 0, w)), float(np.clip(py.max(), 0, h)))
        box = bb if box is None else (min(box[0], bb[0]), min(box[1], bb[1]), max(box[2], bb[2]), max(box[3], bb[3]))
        if boxes is not None:
            boxes.append(bb)
    return float(grid.mean()), box


RULE_MAX_PT = 2.0  # a rule is at most this thick (points) and at least twice as long as thick


def _rules(page, A: np.ndarray):
    """Thin path objects as pixel boxes with their fill colours: (horizontal, fills, vertical, fills)
    on the rendered page.  Some PDFs draw rules as tiny image objects instead (fill -1)."""
    out = ([], [], [], [])
    sc = math.hypot(A[0, 0], A[1, 0])  # pixels per point
    cr, cg, cb, ca = (ctypes.c_uint() for _ in range(4))
    for obj, kind, px, py in _objects(page, A, (R.FPDF_PAGEOBJ_PATH, R.FPDF_PAGEOBJ_IMAGE)):
        w, h = (px.max() - px.min()) / sc, (py.max() - py.min()) / sc  # in points, as displayed
        if 0 <= h <= RULE_MAX_PT and w >= 2 * max(h, 0.05):
            boxes, fills = out[0], out[1]
        elif 0 <= w <= RULE_MAX_PT and h >= 2 * max(w, 0.05):
            boxes, fills = out[2], out[3]
        else:
            continue
        boxes.append([px.min(), py.min(), px.max(), py.max()])
        if kind == R.FPDF_PAGEOBJ_IMAGE:
            fills.append(-1)
        elif R.FPDFPageObj_GetFillColor(obj, ctypes.byref(cr), ctypes.byref(cg), ctypes.byref(cb), ctypes.byref(ca)):
            fills.append((cr.value << 16) | (cg.value << 8) | cb.value)
        elif R.FPDFPageObj_GetStrokeColor(obj, ctypes.byref(cr), ctypes.byref(cg), ctypes.byref(cb), ctypes.byref(ca)):
            fills.append((cr.value << 16) | (cg.value << 8) | cb.value)
        else:
            fills.append(-1)
    return (np.array(out[0], np.float32).reshape(-1, 4), np.array(out[1], np.int32),
            np.array(out[2], np.float32).reshape(-1, 4), np.array(out[3], np.int32))


def turn_points(x, y, k: int, W: float, H: float):
    """Points of a W x H page after turning it k quarter turns counter-clockwise (np.rot90's sense)."""
    k %= 4
    if k == 0:
        return x, y
    if k == 1:
        return y, W - x
    if k == 2:
        return W - x, H - y
    return H - y, x


def turn_boxes(b: np.ndarray, k: int, W: float, H: float) -> np.ndarray:
    """[N, 4] x0, y0, x1, y1 boxes of a W x H page after k quarter turns counter-clockwise."""
    b = np.asarray(b, np.float32).reshape(-1, 4)
    if k % 4 == 0 or not len(b):
        return b.copy()
    xa, ya = turn_points(b[:, 0], b[:, 1], k, W, H)
    xb, yb = turn_points(b[:, 2], b[:, 3], k, W, H)
    return np.stack([np.minimum(xa, xb), np.minimum(ya, yb), np.maximum(xa, xb), np.maximum(ya, yb)], 1).astype(np.float32)


def turn(pg: PdfPage, k: int) -> PdfPage:
    """The page turned k quarter turns counter-clockwise: text whose direction was quarter k now runs
    left to right.  Image, character boxes, origins, directions, rules and the image box all move together."""
    k %= 4
    if k == 0:
        return pg
    H, W = pg.gray.shape
    ch = pg.chars
    ox, oy = turn_points(ch.origin[:, 0], ch.origin[:, 1], k, W, H)
    q = np.where(ch.quarter >= 0, (ch.quarter.astype(np.int16) - k) % 4, -1).astype(np.int8)
    chars = Chars(text=ch.text, loose=turn_boxes(ch.loose, k, W, H), tight=turn_boxes(ch.tight, k, W, H),
                  size=ch.size, quarter=q, generated=ch.generated, weight=ch.weight, invisible=ch.invisible,
                  unmapped=ch.unmapped, unmapped_math=ch.unmapped_math, font=ch.font, flags=ch.flags,
                  origin=np.stack([ox, oy], 1).astype(np.float32).reshape(-1, 2), fill=ch.fill)
    hr, hf = turn_boxes(pg.rules, k, W, H), pg.rule_fill
    vr, vf = turn_boxes(pg.vrules, k, W, H), pg.vrule_fill
    if k % 2:
        hr, hf, vr, vf = vr, vf, hr, hf
    ib = None
    if pg.image_box is not None:
        x0, y0, x1, y1 = pg.image_box
        xa, ya = turn_points(x0, y0, k, W, H)
        xb, yb = turn_points(x1, y1, k, W, H)
        ib = (min(xa, xb), min(ya, yb), max(xa, xb), max(ya, yb))
    return PdfPage(gray=np.ascontiguousarray(np.rot90(pg.gray, k)), scale=pg.scale, chars=chars,
                   rotation=pg.rotation, image_area=pg.image_area, image_box=ib, meta=pg.meta, rules=hr, rule_fill=hf,
                   vrules=vr, vrule_fill=vf, turned=(pg.turned + k) % 4)


def _font_name(raw: bytes) -> str:
    s = raw.decode("latin-1", errors="replace")
    if len(s) > 7 and s[6] == "+" and s[:6].isupper() and s[:6].isalpha():
        s = s[7:]  # subset prefix "ABCDEF+"
    return s


def _load_native(name: str, setup):
    """native/<name> (built by native/build.sh) as a ctypes library, its functions declared by setup(lib); None
    when MYNA_NO_NATIVE is set (any value but "" or "0": the NumPy / Python paths, which give the same results),
    when the library is absent or when it does not load."""
    f = os.path.join(os.path.dirname(__file__), "native", name)
    if os.environ.get("MYNA_NO_NATIVE", "0") not in ("", "0") or not os.path.exists(f):
        return None
    try:
        lib = ctypes.CDLL(f)
        setup(lib)
    except (OSError, AttributeError):
        return None
    return lib


def _chars_setup(lib):
    P = np.ctypeslib.ndpointer
    lib.read_all.restype = None
    lib.read_all.argtypes = [ctypes.c_void_p, ctypes.c_int, P(np.uint32), P(np.int32), P(np.int32), P(np.float64),
                             P(np.int32), P(np.float64), P(np.float64), P(np.int32), P(np.float64), P(np.float64),
                             P(np.int32), P(np.float64), P(np.int32), P(np.int32), P(np.int32), P(np.uint8),
                             P(np.int32), P(np.int32), P(np.int32)]


@functools.lru_cache(maxsize=1)
def _chars_lib():
    """native/libpdfchars.so: read_chars' pdfium calls for every character in one C pass."""
    return _load_native("libpdfchars.so", _chars_setup)


class _Answers:
    """pdfium's answers for every character of a text page, as lists indexed by character: from one native call
    (native/pdfchars.c), or from the same FPDFText_* calls made one at a time.
      uni, maperr               FPDFText_GetUnicode, FPDFText_HasUnicodeMapError
      tok, tb                   FPDFText_GetCharBox succeeded, its (left, right, bottom, top)
      lok, lb                   FPDFText_GetLooseCharBox succeeded, its (left, bottom, right, top)
      fs                        FPDFText_GetFontSize
      mok, mt, ang              FPDFText_GetMatrix succeeded, its (a, b, c, d); else FPDFText_GetCharAngle
      ook, org                  FPDFText_GetCharOrigin succeeded, its (x, y)
      gen, wt                   FPDFText_IsGenerated, FPDFText_GetFontWeight
      font, ffl                 FPDFText_GetFontInfo: the raw font name (None when it fails), its flags
      fillok, fill              FPDFText_GetFillColor succeeded, its 0xRRGGBB"""

    def __init__(self, tp, n: int, lib=None):
        if lib is not None:
            self._native(lib, tp, n)
        else:
            self._pdfium(tp, n)

    def _native(self, lib, tp, n):
        z = lambda *s, d=np.int32: np.zeros(s, d)  # noqa: E731
        uni, maperr, tok, tb = z(n, d=np.uint32), z(n), z(n), z(n, 4, d=np.float64)
        lok, lb, fs, mok = z(n), z(n, 4, d=np.float64), z(n, d=np.float64), z(n)
        mt, ang, ook, org = z(n, 4, d=np.float64), z(n, d=np.float64), z(n), z(n, 2, d=np.float64)
        gen, wt, fok, font = z(n), z(n), z(n), z(n, 256, d=np.uint8)
        ffl, fillok, fill = z(n), z(n), z(n)
        lib.read_all(ctypes.cast(tp, ctypes.c_void_p), n, uni, maperr, tok, tb, lok, lb, fs, mok, mt, ang, ook, org,
                     gen, wt, fok, font, ffl, fillok, fill)
        if CHARS_NP:
            self.np = dict(uni=uni, maperr=maperr, tok=tok, tb=tb, lok=lok, lb=lb, fs=fs, mok=mok, mt=mt, ang=ang, ook=ook, org=org,
                           gen=gen, wt=wt, fok=fok, font=font, ffl=ffl, fillok=fillok, fill=fill)
            return
        self.uni, self.maperr, self.tok, self.tb = uni.tolist(), maperr.tolist(), tok.tolist(), tb.tolist()
        self.lok, self.lb, self.fs, self.mok = lok.tolist(), lb.tolist(), fs.tolist(), mok.tolist()
        self.mt, self.ang, self.ook, self.org = mt.tolist(), ang.tolist(), ook.tolist(), org.tolist()
        self.gen, self.wt, self.ffl = gen.tolist(), wt.tolist(), ffl.tolist()
        self.fillok, self.fill = fillok.tolist(), fill.tolist()
        self.font = [font[i].tobytes().split(b"\0", 1)[0] if ok else None for i, ok in enumerate(fok.tolist())]
        self.np = dict(uni=uni, maperr=maperr, tok=tok, tb=tb, lok=lok, lb=lb, fs=fs, mok=mok, mt=mt, ang=ang, ook=ook, org=org,
                       gen=gen, wt=wt, fok=fok, font=font, ffl=ffl, fillok=fillok, fill=fill)

    def _pdfium(self, tp, n):
        for k in ("uni", "maperr", "tok", "tb", "lok", "lb", "fs", "mok", "mt", "ang", "ook", "org", "gen", "wt", "font",
                  "ffl", "fillok", "fill"):
            setattr(self, k, [])
        l, r, b, t = (ctypes.c_double() for _ in range(4))
        rect = R.FS_RECTF()
        ox, oy = ctypes.c_double(), ctypes.c_double()
        mat = R.FS_MATRIX()
        fbuf = ctypes.create_string_buffer(256)   # one buffer for all, as in the native pass
        fflag = ctypes.c_int()
        cr, cg, cb, ca = (ctypes.c_uint() for _ in range(4))
        for i in range(n):
            self.uni.append(R.FPDFText_GetUnicode(tp, i))
            self.maperr.append(R.FPDFText_HasUnicodeMapError(tp, i))
            self.tok.append(R.FPDFText_GetCharBox(tp, i, ctypes.byref(l), ctypes.byref(r), ctypes.byref(b), ctypes.byref(t)))
            self.tb.append([l.value, r.value, b.value, t.value])
            self.lok.append(R.FPDFText_GetLooseCharBox(tp, i, ctypes.byref(rect)))
            self.lb.append([rect.left, rect.bottom, rect.right, rect.top])
            self.fs.append(R.FPDFText_GetFontSize(tp, i))
            self.mok.append(R.FPDFText_GetMatrix(tp, i, ctypes.byref(mat)))
            self.mt.append([mat.a, mat.b, mat.c, mat.d])
            self.ang.append(0.0 if self.mok[-1] else R.FPDFText_GetCharAngle(tp, i))
            self.ook.append(R.FPDFText_GetCharOrigin(tp, i, ctypes.byref(ox), ctypes.byref(oy)))
            self.org.append([ox.value, oy.value])
            self.gen.append(R.FPDFText_IsGenerated(tp, i))
            self.wt.append(R.FPDFText_GetFontWeight(tp, i))
            fflag.value = 0
            self.font.append(fbuf.value if R.FPDFText_GetFontInfo(tp, i, fbuf, 256, ctypes.byref(fflag)) else None)
            self.ffl.append(fflag.value)
            self.fillok.append(R.FPDFText_GetFillColor(tp, i, ctypes.byref(cr), ctypes.byref(cg), ctypes.byref(cb), ctypes.byref(ca)))
            self.fill.append((cr.value << 16) | (cg.value << 8) | cb.value)


CHARS_NP = os.environ.get("MYNA_CHARS_NP", "1") == "1"   # 2026-11-25: vectorised read_chars (bit-identical; 0 = per-character loop)


def _read_chars_np(X: dict, n: int, A: np.ndarray) -> Chars:
    """read_chars on the native answer arrays without a per-character Python loop.  Same values as the loop: float64
    arithmetic in the same order; math.cos / math.sin / math.hypot / _quarter evaluated with the math module on the
    distinct inputs only; surrogate pairs, the hyphen mark, radicals, box fallbacks and origins as there."""
    uni = X["uni"].astype(np.int64)
    hi = (uni >= 0xD800) & (uni <= 0xDBFF); lo = (uni >= 0xDC00) & (uni <= 0xDFFF)
    pair = np.zeros(n, bool)
    if n > 1:
        pair[:-1] = hi[:-1] & lo[1:]
    skip = np.zeros(n, bool); skip[1:] = pair[:-1]
    keep = np.flatnonzero(~skip)
    u = uni.copy()
    pi = np.flatnonzero(pair)
    u[pi] = 0x10000 + ((uni[pi] - 0xD800) << 10) + (uni[pi + 1] - 0xDC00)
    u = u[keep]
    bad = (u < 0) | (u > 0x10FFFF) | ((u >= 0xD800) & (u <= 0xDFFF))
    u = np.where(bad, 0xFFFD, u)
    u = np.where(u == 2, 0xAD, u)
    texts = list(map(chr, u.tolist()))
    for k in np.flatnonzero((u >= 0x2E80) & (u <= 0x2FDF)).tolist():
        texts[k] = _rad(texts[k])
    me = X["maperr"][keep] == 1
    unmapped = int(me.sum()); um_idx = np.flatnonzero(me)
    tok, lok = X["tok"][keep] != 0, X["lok"][keep] != 0
    T = X["tb"][keep][:, [0, 2, 1, 3]]; Lb = X["lb"][keep]
    tight = np.where(tok[:, None], T, np.where(lok[:, None], Lb, 0.0))
    loose = np.where(lok[:, None], Lb, np.where(tok[:, None], T, 0.0))
    fs = X["fs"][keep]; mok = X["mok"][keep] != 0; mt = X["mt"][keep]; ang = X["ang"][keep]
    vx, vy, ux, uy = mt[:, 0].copy(), mt[:, 1].copy(), mt[:, 2].copy(), mt[:, 3].copy()
    for k in np.flatnonzero(~mok).tolist():
        a_ = float(ang[k])
        cx, sy = (math.cos(a_), math.sin(a_)) if a_ >= 0 else (1.0, 0.0)
        vx[k], vy[k], ux[k], uy[k] = cx, sy, -sy, cx
    a00, a01, a02 = (float(v) for v in A[0, :3]); a10, a11, a12 = (float(v) for v in A[1, :3])
    px = a00 * vx + a01 * vy; py = a10 * vx + a11 * vy
    upx = a00 * ux + a01 * uy; upy = a10 * ux + a11 * uy
    quarter = _runs(np.stack([px, py], 1), lambda r: _quarter(float(r[0]), float(r[1])), np.int64)
    hyp = _runs(np.stack([upx, upy], 1), lambda r: math.hypot(float(r[0]), float(r[1])), np.float64)
    sizes = np.where(fs > 0, fs * hyp, 0.0)
    ook = X["ook"][keep] != 0; org = X["org"][keep]
    ox = a00 * org[:, 0] + a01 * org[:, 1] + a02; oy = a10 * org[:, 0] + a11 * org[:, 1] + a12
    gen = X["gen"][keep] == 1; wt = X["wt"][keep]
    fok = X["fok"][keep] != 0; fraw = X["font"][keep]
    fonts = _runs(np.concatenate([fok[:, None].astype(np.uint8), fraw], 1),
                  lambda r: _font_name(r[1:].tobytes().split(b"\0", 1)[0]) if r[0] else "", object).tolist()
    fills = np.where(X["fillok"][keep] != 0, X["fill"][keep], -1)
    c = _finish_chars_np(A, texts, loose, tight, quarter, gen, wt, sizes, ox, oy, ook, fonts, X["ffl"][keep], fills, unmapped)
    c.unmapped_math = sum(1 for k in um_idx.tolist() if k < len(fonts) and _MATH_FONT.search(fonts[k] or ""))
    return c


def _runs(rows: np.ndarray, fn, dtype):
    """fn(row) for every row of a 2-D array, evaluated once per run of equal consecutive rows (exact: same inputs)."""
    n = len(rows)
    if n == 0:
        return np.zeros(0, dtype)
    start = np.ones(n, bool); start[1:] = (rows[1:] != rows[:-1]).any(1)
    idx = np.flatnonzero(start)
    vals = np.empty(len(idx), dtype)
    for j, k in enumerate(idx.tolist()):
        vals[j] = fn(rows[k])
    return vals[np.cumsum(start) - 1]


def _finish_chars_np(A, texts, loose, tight, quarter, gen, weight, sizes, ox, oy, ook, fonts, flags, fills, unmapped) -> Chars:
    """_finish_chars on arrays (origins as ox / oy where ook), the per-character font-box rebuild vectorised."""
    def to_px(b):
        xs = b[:, [0, 2, 0, 2]]; ys = b[:, [1, 1, 3, 3]]
        px = A[0, 0] * xs + A[0, 1] * ys + A[0, 2]
        py = A[1, 0] * xs + A[1, 1] * ys + A[1, 2]
        return np.stack([px.min(1), py.min(1), px.max(1), py.max(1)], 1).astype(np.float32)
    lpx = to_px(np.asarray(loose, np.float64).reshape(-1, 4)); tpx = to_px(np.asarray(tight, np.float64).reshape(-1, 4))
    qa = np.asarray(quarter, np.int8).reshape(-1)
    size = np.asarray(sizes, np.float32).reshape(-1)
    across = np.where(qa % 2 == 1, lpx[:, 2] - lpx[:, 0], lpx[:, 3] - lpx[:, 1])
    tacross = np.where(qa % 2 == 1, tpx[:, 2] - tpx[:, 0], tpx[:, 3] - tpx[:, 1])
    size = np.where(size > 0, size, np.maximum(across, tacross)).astype(np.float32)
    rebuild = ook & (size > 0)
    rebuild |= ((lpx[:, 2] - lpx[:, 0]) < 0.5) | ((lpx[:, 3] - lpx[:, 1]) < 0.5)
    r = np.flatnonzero(rebuild)
    if len(r):
        s_ = size[r].astype(np.float64); t = tpx[r].astype(np.float64)
        tx0, ty0, tx1, ty1 = t[:, 0], t[:, 1], t[:, 2], t[:, 3]
        has = ook[r]
        o0 = np.where(has, ox[r], (tx0 + tx1) / 2); o1 = np.where(has, oy[r], (ty0 + ty1) / 2)
        q = qa[r].astype(np.int64)
        out = np.stack([np.minimum(tx0, o0 - 0.5 * s_), np.minimum(ty0, o1 - 0.5 * s_), np.maximum(tx1, o0 + 0.5 * s_), np.maximum(ty1, o1 + 0.5 * s_)], 1)
        for qq, cols in ((0, (np.minimum(tx0, o0), o1 - 0.8 * s_, np.maximum(tx1, o0), o1 + 0.25 * s_)),
                         (2, (np.minimum(tx0, o0), o1 - 0.25 * s_, np.maximum(tx1, o0), o1 + 0.8 * s_)),
                         (1, (o0 - 0.25 * s_, np.minimum(ty0, o1), o0 + 0.8 * s_, np.maximum(ty1, o1))),
                         (3, (o0 - 0.8 * s_, np.minimum(ty0, o1), o0 + 0.25 * s_, np.maximum(ty1, o1)))):
            sel = q == qq
            if sel.any():
                out[sel] = np.stack(cols, 1)[sel]
        lpx[r] = out.astype(np.float32)
    origin = np.where(ook[:, None], np.stack([ox, oy], 1), np.nan).astype(np.float32).reshape(-1, 2)
    return Chars(text=texts, loose=lpx, tight=tpx, size=size, quarter=qa, generated=np.asarray(gen, bool).reshape(-1),
                 weight=np.asarray(weight, np.int16).reshape(-1), invisible=np.zeros(len(texts), bool), unmapped=unmapped,
                 font=fonts, flags=np.asarray(flags, np.int32).reshape(-1), origin=origin, fill=np.asarray(fills, np.int32).reshape(-1))


SHRIKE_RAW = os.environ.get("MYNA_SHRIKE_RAW", "1") == "1"
SHRIKE_WALK = os.environ.get("MYNA_SHRIKE_WALK", "1") == "1"   # 12-14: shrike's stroke walk done here too (see _shrike_raw)   # 12-14: keep pdfium's raw per-char answers for shrike


def _shrike_raw(page, tp, X) -> dict | None:
    """12-14: what shrike's extract_page reads per character (raw pdfium answers, PDF points) plus the page's link
    rectangles (annotation links and web links), so shrike need not read every character a second time."""
    try:
        H = float(page.get_size()[1])
        links = []
        pos = ctypes.c_int(0); link = R.FPDF_LINK()
        while R.FPDFLink_Enumerate(page.raw, ctypes.byref(pos), ctypes.byref(link)):
            r = R.FS_RECTF()
            if R.FPDFLink_GetAnnotRect(link, ctypes.byref(r)):
                links.append((min(r.left, r.right), H - max(r.top, r.bottom), max(r.left, r.right), H - min(r.top, r.bottom)))
        wl = R.FPDFLink_LoadWebLinks(tp)
        if wl:
            try:
                for k in range(R.FPDFLink_CountWebLinks(wl)):
                    for j in range(R.FPDFLink_CountRects(wl, k)):
                        l, t, r_, b = (ctypes.c_double() for _ in range(4))
                        if R.FPDFLink_GetRect(wl, k, j, ctypes.byref(l), ctypes.byref(t), ctypes.byref(r_), ctypes.byref(b)):
                            links.append((l.value, H - t.value, r_.value, H - b.value))
            finally:
                R.FPDFLink_CloseWebLinks(wl)
        out = dict(np=X.np, H=H, links=links)
        if SHRIKE_WALK:   # 12-14: shrike's stroke walk on this open page (shrike then never re-opens the PDF)
            from .shrike.extract import _walk
            rules, extra = [], {"images": [], "invisible": []}
            _walk([R.FPDFPage_GetObject(page.raw, k) for k in range(R.FPDFPage_CountObjects(page.raw))], H, rules, 0, extra)
            out.update(W=float(page.get_size()[0]), rules=rules, extra=extra)
        return out
    except Exception:  # noqa: BLE001  shrike then reads the page itself
        return None


def read_chars(page, A: np.ndarray) -> Chars:
    tp = page.get_textpage()
    raw = None
    try:
        n = R.FPDFText_CountChars(tp.raw)
        X = _Answers(tp.raw, n, _chars_lib())
        if SHRIKE_RAW and getattr(X, "np", None) is not None:
            raw = _shrike_raw(page, tp.raw, X)
    finally:
        tp.close()
    if getattr(X, "np", None) is not None and CHARS_NP:
        out = _read_chars_np(X.np, n, A)
        out.shrike_raw = raw
        return out
    texts, loose, tight, quarter, gen, weight, sizes, origins = [], [], [], [], [], [], [], []
    fonts, flags, fills = [], [], []
    unmapped = 0
    um_idx: list[int] = []   # map errors' char indices (unmapped_math)
    font_cache: dict[bytes, str] = {}
    skip = False
    a00, a01, a02 = (float(v) for v in A[0, :3])
    a10, a11, a12 = (float(v) for v in A[1, :3])
    for i in range(n):
        if skip:
            skip = False
            continue
        u = X.uni[i]
        if 0xD800 <= u <= 0xDBFF and i + 1 < n:   # a surrogate pair: one character
            u2 = X.uni[i + 1]
            if 0xDC00 <= u2 <= 0xDFFF:
                u = 0x10000 + ((u - 0xD800) << 10) + (u2 - 0xDC00)
                skip = True
        c = chr(u) if 0 <= u <= 0x10FFFF and not (0xD800 <= u <= 0xDFFF) else "\ufffd"
        if c == "\x02":  # pdfium's mark for a hyphen it found at a line break
            c = "\u00ad"
        if X.maperr[i] == 1:
            unmapped += 1
            um_idx.append(len(texts))
        # boxes: the glyph's and the font's (ascent to descent)
        tbox = (lambda v: (v[0], v[2], v[1], v[3]))(X.tb[i]) if X.tok[i] else None
        lbox = tuple(X.lb[i]) if X.lok[i] else tbox
        if tbox is None and lbox is None:
            tbox = lbox = (0.0, 0.0, 0.0, 0.0)
        tbox = tbox or lbox
        lbox = lbox or tbox
        # direction: the text matrix's x axis mapped onto the page; size: the font size (Tf) times the
        # matrix's y-axis scale, in pixels
        fs = X.fs[i]
        if X.mok[i]:
            vx, vy, ux, uy = X.mt[i]
        else:
            ang = X.ang[i]
            vx, vy = (math.cos(ang), math.sin(ang)) if ang >= 0 else (1.0, 0.0)
            ux, uy = -vy, vx
        px = a00 * vx + a01 * vy
        py = a10 * vx + a11 * vy
        upx = a00 * ux + a01 * uy
        upy = a10 * ux + a11 * uy
        if X.ook[i]:
            oxv, oyv = X.org[i]
            org = (a00 * oxv + a01 * oyv + a02, a10 * oxv + a11 * oyv + a12)
        else:
            org = None
        if 0x2E80 <= ord(c[0]) <= 0x2FDF:
            c = _rad(c)
        texts.append(c)
        tight.append(tbox)
        loose.append(lbox)
        quarter.append(_quarter(px, py))
        sizes.append(fs * math.hypot(upx, upy) if fs > 0 else 0.0)
        origins.append(org)
        gen.append(X.gen[i] == 1)
        weight.append(X.wt[i])
        raw = X.font[i]
        if raw is not None:
            if raw not in font_cache:
                font_cache[raw] = _font_name(raw)
            fonts.append(font_cache[raw])
        else:
            fonts.append("")
        flags.append(X.ffl[i])
        fills.append(X.fill[i] if X.fillok[i] else -1)
    c = _finish_chars(A, texts, loose, tight, quarter, gen, weight, sizes, origins, fonts, flags, fills, unmapped)
    c.unmapped_math = sum(1 for k in um_idx if k < len(fonts) and _MATH_FONT.search(fonts[k] or ""))
    return c


def _finish_chars(A, texts, loose, tight, quarter, gen, weight, sizes, origins, fonts, flags, fills, unmapped) -> Chars:
    def to_px(boxes):
        b = np.asarray(boxes, np.float64).reshape(-1, 4)
        xs = b[:, [0, 2, 0, 2]]
        ys = b[:, [1, 1, 3, 3]]
        px = A[0, 0] * xs + A[0, 1] * ys + A[0, 2]
        py = A[1, 0] * xs + A[1, 1] * ys + A[1, 2]
        return np.stack([px.min(1), py.min(1), px.max(1), py.max(1)], 1).astype(np.float32)

    lpx = to_px(loose)
    tpx = to_px(tight)
    qa = np.asarray(quarter, np.int8).reshape(-1)
    size = np.asarray(sizes, np.float32).reshape(-1)
    across = np.where(qa % 2 == 1, lpx[:, 2] - lpx[:, 0], lpx[:, 3] - lpx[:, 1])
    tacross = np.where(qa % 2 == 1, tpx[:, 2] - tpx[:, 0], tpx[:, 3] - tpx[:, 1])
    size = np.where(size > 0, size, np.maximum(across, tacross)).astype(np.float32)
    # the font box from the baseline origin: ascent 0.8 and descent 0.25 of the size across the
    # direction, the glyph's ink along it.  Every character of one size on one baseline gets the same
    # band (pdfium's own loose box follows each font's metrics: a math italic's can span two lines,
    # and some fonts give a point); pdfium's box stays only where the origin is unknown.
    rebuild = np.array([o is not None for o in origins], bool) & (size > 0)
    rebuild |= ((lpx[:, 2] - lpx[:, 0]) < 0.5) | ((lpx[:, 3] - lpx[:, 1]) < 0.5)   # and where pdfium's box is degenerate
    for i in np.nonzero(rebuild)[0]:
        s_ = float(size[i])
        tx0, ty0, tx1, ty1 = (float(v) for v in tpx[i])
        o = origins[i] or ((tx0 + tx1) / 2, (ty0 + ty1) / 2)
        q = int(qa[i])
        if q == 0:
            lpx[i] = (min(tx0, o[0]), o[1] - 0.8 * s_, max(tx1, o[0]), o[1] + 0.25 * s_)
        elif q == 2:
            lpx[i] = (min(tx0, o[0]), o[1] - 0.25 * s_, max(tx1, o[0]), o[1] + 0.8 * s_)
        elif q == 1:
            lpx[i] = (o[0] - 0.25 * s_, min(ty0, o[1]), o[0] + 0.8 * s_, max(ty1, o[1]))
        elif q == 3:
            lpx[i] = (o[0] - 0.8 * s_, min(ty0, o[1]), o[0] + 0.25 * s_, max(ty1, o[1]))
        else:
            lpx[i] = (min(tx0, o[0] - 0.5 * s_), min(ty0, o[1] - 0.5 * s_), max(tx1, o[0] + 0.5 * s_), max(ty1, o[1] + 0.5 * s_))
    return Chars(
        text=texts,
        loose=lpx,
        tight=tpx,
        size=size,
        quarter=qa,
        generated=np.asarray(gen, bool).reshape(-1),
        weight=np.asarray(weight, np.int16).reshape(-1),
        invisible=np.zeros(len(texts), bool),
        unmapped=unmapped,
        font=fonts,
        flags=np.asarray(flags, np.int32).reshape(-1),
        origin=np.array([o if o is not None else (np.nan, np.nan) for o in origins], np.float32).reshape(-1, 2),
        fill=np.asarray(fills, np.int32).reshape(-1),
    )


MIN_CONTRAST = 30  # grey levels: a glyph box with less spread than this shows nothing


def _drawn_setup(lib):
    P = np.ctypeslib.ndpointer
    lib.drawn.restype = None
    lib.drawn.argtypes = [P(np.uint8, flags="C"), ctypes.c_int, ctypes.c_int, P(np.float32, flags="C"),
                          P(np.uint8, flags="C"), ctypes.c_int, ctypes.c_int, P(np.uint8, flags="C")]


@functools.lru_cache(maxsize=1)
def _drawn_lib():
    """native/libdrawn.so: _drawn's loop in C, with the same results."""
    return _load_native("libdrawn.so", _drawn_setup)


def _drawn(gray: np.ndarray, ch: Chars) -> np.ndarray:
    """Whether each character shows on the rendered page: its glyph box lies on the page and holds
    some contrast (hidden text, text under an image or outside the crop box does not).  Spaces count
    as drawn."""
    H, W = gray.shape
    lib = _drawn_lib()
    if lib is not None and gray.dtype == np.uint8 and ch.tight.dtype == np.float32:
        n = len(ch)
        out = np.ones(n, np.uint8)
        skip = np.fromiter((c.isspace() for c in ch.text), np.uint8, n)
        lib.drawn(np.ascontiguousarray(gray), H, W, np.ascontiguousarray(ch.tight), skip, n, MIN_CONTRAST, out)
        return out.astype(bool)
    out = np.ones(len(ch), bool)
    for i, c in enumerate(ch.text):
        if c.isspace():
            continue
        x0, y0, x1, y1 = ch.tight[i]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if not (0 <= cx < W and 0 <= cy < H):
            out[i] = False
            continue
        a0, b0 = max(int(x0) - 1, 0), max(int(y0) - 1, 0)
        a1, b1 = min(int(np.ceil(x1)) + 1, W), min(int(np.ceil(y1)) + 1, H)
        if a1 <= a0 or b1 <= b0:
            continue
        r = gray[b0:b1, a0:a1]
        out[i] = int(r.max()) - int(r.min()) >= MIN_CONTRAST
    return out


MAX_PIXELS = 40e6  # a poster-sized page renders at a lower dpi so it stays under this many pixels


PAGE_SIZES: dict = {}   # (id(document), page index) -> (width, height) in points as displayed, set by load_page


def load_page(pdf: pdfium.PdfDocument, index: int, dpi: float = 200.0, render: bool = True, keep: bool = False) -> PdfPage:
    """render=False (training data from known-clean PDFs): no image (gray is 1 x 1) and no drawn
    check; every character counts as visible."""
    page = pdf[index]
    kept = False   # 12-21: True once the open page is handed to the caller (keep=True); closed here otherwise, errors included
    try:
        w_pt, h_pt = page.get_size()  # as displayed (rotation applied)
        PAGE_SIZES[(id(pdf), index)] = (w_pt, h_pt)   # 2026-11-25: the caller needs it too (no second page load)
        scale = dpi / 72.0
        scale = min(scale, math.sqrt(MAX_PIXELS / max(w_pt * h_pt, 1.0)))
        if render:
            bmp = page.render(scale=scale, grayscale=True, draw_annots=True)
            try:
                gray = np.array(bmp.to_numpy(), copy=True)
            finally:
                bmp.close()
            if gray.ndim == 3:
                gray = gray[..., 0]
            H, W = gray.shape
        else:
            W, H = int(math.ceil(w_pt * scale)), int(math.ceil(h_pt * scale))
            gray = np.full((1, 1), 255, np.uint8)
        A = _affine(page, W, H)
        chars = read_chars(page, A)
        if render and len(chars):
            drawn = _drawn(gray, chars)
            if BLANK_TRUST and not drawn.all():
                # 12-14: pdfium rendered the page blank (a font or content stream it cannot draw) while the layer holds
                # plenty of text: "no contrast under the glyph" means nothing then; the layer is trusted (render-mode
                # invisible text below still counts as invisible)
                ns = np.fromiter((not c.isspace() for c in chars.text), bool, len(chars))
                if ns.sum() >= 100 and drawn[ns].mean() < 0.05 and float((gray < 200).mean()) < 0.0005:
                    drawn[:] = True
            chars.invisible |= ~drawn
            inv = _invisible_rects(page, A)
            if len(inv):
                cx = (chars.tight[:, 0] + chars.tight[:, 2]) / 2
                cy = (chars.tight[:, 1] + chars.tight[:, 3]) / 2
                inside = ((inv[None, :, 0] <= cx[:, None]) & (cx[:, None] <= inv[None, :, 2])
                          & (inv[None, :, 1] <= cy[:, None]) & (cy[:, None] <= inv[None, :, 3]))
                chars.invisible |= inside.any(1)
        rules, rule_fill, vrules, vrule_fill = _rules(page, A)
        ib: list = []
        image_area, image_box = _images(page, A, W, H, ib, chars if render else None)
        cbs = _checkboxes(page, A, scale) if CHECKBOXES else []
        out = PdfPage(gray=gray, scale=scale, chars=chars, rotation=int(page.get_rotation()),
                      image_area=image_area, image_box=image_box, image_boxes=ib, rules=rules, rule_fill=rule_fill,
                      vrules=vrules, vrule_fill=vrule_fill, checkboxes=cbs)
        if keep:   # 12-21 speed: the caller reuses the open page (vector charts) and closes it (close_kept)
            out.meta["pdfium_page"] = page; kept = True
        return out
    finally:
        _OBJ_CACHE.clear()
        if not kept:
            page.close()


def close_kept(pg) -> None:
    """Close the pdfium page load_page(keep=True) left open (no-op otherwise)."""
    pp = pg.meta.pop("pdfium_page", None) if pg is not None else None
    if pp is not None:
        pp.close()
