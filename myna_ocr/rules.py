"""Ruling lines from pixels: the same detector for scans and rendered PDF pages.

A rule is a long thin run of dark pixels: horizontal rules survive a morphological opening with a
wide flat kernel, vertical ones with a tall narrow kernel.  Opened pixels are grouped into
connected pieces (a slight dilation across the rule joins pieces broken by skew or speckle); each
piece becomes one rule box [x0, y0, x1, y1].  Thick pieces (filled bands, shaded rows) give their
two long edges as rules.  Pieces lying inside a text segment (letter strokes of big type, strike
-throughs inside a word) are dropped.

    hr, vr = find_rules(gray, unit, seg_boxes)
unit: median text-line height in pixels (sets the minimum rule length).
"""
from __future__ import annotations

import cv2

from . import pyramid as _pyr
import numpy as np

MIN_H_UNITS = 3.0      # a horizontal rule is at least this many line heights long ...
MIN_V_UNITS = 1.6      # ... a vertical one this many
MIN_FRAC = 0.02        # ... and at least this share of the page side
THIN_UNITS = 0.35      # thicker than this (in line heights): a band, its two edges are rules
BAND_RATIO = 4.0       # a band must be this many times longer than thick (else a blob or a big letter)
MAX_SIDE = 2000        # work at most this resolution
MAX_RULES = 300        # keep the longest of each direction (pictures can give thousands of pieces)


def _binary(gray: np.ndarray) -> np.ndarray:
    g = gray if gray.dtype == np.uint8 else np.clip(gray, 0, 255).astype(np.uint8)
    # local threshold: dark against its neighbourhood (works on uneven scan backgrounds), and dark overall
    bg = cv2.blur(g, (31, 31))
    t, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # (g < bg - 20) | (g < thr) with saturating uint8 ops (11-29 speed; identical: when g + 20 saturates, g >= 236 > bg - 20)
    m = cv2.compare(cv2.add(g, 20), bg, cv2.CMP_LT)
    cv2.bitwise_or(m, cv2.compare(g, float(min(t, 160)), cv2.CMP_LT), dst=m)
    np.right_shift(m, 7, out=m)
    return m


def _pieces(mask: np.ndarray, horizontal: bool, join: int):
    """Connected pieces of the mask after a slight dilation across the rule direction, as (x0, y0, x1, y1).
    The opened mask is mostly empty: only its bounding box (plus the dilation's reach) is labelled."""
    rows = np.flatnonzero(mask.any(1))
    if not len(rows):
        return []
    cols = np.flatnonzero(mask.any(0))
    oy, ox = max(0, int(rows[0]) - join) & ~1, max(0, int(cols[0]) - join) & ~1   # even: the labeller's 2x2 block grid
    mask = mask[oy:min(mask.shape[0], int(rows[-1]) + join + 1), ox:min(mask.shape[1], int(cols[-1]) + join + 1)]
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (1, join) if horizontal else (join, 1))
    st = cv2.connectedComponentsWithStats(cv2.dilate(mask, k), connectivity=8)[2]
    return [(x + ox, y + oy, x + ox + w, y + oy + h) for x, y, w, h, _ in st[1:]]


_CACHE: dict = {}   # 11-29 speed: the last page image's (scale, binary) and its opened pieces per (Lh, Lv); a page's layout
#                     is often built more than once on the same image (main / L-only / spaced segments, table re-check)


def _prep(gray: np.ndarray):
    c = _CACHE.get("img")
    if c is not None and c[0] is gray:   # the same array object (held here, so its memory cannot be reused meanwhile)
        return c[1], c[2], c[3]
    H, W = gray.shape[:2]
    s = min(1.0, MAX_SIDE / max(H, W))
    g = _pyr.area(gray, (max(1, int(W * s)), max(1, int(H * s)))) if s < 1 else gray
    b = _binary(g)
    _CACHE.clear(); _CACHE["img"] = (gray, s, g.shape[:2], b)
    return s, g.shape[:2], b


def find_rules(gray: np.ndarray, unit: float, seg_boxes=None):
    """-> (hr [M, 4], vr [M, 4]) float32 page px."""
    s, (h, w), b = _prep(gray)
    u = max(unit * s, 4.0)
    Lh = int(max(MIN_H_UNITS * u, MIN_FRAC * w))
    Lv = int(max(MIN_V_UNITS * u, MIN_FRAC * h))
    pk = _CACHE.get((Lh, Lv))
    if pk is None:
        ho = cv2.morphologyEx(b, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (Lh, 1)))
        vo = cv2.morphologyEx(b, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, Lv)))
        pk = _CACHE[(Lh, Lv)] = (_pieces(ho, True, 3), _pieces(vo, False, 3))
    thin = THIN_UNITS * u
    hr, vr = [], []
    for x0, y0, x1, y1 in pk[0]:
        if x1 - x0 < Lh:
            continue
        if y1 - y0 > thin:
            if x1 - x0 < max(BAND_RATIO * (y1 - y0), 2 * Lh):
                continue
            hr += [(x0, y0, x1, y0 + 1), (x0, y1 - 1, x1, y1)]
        else:
            hr.append((x0, y0, x1, y1))
    for x0, y0, x1, y1 in pk[1]:
        if y1 - y0 < Lv:
            continue
        if x1 - x0 > thin:
            if y1 - y0 < max(BAND_RATIO * (x1 - x0), 2 * Lv):
                continue
            vr += [(x0, y0, x0 + 1, y1), (x1 - 1, y0, x1, y1)]
        else:
            vr.append((x0, y0, x1, y1))
    hr = _longest(np.array(hr, np.float32).reshape(-1, 4) / s, 0)
    vr = _longest(np.array(vr, np.float32).reshape(-1, 4) / s, 1)
    if seg_boxes is not None and len(seg_boxes):
        sb = np.asarray(seg_boxes, np.float32).reshape(-1, 4)
        hr = hr[~_inside(hr, sb, along=0)]
        vr = vr[~_inside(vr, sb, along=1)]
    return hr, vr


def _longest(r: np.ndarray, axis: int) -> np.ndarray:
    if len(r) <= MAX_RULES:
        return r
    return r[np.argsort(-(r[:, 2 + axis] - r[:, axis]), kind="stable")[:MAX_RULES]]


def _inside(r: np.ndarray, sb: np.ndarray, along: int) -> np.ndarray:
    """Rules lying inside a segment box: a stroke of its letters, not a rule.  A horizontal rule
    (along=0) counts as inside when it sits within the box's middle 80% vertically and its length
    is mostly within the box; a vertical one when it is no longer than the box is tall and lies
    within it."""
    if not len(r):
        return np.zeros(0, bool)
    out = np.zeros(len(r), bool)
    for i0 in range(0, len(r), 256):
        q = r[i0:i0 + 256]
        if along == 0:
            yc = (q[:, None, 1] + q[:, None, 3]) / 2
            hgt = sb[None, :, 3] - sb[None, :, 1]
            iny = (yc > sb[None, :, 1] + 0.1 * hgt) & (yc < sb[None, :, 3] - 0.1 * hgt)
            ov = np.minimum(q[:, None, 2], sb[None, :, 2]) - np.maximum(q[:, None, 0], sb[None, :, 0])
            inx = ov > 0.8 * (q[:, None, 2] - q[:, None, 0])
        else:
            ov = np.minimum(q[:, None, 3], sb[None, :, 3]) - np.maximum(q[:, None, 1], sb[None, :, 1])
            iny = ov > 0.8 * (q[:, None, 3] - q[:, None, 1])
            xc = (q[:, None, 0] + q[:, None, 2]) / 2
            inx = (xc > sb[None, :, 0] + 1) & (xc < sb[None, :, 2] - 1)
        out[i0:i0 + 256] = (iny & inx).any(1)
    return out
