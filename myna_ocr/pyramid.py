"""2026-11-30 shared page pyramid: one INTER_AREA downscale of a page image to BASE (long side) is kept for the current image object;
callers that need the page at most BASE long read it from there (exact for BASE itself; smaller sizes are a downscale of the downscale,
not of the full page — gated by OPB), so a 4000-9000 px scan is area-resized once instead of three times (rules, det, deskew).
MYNA_PYRAMID=0 turns it off (every caller resizes the full page, as before)."""
from __future__ import annotations

import os

import cv2
import numpy as np

BASE = 2000
ON = os.environ.get("MYNA_PYRAMID", "1") == "1"
_C: dict = {}


def base(gray: np.ndarray):
    """(the page at most BASE long side, its scale) — cached for this array object."""
    c = _C.get("b")
    if c is not None and c[0] is gray:
        return c[1], c[2]
    H, W = gray.shape[:2]
    s = min(1.0, BASE / max(H, W))
    g = cv2.resize(gray, (max(1, int(W * s)), max(1, int(H * s))), interpolation=cv2.INTER_AREA) if s < 1 else gray
    _C.clear(); _C["b"] = (gray, g, s)
    return g, s


def area(gray: np.ndarray, size: tuple) -> np.ndarray:
    """gray resized to size (w, h) with INTER_AREA — from the cached base when the target is no larger than it."""
    w, h = size
    if ON and max(w, h) < max(gray.shape[:2]):
        g, s = base(gray)
        if s < 1 and max(w, h) <= max(g.shape[:2]):
            return g if (g.shape[1], g.shape[0]) == (w, h) else cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA)
    return cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA)
