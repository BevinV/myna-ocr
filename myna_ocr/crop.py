"""Line crops for the recognizer: the line resampled along its centre line, as an ink map.

  1. straighten: sample the page along the centre polyline, PAD_Y x H above and below the body
     band (H tall) and PAD_X x H beyond each end, so a curved or skewed line comes out level;
  2. polarity: a line whose median is dark (light text on a dark band) is inverted;
  3. contrast: paper = the strip's PAPER_PCT percentile, ink = its INK_PCT percentile (at least
     MIN_CONTRAST apart), mapped to 0 (paper) .. 1 (ink), clipped;
  4. resize to HEIGHT rows (area filter when shrinking, linear when growing), the width in proportion.

The same function cuts training lines, so training and reading see the same crops.  A line from a
box (text layer, or a box without a centre line) uses a level centre line through the box's middle.
"""
from __future__ import annotations

import os

import cv2
import numpy as np
from .fastnp import median as _fmedian   # 11-30 night: exact, faster np.median for small 1-D inputs

HEIGHT = int(os.environ.get("MYNA_CROP_H", "32"))   # rows of a crop (training data builds may set 48)
PAD_Y = 0.25
PAD_X = 0.25
PAPER_PCT = 90
INK_PCT = 3
MIN_CONTRAST = 40.0
DARK_MEDIAN = 100
MAX_WIDTH = 4096


def straighten(gray: np.ndarray, centre: np.ndarray, H: float, pad: float | None = None) -> np.ndarray:
    """uint8 strip [rows, cols] sampled along the centre line (x increasing)."""
    H = max(float(H), 2.0)
    half = int(round(H * (0.5 + PAD_Y)))
    ext = H * (PAD_X if pad is None else pad)
    c = np.asarray(centre, np.float32).reshape(-1, 2)
    if len(c) == 1:
        c = np.concatenate([c, c + [[1.0, 0.0]]])
    x0, x1 = float(c[0, 0]) - ext, float(c[-1, 0]) + ext
    xs = np.arange(np.floor(x0), np.ceil(x1) + 1, dtype=np.float32)
    # the centre's y along x (constant beyond the ends)
    yc = np.interp(xs, c[:, 0], c[:, 1]).astype(np.float32)
    rows = np.arange(-half, half + 1, dtype=np.float32)[:, None]
    mapy = yc[None, :] + rows
    mapx = np.broadcast_to(xs[None, :], mapy.shape)
    return cv2.remap(gray, np.ascontiguousarray(mapx, np.float32), np.ascontiguousarray(mapy, np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)


_SI = [None, False]   # native/libstraighten.so (loaded once), tried
STRIP_NATIVE = os.environ.get("MYNA_STRIP_NATIVE", "1") == "1"


def _si_lib():
    if not _SI[1]:
        _SI[1] = True
        f = os.path.join(os.path.dirname(__file__), "native", "libstraighten.so")
        if STRIP_NATIVE and os.environ.get("MYNA_NO_NATIVE", "0") in ("", "0") and os.path.exists(f):
            try:
                import ctypes
                lib = ctypes.CDLL(f); vp = ctypes.c_void_p
                lib.strip_ink.restype = ctypes.c_int
                lib.strip_ink.argtypes = [vp, ctypes.c_long, ctypes.c_long, ctypes.c_long, ctypes.c_float, vp, ctypes.c_long,
                                          ctypes.c_int, ctypes.c_int, vp, vp, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                                          ctypes.c_double, ctypes.c_int, vp, vp, vp, ctypes.c_double, vp]
                _SI[0] = lib
            except (OSError, AttributeError):
                _SI[0] = None
    return _SI[0]


def strip_ink(gray: np.ndarray, centre: np.ndarray, H: float, pad: float | None = None):
    """ink_map(straighten(gray, centre, H)) and the strip's shape.  11-30 night: one native pass (native/straighten.c:
    OpenCV's fixed-point bilinear remap reproduced byte for byte, the histogram, the light-type test and the ink table),
    identical output; the NumPy / OpenCV path when the library or the input layout is not available."""
    lib = _si_lib()
    if lib is not None and gray.dtype == np.uint8 and gray.ndim == 2 and gray.strides[1] == 1 and gray.size > 0:
        Hf = max(float(H), 2.0)
        half = int(round(Hf * (0.5 + PAD_Y)))
        ext = Hf * (PAD_X if pad is None else pad)
        c = np.asarray(centre, np.float32).reshape(-1, 2)
        if len(c) == 1:
            c = np.concatenate([c, c + [[1.0, 0.0]]])
        x0, x1 = float(c[0, 0]) - ext, float(c[-1, 0]) + ext
        xs = np.arange(np.floor(x0), np.ceil(x1) + 1, dtype=np.float32)
        n = len(xs)
        if n > 0 and np.all(xs == xs[0] + np.arange(n, dtype=np.float32)):
            yc = np.ascontiguousarray(np.interp(xs, c[:, 0], c[:, 1]).astype(np.float32))
            R = 2 * half + 1
            tmp = np.empty(R * n, np.uint8); out = np.empty((R, n), np.float32)
            cx = np.empty(n, np.int32); cy = np.empty(n, np.int32); fa = np.empty(n, np.uint8); cd = np.zeros(1, np.int32)
            if lib.strip_ink(gray.ctypes.data, gray.shape[0], gray.shape[1], gray.strides[0], float(xs[0]), yc.ctypes.data, n,
                             half, 255, tmp.ctypes.data, out.ctypes.data, float(PAPER_PCT), float(INK_PCT), float(MIN_CONTRAST),
                             float(DARK_MEDIAN), 2 if FORCE_FLIP[0] else int(LIGHT_TYPE), cx.ctypes.data, cy.ctypes.data, fa.ctypes.data,
                             float(DP_LIGHT), cd.ctypes.data) == 0:
                CAND_LOG.append(bool(cd[0]))
                return out, (R, n)
    strip = straighten(gray, centre, H, pad)
    CAND_LOG.append(_dp_cand(strip))
    return ink_map(strip), strip.shape


def _dp_cand(st: np.ndarray) -> bool:
    """pipeline._dual_polarity's candidate test (native/straighten.c computes the same on its strip)."""
    if st.dtype != np.uint8 or st.size < 64:
        return False
    h = np.bincount(st.ravel(), minlength=256); n = st.size
    med = int(np.searchsorted(np.cumsum(h), n // 2))
    if med < DARK_MEDIAN:
        return False
    dark = float(h[:max(0, med - 40)].sum()) / n; light = float(h[min(256, med + 41):].sum()) / n
    return light >= DP_LIGHT and dark >= 0.005


def _pct(cum: np.ndarray, n: int, q: float) -> float:
    """np.percentile(values, q) (linear interpolation) of n uint8 values from their cumulative counts."""
    pos = (n - 1) * q / 100.0
    lo = int(np.floor(pos))
    hi = min(lo + 1, n - 1)
    vlo = int(np.searchsorted(cum, lo, side="right"))
    vhi = int(np.searchsorted(cum, hi, side="right"))
    return vlo + (vhi - vlo) * (pos - lo)


_INK = [None, False]   # native/libinkmap.so (loaded once), tried


def _ink_lib():
    if not _INK[1]:
        _INK[1] = True
        f = os.path.join(os.path.dirname(__file__), "native", "libinkmap.so")
        if os.environ.get("MYNA_NO_NATIVE", "0") in ("", "0") and os.environ.get("MYNA_INK_NATIVE", "1") == "1" and os.path.exists(f):
            try:
                import ctypes
                lib = ctypes.CDLL(f); P = np.ctypeslib.ndpointer
                lib.ink_map_u8.restype = ctypes.c_int
                lib.ink_map_u8.argtypes = [P(np.uint8, flags="C"), ctypes.c_long, P(np.float32, flags="C"), ctypes.c_double,
                                           ctypes.c_double, ctypes.c_double, ctypes.c_double]
                lib.skew_score.restype = ctypes.c_double
                lib.skew_score.argtypes = [P(np.float64, flags="C"), P(np.float64, flags="C"), ctypes.c_long, ctypes.c_double, ctypes.c_double]
                lib.hist_u8.restype = None
                lib.hist_u8.argtypes = [P(np.uint8, flags="C"), ctypes.c_long, P(np.int64, flags="C")]
                _INK[0] = lib
            except (OSError, AttributeError):
                _INK[0] = None
    return _INK[0]


LIGHT_TYPE = os.environ.get("MYNA_LIGHT_TYPE", "1") == "1"   # 11-29: light type on mid-grey ground (white on blue) flipped first
FORCE_FLIP = [False]   # 12-04: dual-polarity re-read (pipeline.DUALPOL): strips cut while set are read as light type
DP_LIGHT = float(os.environ.get("MYNA_DUALPOL_LIGHT", "0.03"))   # = pipeline.DUALPOL_LIGHT (the candidate test's light tail)
CAND_LOG = []   # 12-05: per strip_ink call, the dual-polarity candidate flag (pipeline clears / reads it around the line pass)


def _light_on_mid(strip: np.ndarray) -> bool:
    """Light type on a ground too light for the DARK_MEDIAN rule (white text on a blue / green panel): the strip's light
    tail is far from its median while its dark tail is close (dark type on paper has it the other way round)."""
    if strip.dtype != np.uint8 or strip.size < 64:
        return False
    h = np.bincount(strip.ravel(), minlength=256); cum = np.cumsum(h); n = strip.size
    med = int(np.searchsorted(cum, n // 2))
    if med < DARK_MEDIAN:
        return False
    dark = float(h[:max(0, med - 40)].sum()) / n    # pixels well below the ground: dark type
    light = float(h[min(256, med + 41):].sum()) / n   # pixels well above it: light type (or paper margins)
    # 11-29 v2: only when the strip has essentially no dark pixels (dark type on a shaded band always has some)
    return dark < 0.005 and light >= 0.03


def ink_map(strip: np.ndarray) -> np.ndarray:
    flipped = FORCE_FLIP[0] or (LIGHT_TYPE and _light_on_mid(strip))
    if flipped:
        # 12-04: the flip makes it dark type on a lighter ground; the dark-ground inversion must NOT run after it
        # (for grounds > 155 the flipped median fell below DARK_MEDIAN and the second inversion undid the flip)
        strip = np.ascontiguousarray(255 - strip)
    dm = 0.0 if flipped else float(DARK_MEDIAN)
    lib = _ink_lib()
    if lib is not None and strip.dtype == np.uint8 and strip.size > 0:   # native/inkmap.c: the same values (2026-11-25)
        a = np.ascontiguousarray(strip); out = np.empty(a.shape, np.float32)
        if lib.ink_map_u8(a, a.size, out, float(PAPER_PCT), float(INK_PCT), float(MIN_CONTRAST), dm) == 0:
            return out
    return _ink_map_np(strip, dm)


def _ink_map_np(strip: np.ndarray, dark_median: float = DARK_MEDIAN) -> np.ndarray:
    """uint8 strip -> float32 ink 0..1, polarity and contrast normalised.  The median and percentiles come
    from the strip's 256-bin histogram and the mapping is a 256-entry table; ink_map_sorted is the reference
    version with sorted percentiles (and serves non-uint8 strips)."""
    if strip.dtype != np.uint8 or strip.size == 0:
        return ink_map_sorted(strip)
    h = np.bincount(strip.ravel(), minlength=256)
    n = strip.size
    inv = _pct(np.cumsum(h), n, 50.0) < dark_median
    if inv:
        h = h[::-1]
    cum = np.cumsum(h)
    paper = float(_pct(cum, n, PAPER_PCT))
    ink = float(_pct(cum, n, INK_PCT))
    ink = min(ink, paper - MIN_CONTRAST)
    s = np.arange(256, dtype=np.float32)
    if inv:
        s = 255.0 - s
    return np.clip((paper - s) / (paper - ink), 0.0, 1.0)[strip]


def ink_map_sorted(strip: np.ndarray) -> np.ndarray:
    """The reference ink_map (sorting percentiles)."""
    s = strip.astype(np.float32)
    if _fmedian(s) < DARK_MEDIAN:
        s = 255.0 - s
    paper = float(np.percentile(s, PAPER_PCT))
    ink = float(np.percentile(s, INK_PCT))
    ink = min(ink, paper - MIN_CONTRAST)
    return np.clip((paper - s) / (paper - ink), 0.0, 1.0)


def resize(ink: np.ndarray, height: int = 0) -> np.ndarray:
    height = height or HEIGHT
    h, w = ink.shape
    out_w = int(min(MAX_WIDTH * height // HEIGHT, max(8, round(w * height / max(h, 1)))))
    interp = cv2.INTER_AREA if h > height else cv2.INTER_LINEAR
    return cv2.resize(ink, (out_w, height), interpolation=interp)


def crop_line(gray: np.ndarray, centre: np.ndarray, H: float) -> np.ndarray:
    return resize(strip_ink(gray, centre, H)[0])


def _geo(gray: np.ndarray, centre: np.ndarray, H: float):
    """-> ((crop, x0, sx), the strip's ink map)."""
    ink, shape = strip_ink(gray, centre, H)
    out = resize(ink)
    c = np.asarray(centre, np.float32).reshape(-1, 2)
    x0 = float(np.floor(float(c[0, 0]) - max(float(H), 2.0) * PAD_X))
    return (out, x0, shape[1] / max(out.shape[1], 1)), ink


def crop_line_geo(gray: np.ndarray, centre: np.ndarray, H: float) -> tuple[np.ndarray, float, float]:
    """(crop, x0, sx): crop column u lies at page x = x0 + u * sx (the strip keeps page x as its
    column coordinate, so this holds exactly for curved lines too)."""
    return _geo(gray, centre, H)[0]


def crop_line_geo_hi(gray: np.ndarray, centre: np.ndarray, H: float, hi: int):
    """crop_line_geo plus the same strip at `hi` rows (for a group recognizer trained on taller crops):
    ((crop, x0, sx), LazyHi).  The LazyHi's .get() gives the hi crop, whose column v lies at crop column
    v * crop width / hi crop width."""
    geo, ink = _geo(gray, centre, H)
    return geo, LazyHi(ink, hi)


class LazyHi:
    """The `hi`-row crop of a strip, resized only when a group recognizer asks for it (.get()): most lines are read
    by the 32-row L recognizer and never need it."""
    __slots__ = ("ink", "h", "_v")

    def __init__(self, ink: np.ndarray, h: int):
        self.ink, self.h, self._v = ink, h, None

    def get(self) -> np.ndarray:
        if self._v is None:
            self._v = resize(self.ink, self.h); self.ink = None
        return self._v

    def narrow(self, w: int) -> np.ndarray:
        """`hi` rows at the 32-row crop's width `w` (the 48-row L reader's crop: full rows, 32-row column pitch)."""
        a = self.ink if self._v is None else self._v
        return cv2.resize(a, (w, self.h), interpolation=cv2.INTER_AREA if a.shape[0] > self.h else cv2.INTER_LINEAR)


class TallHi:
    """A taller strip of the same line (H x mul around the same centre line) at `hi` rows, cut only when a recognizer
    that reads stacked marks asks for it (.get())."""
    __slots__ = ("gray", "c", "H", "h", "_v")

    def __init__(self, gray, centre, H: float, h: int):
        self.gray, self.c, self.H, self.h, self._v = gray, centre, H, h, None

    def get(self) -> np.ndarray:
        if self._v is None:
            _, ink = _geo(self.gray, self.c, self.H)
            self._v = resize(ink, self.h); self.gray = None
        return self._v


class PadHi:
    """12-21 night (MYNA_WPAD): the same line cut with a wider end pad (pad x H beyond each end; strip height H x mul) at
    `hi` rows, for the W experts (line-final marks / punctuation clipped at PAD_X).  .map(xs, crop_w) takes this crop's
    column positions to the normal 32-row crop's columns exactly (both strips keep page x as their column coordinate)."""
    __slots__ = ("gray", "c", "H", "h", "pad", "mul", "_v", "_n")

    def __init__(self, gray, centre, H: float, h: int, pad: float, mul: float = 1.0):
        self.gray, self.c, self.H, self.h, self.pad, self.mul, self._v, self._n = gray, centre, H, h, pad, mul, None, 0

    def _ext(self, Hs: float, pad: float):
        c = np.asarray(self.c, np.float32).reshape(-1, 2)
        if len(c) == 1:
            c = np.concatenate([c, c + [[1.0, 0.0]]])
        Hf = max(float(Hs), 2.0); x0 = float(np.floor(float(c[0, 0]) - Hf * pad)); x1 = float(np.ceil(float(c[-1, 0]) + Hf * pad))
        return x0, x1 - x0 + 1   # first strip column's page x, strip width

    def get(self) -> np.ndarray:
        if self._v is None:
            ink, shape = strip_ink(self.gray, self.c, self.H * self.mul, self.pad / self.mul)
            self._n = shape[1]; self._v = resize(ink, self.h); self.gray = None
        return self._v

    def map(self, xs, crop_w: int):
        x0p, _ = self._ext(self.H * self.mul, self.pad / self.mul); x0, n = self._ext(self.H, PAD_X)
        sxp = self._n / max(self._v.shape[1], 1); sx = n / max(crop_w, 1)
        return [min(max((x0p + x * sxp - x0) / sx, 0.0), float(crop_w)) for x in xs]


def crop_box(gray: np.ndarray, box) -> np.ndarray:
    """A line given as an axis-aligned box: level centre line through its middle, H = its height."""
    x0, y0, x1, y1 = (float(v) for v in box[:4])
    cy = (y0 + y1) / 2
    H = max(y1 - y0, 2.0)
    return crop_line(gray, np.array([[x0, cy], [x1, cy]], np.float32), H)
