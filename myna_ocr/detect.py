"""Text lines on a page image: LineNet2 (our detector, detector/det2.py) and its decoding.

Each line comes out as a centre polyline (page pixels, left to right) and one body height H.  The
network sees the page scaled to DET_LONG (long side), ink = 1 - gray/255.  When the lines found are
very small (median H below SMALL_H pixels at that scale), the page is read again at a larger scale,
up to DET_LONG_MAX, so small print gets the resolution the network was trained at.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2

from . import pyramid as _pyr
import os

import numpy as np
from .fastnp import median as _fmedian   # 11-30 night: exact, faster np.median for small 1-D inputs

from .ortsess import session

OUT_STRIDE = 2
INPUT_MULTIPLE = 32
END_SHRINK = 0.15
H_PCT = 60
DET_LONG = 1024
DET_LONG_MAX = int(__import__("os").environ.get("MYNA_DET_LONG_MAX", "2048"))
SMALL_H = 9.0  # pixels at the detector's scale
TARGET_H = 16.0


@dataclass
class Line:
    centre: np.ndarray   # [n, 2] float32 page pixels
    H: float             # body height, page pixels
    score: float
    box: np.ndarray      # axis-aligned band box [4]



_BG_CACHE: dict = {}


def page_bg(gray) -> int:
    """int(np.median(gray)) for a uint8 page, from a 256-bin histogram (the same value, both middle elements of an even
    count averaged as np.median does), computed once per page array (cached on the array object)."""
    import weakref
    k = id(gray)
    hit = _BG_CACHE.get(k)
    if hit is not None and hit[0]() is gray:
        return hit[1]
    if gray.dtype != np.uint8:
        bg = int(_fmedian(gray))
    else:
        n = gray.size
        from .crop import _ink_lib
        lib = _ink_lib()
        if lib is not None and gray.flags.c_contiguous:   # native histogram: the same counts (2026-11-25)
            hh = np.empty(256, np.int64); lib.hist_u8(gray, n, hh); cum = np.cumsum(hh)
        else:
            cum = np.cumsum(np.bincount(gray.ravel(), minlength=256))
        lo = int(np.searchsorted(cum, (n - 1) // 2 + 1)); hi = int(np.searchsorted(cum, n // 2 + 1))
        bg = int((lo + hi) / 2.0)
    try:
        _BG_CACHE.clear(); _BG_CACHE[k] = (weakref.ref(gray), bg)
    except TypeError:
        pass
    return bg

def page_to_input(gray, long_side):
    """(float32 [H, W] ink map, the page scaled so its long side is long_side and padded to a
    multiple of INPUT_MULTIPLE, scale)."""
    h, w = gray.shape
    scale = long_side / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    if (nh, nw) != (h, w):
        gray = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)   # 20e2: det reads the full page
    ph = math.ceil(nh / INPUT_MULTIPLE) * INPUT_MULTIPLE
    pw = math.ceil(nw / INPUT_MULTIPLE) * INPUT_MULTIPLE
    out = np.zeros((ph, pw), np.float32)
    out[:nh, :nw] = 1.0 - gray.astype(np.float32) / 255.0
    return out, scale


def _pct_sorted(v, starts, cnt):
    """np.percentile(v[a:b], H_PCT) for every run, v float32 sorted within each run (numpy's
    'linear' method in float32: q = 60 / float32(100), virtual index (n - 1) * q, _lerp)."""
    q = np.true_divide(H_PCT, np.float32(100))
    vi = (cnt - 1).astype(np.float32) * q  # float32 like numpy's (n - 1) * q with q float32
    prev = np.floor(vi)
    gamma = (vi - prev).astype(np.float32)
    pi = prev.astype(np.intp)
    ni = np.minimum(pi + 1, cnt - 1)
    a = v[starts + pi]
    b = v[starts + ni]
    d = b - a
    res = a + d * gamma
    hi = gamma >= 0.5
    res[hi] = (b - d * (np.float32(1) - gamma))[hi]
    return res


_DD = [None, False]   # native/libdetdec.so (loaded once), tried


def _dd_lib():
    if not _DD[1]:
        _DD[1] = True
        f = os.path.join(os.path.dirname(__file__), "native", "libdetdec.so")
        if os.environ.get("MYNA_NO_NATIVE", "0") in ("", "0") and os.environ.get("MYNA_DETDEC_NATIVE", "1") == "1" and os.path.exists(f):
            try:
                import ctypes
                lib = ctypes.CDLL(f); vp = ctypes.c_void_p
                lib.det_lines.restype = ctypes.c_long
                lib.det_lines.argtypes = [vp, vp, vp, vp, vp, ctypes.c_long, ctypes.c_int, ctypes.c_double, ctypes.c_double,
                                          ctypes.c_double, vp, vp, vp, vp]
                _DD[0] = lib
            except (OSError, AttributeError):
                _DD[0] = None
    return _DD[0]


def _decode_native(lib, idx, hh, px, cy, sc, min_area):
    """decode's lines (before _join) from the label-sorted points, by native/detdec.c; None when the inputs are not in the
    expected types (then the NumPy code runs)."""
    if not (idx.dtype == np.int32 and hh.dtype == np.float32 and px.dtype == np.float64 and cy.dtype == np.float64
            and sc.dtype == np.float32):
        return None
    n = len(idx)
    idx, hh, px, cy, sc = (np.ascontiguousarray(a) for a in (idx, hh, px, cy, sc))
    npt = np.empty(n, np.int32); H = np.empty(n, np.float32); S = np.empty(n, np.float32); xy = np.empty(2 * (3 * n + 2), np.float32)
    k = lib.det_lines(idx.ctypes.data, hh.ctypes.data, px.ctypes.data, cy.ctypes.data, sc.ctypes.data, n, int(min_area),
                      float(H_PCT), float(END_SHRINK), float(OUT_STRIDE), npt.ctypes.data, H.ctypes.data, S.ctypes.data,
                      xy.ctypes.data)
    if k < 0:
        return None
    lines = []; o = 0
    for j in range(k):
        m = int(npt[j]); lines.append((xy[2 * o:2 * (o + m)].reshape(m, 2).copy(), float(H[j]), float(S[j]))); o += m
    return lines


DET_HYST = float(__import__("os").environ.get("MYNA_DET_HYST", "0.3"))


MIN_AREA = int(__import__("os").environ.get("MYNA_DET_MINAREA", "3"))   # 12-23: cells a line needs in the detector's map (a lone digit has 1-3)


def decode(out, thresh=0.5, min_area=MIN_AREA, join=True):
    prob = 1.0 / (1.0 + np.exp(-out[0]))
    mask = (prob > thresh).astype(np.uint8)
    if DET_HYST > 0:   # 12-16 arm N: per-row hysteresis - a seed run grows along its row through prob > DET_HYST (vectorised)
        link = prob > DET_HYST
        start = link.copy(); start[:, 1:] &= ~link[:, :-1]
        rid = np.cumsum(start.ravel()).reshape(link.shape) * link
        seeded = np.zeros(int(rid.max()) + 1, bool); seeded[rid[mask > 0]] = True; seeded[0] = False
        mask = (seeded[rid] | (mask > 0)).astype(np.uint8)
    n, lab = cv2.connectedComponents(mask, connectivity=4)
    if n <= 1:
        return []
    s = OUT_STRIDE
    yy, xx = np.nonzero(lab)
    idx = lab[yy, xx]
    order = np.argsort(idx, kind="stable")
    yy, xx, idx = yy[order], xx[order], idx[order]
    bounds = np.searchsorted(idx, np.arange(1, n + 1))
    hh = np.exp(out[2, yy, xx])
    cy = (yy + 0.5) * s + out[1, yy, xx] * hh
    px = (xx + 0.5) * s
    sc = prob[yy, xx]
    lib = _dd_lib()
    if lib is not None:   # 11-30 night: the per-component body in C (native/detdec.c), identical lines
        lines = _decode_native(lib, idx, hh, px, cy, sc, min_area)
        if lines is not None:
            return _join(lines) if join else lines
    a_, b_ = bounds[:-1], bounds[1:]
    cnt_all = b_ - a_
    keep = np.nonzero(cnt_all >= min_area)[0]
    if len(keep) == 0:
        return _join([]) if join else []
    # points of kept components only, component k = position in keep
    comp_of = np.full(n, -1, np.int64)
    comp_of[keep + 1] = np.arange(len(keep))
    cidx = comp_of[idx]
    sel = cidx >= 0
    cidx = cidx[sel]
    hh_k, x_k, y_k = hh[sel], px[sel], cy[sel]
    cnt = cnt_all[keep]
    starts = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    # line height: percentile of each component's heights
    o = np.lexsort((hh_k, cidx))
    H32 = _pct_sorted(hh_k[o], starts, cnt)
    Hs = [float(h) for h in H32]
    scores = [float(sc[a_[k]:b_[k]].mean()) for k in keep]
    # x range per component (float32 values, as python floats in the original)
    x0 = np.minimum.reduceat(x_k, starts)
    x1 = np.maximum.reduceat(x_k, starts)
    x0f, x1f = x0.astype(np.float64), x1.astype(np.float64)
    Hf = H32.astype(np.float64)
    step = np.maximum(OUT_STRIDE * 2.0, 0.5 * Hf)
    nb = np.maximum(1, np.round((x1f - x0f) / step).astype(np.int64))
    den = np.maximum(x1f - x0f, 1e-3).astype(np.float32)
    bi = np.minimum(((x_k - x0[cidx]) / den[cidx] * nb[cidx].astype(np.float32)).astype(np.int64), nb[cidx] - 1)
    # per (component, bin) medians of x and y
    key_c, key_b = cidx, bi

    def med(v):
        o2 = np.lexsort((v, key_b, key_c))
        vs, cs, bs = v[o2], key_c[o2], key_b[o2]
        newrun = np.ones(len(vs), bool)
        newrun[1:] = (cs[1:] != cs[:-1]) | (bs[1:] != bs[:-1])
        rs = np.nonzero(newrun)[0]
        rc = np.diff(np.concatenate([rs, [len(vs)]]))
        lo, hi = rs + (rc - 1) // 2, rs + rc // 2
        return np.float32(0.5) * (vs[lo] + vs[hi]), cs[rs]

    mx, comp_run = med(x_k)
    my, _ = med(y_k)
    p_all = np.stack([mx, my], 1).astype(np.float32)
    run_start = np.searchsorted(comp_run, np.arange(len(keep)))
    run_end = np.searchsorted(comp_run, np.arange(len(keep)), side="right")
    ext = END_SHRINK * Hf + OUT_STRIDE / 2
    first_x = (x0f - ext).astype(np.float32)
    last_x = (x1f + ext).astype(np.float32)
    lines = []
    for k in range(len(keep)):
        p = p_all[run_start[k]:run_end[k]].copy()
        if len(p) >= 3:
            a1, b1, c1 = p[:-2, 1], p[1:-1, 1], p[2:, 1]
            p[1:-1, 1] = np.maximum(np.minimum(a1, b1), np.minimum(np.maximum(a1, b1), c1))
        c = np.empty((len(p) + 2, 2), np.float32)
        c[0] = (first_x[k], p[0, 1])
        c[1:-1] = p
        c[-1] = (last_x[k], p[-1, 1])
        lines.append((c, Hs[k], scores[k]))
    if join:
        lines = _join(lines)
    return lines


JOIN_GAP = float(__import__("os").environ.get("MYNA_DET_JOIN", "0.45"))   # 12-23: pieces of a line are joined over gaps up to this x line height


def _join(lines, gap=JOIN_GAP, dy=0.3, dh=0.35):
    lines = sorted(lines, key=lambda t: t[0][0, 0])
    used = [False] * len(lines)
    sx = [t[0][0, 0] for t in lines]
    sxf = [float(v) for v in sx]   # 12-01 night: float(sx[j]) once per line instead of once per comparison (same values)
    sy = [t[0][0, 1] for t in lines]
    Hl = [t[1] for t in lines]
    # max height over lines j.. (for the early stop)
    hmax_from = [0.0] * (len(lines) + 1)
    for j in range(len(lines) - 1, -1, -1):
        hmax_from[j] = max(hmax_from[j + 1], float(Hl[j]))
    out = []
    for i, (c, H, sc) in enumerate(lines):
        if used[i]:
            continue
        used[i] = True
        while True:
            best = None
            ex, ey = c[-1, 0], c[-1, 1]
            exf = float(ex)
            Hf = float(H)
            for j in range(i + 1, len(lines)):
                if sxf[j] - exf > gap * max(Hf, hmax_from[j]) * (1 + 1e-6) + 1e-6:
                    break  # this and every later line starts too far right
                if used[j]:
                    continue
                H2 = Hl[j]
                g = sx[j] - ex
                hm = max(H, H2)
                if g > gap * hm:
                    continue
                if g < -0.5 * hm or abs(H2 - H) > dh * hm or abs(sy[j] - ey) > dy * hm:
                    continue
                if best is None or g < best[0]:
                    best = (g, j)
            if best is None:
                break
            j = best[1]
            used[j] = True
            c2, H2, sc2 = lines[j]
            w1, w2 = c[-1, 0] - c[0, 0], c2[-1, 0] - c2[0, 0]
            H = (H * w1 + H2 * w2) / max(w1 + w2, 1e-3)
            sc = (sc * w1 + sc2 * w2) / max(w1 + w2, 1e-3)
            c = np.concatenate([c, c2]).astype(np.float32)
        out.append((c, H, sc))
    return out


def line_box(c, H):
    """The axis-aligned box of a line's band (for layout, order and tables)."""
    return np.array([c[:, 0].min(), c[:, 1].min() - H / 2, c[:, 0].max(), c[:, 1].max() + H / 2], np.float32)


DET_OV = os.environ.get("MYNA_DET_OV", "1") == "1"   # 11-29 speed: the line detector on OpenVINO's CPU plugin when installed


def _unexplained_ink(gray: np.ndarray, lines) -> bool:
    """11-30 speed: the large-type pass only where the page has dark ink that no detected line covers (a title too big for
    the page-scale pass, or a picture): on an 8x-reduced page, ink pixels outside every line box >= 0.5 % of the page and
    >= 25 % of all ink."""
    sm = gray[::8, ::8]
    if not sm.size:
        return False
    bg = int(_fmedian(sm))
    thr = min(160, bg - 60)
    if thr <= 0:   # 12-15: a dark page (median < 60): no uint8 pixel is below thr, and the uint8-vs-negative-int compare
        return False   # segfaulted (NumPy 2.0.2, strided cv2 buffer; cPAS-2706); same result as before wherever it did not crash
    ink = sm < thr
    n_ink = int(ink.sum())
    if n_ink == 0:
        return False
    cov = np.zeros_like(ink)
    for ln in lines:
        b = (np.asarray(ln.box[:4]) / 8).astype(int)
        cov[max(0, b[1]):b[3] + 1, max(0, b[0]):b[2] + 1] = True
    un = int((ink & ~cov).sum())
    return un >= 0.005 * sm.size and un >= 0.25 * n_ink


class _OVSession:
    """det.onnx compiled by OpenVINO (CPU, f32, the given thread count): 1.35x ONNX Runtime's speed on this conv net,
    outputs within 2e-5.  Same run(None, feed) -> [outputs] interface."""

    def __init__(self, path: str, threads: int):
        import openvino as ov
        self._cm = ov.Core().compile_model(path, "CPU", {"INFERENCE_NUM_THREADS": max(1, int(threads)), "NUM_STREAMS": 1,
                                                          "PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": "f32"})
        self._req = self._cm.create_infer_request()
        self._outs = list(self._cm.outputs)

    def run(self, names, feed):
        r = self._req.infer(feed)
        return [np.array(r[o]) for o in self._outs]


DET_EXTRA = os.environ.get("MYNA_DET_EXTRA", "1") == "1"   # 11-29: large-type and light-on-dark passes (Detector._extra)
DET_MERGE = os.environ.get("MYNA_DET_MERGE", "1") == "1"   # 1.0.1: pieces of a large / light line give way to it


def _piece(a, e) -> bool:
    """Box a is a piece of line box e: at least 70 % of a lies inside e and a spans at most 60 % of e's width (a
    fragment of a title or of a light-on-dark line found at the page scale; a tight box on bold white type has a bright
    median, so the ground test alone keeps it)."""
    iw = min(a[2], e[2]) - max(a[0], e[0]); ih = min(a[3], e[3]) - max(a[1], e[1])
    if iw <= 0 or ih <= 0:
        return False
    aa = max((a[2] - a[0]) * (a[3] - a[1]), 1.0)
    return iw * ih >= 0.7 * aa and (a[2] - a[0]) <= 0.6 * (e[2] - e[0])


BIG_MAX_LINES = 60     # the large-type pass runs on pages with fewer lines than this
BIG_H = 2.0 * TARGET_H  # ... and keeps lines this tall (detector pixels at the page scale) or taller
DARK_SHARE = 0.15      # the light-on-dark pass runs on pages with at least this share of dark pixels


class Detector:
    def __init__(self, onnx_path: str, threads: int = 1):
        self.sess = None
        if DET_OV:
            try:
                self.sess = _OVSession(onnx_path, threads if isinstance(threads, int) else 1)
            except Exception:  # noqa: BLE001  OpenVINO missing or unable: ONNX Runtime
                self.sess = None
        if self.sess is None:
            self.sess = session(onnx_path, threads)

    def _at(self, gray: np.ndarray, long_side: int):
        x, s = page_to_input(gray, long_side)
        out = self.sess.run(None, {"x": x[None, None]})[0][0]
        return decode(out), s

    def _find(self, img: np.ndarray, frac: float):
        """Decoded lines of img and their scale.  img is `frac` of the page (by long side) and is read at the scale the
        whole page would be: DET_LONG, or larger (up to DET_LONG_MAX) when the lines found there are small."""
        lines, s = self._at(img, max(INPUT_MULTIPLE, round(DET_LONG * frac)))
        self._base = (lines, s)   # 11-29: the page-scale pass, kept for its large-type lines when a larger scale replaces it
        if len(lines) >= 8:
            med = float(_fmedian([H for _, H, _ in lines]))
            if med < SMALL_H:
                ls = int(min(DET_LONG_MAX, DET_LONG * TARGET_H / max(med, 1.0))) // INPUT_MULTIPLE * INPUT_MULTIPLE
                if ls > DET_LONG:
                    lines, s = self._at(img, max(INPUT_MULTIPLE, round(ls * frac)))
        return lines, s

    def __call__(self, gray: np.ndarray) -> list[Line]:
        lines, s = self._find(gray, 1.0)
        out = self._lines(lines, s, gray.shape, 0, 0)
        if DET_EXTRA:
            lb, sb = self._base
            if s > sb * 1.01:   # small type made _find read the page at a larger scale: large type breaks up there
                big = [ln for ln in self._lines(lb, sb, gray.shape, 0, 0) if ln.H * sb >= BIG_H]
                if big:
                    def hit(a, e):
                        iw = min(a[2], e[2]) - max(a[0], e[0]); ih = min(a[3], e[3]) - max(a[1], e[1])
                        return iw > 0 and ih > 0 and iw * ih >= 0.3 * max(min((a[2] - a[0]) * (a[3] - a[1]), (e[2] - e[0]) * (e[3] - e[1])), 1.0)
                    out = [ln for ln in out if not any(hit(ln.box, b.box) for b in big)] + big
            out = self._extra(gray, out, sb)
        return out

    def _extra(self, gray: np.ndarray, base: list, s: float) -> list:
        """11-29: lines the page-scale pass misses.  (1) Very large type (slide / poster titles: far taller than the
        detector's training heights at DET_LONG): on pages with few lines, a pass at half the scale, keeping lines at least
        BIG_H detector pixels tall at the page scale.  (2) Light type on dark ground (white text on a coloured panel): on pages
        with a dark share >= DARK_SHARE, a pass on the inverted page, keeping lines whose own ground is dark.  A new line
        is kept only where it overlaps no line found already."""
        h, w = gray.shape
        boxes = [ln.box for ln in base]

        def free(b):
            ab = max((b[2] - b[0]) * (b[3] - b[1]), 1.0)
            for e in boxes:
                iw = min(b[2], e[2]) - max(b[0], e[0]); ih = min(b[3], e[3]) - max(b[1], e[1])
                if iw > 0 and ih > 0 and iw * ih >= 0.3 * min(ab, max((e[2] - e[0]) * (e[3] - e[1]), 1.0)):
                    return False
            return True

        def over(a, e):
            iw = min(a[2], e[2]) - max(a[0], e[0]); ih = min(a[3], e[3]) - max(a[1], e[1])
            return iw > 0 and ih > 0 and iw * ih >= 0.3 * max(min((a[2] - a[0]) * (a[3] - a[1]), (e[2] - e[0]) * (e[3] - e[1])), 1.0)

        add = []
        if len(base) < BIG_MAX_LINES and _unexplained_ink(gray, base):
            l2, s2 = self._at(gray, max(INPUT_MULTIPLE, DET_LONG // 2))
            for ln in self._lines(l2, s2, gray.shape, 0, 0):
                if ln.H * s >= BIG_H:
                    # lines under it much shorter than it are its fragments (or stray marks): it replaces them.
                    # 1.0.1 (DET_MERGE): also pieces of it -- base lines inside its box covering well under its width,
                    # however tall (a giant title cut into partial boxes at the page scale)
                    base = [b for b in base if not (over(b.box, ln.box) and (b.H < 0.6 * ln.H or (DET_MERGE and _piece(b.box, ln.box))))]
                    boxes = [b.box for b in base] + [a.box for a in add]
                    if free(ln.box):
                        add.append(ln); boxes.append(ln.box)
        small = gray[::8, ::8]
        if small.size and float(np.mean(small < 110)) >= DARK_SHARE:
            def ground(b):
                b = np.asarray(b).astype(int)
                reg = gray[max(0, b[1]):max(b[1] + 1, b[3]), max(0, b[0]):max(b[0] + 1, b[2])]
                return float(_fmedian(reg)) if reg.size else 255.0
            inv = np.ascontiguousarray(255 - gray)
            l3, s3 = self._find(inv, 1.0)
            light = [ln for ln in self._lines(l3, s3, gray.shape, 0, 0) if ground(ln.box) < 128]
            if light:
                # a page-pass line on dark ground under a light-type line is the dark ground's texture read as type
                def over(a, e):
                    iw = min(a[2], e[2]) - max(a[0], e[0]); ih = min(a[3], e[3]) - max(a[1], e[1])
                    return iw > 0 and ih > 0 and iw * ih >= 0.3 * max(min((a[2] - a[0]) * (a[3] - a[1]), (e[2] - e[0]) * (e[3] - e[1])), 1.0)
                base = [ln for ln in base if not (any(over(ln.box, L.box) for L in light)
                                                  and (ground(ln.box) < 128 or (DET_MERGE and any(_piece(ln.box, L.box) for L in light))))]
                boxes = [ln.box for ln in base] + [ln.box for ln in add]
                for ln in light:
                    if free(ln.box):
                        add.append(ln); boxes.append(ln.box)
        return base + add

    def region(self, gray: np.ndarray, box) -> list[Line]:
        """Lines inside box (x0, y0, x1, y1) of the page, found at the scale the whole page would be read at (pages
        that mix a text layer with images read only their image regions); page coordinates."""
        h, w = gray.shape
        x0, y0 = max(0, int(box[0])), max(0, int(box[1]))
        x1, y1 = min(w, int(math.ceil(box[2]))), min(h, int(math.ceil(box[3])))
        if x1 - x0 < 8 or y1 - y0 < 8:
            return []
        lines, s = self._find(gray[y0:y1, x0:x1], max(y1 - y0, x1 - x0) / max(h, w))
        return self._lines(lines, s, gray.shape, x0, y0)

    def _lines(self, lines, s, shape, ox, oy) -> list[Line]:
        h, w = shape
        out = []
        for c, H, sc in lines:
            c = (c / s).astype(np.float32)
            if ox or oy:
                c[:, 0] += ox
                c[:, 1] += oy
            H = float(H / s)
            c[:, 0] = c[:, 0].clip(0, w)
            b = line_box(c, H)
            b = np.array([np.clip(b[0], 0, w), np.clip(b[1], 0, h), np.clip(b[2], 0, w), np.clip(b[3], 0, h)], np.float32)
            if b[2] - b[0] < 2 or b[3] - b[1] < 2:
                continue
            out.append(Line(c, H, float(sc), b))
        return out


# ---------------------------------------------------------------------------------------------- column gutters
GUTTER_GAP = 0.5      # a blank run at least this many line heights wide counts as a gap in one line
GUTTER_SHARE = 0.8    # share of the lines over an x position that must be blank there for a gutter
GUTTER_LINES = 6      # and at least this many of them
GUTTER_MINLINE = 12   # only lines at least this many line heights long can be joined columns
GUTTER_MINCOL = 6     # and each side of a cut is at least this many line heights (a column, not a word)
GUTTER_PAIR = __import__("os").environ.get("MYNA_GUTTER_PAIR", "1") == "1"   # rows the detector already split vote for the gutter too
GUTTER_PAIRW = 4.0    # ... when the gap between the two lines is at most this many line heights
GUTTER_MAXW = 0.2      # gutter runs wider than this share of the page width are not gutters


class _LazyInk:
    """gray < min(160, bg - 40) (dark text) or gray > max(95, bg + 40) (light text), computed only for the slices read."""

    def __init__(self, gray, bg):
        self.g, self.dark = gray, bg >= 128
        self.t = min(160, bg - 40) if self.dark else max(95, bg + 40)

    def __getitem__(self, key):
        v = self.g[key]
        return v < self.t if self.dark else v > self.t


def _blank_runs(ink_cols, min_w):
    """Bool mask of the blank columns that lie in a blank run at least min_w wide (vectorised; same mask as
    _blank_runs_loop)."""
    blank = ~ink_cols
    if blank.dtype != bool or blank.ndim != 1:
        return _blank_runs_loop(ink_cols, min_w)
    d = np.diff(np.concatenate(([0], blank.view(np.int8), [0])))
    st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    keep = (en - st) >= min_w
    mark = np.zeros(len(blank) + 1, np.int32)
    np.add.at(mark, st[keep], 1); np.add.at(mark, en[keep], -1)
    return np.cumsum(mark[:-1]) > 0


def _blank_runs_loop(ink_cols, min_w):
    """Bool mask of the blank columns that lie in a blank run at least min_w wide."""
    blank = ~ink_cols
    out = np.zeros_like(blank)
    n, i = len(blank), 0
    while i < n:
        if blank[i]:
            j = i
            while j < n and blank[j]:
                j += 1
            if j - i >= min_w:
                out[i:j] = True
            i = j
        else:
            i += 1
    return out


def _cut(ln, a, b):
    """The part of a line between x = a and x = b (its centre polyline clipped, y interpolated at the ends)."""
    c = ln.centre
    xs, ys = c[:, 0], c[:, 1]
    keep = [(a, float(np.interp(a, xs, ys)))] + [(float(x), float(y)) for x, y in c if a < x < b] + [(b, float(np.interp(b, xs, ys)))]
    box = np.array([a, ln.box[1], b, ln.box[3]], np.float32)
    return Line(np.array(keep, np.float32), ln.H, ln.score, box)


def inked_between(m, p, q):
    """Whether a line (its split_gutters mask) has ink between x = p and x = q."""
    x0, _, _, inked = m
    return bool(inked[max(0, int(p) - x0): max(0, int(q) - x0)].any())


def _pair_votes(lines, span, gap):
    """Two neighbouring lines on one row, each as long as a column line, show the gutter between them: one vote for that gap."""
    b = np.array([ln.box for ln in lines], np.float32); h = np.array([ln.H for ln in lines], np.float32)
    cy = np.array([float(_fmedian(ln.centre[:, 1])) for ln in lines], np.float32)
    ok = b[:, 2] - b[:, 0] >= GUTTER_MINCOL * h
    for i in np.flatnonzero(ok):
        d = b[:, 0] - b[i, 2]
        near = np.flatnonzero((d >= GUTTER_GAP * h[i]) & (d <= GUTTER_PAIRW * h[i]) & (np.abs(cy - cy[i]) < 0.5 * h[i]))
        if len(near):
            j = near[np.argmin(d[near])]
            if ok[j]:
                x0, x1 = int(max(0, b[i, 2])), int(min(len(span), b[j, 0]))
                span[x0:x1] += 1; gap[x0:x1] += 1


def split_gutters(gray, lines):
    """Cut detected lines at column gutters.  On tight two-column scans (narrow gutter, baselines level across it)
    the detector can join a left- and a right-column line into one, which mixes the columns and garbles the read.
    A gutter is an x range blank in most of the lines over it (GUTTER_SHARE, at least GUTTER_LINES lines), each
    blank there for at least GUTTER_GAP line heights; lines blank at the gutter are cut there, lines with ink
    across it (headings, full-width text) are kept whole."""
    if len(lines) < GUTTER_LINES:
        return lines
    H, W = gray.shape
    bg = page_bg(gray)
    # ink differs from the page background (light text on dark slides too)
    ink = _LazyInk(gray, bg)   # thresholded per slice on demand (same values as the full-page array)
    span = np.zeros(W, np.int32)
    gap = np.zeros(W, np.int32)
    masks = []
    for ln in lines:
        c = ln.centre
        flat = abs(float(c[-1, 1] - c[0, 1])) < 0.5 * ln.H
        x0, x1 = int(max(0, ln.box[0])), int(min(W, ln.box[2]))
        if not flat or x1 - x0 < GUTTER_MINLINE * ln.H:
            masks.append(None)
            continue
        cy = float(_fmedian(c[:, 1]))
        y0, y1 = int(max(0, cy - 0.35 * ln.H)), int(min(H, cy + 0.35 * ln.H + 1))
        inked = ink[y0:y1, x0:x1].any(0)
        if inked.sum() < 2 * ln.H:   # no ink seen on this line (unusual contrast): never cut it
            masks.append(None)
            continue
        g = _blank_runs(inked, max(2, int(GUTTER_GAP * ln.H)))
        masks.append((x0, x1, g, inked))
        span[x0:x1] += 1
        gap[x0:x1] += g
    if GUTTER_PAIR:
        _pair_votes(lines, span, gap)
    gut = (span >= GUTTER_LINES) & (gap >= GUTTER_SHARE * np.maximum(span, 1))
    gut[: int(0.15 * W)] = False
    gut[int(0.85 * W):] = False
    if not gut.any():
        return lines
    runs, i = [], 0
    while i < W:
        if gut[i]:
            j = i
            while j < W and gut[j]:
                j += 1
            if j - i <= GUTTER_MAXW * W:   # a gutter is a narrow channel, not a blank half page
                runs.append((i, j))
            i = j
        else:
            i += 1
    out = []
    for ln, m in zip(lines, masks):
        if m is None:
            out.append(ln)
            continue
        x0, x1, g, _ = m
        pieces, a = [], float(ln.box[0])
        for r0, r1 in runs:
            mid = (r0 + r1) // 2
            if x0 + GUTTER_MINCOL * ln.H < mid < x1 - GUTTER_MINCOL * ln.H and g[mid - x0] \
                    and mid - a >= GUTTER_MINCOL * ln.H:
                # the blank run of this line around the gutter: cut at its edges
                l, r = mid - x0, mid - x0
                while l > 0 and g[l - 1]:
                    l -= 1
                while r < len(g) - 1 and g[r + 1]:
                    r += 1
                pieces.append((a, float(x0 + l)))
                a = float(x0 + r + 1)
        if not pieces:
            out.append(ln)
            continue
        pieces.append((a, float(ln.box[2])))
        kept = [_cut(ln, p, q) for p, q in pieces if q - p >= ln.H and inked_between(m, p, q)]
        out += kept if kept else [ln]   # never lose a line
    return out


ALIGN_EDGES = 3        # lines ending at a gap's left edge, and starting at its right edge, that make it a column gap
ALIGN_TOL = 1.0        # line heights: how close a column edge must be to the gap's edge
ALIGN_WIN = 20         # line heights above and below the joined line where the column edges are looked for


def split_aligned(gray, lines):
    """Cut a long line at a blank gap that sits between two columns: at least ALIGN_EDGES nearby lines end at the
    gap's left edge and as many start at its right edge.  Catches joined lines that split_gutters cannot (its gutter
    needs GUTTER_LINES lines across it; when the columns' own lines stop short of the gutter only the joined lines
    cross it)."""
    if len(lines) < 2 * ALIGN_EDGES + 1:
        return lines
    H, W = gray.shape
    bg = page_bg(gray)
    ink = _LazyInk(gray, bg)   # thresholded per slice on demand (same values as the full-page array)
    B = np.array([ln.box[:4] for ln in lines], np.float32)
    cy = (B[:, 1] + B[:, 3]) / 2
    out = []
    for k, ln in enumerate(lines):
        x0, x1 = int(max(0, ln.box[0])), int(min(W, ln.box[2]))
        c = ln.centre
        if x1 - x0 < GUTTER_MINLINE * ln.H or abs(float(c[-1, 1] - c[0, 1])) >= 0.5 * ln.H:
            out.append(ln)
            continue
        y = float(_fmedian(c[:, 1]))
        y0, y1 = int(max(0, y - 0.35 * ln.H)), int(min(H, y + 0.35 * ln.H + 1))
        inked = ink[y0:y1, x0:x1].any(0)
        if inked.sum() < 2 * ln.H:
            out.append(ln)
            continue
        g = _blank_runs(inked, max(2, int(GUTTER_GAP * ln.H)))
        win = np.abs(cy - y) < ALIGN_WIN * ln.H
        win[k] = False
        near = win & (B[:, 2] - B[:, 0] < 0.8 * (x1 - x0))
        tol = ALIGN_TOL * ln.H
        pieces, a = [], float(ln.box[0])
        gd = np.diff(np.concatenate(([0], np.asarray(g, np.int8), [0])))   # 11-30 night: the runs found by NumPy (same runs)
        for i, j in zip(np.flatnonzero(gd == 1).tolist(), np.flatnonzero(gd == -1).tolist()):
            l, r = x0 + i, x0 + j   # blank run [l, r)  (Python ints, as before)
            ends = int((near & (np.abs(B[:, 2] - l) < tol)).sum())
            starts = int((near & (np.abs(B[:, 0] - r) < tol)).sum())
            cross = int((win & (B[:, 0] < l - tol) & (B[:, 2] > r + tol)).sum())   # lines running across the gap
            if ends >= ALIGN_EDGES and starts >= ALIGN_EDGES and cross < min(ends, starts) and l - a >= GUTTER_MINCOL * ln.H \
                    and x1 - r >= GUTTER_MINCOL * ln.H:
                pieces.append((a, float(l)))
                a = float(r)
        if not pieces:
            out.append(ln)
            continue
        pieces.append((a, float(ln.box[2])))
        m = (x0, x1, g, inked)
        kept = [_cut(ln, p, q) for p, q in pieces if q - p >= ln.H and inked_between(m, p, q)]
        out += kept if kept else [ln]
    return out


CHAN_WIN = float(__import__("os").environ.get("MYNA_CHAN_WIN", "3.0"))       # line heights above and below a line: the window a gutter must stay blank in
CHAN_GAP = 0.6       # line heights: narrowest blank channel that is a gutter
CHAN_SIDE = float(__import__("os").environ.get("MYNA_CHAN_SIDE", "12"))      # line heights: each piece of a cut line is at least this long
CHAN_MINLINES = int(__import__("os").environ.get("MYNA_CHAN_MINLINES", "200"))   # only pages with at least this many detected lines (dense pages: newspapers)


def split_channels(gray, lines):
    """Cut a long line where a vertical blank channel (a column gutter) runs through it: an x range at least CHAN_GAP line
    heights wide with no ink anywhere in the window CHAN_WIN line heights above and below the line, and the line's own ink on
    both sides.  Catches lines the detector joined across columns whose baselines are not level (newspapers), which
    split_gutters / split_aligned skip (they need flat lines and clean column edges)."""
    if len(lines) < max(4, CHAN_MINLINES):
        return lines
    H_, W_ = gray.shape
    bg = page_bg(gray)
    ink = _LazyInk(gray, bg)   # thresholded per slice on demand (same values as the full-page array)
    out = []
    for ln in lines:
        x0, x1 = int(max(0, ln.box[0])), int(min(W_, ln.box[2]))
        h = float(ln.H)
        if h < 4 or x1 - x0 < 2 * CHAN_SIDE * h:
            out.append(ln)
            continue
        y0 = int(max(0, ln.box[1] - CHAN_WIN * h)); y1 = int(min(H_, ln.box[3] + CHAN_WIN * h))
        blank = ~ink[y0:y1, x0:x1].any(0)
        own = ink[int(max(0, ln.box[1])):int(min(H_, ln.box[3])) + 1, x0:x1].any(0)
        g = _blank_runs(~blank, max(2, int(CHAN_GAP * h)))   # blank runs >= CHAN_GAP h in the window
        pieces, a, i, n = [], float(ln.box[0]), 0, len(g)
        while i < n:
            if not g[i]:
                i += 1
                continue
            j = i
            while j < n and g[j]:
                j += 1
            l, r = x0 + i, x0 + j
            if l - a >= CHAN_SIDE * h and x1 - r >= CHAN_SIDE * h and own[:i].any() and own[j:].any():
                pieces.append((a, float(l))); a = float(r)
            i = j
        if not pieces:
            out.append(ln)
            continue
        pieces.append((a, float(ln.box[2])))
        m = (x0, x1, None, own)
        kept = [_cut(ln, p, q) for p, q in pieces if q - p >= h and own[max(0, int(p) - x0): max(0, int(q) - x0)].any()]
        out += kept if kept else [ln]
    return out
