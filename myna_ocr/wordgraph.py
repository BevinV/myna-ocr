"""WordGraph: one word-level network for a page's layout and its tables' structure.

Every word of the page is a node.  Each word attends only to a sparse neighbourhood graph (its
K_NEAR nearest words by box gap, the K_ROW nearest in its row band and the K_COL nearest in its
column band), with edge features as attention biases; every second layer also exchanges information
with N_LATENT learned page tokens (they read all words and the words read them back), so page-wide
context costs O(N x N_LATENT) instead of O(N^2).

Outputs:
  per word  layout class (CLASSES: DocLayNet's 11 + none), and table flags (header, projected row
            header, spans rows, spans columns)
  per edge  same block, same cell, same row, same column
A page is read once for layout; a table block is read again on its own (its box as the frame), the
view its table outputs were trained on, for cells, rows and columns.

Geometry is in units of the median word height; nothing depends on the resolution.
"""
from __future__ import annotations

import ctypes
import functools
import heapq
import math
import os
import re
import zlib

import numpy as np
from .fastnp import median as _fmedian   # 11-30 night: exact, faster np.median for small 1-D inputs

from .tabnet import shape as _table_shape

CLASSES = ("none", "Caption", "Footnote", "Formula", "List-item", "Page-footer", "Page-header", "Picture",
           "Section-header", "Table", "Text", "Title")
TO_LABEL = {"none": "text", "Caption": "caption", "Footnote": "footnote", "Formula": "equation",
            "List-item": "list", "Page-footer": "page_furniture", "Page-header": "page_furniture",
            "Picture": "figure", "Section-header": "heading", "Table": "table", "Text": "text", "Title": "heading"}
EDGE_HEADS = ("block", "cell", "row", "col")
TAB_HEADS = ("head", "prh", "rspan", "cspan")
K_NEAR, K_ROW, K_COL = 16, 12, 12
K = K_NEAR + K_ROW + K_COL
N_FEAT = 51            # 44 word/segment cues + 7 ruling-line cues (rule_feats)
N_EDGE = 18            # 16 + 2: ruling lines between the two words (rule_edges)
N_FEAT_V1 = 44         # feature count of models without the ruling-line cues (structure.py gives them no rules)
SHAPE_BUCKETS = 512
N_LATENT = 16

_BULLET = set("•◦▪▫■□●○◆◇►▸‣⁃–—-*·∙➢➤✓✔")
_ENUM = re.compile(r"^(\(?\d{1,3}[.)]|\(?[a-zA-Z][.)]|\(?[ivxIVX]{1,5}[.)])$")
_CAPTION = re.compile(r"^(fig(ure)?|tab(le)?|chart|exhibit|graph|plate|scheme|source|note|notes)s?\.?$", re.I)
_NUMERIC = re.compile(r"^[\d.,%()$€£+\-−]+$")
_MATH = set("=+−∑∫√≤≥≈±×÷∂∞∈∉⊂⊆∪∩∀∃∇αβγδεζηθικλμνξπρστυφχψωΓΔΘΛΞΠΣΦΨΩ^_{}\\|<>")


def _shape(t: str) -> str:
    """The word's shape ("Xxxx", "d.d", ...), first 8 characters (TabNet's shape keeps 10)."""
    return _table_shape(t)[:8]


# per-text features are pure functions of the text: cached (cleared when they grow past 200k entries)
_WF: dict = {}
_SH: dict = {}


def _word_feats_c(t: str):
    v = _WF.get(t)
    if v is None:
        v = _word_feats(t)
        if len(_WF) > 200_000:
            _WF.clear()
        _WF[t] = v
    return v


def _shape_id(t: str) -> int:
    v = _SH.get(t)
    if v is None:
        v = zlib.crc32(_shape(t).encode()) % SHAPE_BUCKETS
        if len(_SH) > 200_000:
            _SH.clear()
        _SH[t] = v
    return v


WGMARKS = os.environ.get("MYNA_WGMARKS", "1") == "1"   # 12-20 WG v2: combining marks (Indic matras, Thai / Khmer signs) are letters


@functools.lru_cache(maxsize=65536)   # 12-21 speed: one Unicode lookup per distinct character
def _isletter(c: str) -> bool:
    if c.isalpha():
        return True
    if WGMARKS:
        import unicodedata
        return unicodedata.category(c)[0] == "M"
    return False


def _word_feats(t: str) -> list[float]:
    n = max(len(t), 1)
    letters = [c for c in t if _isletter(c)]
    nl = max(len(letters), 1)
    return [
        math.log1p(len(t)) / 3.0,
        sum(c.isdigit() for c in t) / n,
        len(letters) / n,
        sum(c.isupper() for c in letters) / nl,
        sum((not c.isalnum() and not _isletter(c)) for c in t) / n,
        float(len(t) == 1 and t in _BULLET),
        float(bool(_ENUM.match(t))),
        float(t.endswith(".")),
        float(t.endswith(":")),
        float(t[:1].isupper()),
        float(len(letters) >= 2 and all(c.isupper() for c in letters)),
        float(bool(_NUMERIC.match(t))),
        float("@" in t or "http" in t or "www." in t),
        sum(c in _MATH for c in t) / n,
    ]


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------


def prepare(words: list[dict], W: float, H: float, rules=None, k_next: int = 0):
    """words: dicts with box [4] (page px), text, size, bold, q, ocr, line (text line id), seg
    (segment id), pos (index within its segment), nseg (words in its segment).
    rules: None (no ruling-line information: those inputs stay 0) or (hr [M, 4], vr [M, 4]) page px.
    -> feats [N, N_FEAT] f32, ids [N] i64, nb [N, K] i64, nbm [N, K] bool, ef [N, K, N_EDGE] f32."""
    n = len(words)
    # 11-30 night: every per-word field read in one pass (the same values as the per-field comprehensions)
    boxes, sizes, bolds, qs, ocrs, texts, segl, posl, nsegl, linel = [], [], [], [], [], [], [], [], [], []
    for i, w in enumerate(words):
        g = w.get
        boxes.append(w["box"]); sizes.append(max(float(g("size", 0) or 0), 1.0)); bolds.append(float(g("bold", 0.0)))
        qs.append(int(g("q", 0)) % 4); ocrs.append(float(bool(g("ocr", False)))); texts.append(str(w["text"]))
        segl.append(int(g("seg", -1 - i))); posl.append(int(g("pos", 0))); nsegl.append(max(int(g("nseg", 1)), 1))
        linel.append(int(g("line", -1 - i)))
    b = np.array(boxes, np.float32).reshape(-1, 4)
    hh = (b[:, 3] - b[:, 1]).clip(1.0)
    med = float(_fmedian(hh)) if n else 1.0
    size = np.array(sizes, np.float32)
    msz = float(_fmedian(size)) if n else 1.0
    u = b / med
    f = np.zeros((n, N_FEAT), np.float32)
    if n == 0:
        return f, np.zeros(0, np.int64), np.zeros((0, K + k_next), np.int64), np.zeros((0, K + k_next), bool), np.zeros((0, K + k_next, N_EDGE), np.float32)
    f[:, 0] = b[:, 0] / W
    f[:, 1] = b[:, 1] / H
    f[:, 2] = b[:, 2] / W
    f[:, 3] = b[:, 3] / H
    f[:, 4] = (b[:, 0] + b[:, 2]) / (2 * W)
    f[:, 5] = (b[:, 1] + b[:, 3]) / (2 * H)
    f[:, 6] = (b[:, 2] - b[:, 0]) / W
    f[:, 7] = np.log(hh / med)
    f[:, 8] = np.log(size / msz)
    f[:, 9] = med / H * 50.0
    f[:, 10] = bolds
    q = np.array(qs)
    f[np.arange(n), 11 + q] = 1.0
    f[:, 15] = ocrs
    f[:, 16] = (b[:, 3] < 0.08 * H).astype(np.float32)
    f[:, 17] = (b[:, 1] > 0.92 * H).astype(np.float32)
    f[:, 18] = float(W > H)
    f[:, 19:33] = np.array([_word_feats_c(t) for t in texts], np.float32)
    seg = np.array(segl, np.int64)
    pos = np.array(posl, np.int64)
    nseg = np.array(nsegl, np.int64)
    f[:, 33] = (pos == 0)
    f[:, 34] = (pos == nseg - 1)
    f[:, 35] = np.log1p(nseg) / 3.0
    # segment-level cues, broadcast to its words: its first word's bullet / enum / caption cue, its end
    first = {}
    last = {}
    for i in range(n):
        if posl[i] == 0:
            first[segl[i]] = texts[i]
        if posl[i] == nsegl[i] - 1:
            last[segl[i]] = texts[i]
    cue = {}   # per segment: its first word's bullet / enum / caption cue and its end (the same for every word of it)
    for s_ in segl:
        if s_ not in cue:
            t = first.get(s_, "")
            cue[s_] = (float(len(t) == 1 and t in _BULLET), float(bool(_ENUM.match(t))), float(bool(_CAPTION.match(t))),
                       float(last.get(s_, "").endswith(".")))
    f[:, 36:40] = np.array([cue[s_] for s_ in segl], np.float32).reshape(-1, 4)
    f[:, 40] = pos / np.maximum(nseg - 1, 1)
    line = np.array(linel, np.int64)
    # line context: leftmost / rightmost word of its line, segments on the line
    order = np.lexsort((b[:, 0], line))
    first_in_line = np.zeros(n, bool)
    last_in_line = np.zeros(n, bool)
    first_in_line[order[np.r_[True, line[order][1:] != line[order][:-1]]]] = True
    last_in_line[order[np.r_[line[order][1:] != line[order][:-1], True]]] = True
    f[:, 41] = first_in_line
    f[:, 42] = last_in_line
    segs_per_line = {}
    for li, s_ in zip(linel, segl):
        segs_per_line.setdefault(li, set()).add(s_)
    f[:, 43] = [math.log1p(len(segs_per_line[li])) / 2.0 for li in linel]
    ids = np.array([_shape_id(t) for t in texts], np.int64)
    nb, nbm, kind = neighbours(u)
    if k_next:
        nb, nbm, kind = _next_line(u, nb, nbm, kind, k_next)
    ef = edge_features(u, nb, nbm, kind, line, seg, size / msz, f[:, 10], b)
    if rules is not None:
        hr = np.asarray(rules[0], np.float32).reshape(-1, 4) / med
        vr = np.asarray(rules[1], np.float32).reshape(-1, 4) / med
        f[:, 44:51] = rule_feats(u, hr, vr)
        ef[..., 16:18] = rule_edges(u, nb, hr, vr)
        ef[~nbm] = 0.0
    return f, ids, nb, nbm, ef


def rule_feats(u: np.ndarray, hr: np.ndarray, vr: np.ndarray) -> np.ndarray:
    """Per word (units of median word height): nearness of a rule just above / below it (one that
    spans at least half the word), of a vertical rule just left / right of it (one that spans its
    middle), log count of vertical rules crossing its row band and of horizontal rules crossing its
    column within 8 units, and a flag that rules were looked for."""
    n = len(u)
    out = np.zeros((n, 7), np.float32)
    out[:, 6] = 1.0
    if n == 0:
        return out
    cx, cy = (u[:, 0] + u[:, 2]) / 2, (u[:, 1] + u[:, 3]) / 2
    w = (u[:, 2] - u[:, 0]).clip(0.1)
    CH = 256
    if len(hr):
        for r0 in range(0, len(hr), CH):
            r = hr[r0:r0 + CH]
            ry = (r[:, 1] + r[:, 3]) / 2
            ov = np.minimum(u[:, None, 2], r[None, :, 2]) - np.maximum(u[:, None, 0], r[None, :, 0])
            span = ov > 0.5 * w[:, None]
            up = u[:, None, 1] - ry[None, :]           # rule above: positive
            dn = ry[None, :] - u[:, None, 3]
            ok_up = span & (up > -0.3) & (up < 3.0)
            ok_dn = span & (dn > -0.3) & (dn < 3.0)
            out[:, 0] = np.maximum(out[:, 0], np.where(ok_up, np.exp(-up.clip(0)), 0).max(1))
            out[:, 1] = np.maximum(out[:, 1], np.where(ok_dn, np.exp(-dn.clip(0)), 0).max(1))
            col = (r[None, :, 0] <= cx[:, None]) & (r[None, :, 2] >= cx[:, None]) & (np.abs(ry[None, :] - cy[:, None]) < 8.0)
            out[:, 5] += col.sum(1)
    if len(vr):
        for r0 in range(0, len(vr), CH):
            r = vr[r0:r0 + CH]
            rx = (r[:, 0] + r[:, 2]) / 2
            span = (r[None, :, 1] <= cy[:, None]) & (r[None, :, 3] >= cy[:, None])
            lf = u[:, None, 0] - rx[None, :]
            rt = rx[None, :] - u[:, None, 2]
            ok_l = span & (lf > -0.3) & (lf < 6.0)
            ok_r = span & (rt > -0.3) & (rt < 6.0)
            out[:, 2] = np.maximum(out[:, 2], np.where(ok_l, np.exp(-lf.clip(0) / 2), 0).max(1))
            out[:, 3] = np.maximum(out[:, 3], np.where(ok_r, np.exp(-rt.clip(0) / 2), 0).max(1))
            out[:, 4] += span.sum(1)
    out[:, 4] = np.log1p(out[:, 4]) / 2.0
    out[:, 5] = np.log1p(out[:, 5]) / 2.0
    return out


_RULE = [None, False]   # native/libwgrule.so (loaded once), tried


def _rule_lib():
    if not _RULE[1]:
        _RULE[1] = True
        f = os.path.join(os.path.dirname(__file__), "native", "libwgrule.so")
        if os.environ.get("MYNA_NO_NATIVE", "0") in ("", "0") and os.environ.get("MYNA_RULE_NATIVE", "1") == "1" and os.path.exists(f):
            try:
                import ctypes as _ct
                lib = _ct.CDLL(f); vp = _ct.c_void_p
                lib.rule_edges_c.restype = None
                lib.rule_edges_c.argtypes = [vp, vp, _ct.c_long, vp, _ct.c_long, vp, _ct.c_long, vp, _ct.c_long, vp]
                _RULE[0] = lib
            except (OSError, AttributeError):
                _RULE[0] = None
    return _RULE[0]


def rule_edges(u: np.ndarray, nb: np.ndarray, hr: np.ndarray, vr: np.ndarray) -> np.ndarray:
    """Per word pair [N, K, 2]: horizontal rules lying between the two words' centres and spanning
    both of them in x; vertical rules between them spanning both in y (count / 3, at most 1)."""
    n = len(u)
    out = np.zeros((n, nb.shape[1], 2), np.float32)
    if n == 0:
        return out
    cx, cy = (u[:, 0] + u[:, 2]) / 2, (u[:, 1] + u[:, 3]) / 2
    lib = _rule_lib()
    if lib is not None and u.dtype == np.float32 and nb.dtype == np.int64 and nb.ndim == 2 and hr.dtype == np.float32 \
            and vr.dtype == np.float32:   # 11-30 night: the counts in C (native/wgrule.c), the same integers
        c_, y_, nb_, h_, v_ = (np.ascontiguousarray(a) for a in (cx, cy, nb, hr.reshape(-1, 4), vr.reshape(-1, 4)))
        lib.rule_edges_c(c_.ctypes.data, y_.ctypes.data, n, nb_.ctypes.data, nb.shape[1], h_.ctypes.data, len(h_),
                         v_.ctypes.data, len(v_), out.ctypes.data)
        return (out / 3.0).clip(0, 1)
    xa, xb = np.minimum(cx[:, None], cx[nb]), np.maximum(cx[:, None], cx[nb])
    ya, yb = np.minimum(cy[:, None], cy[nb]), np.maximum(cy[:, None], cy[nb])
    CH = 64
    for k, (rs, lo, hi, a0, a1) in enumerate(((hr, ya, yb, xa, xb), (vr, xa, xb, ya, yb))):
        if not len(rs):
            continue
        c = 1 if k == 0 else 0          # the rule's position across: y for horizontal, x for vertical
        for r0 in range(0, len(rs), CH):
            r = rs[r0:r0 + CH]
            pos = (r[:, c] + r[:, c + 2]) / 2
            s0, s1 = (r[:, 0], r[:, 2]) if k == 0 else (r[:, 1], r[:, 3])
            m = (pos[None, None, :] > lo[..., None]) & (pos[None, None, :] < hi[..., None]) \
                & (s0[None, None, :] <= a0[..., None] + 0.3) & (s1[None, None, :] >= a1[..., None] - 0.3)
            out[..., k] += m.sum(-1)
    return (out / 3.0).clip(0, 1)


@functools.lru_cache(maxsize=1)
def _nb_native():
    """native/libwgnb.so (native/build.sh); None when MYNA_NO_NATIVE is set (any value but "" or "0"), when it
    is absent or when it does not load."""
    f = os.path.join(os.path.dirname(__file__), "native", "libwgnb.so")
    if os.environ.get("MYNA_NO_NATIVE", "0") not in ("", "0") or not os.path.exists(f):
        return None
    try:
        lib = ctypes.CDLL(f)
        P = np.ctypeslib.ndpointer
        lib.wg_neighbours.restype = ctypes.c_int   # 0 done, -1 out of memory
        lib.wg_neighbours.argtypes = [P(np.float32), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                      P(np.int64), P(np.uint8), P(np.float32)]
    except (OSError, AttributeError):
        return None
    return lib


def neighbours(u: np.ndarray):
    """native/libwgnb.so when it loads (the same float32 distances, ties to the lower index), else (or when it
    runs out of memory) the NumPy version below."""
    lib = _nb_native()
    if lib is None:
        return _neighbours_np(u)
    u = np.ascontiguousarray(u, np.float32)
    n = len(u)
    nb = np.zeros((n, K), np.int64); m = np.zeros((n, K), np.uint8); kind = np.zeros((n, K, 3), np.float32)
    if lib.wg_neighbours(u, n, K, K_NEAR, K_ROW, K_COL, nb, m, kind) != 0:
        return _neighbours_np(u)
    return nb, m.astype(bool), kind


def _neighbours_np(u: np.ndarray):
    """[N, K] neighbour ids (padding: the word itself, masked), mask, kind flags [N, K, 3]
    (nearest by gap / in the row band / in the column band; a neighbour found by several kinds takes
    one slot with all its flags)."""
    n = len(u)
    nb = np.tile(np.arange(n)[:, None], (1, K)).astype(np.int64)
    nbm = np.zeros((n, K), bool)
    kind = np.zeros((n, K, 3), np.float32)
    if n <= 1:
        return nb, nbm, kind
    cx, cy = (u[:, 0] + u[:, 2]) / 2, (u[:, 1] + u[:, 3]) / 2
    h = (u[:, 3] - u[:, 1]).clip(0.3)
    CH = 512
    for r0 in range(0, n, CH):
        idx = np.arange(r0, min(n, r0 + CH))
        R = len(idx)
        ui = u[idx]
        gx = np.maximum(0, np.maximum(u[None, :, 0] - ui[:, None, 2], ui[:, None, 0] - u[None, :, 2]))
        gy = np.maximum(0, np.maximum(u[None, :, 1] - ui[:, None, 3], ui[:, None, 1] - u[None, :, 3]))
        dc = np.hypot(cx[None, :] - cx[idx, None], cy[None, :] - cy[idx, None])
        row = np.abs(cy[None, :] - cy[idx, None]) < 0.6 * np.minimum(h[None, :], h[idx, None])
        colb = (np.minimum(ui[:, None, 2], u[None, :, 2]) - np.maximum(ui[:, None, 0], u[None, :, 0])) > 0
        colb |= np.abs(cx[None, :] - cx[idx, None]) < 1.0
        dists = (np.hypot(gx, gy) + 0.01 * dc, np.where(row, gx + 0.01 * dc, np.inf), np.where(colb, gy + 0.01 * dc, np.inf))
        sel = np.zeros((R, n, 3), bool)
        for kk, (dist, take) in enumerate(zip(dists, (K_NEAR, K_ROW, K_COL))):
            dist[np.arange(R), idx] = np.inf
            m = min(take, n - 1)
            cand = np.argpartition(dist, m - 1, axis=1)[:, :m]
            ok = np.isfinite(np.take_along_axis(dist, cand, 1))
            rr = np.repeat(np.arange(R)[:, None], m, 1)
            sel[rr[ok], cand[ok], kk] = True
        anyk = sel.any(2)
        rows, cols = np.nonzero(anyk)                  # sorted by row
        # slot = rank of the neighbour within its row (at most K: the three kinds give K at most)
        start = np.searchsorted(rows, np.arange(R))
        slot = np.arange(len(rows)) - start[rows]
        keep = slot < K
        rows, cols, slot = rows[keep], cols[keep], slot[keep]
        gi = idx[rows]
        nb[gi, slot] = cols
        nbm[gi, slot] = True
        kind[gi, slot] = sel[rows, cols]
    return nb, nbm, kind


def _next_line(u: np.ndarray, nb: np.ndarray, nbm: np.ndarray, kind: np.ndarray, k_next: int):
    """12-23 im11: + the nearest words of the next text line down, k_next / 2 to the left and to the right (kind flags all 0,
    words that already are neighbours left out): a centred spanning heading reaches the outer columns it covers."""
    n, k0 = nb.shape
    nb2 = np.tile(np.arange(n)[:, None], (1, k_next)).astype(np.int64)
    m2 = np.zeros((n, k_next), bool)
    if n > 1:
        cx, cy = (u[:, 0] + u[:, 2]) / 2, (u[:, 1] + u[:, 3]) / 2
        h = (u[:, 3] - u[:, 1]).clip(0.3)
        dy = cy[None, :] - cy[:, None]
        below = dy > 0.6 * h[:, None]
        nl = np.where(below, dy, np.inf).min(1)
        on = below & (dy < (nl + 0.6 * h)[:, None])
        on[np.repeat(np.arange(n), k0)[nbm.ravel()], nb.ravel()[nbm.ravel()]] = False
        dx = cx[None, :] - cx[:, None]
        half = k_next // 2
        for s_, side in enumerate((dx < 0, dx >= 0)):
            d = np.where(on & side, np.abs(dx), np.inf)
            m = min(half, n)
            o = np.argsort(d, axis=1, kind="stable")[:, :m]
            ok = np.isfinite(np.take_along_axis(d, o, 1))
            nb2[:, s_ * half:s_ * half + m] = np.where(ok, o, np.arange(n)[:, None])
            m2[:, s_ * half:s_ * half + m] = ok
    return np.concatenate([nb, nb2], 1), np.concatenate([nbm, m2], 1), np.concatenate([kind, np.zeros((n, k_next, 3), np.float32)], 1)


def edge_features(u, nb, nbm, kind, line, seg, size_rel, bold, b_px):
    n = len(u)
    sl = lambda v: np.sign(v) * np.log1p(np.abs(v))  # noqa: E731
    i = np.repeat(np.arange(n), nb.shape[1]).reshape(nb.shape)
    j = nb
    ui, uj = u[i], u[j]
    cxi, cyi = (ui[..., 0] + ui[..., 2]) / 2, (ui[..., 1] + ui[..., 3]) / 2
    cxj, cyj = (uj[..., 0] + uj[..., 2]) / 2, (uj[..., 1] + uj[..., 3]) / 2
    ox = np.minimum(ui[..., 2], uj[..., 2]) - np.maximum(ui[..., 0], uj[..., 0])
    oy = np.minimum(ui[..., 3], uj[..., 3]) - np.maximum(ui[..., 1], uj[..., 1])
    wmin = np.minimum(ui[..., 2] - ui[..., 0], uj[..., 2] - uj[..., 0]).clip(min=0.3)
    hmin = np.minimum(ui[..., 3] - ui[..., 1], uj[..., 3] - uj[..., 1]).clip(min=0.3)
    same_line = line[i] == line[j]
    ef = np.zeros((*nb.shape, N_EDGE), np.float32)
    ef[..., 0] = sl(cxj - cxi)
    ef[..., 1] = sl(cyj - cyi)
    ef[..., 2] = (ox / wmin).clip(-3, 1)
    ef[..., 3] = (oy / hmin).clip(-3, 1)
    ef[..., 4] = sl(uj[..., 0] - ui[..., 2])
    ef[..., 5] = sl(uj[..., 1] - ui[..., 3])
    ef[..., 6] = sl(uj[..., 0] - ui[..., 0])
    ef[..., 7] = sl(uj[..., 2] - ui[..., 2])
    ef[..., 8] = same_line
    ef[..., 9] = seg[i] == seg[j]
    ef[..., 10] = np.log(size_rel[j] / size_rel[i])
    ef[..., 11] = np.abs(bold[i] - bold[j]) < 0.5
    ef[..., 12:15] = kind
    ef[..., 15] = _widest_gap(u, line, i, j, same_line)
    ef[~nbm] = 0.0
    return ef


_GAP = [None, False]   # native/libwggap.so (loaded once), tried


def _gap_lib():
    if not _GAP[1]:
        _GAP[1] = True
        f = os.path.join(os.path.dirname(__file__), "native", "libwggap.so")
        if os.environ.get("MYNA_NO_NATIVE", "0") in ("", "0") and os.environ.get("MYNA_GAP_NATIVE", "1") == "1" and os.path.exists(f):
            try:
                import ctypes
                lib = ctypes.CDLL(f); vp = ctypes.c_void_p
                lib.widest_gap.restype = ctypes.c_int
                lib.widest_gap.argtypes = [vp, ctypes.c_long, vp, vp, ctypes.c_long, vp, vp]
                _GAP[0] = lib
            except (OSError, AttributeError):
                _GAP[0] = None
    return _GAP[0]


def _widest_gap(u, line, i, j, same_line):
    """For pairs on one text line: log1p of the widest whitespace between neighbouring words from one
    to the other (the cell-boundary cue); -1 otherwise."""
    out = np.full(i.shape, -1.0, np.float32)
    if not same_line.any():
        return out
    lib = _gap_lib()
    if lib is not None and u.dtype == np.float32 and line.dtype == np.int64 and j.dtype == np.int64 and j.ndim == 2:
        # 11-30 night: the gaps in C (native/wggap.c, same float32 values), log1p stays in NumPy
        uc, lc, jc = (np.ascontiguousarray(a) for a in (u, line, j))
        raw = np.empty(j.shape, np.float32); flag = np.empty(j.shape, np.uint8)
        if lib.widest_gap(uc.ctypes.data, len(uc), lc.ctypes.data, jc.ctypes.data, j.shape[1], raw.ctypes.data, flag.ctypes.data) == 0:
            sel = flag.astype(bool)
            out[sel] = np.log1p(raw[sel])
            return out
    n = len(u)
    pos = np.zeros(n, np.int64)
    off = np.zeros(n, np.int64)
    msize = np.zeros(n, np.int64)
    flat = []
    base = 0
    for li in np.unique(line):
        ids = np.nonzero(line == li)[0]
        ids = ids[np.argsort(u[ids, 0], kind="stable")]
        m = len(ids)
        pos[ids] = np.arange(m)
        off[ids] = base
        msize[ids] = m
        R = np.zeros((m, m), np.float32)
        if m > 1:
            right = np.maximum.accumulate(u[ids, 2])
            g = np.maximum(u[ids[1:], 0] - right[:-1], 0)
            for a in range(m - 1):
                R[a, a + 1:] = np.maximum.accumulate(g[a:])
            R = np.maximum(R, R.T)
        flat.append(R.ravel())
        base += m * m
    flat = np.concatenate(flat)
    sel = same_line
    k = off[i[sel]] + pos[i[sel]] * msize[i[sel]] + pos[j[sel]]
    out[sel] = np.log1p(flat[k])
    return out


# ---------------------------------------------------------------------------
# the network (torch only here)
# ---------------------------------------------------------------------------


def build(d: int = 96, layers: int = 4, heads: int = 4, latent: int = N_LATENT):
    import torch
    import torch.nn as nn

    dh = d // heads

    def gather(x, nb):
        """x [B, N, C], nb [B, N, K] -> [B, N, K, C]."""
        B, N, C = x.shape
        k = nb.shape[-1]
        idx = nb.reshape(B, N * k, 1).expand(B, N * k, C)
        return x.gather(1, idx).reshape(B, N, k, C)

    class Local(nn.Module):
        def __init__(self):
            super().__init__()
            self.n = nn.LayerNorm(d)
            self.q, self.kv, self.o = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)

        def forward(self, x, nb, nbm, bias):
            B, N, _ = x.shape
            h = self.n(x)
            q = self.q(h).view(B, N, 1, heads, dh)
            kv = gather(self.kv(h), nb).view(B, N, nb.shape[-1], 2, heads, dh)
            a = (q * kv[:, :, :, 0]).sum(-1) / math.sqrt(dh) + bias           # [B, N, K, heads]
            a = a.masked_fill(~nbm[..., None], -1e4).softmax(2)
            out = (a[..., None] * kv[:, :, :, 1]).sum(2).reshape(B, N, d)
            return x + self.o(out)

    class Cross(nn.Module):
        """Multi-head attention of queries on keys/values (key mask optional); shapes stay dynamic
        in ONNX (no sequence length is baked in)."""

        def __init__(self):
            super().__init__()
            self.q, self.kv, self.o = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)

        def forward(self, xq, xkv, kmask=None):
            B, Nq, _ = xq.shape
            q = self.q(xq).view(B, Nq, heads, dh).transpose(1, 2)                 # [B, h, Nq, dh]
            kv = self.kv(xkv).view(B, xkv.shape[1], 2, heads, dh).permute(2, 0, 3, 1, 4)
            a = (q @ kv[0].transpose(-1, -2)) / math.sqrt(dh)                      # [B, h, Nq, Nk]
            if kmask is not None:
                a = a.masked_fill(~kmask[:, None, None, :], -1e4)
            out = (a.softmax(-1) @ kv[1]).transpose(1, 2).reshape(B, Nq, d)
            return self.o(out)

    class Global(nn.Module):
        """Latent tokens read the words (masked), then the words read the latent tokens."""

        def __init__(self):
            super().__init__()
            self.z = nn.Parameter(torch.randn(latent, d) * 0.02)
            self.nx, self.nz = nn.LayerNorm(d), nn.LayerNorm(d)
            self.read, self.back = Cross(), Cross()

        def forward(self, x, mask):
            hx = self.nx(x)
            z = self.z[None].expand(x.shape[0], -1, -1)
            z = z + self.read(z, hx, mask)
            hz = self.nz(z)
            return x + self.back(hx, hz)

    class FF(nn.Module):
        def __init__(self):
            super().__init__()
            self.n = nn.LayerNorm(d)
            self.f = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

        def forward(self, x):
            return x + self.f(self.n(x))

    class WordGraph(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(N_FEAT, d)
            self.shape = nn.Embedding(SHAPE_BUCKETS, d)
            self.eemb = nn.Sequential(nn.Linear(N_EDGE, 32), nn.GELU())
            self.ebias = nn.Linear(32, heads * layers)
            self.local = nn.ModuleList(Local() for _ in range(layers))
            self.glob = nn.ModuleDict({str(i): Global() for i in range(layers) if i % 2 == 1})
            self.ff = nn.ModuleList(FF() for _ in range(layers))
            self.norm = nn.LayerNorm(d)
            self.cls = nn.Linear(d, len(CLASSES))
            self.tab = nn.Linear(d, len(TAB_HEADS))
            self.pa, self.pb, self.pe = nn.Linear(d, 32), nn.Linear(d, 32), nn.Linear(32, 32)
            self.pout = nn.Sequential(nn.LayerNorm(32), nn.GELU(), nn.Linear(32, len(EDGE_HEADS)))

        def forward(self, feats, ids, nb, nbm, ef, mask):
            """-> class logits [B, N, C], table flags [B, N, 4], edge logits [B, N, K, 4]."""
            x = self.inp(feats) + self.shape(ids)
            e = self.eemb(ef)
            bias = self.ebias(e)                                  # [B, N, K, heads * layers]
            for i in range(len(self.local)):
                x = self.local[i](x, nb, nbm, bias[..., i * heads:(i + 1) * heads])
                if str(i) in self.glob:
                    x = self.glob[str(i)](x, mask)
                x = self.ff[i](x)
            x = self.norm(x)
            h = self.pa(x)[:, :, None] + gather(self.pb(x), nb) + self.pe(e)
            return self.cls(x), self.tab(x), self.pout(h)

    return WordGraph()


# ---------------------------------------------------------------------------
# decoding
# ---------------------------------------------------------------------------


def edge_probs_arr(nb: np.ndarray, nbm: np.ndarray, logits: np.ndarray, head: int):
    """edge_probs as arrays (11-30 night): (a, b, p) int64 / int64 / float64 in the order edge_probs' dict has its keys."""
    p = 1.0 / (1.0 + np.exp(-logits[..., head]))
    ii, kk = np.nonzero(nbm)
    z = (np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.float64))
    if not len(ii):
        return z
    jj = nb[ii, kk].astype(np.int64)
    keep = jj != ii
    ii, kk, jj = ii[keep], kk[keep], jj[keep]
    if not len(ii):
        return z
    a, b = np.minimum(ii, jj), np.maximum(ii, jj)
    key = a * (int(max(nb.shape[0], jj.max() + 1)) + 1) + b
    uk, first, inv = np.unique(key, return_index=True, return_inverse=True)
    sums = np.bincount(inv, weights=p[ii, kk].astype(np.float64), minlength=len(uk))
    cnt = np.bincount(inv, minlength=len(uk))
    order = np.argsort(first, kind="stable")
    return a[first[order]], b[first[order]], sums[order] / cnt[order]


def aggregate_arr(a: np.ndarray, b: np.ndarray, p: np.ndarray, assign: np.ndarray):
    """aggregate on arrays (11-30 night): pairs (a[k], b[k]) -> p[k] in dict order, groups assign[.] -> (A, B, sum, count)
    arrays in the order aggregate's dict has its keys; each sum accumulated in pair order from 0.0 (= aggregate's
    p1 + p2 + ... since 0.0 + p1 == p1 for p1 >= 0)."""
    z = (np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.float64), np.zeros(0, np.int64))
    if not len(a):
        return z
    A, B = assign[a], assign[b]
    keep = A != B
    A, B, p = A[keep], B[keep], p[keep]
    if not len(A):
        return z
    lo, hi = np.minimum(A, B), np.maximum(A, B)
    key = lo * (int(max(lo.max(), hi.max())) + 1) + hi
    uk, first, inv = np.unique(key, return_index=True, return_inverse=True)
    sums = np.bincount(inv, weights=p, minlength=len(uk))
    cnt = np.bincount(inv, minlength=len(uk))
    order = np.argsort(first, kind="stable")
    return lo[first[order]], hi[first[order]], sums[order], cnt[order]


def graph_clusters_arr(n: int, ea, eb, es, ec, thr: float = 0.5, members: list | None = None) -> list[list[int]]:
    """graph_clusters for edges given as arrays in dict order (sums es, counts ec): the native library straight from the
    arrays, else the dict and graph_clusters_py (the same result as graph_clusters on that dict)."""
    lib = _gc_lib()
    if lib is not None and n > 0:
        a32, b32 = np.ascontiguousarray(ea, np.int32), np.ascontiguousarray(eb, np.int32)
        s64, c64 = np.ascontiguousarray(es, np.float64), np.ascontiguousarray(ec, np.int64)
        nodes = np.empty(n, np.int32); sizes = np.empty(n, np.int32)
        g = lib.graph_clusters(n, len(a32), a32, b32, s64, c64, float(thr), nodes, sizes)
        if g >= 0:
            out, k = [], 0
            nl = nodes.tolist()
            for sz in sizes[:g].tolist():
                grp = nl[k:k + sz]; k += sz
                out.append(grp if members is None else [w for v in grp for w in members[v]])
            return out
    return graph_clusters_py(n, {(int(x), int(y)): (float(sv), int(cv)) for x, y, sv, cv in zip(ea, eb, es, ec)}, thr, members)


def edge_probs(nb: np.ndarray, nbm: np.ndarray, logits: np.ndarray, head: int) -> dict:
    """{(i, j) i < j: probability} for one edge head, averaged over the directions present; keys in the order the
    pairs are first seen (row-major over nb), sums in float64."""
    p = 1.0 / (1.0 + np.exp(-logits[..., head]))
    ii, kk = np.nonzero(nbm)
    if not len(ii):
        return {}
    jj = nb[ii, kk].astype(np.int64)
    keep = jj != ii
    ii, kk, jj = ii[keep], kk[keep], jj[keep]
    if not len(ii):
        return {}
    a, b = np.minimum(ii, jj), np.maximum(ii, jj)
    key = a * (int(max(nb.shape[0], jj.max() + 1)) + 1) + b
    uk, first, inv = np.unique(key, return_index=True, return_inverse=True)
    sums = np.bincount(inv, weights=p[ii, kk].astype(np.float64), minlength=len(uk))
    cnt = np.bincount(inv, minlength=len(uk))
    order = np.argsort(first, kind="stable")
    A, B, V = a[first[order]].tolist(), b[first[order]].tolist(), (sums[order] / cnt[order]).tolist()
    return {(x, y): v for x, y, v in zip(A, B, V)}


_GC = [None, False]


def _gc_lib():
    if not _GC[1]:
        _GC[1] = True
        f = os.path.join(os.path.dirname(__file__), "native", "libwgclust.so")
        if os.environ.get("MYNA_NO_NATIVE", "0") in ("", "0") and os.environ.get("MYNA_GC_NATIVE", "1") == "1" and os.path.exists(f):
            try:
                import ctypes
                lib = ctypes.CDLL(f); P = np.ctypeslib.ndpointer
                lib.graph_clusters.restype = ctypes.c_int
                lib.graph_clusters.argtypes = [ctypes.c_int, ctypes.c_int, P(np.int32, flags="C"), P(np.int32, flags="C"),
                                               P(np.float64, flags="C"), P(np.int64, flags="C"), ctypes.c_double,
                                               P(np.int32, flags="C"), P(np.int32, flags="C")]
                _GC[0] = lib
            except (OSError, AttributeError):
                _GC[0] = None
    return _GC[0]


def graph_clusters(n: int, pairs: dict, thr: float = 0.5, members: list | None = None) -> list[list[int]]:
    """native/libwgclust.so when it loads (identical results), else graph_clusters_py."""
    lib = _gc_lib()
    if lib is not None and n > 0:
        E = len(pairs)
        ea = np.empty(E, np.int32); eb = np.empty(E, np.int32); es = np.empty(E, np.float64); ec = np.empty(E, np.int64)
        for k, ((a, b), p) in enumerate(pairs.items()):
            ea[k] = a; eb[k] = b
            if isinstance(p, tuple):
                es[k] = p[0]; ec[k] = p[1]
            else:
                es[k] = p; ec[k] = 1
        nodes = np.empty(n, np.int32); sizes = np.empty(n, np.int32)
        g = lib.graph_clusters(n, E, ea, eb, es, ec, float(thr), nodes, sizes)
        if g >= 0:
            out, k = [], 0
            nl = nodes.tolist()
            for sz in sizes[:g].tolist():
                grp = nl[k:k + sz]; k += sz
                out.append(grp if members is None else [w for v in grp for w in members[v]])
            return out
    return graph_clusters_py(n, pairs, thr, members)


def graph_clusters_py(n: int, pairs: dict, thr: float = 0.5, members: list | None = None) -> list[list[int]]:
    """Agglomerative clustering on a sparse graph: two clusters merge while the mean probability of
    the edges observed between them is above thr (unobserved pairs do not count: the graph is local
    by design).  pairs: {(a, b): p or (sum of p, count)} over node ids 0..n-1; members: the words
    each node stands for (default: itself)."""
    groups = {i: [i] if members is None else list(members[i]) for i in range(n)}
    adj: dict[int, dict[int, list]] = {i: {} for i in range(n)}
    for (a, b), p in pairs.items():
        if a == b:
            continue
        sp, cp = (p if isinstance(p, tuple) else (p, 1))
        for x, y in ((a, b), (b, a)):
            e = adj[x].setdefault(y, [0.0, 0])
            e[0] += sp
            e[1] += cp
    heap = []
    for a in adj:
        for b, (s, c) in adj[a].items():
            if a < b:
                heap.append((-s / c, a, b))
    heapq.heapify(heap)
    alive = set(range(n))
    while heap:
        negm, a, b = heapq.heappop(heap)
        if a not in alive or b not in alive:
            continue
        e = adj[a].get(b)
        if e is None or abs(-negm - e[0] / e[1]) > 1e-9:
            continue  # stale entry
        if -negm <= thr:
            break
        # merge b into a
        groups[a] += groups.pop(b)
        alive.discard(b)
        for y, (s, c) in adj.pop(b).items():
            if y == a:
                continue
            del adj[y][b]
            ea = adj[a].setdefault(y, [0.0, 0])
            ea[0] += s
            ea[1] += c
            ey = adj[y].setdefault(a, [0.0, 0])
            ey[0] += s
            ey[1] += c
        adj[a].pop(b, None)
        for y, (s, c) in adj[a].items():
            heapq.heappush(heap, (-s / c, min(a, y), max(a, y)))
    return [groups[g] for g in sorted(groups)]


def segment_words(boxes: np.ndarray, overlap: float = 0.5, seg_gap: float = 0.75):
    """Text lines and segments of a plain word list (no text layer structure): words chained by
    vertical overlap (at least `overlap` of the smaller height) form a line; a line is cut where the
    gap to the next word exceeds seg_gap x the line's median height (as textlines does).
    -> line [N], seg [N], pos [N], nseg [N]."""
    b = np.asarray(boxes, np.float32).reshape(-1, 4)
    n = len(b)
    line = np.full(n, -1, np.int64)
    if n == 0:
        z = np.zeros(0, np.int64)
        return z, z, z, z
    order = np.argsort((b[:, 1] + b[:, 3]) / 2, kind="stable")
    cur = [order[0]]
    lid = 0
    for i in order[1:]:
        lo, hi = b[cur, 1].min(), b[cur, 3].max()
        ov = min(hi, b[i, 3]) - max(lo, b[i, 1])
        if ov > overlap * min(hi - lo, b[i, 3] - b[i, 1]):
            cur.append(i)
        else:
            line[cur] = lid
            lid += 1
            cur = [i]
    line[cur] = lid
    seg = np.full(n, -1, np.int64)
    pos = np.zeros(n, np.int64)
    nseg = np.ones(n, np.int64)
    sid = 0
    for li in range(lid + 1):
        ids = np.nonzero(line == li)[0]
        ids = ids[np.argsort(b[ids, 0], kind="stable")]
        lh = float(_fmedian(b[ids, 3] - b[ids, 1])) if len(ids) else 1.0
        parts, cur, right = [], [ids[0]], b[ids[0], 2]
        for i in ids[1:]:
            if b[i, 0] - right > seg_gap * lh:
                parts.append(cur)
                cur = []
            cur.append(i)
            right = max(right, b[i, 2])
        parts.append(cur)
        for p in parts:
            seg[p] = sid
            pos[p] = np.arange(len(p))
            nseg[p] = len(p)
            sid += 1
    return line, seg, pos, nseg


def aggregate(pairs: dict, assign) -> dict:
    """Word-pair probabilities -> {(A, B): (sum, count)} between the groups `assign` maps words to
    (pairs within one group are dropped)."""
    out: dict = {}
    for (a, b), p in pairs.items():
        A, B = assign[a], assign[b]
        if A == B:
            continue
        key = (A, B) if A < B else (B, A)
        e = out.get(key)
        out[key] = (p, 1) if e is None else (e[0] + p, e[1] + 1)
    return out
