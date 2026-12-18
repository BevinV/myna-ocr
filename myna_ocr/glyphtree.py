"""GlyphTree: math from a PDF's own glyphs.  A graph network over a block's glyphs and thin rules
predicts, for every node, its relation to a parent node (a symbol layout tree), the parent among its
candidate neighbours, the symbol it stands for and its letter variant; LaTeX follows from the tree
(mathtree.decode).  No pixels: the text layer's characters, fonts and positions, and the rules
(fraction bars, radical bars, overlines) drawn as paths.

Nodes: [char, font, flags, size, x0, y0, x1, y1, ox, oy, is_rule] in drawing order (glyphs, then rules).
Candidates of a node (K slots): the K_NEAR nearest by box gap and the K_LEFT nearest to its left whose
vertical extent overlaps its own; the parent pointer scores those slots plus "none".

Relations (mathtree.REL): TEXT, START, NEXT, SUP, SUB, NUM, DEN, IN, IDX, ACC, PIECE.
"""
from __future__ import annotations

import math
import re
import unicodedata
import zlib

import os

import numpy as np
from .fastnp import median as _fmedian   # 11-30 night: exact, faster np.median for small 1-D inputs

K_NEAR, K_LEFT = 16, 8
K = K_NEAR + K_LEFT
N_FEAT = 40
N_EDGE = 18
FONT_BUCKETS = 512
N_REL = 11
N_VAR = 4
UNK, PAD_SYM = 1, 0  # symbol / char vocabulary: 0 pad, 1 unknown, 2.. entries

_FONT_FLAGS = [  # (pattern on the font name, feature)
    r"(?i)(cmmi|mathitalic|math-?it|mi$|-mi\b|txmi|pxmi|mathi\b|math-letters-italic|ital|\bit\b|-it$)",
    r"(?i)(cmsy|mathsymbols|sy$|txsy|pxsy|symbol|math-symbols|\bsy\b|stixtwomath|mathsy)",
    r"(?i)(cmex|ex$|extension|txex|pxex|largesymbols|math-extension)",
    r"(?i)(msbm|bbold|dsrom|doublestroke|\bbb\b|blackboard|bbm)",
    r"(?i)(eufm|frak|fraktur|yfrak)",
    r"(?i)(rsfs|script|eusm|calligra|mathcal|cal\b)",
    r"(?i)(bold|bx|-bd|black|heavy|semibold)",
    r"(?i)(sans|cmss|ss\d|helvet|arial)",
    r"(?i)(cmtt|mono|courier|\btt\b)",
    r"(?i)(cmr\d|roman|-regu|regular|serif|times|termes|nimbus|pagella|utopia)",
    r"(?i)(msam|amsa)",
    r"(?i)(math)",
]
_FONT_RE = [re.compile(p) for p in _FONT_FLAGS]


def font_family(name: str) -> str:
    """A font's name without its design size digits: CMMI10 -> CMMI, LMMathItalic10-Regular ->
    LMMathItalic-Regular."""
    return re.sub(r"\d+", "", name or "")


def font_bucket(name: str) -> int:
    return 2 + zlib.crc32(font_family(name).encode()) % (FONT_BUCKETS - 2) if name else 1


def _char_feats(c: str) -> list[float]:
    if not c:
        return [0.0] * 10
    o = ord(c[0])
    cat = unicodedata.category(c[0])
    return [float(c.isalpha()), float(c.isdigit()), float(c.isupper()), float(0x370 <= o <= 0x3FF or 0x1D6A8 <= o <= 0x1D7CB),
            float(cat == "Sm"), float(cat.startswith("P")), float(cat in ("Mn", "Me")), float(cat.startswith("S") and cat != "Sm"),
            float(o >= 0x1D400 and o <= 0x1D7FF), float(c in "()[]{}|‖⟨⟩⌈⌉⌊⌋⎛⎜⎝⎞⎟⎠⎡⎢⎣⎤⎥⎦⎧⎨⎩⎪⎫⎬⎭")]


def node_arrays(nodes: list) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """-> boxes [N, 4], origin y [N] (NaN none), size [N], is_rule [N]."""
    b = np.array([[nd[4], nd[5], nd[6], nd[7]] for nd in nodes], np.float32).reshape(-1, 4)
    oy = np.array([np.nan if nd[9] is None else nd[9] for nd in nodes], np.float32)
    sz = np.array([nd[3] or 0.0 for nd in nodes], np.float32)
    rule = np.array([nd[10] for nd in nodes], bool)
    return b, oy, sz, rule


def prepare(nodes: list, vocab: dict):
    """Model inputs for one block: feats [N, N_FEAT], char ids [N], font ids [N], nb [N, K],
    nbm [N, K], ef [N, K, N_EDGE]."""
    n = len(nodes)
    b, oy, sz, rule = node_arrays(nodes)
    glyph_sz = sz[~rule & (sz > 0)]
    unit = float(_fmedian(glyph_sz)) if len(glyph_sz) else 10.0
    unit = max(unit, 1.0)
    s = np.where(sz > 0, sz, unit).astype(np.float32)
    w, h = (b[:, 2] - b[:, 0]), (b[:, 3] - b[:, 1])
    oyf = np.where(np.isnan(oy), b[:, 3], oy)
    f = np.zeros((n, N_FEAT), np.float32)
    f[:, 0] = np.log(s / unit)
    f[:, 1] = w / s
    f[:, 2] = h / s
    f[:, 3] = (oyf - b[:, 1]) / s      # glyph top above the baseline
    f[:, 4] = (b[:, 3] - oyf) / s      # glyph bottom below the baseline
    f[:, 5] = rule
    f[:, 6] = np.isnan(oy)
    f[:, 7] = np.log1p(w / unit) * rule
    x0, y0 = b[:, 0].min() if n else 0.0, b[:, 1].min() if n else 0.0
    f[:, 8] = (b[:, 0] - x0) / (40 * unit)
    f[:, 9] = (b[:, 1] - y0) / (40 * unit)
    # 2026-11-23 speed: a block's glyphs share a few fonts, flag sets and characters: each row computed once
    fr, flr, cr, fb = {}, {}, {}, {}
    for i, nd in enumerate(nodes):
        name = nd[1] or ""
        row = fr.get(name)
        if row is None:
            row = fr[name] = [1.0 if r.search(name) else 0.0 for r in _FONT_RE]
        f[i, 10:22] = row
        fl = int(nd[2] or 0)
        row = flr.get(fl)
        if row is None:
            row = flr[fl] = [(fl >> k) & 1 for k in (0, 1, 2, 3, 5, 6, 16, 17)]
        f[i, 22:30] = row
        row = cr.get(nd[0])
        if row is None:
            row = cr[nd[0]] = _char_feats(nd[0])
        f[i, 30:40] = row
    ids = np.array([vocab.get(nd[0], UNK) if not nd[10] else vocab.get("<rule>", UNK) for nd in nodes], np.int64)
    fonts = np.array([(fb[nd[1]] if nd[1] in fb else fb.setdefault(nd[1], font_bucket(nd[1]))) if not nd[10] else 0
                      for nd in nodes], np.int64)
    nb, nbm, kind = neighbours(b, h)
    ef = edge_features(b, oyf, s, rule, nb, nbm, kind)
    return f, ids, fonts, nb, nbm, ef


_GTNB = []


def neighbours(b: np.ndarray, h: np.ndarray):
    """[N, K] candidate ids (padding: the node itself, masked), mask, kind [N, K, 2].  2026-11-30: native/libgtnb.so when it loads (the
    same float32 distances; ties to the lower index, where NumPy's argpartition chooses by its selection algorithm), else NumPy."""
    if not _GTNB:
        lib = None
        f = os.path.join(os.path.dirname(__file__), "native", "libgtnb.so")
        if os.environ.get("MYNA_NO_NATIVE", "0") in ("", "0") and os.path.exists(f):
            try:
                import ctypes
                lib = ctypes.CDLL(f); P = np.ctypeslib.ndpointer
                lib.gt_neighbours.restype = ctypes.c_int
                lib.gt_neighbours.argtypes = [P(np.float32, flags="C"), P(np.float32, flags="C"), ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                              ctypes.c_int, P(np.int64, flags="C"), P(np.uint8, flags="C"), P(np.float32, flags="C")]
            except (OSError, AttributeError):
                lib = None
        _GTNB.append(lib)
    if _GTNB[0] is not None and b.dtype == np.float32 and h.dtype == np.float32:
        n = len(b)
        nb = np.zeros((n, K), np.int64); m = np.zeros((n, K), np.uint8); kind = np.zeros((n, K, 2), np.float32)
        if _GTNB[0].gt_neighbours(np.ascontiguousarray(b), np.ascontiguousarray(h), n, K, K_NEAR, K_LEFT, nb, m, kind) == 0:
            return nb, m.astype(bool), kind
    return _neighbours_np(b, h)


def _neighbours_np(b: np.ndarray, h: np.ndarray):
    """[N, K] candidate ids (padding: the node itself, masked), mask, kind [N, K, 2]."""
    n = len(b)
    nb = np.tile(np.arange(n)[:, None], (1, K)).astype(np.int64)
    nbm = np.zeros((n, K), bool)
    kind = np.zeros((n, K, 2), np.float32)
    if n <= 1:
        return nb, nbm, kind
    CH = 512
    hh = np.maximum(h, 0.5)
    for r0 in range(0, n, CH):
        idx = np.arange(r0, min(n, r0 + CH))
        R = len(idx)
        bi = b[idx]
        gx = np.maximum(0, np.maximum(b[None, :, 0] - bi[:, None, 2], bi[:, None, 0] - b[None, :, 2]))
        gy = np.maximum(0, np.maximum(b[None, :, 1] - bi[:, None, 3], bi[:, None, 1] - b[None, :, 3]))
        d_near = np.hypot(gx, gy) + 0.001 * np.abs(b[None, :, 0] - bi[:, None, 0])
        voverlap = (np.minimum(b[None, :, 3], bi[:, None, 3]) - np.maximum(b[None, :, 1], bi[:, None, 1])) > -0.1 * hh[idx, None]
        left = b[None, :, 0] < bi[:, None, 0]
        d_left = np.where(voverlap & left, np.maximum(0, bi[:, None, 0] - b[None, :, 2]), np.inf)
        sel = np.zeros((R, n, 2), bool)
        for kk, (dist, take) in enumerate(((d_near, K_NEAR), (d_left, K_LEFT))):
            dist = dist.copy()
            dist[np.arange(R), idx] = np.inf
            m = min(take, n - 1)
            cand = np.argpartition(dist, m - 1, axis=1)[:, :m]
            ok = np.isfinite(np.take_along_axis(dist, cand, 1))
            rr = np.repeat(np.arange(R)[:, None], m, 1)
            sel[rr[ok], cand[ok], kk] = True
        anyk = sel.any(2)
        rows, cols = np.nonzero(anyk)
        start = np.searchsorted(rows, np.arange(R))
        slot = np.arange(len(rows)) - start[rows]
        keep = slot < K
        rows, cols, slot = rows[keep], cols[keep], slot[keep]
        gi = idx[rows]
        nb[gi, slot] = cols
        nbm[gi, slot] = True
        kind[gi, slot] = sel[rows, cols]
    return nb, nbm, kind


def edge_features(b, oy, s, rule, nb, nbm, kind):
    n = len(b)
    i = np.repeat(np.arange(n), K).reshape(n, K)
    j = nb
    u = s[i]
    sl = lambda v: np.sign(v) * np.log1p(np.abs(v))  # noqa: E731
    bi, bj = b[i], b[j]
    cyi, cyj = (bi[..., 1] + bi[..., 3]) / 2, (bj[..., 1] + bj[..., 3]) / 2
    cxi, cxj = (bi[..., 0] + bi[..., 2]) / 2, (bj[..., 0] + bj[..., 2]) / 2
    wmin = np.minimum(bi[..., 2] - bi[..., 0], bj[..., 2] - bj[..., 0]).clip(min=0.3)
    hmin = np.minimum(bi[..., 3] - bi[..., 1], bj[..., 3] - bj[..., 1]).clip(min=0.3)
    ox = np.minimum(bi[..., 2], bj[..., 2]) - np.maximum(bi[..., 0], bj[..., 0])
    oyv = np.minimum(bi[..., 3], bj[..., 3]) - np.maximum(bi[..., 1], bj[..., 1])
    ef = np.zeros((n, K, N_EDGE), np.float32)
    ef[..., 0] = sl((bj[..., 0] - bi[..., 0]) / u)
    ef[..., 1] = sl((bj[..., 2] - bi[..., 2]) / u)
    ef[..., 2] = sl((bi[..., 0] - bj[..., 2]) / u)      # gap from j's right edge to i's left edge
    ef[..., 3] = sl((cxj - cxi) / u)
    ef[..., 4] = sl((cyj - cyi) / u)
    ef[..., 5] = sl((oy[j] - oy[i]) / u)
    ef[..., 6] = sl((bj[..., 1] - bi[..., 1]) / u)
    ef[..., 7] = sl((bj[..., 3] - bi[..., 3]) / u)
    ef[..., 8] = np.log(s[j] / s[i])
    ef[..., 9] = (ox / wmin).clip(-3, 1)
    ef[..., 10] = (oyv / hmin).clip(-3, 1)
    ef[..., 11] = rule[j]
    ef[..., 12:14] = kind
    d = (j - i).astype(np.float32)
    ef[..., 14] = sl(d)                                  # drawing order distance
    ef[..., 15] = d == -1
    ef[..., 16] = d == 1
    ef[..., 17] = sl((bj[..., 0] - bi[..., 2]) / u)      # gap from i's right edge to j's left edge
    ef[~nbm] = 0.0
    return ef


# ---------------------------------------------------------------------------
# the network (torch only here)
# ---------------------------------------------------------------------------


def build(n_vocab: int, d: int = 96, layers: int = 4, heads: int = 4, latent: int = 8):
    import torch
    import torch.nn as nn

    dh = d // heads

    def gather(x, nb):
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
            a = (q * kv[:, :, :, 0]).sum(-1) / math.sqrt(dh) + bias
            a = a.masked_fill(~nbm[..., None], -1e4).softmax(2)
            out = (a[..., None] * kv[:, :, :, 1]).sum(2).reshape(B, N, d)
            return x + self.o(out)

    class Cross(nn.Module):
        def __init__(self):
            super().__init__()
            self.q, self.kv, self.o = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)

        def forward(self, xq, xkv, kmask=None):
            B, Nq, _ = xq.shape
            q = self.q(xq).view(B, Nq, heads, dh).transpose(1, 2)
            kv = self.kv(xkv).view(B, xkv.shape[1], 2, heads, dh).permute(2, 0, 3, 1, 4)
            a = (q @ kv[0].transpose(-1, -2)) / math.sqrt(dh)
            if kmask is not None:
                a = a.masked_fill(~kmask[:, None, None, :], -1e4)
            out = (a.softmax(-1) @ kv[1]).transpose(1, 2).reshape(B, Nq, d)
            return self.o(out)

    class Global(nn.Module):
        def __init__(self):
            super().__init__()
            self.z = nn.Parameter(torch.randn(latent, d) * 0.02)
            self.nx, self.nz = nn.LayerNorm(d), nn.LayerNorm(d)
            self.read, self.back = Cross(), Cross()

        def forward(self, x, mask):
            hx = self.nx(x)
            z = self.z[None].expand(x.shape[0], -1, -1)
            z = z + self.read(z, hx, mask)
            return x + self.back(hx, self.nz(z))

    class FF(nn.Module):
        def __init__(self):
            super().__init__()
            self.n = nn.LayerNorm(d)
            self.f = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

        def forward(self, x):
            return x + self.f(self.n(x))

    class GlyphTree(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(N_FEAT, d)
            self.char = nn.Embedding(n_vocab, d)
            self.font = nn.Embedding(FONT_BUCKETS, d)
            self.eemb = nn.Sequential(nn.Linear(N_EDGE, 32), nn.GELU())
            self.ebias = nn.Linear(32, heads * layers)
            self.local = nn.ModuleList(Local() for _ in range(layers))
            self.glob = nn.ModuleDict({str(i): Global() for i in range(layers) if i % 2 == 1})
            self.ff = nn.ModuleList(FF() for _ in range(layers))
            self.norm = nn.LayerNorm(d)
            self.rel = nn.Linear(d, N_REL)
            self.var = nn.Linear(d, N_VAR)
            self.symp = nn.Linear(d, d)         # symbol logits: tied to the character embedding
            self.symb = nn.Parameter(torch.zeros(n_vocab))
            self.pa, self.pb, self.pe = nn.Linear(d, 48), nn.Linear(d, 48), nn.Linear(32, 48)
            self.pout = nn.Sequential(nn.LayerNorm(48), nn.GELU(), nn.Linear(48, 1))
            self.pnone = nn.Linear(d, 1)

        def forward(self, feats, ids, fonts, nb, nbm, ef, mask):
            """-> rel logits [B, N, 11], parent logits [B, N, K + 1] (last: none), variant [B, N, 4],
            symbol logits [B, N, V]."""
            x = self.inp(feats) + self.char(ids) + self.font(fonts)
            e = self.eemb(ef)
            bias = self.ebias(e)
            for i in range(len(self.local)):
                x = self.local[i](x, nb, nbm, bias[..., i * heads:(i + 1) * heads])
                if str(i) in self.glob:
                    x = self.glob[str(i)](x, mask)
                x = self.ff[i](x)
            x = self.norm(x)
            h = self.pa(x)[:, :, None] + gather(self.pb(x), nb) + self.pe(e)
            pl = self.pout(h)[..., 0].masked_fill(~nbm, -1e4)
            parent = torch.cat([pl, self.pnone(x)], -1)
            sym = self.symp(x) @ self.char.weight.t() + self.symb
            return self.rel(x), parent, self.var(x), sym

    return GlyphTree()
