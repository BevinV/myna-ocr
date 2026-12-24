"""TabNet: table structure from a table's words (boxes and text), for the OCR system's tables.

Per word pair: same cell, same row, same column (a cell spanning rows or columns is in each of
them); per word: in the column header, in a projected row header (a section row), its cell spans
rows, its cell spans columns.  decode() builds cells, rows and columns from those, and html()
writes the table with rowspan / colspan and the header rows as <th>.

Words: [x0, y0, x1, y1, text] in any pixel frame (the table's words only).  The model sees each
word's box relative to the table and in units of the median word height, and its shape ("Xxxx",
"d.d", ...), never its characters: it reads layout, not language.
"""
from __future__ import annotations

import functools
import html as _html
import math
import re
import zlib

import os

import numpy as np
from .fastnp import median as _fmedian   # 11-30 night: exact, faster np.median for small 1-D inputs

from .textlines import rtl_share

SHAPE_BUCKETS = 512
N_FEAT = 18
N_PAIR = 10
NODE_HEADS = ("head", "prh", "rspan", "cspan")


# ---------------------------------------------------------------------------
# features (numpy; shared by training and inference)
# ---------------------------------------------------------------------------


def shape(t: str) -> str:
    s = re.sub(r"[A-Z]", "X", t)
    s = re.sub(r"[a-z]", "x", s)
    s = re.sub(r"[0-9]", "d", s)
    s = re.sub(r"[^\x00-\x7f]", "u", s)
    s = re.sub(r"(.)\1+", r"\1\1", s)  # runs: at most two
    return s[:10]


@functools.lru_cache(maxsize=65536)
def shape_id(t: str) -> int:
    return zlib.crc32(shape(t).encode()) % SHAPE_BUCKETS


_DASH = frozenset(("–", "-", "—", "−", "NA", "n/a", "N/A", "ND", "nd", "…", "..."))


@functools.lru_cache(maxsize=65536)
def _text_feats(t: str) -> tuple:
    n = max(len(t), 1)
    return (min(len(t), 30) / 10, sum(c.isdigit() for c in t) / n, sum(c.isalpha() for c in t) / n,
            sum(c.isupper() for c in t) / n, sum((not c.isalnum()) for c in t) / n, float(bool(_NUM.match(t))),
            float(t[:1].isupper()), float(t.endswith(":")), float("%" in t or "(" in t), float(t in _DASH))


_NUM = re.compile(r"^[\(\[]?[-+−–<>≤≥~±]?\$?\d[\d,.\s]*%?[\)\]]?[*†‡a-z]?$")


def features(words: list) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(feats [N, N_FEAT], shape ids [N], boxes in median-height units [N, 4])."""
    b = np.array([w[:4] for w in words], np.float32).reshape(-1, 4)
    x0, y0 = b[:, 0].min(), b[:, 1].min()
    W = max(float(b[:, 2].max() - x0), 1.0)
    H = max(float(b[:, 3].max() - y0), 1.0)
    h = max(float(_fmedian(b[:, 3] - b[:, 1])), 1.0)
    u = (b - np.array([x0, y0, x0, y0], np.float32)) / h
    f = np.zeros((len(words), N_FEAT), np.float32)
    f[:, 0] = (b[:, 0] - x0) / W
    f[:, 1] = (b[:, 1] - y0) / H
    f[:, 2] = (b[:, 2] - x0) / W
    f[:, 3] = (b[:, 3] - y0) / H
    f[:, 4] = (b[:, 2] - b[:, 0]) / h / 10
    f[:, 5] = (b[:, 3] - b[:, 1]) / h
    f[:, 6] = W / h / 100
    f[:, 7] = H / h / 100
    if len(words):
        f[:, 8:18] = np.array([_text_feats(str(w[4])) for w in words], np.float64)
    ids = np.array([shape_id(str(w[4])) for w in words], np.int64)
    return f, ids, u


def _lines(u: np.ndarray) -> np.ndarray:
    """Text line id per word: words chained by vertical overlap of at least half the smaller height."""
    order = np.argsort((u[:, 1] + u[:, 3]) / 2, kind="stable")
    line = np.zeros(len(u), np.int64)
    k, lo, hi = 0, u[order[0], 1], u[order[0], 3]
    for i in order[1:]:
        ov = min(hi, u[i, 3]) - max(lo, u[i, 1])
        if ov > 0.5 * min(hi - lo, u[i, 3] - u[i, 1]):
            lo, hi = min(lo, u[i, 1]), max(hi, u[i, 3])
        else:
            k += 1
            lo, hi = u[i, 1], u[i, 3]
        line[i] = k
    return line


def pair_features(u: np.ndarray) -> np.ndarray:
    """[N, N, N_PAIR] from boxes in median-height units: centre offsets, overlaps, edge offsets, edge
    gaps, same text line, and the widest whitespace between the two words along their line (the
    cell-boundary cue: -1 off the line)."""
    n = len(u)
    cx, cy = (u[:, 0] + u[:, 2]) / 2, (u[:, 1] + u[:, 3]) / 2
    dx = cx[None, :] - cx[:, None]
    dy = cy[None, :] - cy[:, None]
    ox = np.minimum(u[:, None, 2], u[None, :, 2]) - np.maximum(u[:, None, 0], u[None, :, 0])
    oy = np.minimum(u[:, None, 3], u[None, :, 3]) - np.maximum(u[:, None, 1], u[None, :, 1])
    wmin = np.minimum((u[:, 2] - u[:, 0])[:, None], (u[:, 2] - u[:, 0])[None, :]).clip(min=0.3)
    hmin = np.minimum((u[:, 3] - u[:, 1])[:, None], (u[:, 3] - u[:, 1])[None, :]).clip(min=0.3)
    line = _lines(u) if n else np.zeros(0, np.int64)
    same = line[:, None] == line[None, :]
    gapmax = np.full((n, n), -1.0, np.float32)
    for k in np.unique(line):
        ids = np.nonzero(line == k)[0]
        ids = ids[np.argsort(u[ids, 0], kind="stable")]
        m = len(ids)
        if m < 2:
            continue
        # whitespace after each word up to the next one's left edge (overlaps count as 0)
        right = np.maximum.accumulate(u[ids, 2])
        g = np.maximum(u[ids[1:], 0] - right[:-1], 0)
        # range max over gaps[a..b-1] for every a < b
        R = np.zeros((m, m), np.float32)
        for a in range(m - 1):
            R[a, a + 1:] = np.maximum.accumulate(g[a:])
        R = np.maximum(R, R.T)
        gapmax[np.ix_(ids, ids)] = R
    sl = lambda v: np.sign(v) * np.log1p(np.abs(v))  # noqa: E731
    p = np.stack([
        sl(dx),
        sl(dy),
        (ox / wmin).clip(-3, 1),
        (oy / hmin).clip(-3, 1),
        sl(u[None, :, 0] - u[:, None, 0]),  # left edges
        sl(u[None, :, 2] - u[:, None, 2]),  # right edges
        sl(-ox),  # horizontal gap (negative: overlap), median heights
        sl(-oy),  # vertical gap
        same.astype(np.float32),
        np.where(gapmax >= 0, np.log1p(np.maximum(gapmax, 0)), -1.0),
    ], -1)
    return p.astype(np.float32)


def labels(cell: list, cells: list) -> tuple[np.ndarray, np.ndarray]:
    """Pair labels [3, N, N] (same cell, row, column; -1: unknown) and node labels [N, 4]."""
    c = np.array(cell)
    C = np.array(cells, np.int64).reshape(-1, 6)
    n = len(c)
    pair = np.full((3, n, n), -1, np.float32)
    node = np.full((n, 4), -1, np.float32)
    ok = c >= 0
    if ok.any():
        cc = C[c.clip(0)]
        r0, r1, c0, c1 = cc[:, 0], cc[:, 1], cc[:, 2], cc[:, 3]
        same_cell = (c[:, None] == c[None, :])
        same_row = (np.minimum(r1[:, None], r1[None, :]) >= np.maximum(r0[:, None], r0[None, :]))
        same_col = (np.minimum(c1[:, None], c1[None, :]) >= np.maximum(c0[:, None], c0[None, :]))
        m = ok[:, None] & ok[None, :]
        pair[0][m] = same_cell[m]
        pair[1][m] = same_row[m]
        pair[2][m] = same_col[m]
        node[ok, 0] = cc[ok, 4]
        node[ok, 1] = cc[ok, 5]
        node[ok, 2] = (r1 > r0)[ok]
        node[ok, 3] = (c1 > c0)[ok]
    return pair, node


# ---------------------------------------------------------------------------
# the network
# ---------------------------------------------------------------------------


def build(d=96, layers=4, heads=4, light=False):
    import torch.nn as nn

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
            self.qkv = nn.Linear(d, 3 * d)
            self.o = nn.Linear(d, d)
            self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

        def forward(self, x, bias, mask):
            B, N, _ = x.shape
            q, k, v = self.qkv(self.n1(x)).view(B, N, 3, heads, d // heads).permute(2, 0, 3, 1, 4)
            a = (q @ k.transpose(-1, -2)) / math.sqrt(d // heads) + bias  # [B, h, N, N]
            a = a.masked_fill(~mask[:, None, None, :], -1e4).softmax(-1)
            x = x + self.o((a @ v).transpose(1, 2).reshape(B, N, d))
            return x + self.ff(self.n2(x))

    class TabNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(N_FEAT, d)
            self.shape = nn.Embedding(SHAPE_BUCKETS, d)
            self.layers = nn.ModuleList(Layer() for _ in range(layers))
            self.norm = nn.LayerNorm(d)
            self.node = nn.Linear(d, len(NODE_HEADS))
            if light:
                # one 32-wide pair embedding shared by the attention biases and the pair head (about half
                # the per-pair work of the full head)
                self.pemb = nn.Sequential(nn.Linear(N_PAIR, 32), nn.GELU())
                self.pbias = nn.Linear(32, heads * layers)
                self.pa = nn.Linear(d, 32)
                self.pb = nn.Linear(d, 32)
                self.pe = nn.Linear(32, 32)
                self.pout = nn.Sequential(nn.LayerNorm(32), nn.GELU(), nn.Linear(32, 3))
                return
            self.pair = nn.Sequential(nn.Linear(N_PAIR, 32), nn.GELU(), nn.Linear(32, heads * layers + 3))
            self.pa = nn.Linear(d, 64)
            self.pb = nn.Linear(d, 64)
            self.pe = nn.Linear(N_PAIR, 64)
            self.pout = nn.Sequential(nn.LayerNorm(64), nn.GELU(), nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 3))

        def forward(self, feats, ids, pairf, mask):
            """feats [B, N, F], ids [B, N], pairf [B, N, N, P], mask [B, N] -> pair logits [B, 3, N, N],
            node logits [B, N, 4]."""
            B, N, _ = feats.shape
            x = self.inp(feats) + self.shape(ids)
            if light:
                e = self.pemb(pairf)  # [B, N, N, 32]
                pb = self.pbias(e).permute(0, 3, 1, 2)
                for i, lay in enumerate(self.layers):
                    x = lay(x, pb[:, i * heads:(i + 1) * heads], mask)
                x = self.norm(x)
                h = self.pa(x)[:, :, None] + self.pb(x)[:, None] + self.pe(e)
                pl = self.pout(h).permute(0, 3, 1, 2)
                pl = 0.5 * (pl + pl.transpose(-1, -2))
                return pl, self.node(x)
            pb = self.pair(pairf).permute(0, 3, 1, 2)  # [B, heads*layers + 3, N, N]
            for i, lay in enumerate(self.layers):
                x = lay(x, pb[:, i * heads:(i + 1) * heads], mask)
            x = self.norm(x)
            h = self.pa(x)[:, :, None] + self.pb(x)[:, None] + self.pe(pairf)  # [B, N, N, 64]
            pl = self.pout(h).permute(0, 3, 1, 2) + pb[:, -3:]
            pl = 0.5 * (pl + pl.transpose(-1, -2))  # symmetric relations
            return pl, self.node(x)

    return TabNet()


# ---------------------------------------------------------------------------
# decoding
# ---------------------------------------------------------------------------


def _clusters(p, thr=0.5):
    """Average-link agglomerative clustering on a probability matrix: merge the pair of clusters with the highest
    mean probability (the first in row-major order on ties) while it is above thr.  Each merge recomputes only
    the rows it touches."""
    n = len(p)
    groups = [[i] for i in range(n)]
    if n < 2:
        return groups
    sums = p.astype(np.float64).copy()
    np.fill_diagonal(sums, -1)
    size = np.ones(n)
    alive = np.ones(n, bool)
    avg = sums / np.outer(size, size)
    np.fill_diagonal(avg, -1)
    bc = np.argmax(avg, axis=1)
    bv = avg[np.arange(n), bc]
    while True:
        i = int(np.argmax(bv))
        j = int(bc[i])
        if bv[i] <= thr:
            break
        groups[i] += groups[j]
        groups[j] = []
        sums[i, :] += sums[j, :]
        sums[:, i] += sums[:, j]
        sums[i, i] = -1
        size[i] += size[j]
        alive[j] = False
        # row/col i new values, row/col j dead
        row = sums[i] / (size[i] * size)
        row[~alive] = -1
        row[i] = -1
        col = sums[:, i] / (size * size[i])
        col[~alive] = -1
        col[i] = -1
        avg[i, :] = row
        avg[:, i] = col
        avg[j, :] = -1
        avg[:, j] = -1
        bv[j] = -np.inf
        # rows whose best was i or j, and row i: recompute; others: compare with the new column i entry
        redo = np.nonzero(alive & ((bc == i) | (bc == j)))[0]
        others = np.nonzero(alive & (bc != i) & (bc != j))[0]
        better = (col[others] > bv[others]) | ((col[others] == bv[others]) & (i < bc[others]))
        o = others[better]
        bc[o] = i
        bv[o] = col[o]
        for r in set(redo.tolist()) | {i}:
            c = int(np.argmax(avg[r]))
            bc[r] = c
            bv[r] = avg[r, c]
    return [g for g in groups if g]


THR = (0.5, 0.5, 0.5)   # merge thresholds: same cell, same row, same column


ROW_SPLIT = os.environ.get("MYNA_TAB_ROWSPLIT", "0") == "1"   # 12-23: two printed rows grouped as one are two


def _split_rows(cb, rows: dict, cols: dict, nrow: int):
    """A row in which most columns hold two cells, one above the other, is two rows (a header line and the first data
    line grouped as one: their cells would share a slot and be glued together)."""
    r = 0
    while r < nrow:
        ks = [k for k in rows if rows[k] == (r, r)]
        by: dict = {}
        for k in ks:
            by.setdefault(cols[k], []).append(k)
        two = [sorted(g, key=lambda k: cb[k, 1]) for g in by.values() if len(g) == 2]
        two = [g for g in two if cb[g[0], 3] <= cb[g[1], 1] + 0.15 * (cb[g[1], 3] - cb[g[1], 1])]
        if len(two) >= 2 and 2 * len(two) >= len(by):
            up, lo = max(cb[g[0], 3] for g in two), min(cb[g[1], 1] for g in two)
            h = float(_fmedian([cb[g[1], 3] - cb[g[1], 1] for g in two]))
            if up <= lo + 0.3 * h:
                y = (up + lo) / 2
                new = {}
                for k, (a, b) in rows.items():
                    if a > r:
                        new[k] = (a + 1, b + 1)
                    elif b > r or a < r:   # spans past this row
                        new[k] = (a, b + 1) if b >= r else (a, b)
                    elif cb[k, 1] < y - 0.6 * h and cb[k, 3] > y + 0.6 * h:   # stands beside both
                        new[k] = (r, r + 1)
                    else:
                        new[k] = (r, r) if (cb[k, 1] + cb[k, 3]) / 2 < y else (r + 1, r + 1)
                rows, nrow = new, nrow + 1
        r += 1
    return rows, nrow


def decode(words: list, pair: np.ndarray, node: np.ndarray, cells: list | None = None) -> dict:
    """pair [3, N, N], node [N, 4] probabilities -> {"cells": [(r0, r1, c0, c1, word ids, head, prh)],
    "nrow", "ncol"}.  cells: the word groups to use as cells (default: clusters of pair[0])."""
    b = np.array([w[:4] for w in words], np.float32).reshape(-1, 4)
    if cells is None:
        cells = _clusters(pair[0], THR[0])
    m = len(cells)
    cb = np.array([[b[g, 0].min(), b[g, 1].min(), b[g, 2].max(), b[g, 3].max()] for g in cells])

    def cell_p(k):
        out = np.zeros((m, m))
        for a in range(m):
            for c in range(a + 1, m):
                out[a, c] = out[c, a] = pair[k][np.ix_(cells[a], cells[c])].mean()
        return out

    prow, pcol = cell_p(1), cell_p(2)
    nd = np.array([node[g].mean(0) for g in cells]).reshape(-1, 4)
    rspan, cspan = nd[:, 2] > 0.5, nd[:, 3] > 0.5

    def axis(pp, span, lo, hi, thr):
        """Index ranges along one axis: clusters of the cells that do not span, ordered by
        position; a spanning cell covers the clusters it relates to (a contiguous range)."""
        base = [k for k in range(m) if not span[k]] or list(range(m))
        sub = pp[np.ix_(base, base)]
        groups = [[base[i] for i in g] for g in _clusters(sub, thr)]
        groups.sort(key=lambda g: float(_fmedian((cb[g, lo] + cb[g, hi]) / 2)))
        pos = {k: (i, i) for i, g in enumerate(groups) for k in g}
        centre = [float(_fmedian((cb[g, lo] + cb[g, hi]) / 2)) for g in groups]
        for k in range(m):
            if k in pos:
                continue
            rel = [i for i, g in enumerate(groups) if pp[k, g].mean() > 0.5]
            if not rel:  # nearest by position
                c = (cb[k, lo] + cb[k, hi]) / 2
                rel = [int(np.argmin([abs(c - x) for x in centre]))]
            pos[k] = (min(rel), max(rel))
        return pos, len(groups)

    rows, nrow = axis(prow, rspan, 1, 3, THR[1])
    cols, ncol = axis(pcol, cspan, 0, 2, THR[2])
    if ROW_SPLIT:
        rows, nrow = _split_rows(cb, rows, cols, nrow)
    out = []
    for k, g in enumerate(cells):
        r0, r1 = rows[k]
        c0, c1 = cols[k]
        out.append((r0, r1, c0, c1, g, bool(nd[k, 0] > 0.5), bool(nd[k, 1] > 0.5)))
    return {"cells": out, "nrow": nrow, "ncol": ncol}


CELL_MED_H = os.environ.get("MYNA_CELL_MED_H", "1") == "1"


def _cell_lines(lines: list) -> list:
    """12-04: a cell's lines with words hyphenated at a line break rejoined ('Führungs-' / 'punkt' -> one line);
    render.hyphen_join decides keep / drop, a lower-case continuation with no evidence drops the hyphen."""
    from .render import hyphen_join, _FIRST
    out = []
    for t in lines:
        if out and out[-1].endswith("-") and len(out[-1]) > 1 and out[-1][-2].isalpha() and t[:1].islower() and _FIRST.match(t):
            d = hyphen_join(out[-1], t)
            out[-1] = (out[-1] + t) if d == "keep" else (out[-1][:-1] + t)
        else:
            out.append(t)
    return out


def cell_text(words: list, ids: list[int], sep: str = " ") -> str:
    """A cell's words in reading order: lines top to bottom (joined with sep), words left to right (right to left
    on a Hebrew / Arabic line)."""
    ws = sorted(ids, key=lambda i: ((words[i][1] + words[i][3]) / 2, words[i][0]))
    lines: list[list[int]] = []
    # 11-29: the tolerance is half the cell's median word height (a word's own tight height made 'or' / '-' / x-height words
    # start lines of their own, so a wrapped caption cell read 'Common Service Pool / Amenity or - Inground')
    al = [words[i][3] - words[i][1] for i in ws if any(ch.isalnum() for ch in str(words[i][4]))]   # dot leaders don't count
    hm = float(_fmedian(al)) if al and CELL_MED_H else 0.0
    for i in ws:
        h = max(words[i][3] - words[i][1], hm)
        cy = (words[i][1] + words[i][3]) / 2
        if lines and abs(cy - np.mean([(words[j][1] + words[j][3]) / 2 for j in lines[-1]])) < 0.5 * h:
            lines[-1].append(i)
        else:
            lines.append([i])
    out = []
    for l in lines:
        t = " ".join(str(words[i][4]) for i in l)
        rtl = rtl_share(t) > 0.5
        out.append(" ".join(str(words[i][4]) for i in sorted(l, key=lambda i: -words[i][2] if rtl else words[i][0])))
    return sep.join(out)


SECROW = os.environ.get("MYNA_TAB_SECROW", "prh")   # 12-23 im10: "" off | geo: centred over the table | prh: the net's section-row flag | either


def _section_row(words: list, cells: list, grid: list, r: int, nrow: int, ncol: int, heads: list):
    """The only cell of a body row when it is a section title over the whole table ('Celiac Disease' centred between two
    ruled groups): it spans every column, not the one it happens to stand in.  None for any other row."""
    ks = [k for k in grid[r] if k is not None]
    if ncol < 3 or r in heads or r == 0 or r == nrow - 1 or not ks or ks[0] < 0 or any(k >= 0 for k in ks[1:]):
        return None
    k = ks[0]
    r0, r1, c0, c1, g, _, prh = cells[k]
    if r0 != r1 or not g or len(ks) != c1 - c0 + 1 or grid[r][c0] != k:   # one row, and no cell from above reaches into it
        return None
    if sum(1 for q in grid[r + 1] if q is not None and q >= 0) < 2 or not any(ch.isalpha() for i in g for ch in str(words[i][4])):
        return None
    if SECROW in ("prh", "either") and prh:
        return k
    if SECROW == "prh":
        return None
    x0, x1 = min(words[i][0] for i in g), max(words[i][2] for i in g)
    ids = [i for c in cells for i in c[4]]
    a, b = min(words[i][0] for i in ids), max(words[i][2] for i in ids)
    return k if x0 - a > 0.1 * (b - a) and abs((x0 + x1) - (a + b)) < 0.1 * (b - a) else None   # centre within 5 % of the table's


def html(words: list, st: dict) -> str:
    """The table as HTML: a grid of nrow x ncol slots, each cell at its top-left slot with its
    spans; the header rows (from the top, while most of a row's cells are header) as <th>; each printed line of
    a cell on a line of its own (<br>).  st is left as it is."""
    nrow, ncol = st["nrow"], st["ncol"]
    cells = list(st["cells"])
    grid = [[None] * ncol for _ in range(nrow)]
    cover = {}   # slot covered by a span (grid -1) -> the spanning cell
    for k, (r0, r1, c0, c1, g, head, prh) in enumerate(cells):
        if grid[r0][c0] is None:
            grid[r0][c0] = k
            for r in range(r0, r1 + 1):
                for c in range(c0, c1 + 1):
                    if (r, c) != (r0, c0) and grid[r][c] is None:
                        grid[r][c] = -1
                        cover[r, c] = k
        else:  # its slot is taken (another cell's, or inside another cell's span): its words join that cell
            j = grid[r0][c0] if grid[r0][c0] >= 0 else cover[r0, c0]
            cells[j] = (*cells[j][:4], cells[j][4] + g, *cells[j][5:])
    heads = []
    for r in range(nrow):
        ks = [k for k in grid[r] if k is not None and k >= 0]
        if ks and np.mean([cells[k][5] for k in ks]) > 0.5 and len(heads) == r:
            heads.append(r)
    out = ["<table>"]
    for r in range(nrow):
        tag = "th" if r in heads else "td"
        tds = []
        k = _section_row(words, cells, grid, r, nrow, ncol, heads) if SECROW else None
        if k is not None:
            body = "<br>".join(_html.escape(t, quote=False) for t in _cell_lines(cell_text(words, cells[k][4], "\n").split("\n")))
            out.append(f'<tr><td colspan="{ncol}">{body}</td></tr>')
            continue
        for c in range(ncol):
            k = grid[r][c]
            if k is None:
                tds.append(f"<{tag}></{tag}>")
            elif k >= 0:
                r0, r1, c0, c1, g, _, _ = cells[k]
                attr = (f' rowspan="{r1 - r0 + 1}"' if r1 > r0 else "") + (f' colspan="{c1 - c0 + 1}"' if c1 > c0 else "")
                body = "<br>".join(_html.escape(t, quote=False) for t in _cell_lines(cell_text(words, g, "\n").split("\n")))
                tds.append(f"<{tag}{attr}>{body}</{tag}>")
        out.append("<tr>" + "".join(tds) + "</tr>")
    out.append("</table>")
    return "\n".join(out)
