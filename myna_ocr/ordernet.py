"""OrderNet: a small learned reading order for a page's body blocks (MYNA_ORDER=learned, order.onnx in the models).

Input per block: its box (page-normalised and normalised to the body's extent), size in text-line units, label,
line / character counts, relative type size and its xy_cut rank (the net learns "xy_cut, with its failure modes
fixed").  Input per pair (i, j): offsets, overlaps, gaps in line units, a block spanning both between them, xy_cut's
pairwise order.  The net (a few pair-biased attention layers) gives a skew-symmetric score S[i, j] (S = -S^T),
sigmoid(S[i, j]) = P(i is read before j).  Decoding: greedy (the block most likely to come before all the rest
next), then adjacent swaps that raise the pairwise log-likelihood; ties go to the xy_cut order, so the result is
deterministic.  Right-to-left pages are mirrored first (the net sees every page left to right).

features() is shared by the trainer (train/train_order.py) and inference.
"""
from __future__ import annotations

import re

import numpy as np

LABELS = ("text", "heading", "list", "caption", "footnote", "equation", "code", "table", "form", "figure")
NF = 18 + len(LABELS) + 1 + 2  # block features
NP = 22                         # pair features
MIN_BLOCKS = 3


_CJK_NUM = {c: k + 1 for k, c in enumerate("一二三四五六七八九十")}
_ENUM = re.compile(r"^[\s【\[(（]*(?:例|第|题|问题|Example|Exercise|Question|Step|Q|Ex\.?)?\s*"
                   r"(?:(\d{1,3})|([一二三四五六七八九十]))\s*(?=[.．、:：)）】\]题章节条课部]|\s)")
_ENUM_L = re.compile(r"^[\s(（]*([A-Ha-h])\s*(?=[.．、)）])")


def enumerator(text: str):
    """(kind, value) of the enumerator a block starts with: '3.', '(2)', '例4', '五、', 'B.' -> kinds 1 (digits),
    2 (CJK numerals), 3 (letters); (0, 0) when none."""
    m = _ENUM.match(text or "")
    if m:
        return (1, int(m.group(1))) if m.group(1) else (2, _CJK_NUM[m.group(2)])
    m = _ENUM_L.match(text or "")
    return (3, ord(m.group(1).upper()) - 64) if m else (0, 0)


def _slog(v):
    return np.sign(v) * np.log1p(np.abs(v))


def features(boxes, labels, n_lines, n_chars, mean_size, W, H, unit, rtl, xyrank, splits=(), texts=None):
    """(F [N, NF], P [N, N, NP]) float32 for N blocks.  boxes [N, 4] page pixels; xyrank[i] = position of block i
    in xy_cut's order; splits: xy_cut's cuts (layout.xy_cut(splits=[])): the cut that first separates a pair, its
    axis and band width, is a pair feature; texts: each block's first characters (enumerators: '1.', '(2)', '例3')."""
    b = np.asarray(boxes, np.float64).reshape(-1, 4).copy()
    n = len(b)
    W, H, unit = float(max(W, 1)), float(max(H, 1)), float(max(unit, 1.0))
    if rtl:
        b[:, [0, 2]] = W - b[:, [2, 0]]
    b[:, 2] = np.maximum(b[:, 2], b[:, 0] + 1); b[:, 3] = np.maximum(b[:, 3], b[:, 1] + 1)
    x0, y0, x1, y1 = b.T
    w, h = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    L, R, T, B = x0.min(), x1.max(), y0.min(), y1.max()
    bw, bh = max(R - L, unit), max(B - T, unit)
    nl = np.asarray(n_lines, np.float64); nc = np.asarray(n_chars, np.float64); ms = np.asarray(mean_size, np.float64)
    rk = np.asarray(xyrank, np.float64)
    F = np.zeros((n, NF), np.float32)
    F[:, 0:8] = np.stack([x0 / W, y0 / H, x1 / W, y1 / H, cx / W, cy / H, w / W, h / H], 1)
    F[:, 8:12] = np.stack([(x0 - L) / bw, (x1 - L) / bw, (y0 - T) / bh, (y1 - T) / bh], 1)
    F[:, 12] = np.log(h / unit) / 4
    F[:, 13] = np.log(w / unit) / 4
    F[:, 14] = np.log1p(nl) / 3
    F[:, 15] = np.log1p(nc) / 6
    F[:, 16] = np.where(ms > 0, np.clip(np.log(np.maximum(ms, 1e-3) / unit), -2, 2), 0)
    F[:, 17] = rk / max(n - 1, 1)
    for i, lab in enumerate(labels):
        k = LABELS.index(lab) if lab in LABELS else len(LABELS)
        F[i, 18 + k] = 1
    en = [enumerator(t) for t in texts] if texts is not None else [(0, 0)] * n
    kind = np.array([e[0] for e in en]); val = np.array([e[1] for e in en], np.float64)
    F[:, NF - 2] = kind > 0
    F[:, NF - 1] = np.log1p(val) / 3
    # pairs (i, j): j relative to i
    P = np.zeros((n, n, NP), np.float32)
    d = lambda a: a[None, :] - a[:, None]  # noqa: E731
    P[..., 0] = d(cx) / W * 4
    P[..., 1] = d(cy) / H * 4
    P[..., 2] = d(x0) / W * 4
    P[..., 3] = d(y0) / H * 4
    mw = np.minimum(w[:, None], w[None, :]); mh = np.minimum(h[:, None], h[None, :])
    xov = (np.minimum(x1[:, None], x1[None, :]) - np.maximum(x0[:, None], x0[None, :])) / mw
    yov = (np.minimum(y1[:, None], y1[None, :]) - np.maximum(y0[:, None], y0[None, :])) / mh
    P[..., 4] = np.clip(xov, -2, 1)
    P[..., 5] = np.clip(yov, -2, 1)
    P[..., 6] = _slog((y0[None, :] - y1[:, None]) / unit) / 3     # j's top below i's bottom, line units
    P[..., 7] = _slog((x0[None, :] - x1[:, None]) / unit) / 3     # j's left right of i's right
    P[..., 8] = _slog((y1[None, :] - y0[:, None]) / unit) / 3     # j's bottom below i's top
    P[..., 9] = _slog((x1[None, :] - x0[:, None]) / unit) / 3
    # a block between them (vertically) that spans both their x ranges
    tol = unit
    ux0 = np.minimum(x0[:, None], x0[None, :]); ux1 = np.maximum(x1[:, None], x1[None, :])
    ylo = np.minimum(cy[:, None], cy[None, :]); yhi = np.maximum(cy[:, None], cy[None, :])
    sp = np.zeros((n, n), bool)
    for i in range(n):   # row by row: memory n^2, not n^3
        m = ((x0[None, :] <= ux0[i][:, None] + tol) & (x1[None, :] >= ux1[i][:, None] - tol)
             & (y0[None, :] >= ylo[i][:, None]) & (y1[None, :] <= yhi[i][:, None]))
        m[:, i] = False
        m[np.arange(n), np.arange(n)] = False
        sp[i] = m.any(1)
    idx = np.arange(n)
    P[..., 10] = sp
    P[..., 11] = xov > 0.5
    P[..., 12] = np.sign(d(rk))                                     # xy_cut reads j after i: +1
    P[..., 13] = d(rk) / max(n, 1) * 4
    P[..., 14] = (np.abs(d(rk)) == 1)
    P[..., 15] = yov > 0.5
    # the xy_cut cut separating i and j (the first made): row / column cut, band width in line units, depth
    for d_, (first, second, axis, width) in enumerate(splits):
        fi, se = np.asarray(first, np.int64), np.asarray(second, np.int64)
        m = np.zeros((n, n), bool); m[np.ix_(fi, se)] = True; m = m | m.T
        new = m & (P[..., 16] == 0) & (P[..., 17] == 0)
        P[..., 16][new] = axis == 1
        P[..., 17][new] = axis == 0
        P[..., 18][new] = np.log1p(max(width, 0.0) / unit) / 3
        P[..., 19][new] = 1.0 / (1 + d_)
    same = (kind[:, None] == kind[None, :]) & (kind[:, None] > 0)
    P[..., 20] = same & (val[None, :] == val[:, None] + 1)          # j's number follows i's (3. -> 4.)
    P[..., 21] = same * np.sign(val[None, :] - val[:, None])
    P[idx, idx] = 0
    return F, P


def decode(S: np.ndarray, xyrank) -> list[int]:
    """Block indices in reading order from skew-symmetric scores S (S[i, j] > 0: i before j)."""
    n = len(S)
    rk = np.asarray(xyrank, np.float64)
    ls = -np.logaddexp(0.0, -S.astype(np.float64))     # log sigmoid(S[i, j]) = log P(i before j)
    np.fill_diagonal(ls, 0.0)
    left = np.ones(n, bool)
    order = []
    for _ in range(n):
        sc = (ls * left[None, :]).sum(1) - 1e-6 * rk     # log P(i before every block left), xy_cut breaks ties
        sc[~left] = -np.inf
        i = int(np.argmax(sc))
        order.append(i); left[i] = False
    for _ in range(3):   # adjacent swaps that raise the pairwise likelihood
        moved = False
        for k in range(n - 1):
            a, c = order[k], order[k + 1]
            if S[c, a] > S[a, c] + 1e-6:
                order[k], order[k + 1] = c, a; moved = True
        if not moved:
            break
    return order


def refine(S: np.ndarray, start, tau: float, max_moves: int = 0) -> list[int]:
    """xy_cut's order with only the net's confident fixes: repeatedly move the contiguous run of blocks whose move
    raises the order's pairwise score the most (sum of S over the pairs it flips: S[r, b] when run block r jumps ahead
    of b), while that gain exceeds tau (logit units).  tau = inf keeps `start`; tau = 0 is a local search to a
    pairwise-optimal order.  Deterministic: ties go to the earliest (start, length, target)."""
    order = list(start)
    n = len(order)
    if n < 2:
        return order
    S = S.astype(np.float64)
    for _ in range(max_moves or 2 * n):
        T = S[np.ix_(order, order)]                       # T[a, b]: a before b in the current order scores T[a, b]
        C = np.zeros((n + 1, n + 1)); C[1:, 1:] = T.cumsum(0).cumsum(1)
        i = np.arange(n + 1)
        A, Cc, X = i[:, None, None], i[None, :, None], i[None, None, :]
        # ahead[a, c, p]: run [a, c) moves before position p < a; behind[a, c, q]: run moves after position q > c
        ahead = (C[Cc, A] - C[A, A] - C[Cc, X] + C[A, X]).astype(np.float32)
        ahead[~((X < A) & (A < Cc))] = -np.inf
        behind = (C[X, Cc] - C[Cc, Cc] - C[X, A] + C[Cc, A]).astype(np.float32)
        behind[~((A < Cc) & (Cc < X))] = -np.inf
        k1, k2 = int(np.argmax(ahead)), int(np.argmax(behind))
        g1, g2 = float(ahead.flat[k1]), float(behind.flat[k2])
        best = (tau, None)
        if g1 > best[0] + 1e-6:
            best = (g1, ("ahead",) + np.unravel_index(k1, ahead.shape))
        if g2 > best[0] + 1e-6:
            best = (g2, ("behind",) + np.unravel_index(k2, behind.shape))
        if best[1] is None:
            break
        kind, a, c, t = best[1][0], int(best[1][1]), int(best[1][2]), int(best[1][3])
        run = order[a:c]
        if kind == "ahead":
            order = order[:t] + run + order[t:a] + order[c:]
        else:
            order = order[:a] + order[c:t] + run + order[t:]
    return order


class OrderNet:
    """order.onnx: inputs F [1, N, NF], P [1, N, N, NP]; output S [1, N, N]."""

    def __init__(self, path: str, threads: int = 1, tau: float | None = None):
        import os
        from .ortsess import session
        self.sess = session(path, threads)
        # MYNA_ORDER_TAU: < 0 full decode (greedy + swaps); >= 0 xy_cut order with confident fixes only (refine)
        self.tau = float(os.environ.get("MYNA_ORDER_TAU", "0")) if tau is None else tau

    def scores(self, F, P) -> np.ndarray:
        return self.sess.run(None, {"F": F[None], "P": P[None]})[0][0]

    def __call__(self, boxes, labels, n_lines, n_chars, mean_size, W, H, unit, rtl, xyorder, splits=(), texts=None) -> list[int]:
        rank = np.empty(len(xyorder), np.int64)
        rank[np.asarray(xyorder, np.int64)] = np.arange(len(xyorder))
        F, P = features(boxes, labels, n_lines, n_chars, mean_size, W, H, unit, rtl, rank, splits, texts)
        S = self.scores(F, P)
        return decode(S, rank) if self.tau < 0 else refine(S, list(xyorder), self.tau)
