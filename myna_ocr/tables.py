"""Table structure: a table block's words -> TabNet (tabnet.py) -> cells, rows, columns -> HTML.

Words come from the block's segments (text layer word boxes, or OCR word boxes from character
positions).  A table with more than BAND words is read in bands of whole text lines (TabNet was
trained on at most 384 words, and its cost grows with the square of the count); pairs across bands
are "not related".  Piece repair: the words of one segment stay in one cell unless the segment has a
whitespace gap of at least KEEP x its height: its words then move to the cell holding most of them
(a segment is one run of text without a wide gap, so a split inside it is usually wrong).
"""
from __future__ import annotations

import numpy as np
from .fastnp import median as _fmedian   # 11-30 night: exact, faster np.median for small 1-D inputs

from . import tabnet as TN
from .document import Seg
from .ortsess import session as _ortsess

BAND = 300
KEEP = 0.7


class TableReader:
    def __init__(self, onnx_path: str, threads: int = 1):
        self.sess = _ortsess(onnx_path, threads)

    def probs(self, words: list) -> tuple[np.ndarray, np.ndarray]:
        """TabNet's pair probabilities [3, n, n] (same cell, row, column) and node probabilities [n, 4]
        (head, prh, rspan, cspan) for words [x0, y0, x1, y1, text] (bands as in __call__)."""
        n = len(words)
        pl = np.full((3, n, n), -30.0, np.float32)
        nl = np.zeros((n, 4), np.float32)
        for g in self._bands(words):
            f, ids, u = TN.features([words[i] for i in g])
            pf = TN.pair_features(u)
            a, b = self.sess.run(None, {"feats": f[None], "ids": ids[None], "pairf": pf[None], "mask": np.ones((1, len(g)), bool)})
            pl[np.ix_(range(3), g, g)] = a[0]
            nl[g] = b[0]
        return 1.0 / (1.0 + np.exp(-pl)), 1.0 / (1.0 + np.exp(-nl))

    def __call__(self, segs: list[Seg]) -> str | None:
        words, wseg = [], []
        for k, s in enumerate(segs):
            for wb, wt in s.words:
                if str(wt).strip():
                    words.append([float(v) for v in wb[:4]] + [str(wt)])
                    wseg.append(k)
        if len(words) < 2:
            return None
        P, node = self.probs(words)
        cells = TN._clusters(P[0], TN.THR[0])
        if KEEP > 0:
            cells = self._keep_pieces(cells, words, wseg)
        st = TN.decode(words, P, node, cells=cells)
        return TN.html(words, st)

    @staticmethod
    def _bands(words: list) -> list[list[int]]:
        if len(words) <= BAND:
            return [list(range(len(words)))]
        yc = np.array([(w[1] + w[3]) / 2 for w in words])
        hh = max(float(_fmedian([w[3] - w[1] for w in words])), 1.0)
        groups, cur, last = [], [], None
        for i in np.argsort(yc, kind="stable"):
            if (last is None or yc[i] - last > 0.5 * hh) and len(cur) >= BAND:
                groups.append(cur)
                cur = []
            cur.append(int(i))
            last = yc[i]
        groups.append(cur)
        return groups

    @staticmethod
    def _keep_pieces(cells: list[list[int]], words: list, wseg: list) -> list[list[int]]:
        """A segment whose words fall in several cells, with no gap of KEEP x its height or more
        between them, moves all its words to the cell holding most of them."""
        own = {i: k for k, g in enumerate(cells) for i in g}
        cells = [list(g) for g in cells]
        by: dict[int, list[int]] = {}
        for i, k in enumerate(wseg):
            by.setdefault(k, []).append(i)
        for k in sorted(by):
            ids = sorted(by[k], key=lambda i: words[i][0])
            if len({own[i] for i in ids}) < 2:
                continue
            h = max(words[ids[0]][3] - words[ids[0]][1], 1.0)
            gaps = [words[b][0] - words[a][2] for a, b in zip(ids, ids[1:])]
            if max(gaps) >= KEEP * h:
                continue
            cnt: dict[int, int] = {}
            for i in ids:
                cnt[own[i]] = cnt.get(own[i], 0) + 1
            tgt = max(cnt, key=cnt.get)
            for i in ids:
                if own[i] != tgt:
                    cells[own[i]].remove(i)
                    cells[tgt].append(i)
                    own[i] = tgt
        return [g for g in cells if g]
