"""Page structure from WordGraph: blocks (layout) and, for table blocks, cells / rows / columns.

Layout: every word of the page goes through WordGraph once.  Blocks are clusters over the
same-block edges, starting from segments (the words of one segment always share a block); a block's
class is its words' summed class probabilities' argmax (Picture excluded: words alone do not make a
picture).  A block's segments are put in reading order by xy_cut, so a block spanning columns is
read column by column.

Tables: a table block's words go through WordGraph again on their own (the block's box as the
frame; wordgraph_tab.onnx when present, else the page model), as its table outputs were trained.
TabNet's probabilities (tab.onnx) are blended in with weight TAB_ENS.  Cells are clusters over
same-cell edges starting from segment pieces (a segment's words between whitespace gaps of KEEP x
height or more: a run of text without a wide gap is one cell's).  Rows and columns: the cells that do
not span are clustered over the same-row / same-column links between cells (mean over the word edges
between them), ordered by position; a spanning cell covers the rows / columns it links to (mean link
above 0.5), or the nearest one.  Overlapping column (and row) claims are resolved, and adjacent
columns that never clash are merged.  HTML: tabnet.html (header rows as <th>, spans as rowspan /
colspan).
"""
from __future__ import annotations

import os

import numpy as np
from .onnxlora import exists as _lora_exists
from .fastnp import median as _fmedian   # 11-30 night: exact, faster np.median for small 1-D inputs

from . import tabnet as TN
from . import wordgraph as WG
from .document import Block, Seg, union
from .layout import rtl_text, segs_in_order, xy_cut
from .ortsess import session as _ortsess

KEEP = 0.7                # a segment piece ends at a whitespace gap of this x the word height
MAX_WORDS = 2048          # a page with more words is read in bands of whole lines
TAB_BAND = 384            # ... and a table with more words than this
TAB_ENS = 0.4             # TabNet's weight in the blend with WordGraph's table probabilities
SPANR = 0.6               # a cell spans rows when its "spans rows" probability exceeds this
SPANC = 0.5               # ... columns when its "spans columns" probability exceeds this
_PIC = WG.CLASSES.index("Picture")


TAB_EAGER = os.environ.get("MYNA_TAB_EAGER", "1") == "1"
_TAB_SESS: dict = {}


class Structure:
    """WordGraph layout and table structure.  `tab_ens`: a tables.TableReader whose probabilities are
    blended into the table pass (None: WordGraph alone)."""

    def __init__(self, onnx_path: str, threads: int = 1, tab_ens=None):
        self.threads = threads
        self.sess = _ortsess(onnx_path, threads)
        shp = {i.name: i.shape for i in self.sess.get_inputs()}
        self.nf, self.ne = int(shp["feats"][-1]), int(shp["ef"][-1])   # older models: fewer inputs
        self.uses_rules = self.nf > WG.N_FEAT_V1   # models trained with ruling lines take them
        # the table pass's own WordGraph, loaded on the first table
        tp = os.path.join(os.path.dirname(onnx_path), "wordgraph_tab.onnx")
        self._tab_path = tp if _lora_exists(tp) else ""
        self._tab = None
        self.tab_ens = tab_ens
        if self._tab_path and TAB_EAGER:   # 11-29 speed: loaded with the converter, not inside the first page with a table
            self._table_session()

    def _table_session(self):
        """(session, n features, n edge features) of the table pass's own WordGraph (one per file and thread count)."""
        if self._tab is None:
            key = (self._tab_path, self.threads)
            if key not in _TAB_SESS:
                sess = _ortsess(self._tab_path, self.threads)
                shp = {i.name: i.shape for i in sess.get_inputs()}
                _TAB_SESS[key] = (sess, int(shp["feats"][-1]), int(shp["ef"][-1]), max(int(shp["nb"][-1]) - WG.K, 0))
            self._tab = _TAB_SESS[key]
        return self._tab

    def _run(self, words: list[dict], W: float, H: float, rules=None, table_pass: bool = False):
        sess, nf, ne, k_next = self.sess, self.nf, self.ne, 0
        if table_pass and self._tab_path:
            sess, nf, ne, k_next = self._table_session()
        f, ids, nb, nbm, ef = WG.prepare(words, W, H, rules if self.uses_rules else None, k_next)
        f, ef = np.ascontiguousarray(f[:, :nf]), np.ascontiguousarray(ef[..., :ne])
        cl, tb, el = sess.run(None, {"feats": f[None], "ids": ids[None], "nb": nb[None], "nbm": nbm[None],
                                     "ef": ef[None], "mask": np.ones((1, len(words)), bool)})
        e = np.exp(cl[0] - cl[0].max(-1, keepdims=True))
        return e / e.sum(-1, keepdims=True), 1.0 / (1.0 + np.exp(-tb[0])), el[0], nb, nbm

    # ------------------------------------------------------------------ layout
    def blocks(self, segs: list[Seg], W: int, H: int, rules=None) -> list[Block]:
        """Layout blocks of a page's segments.  rules: (hr, vr) ruling lines in page px (rules.find_rules),
        used by models trained with them."""
        words, wseg = _words(segs)
        if not words:
            return []
        n = len(words)
        cls = np.zeros((n, len(WG.CLASSES)), np.float32)
        # 11-30 night: word pairs, segment pairs and the clustering on arrays (the same pairs in the same order, the same
        # float64 sums) instead of three dicts
        PA, PB, PV = [], [], []
        for g in _bands(words, MAX_WORDS):
            c, _, el, nb, nbm = self._run([words[i] for i in g], W, H, rules)
            cls[g] = c
            a_, b_, p_ = WG.edge_probs_arr(nb, nbm, el, 0)
            ga = np.asarray(g, np.int64)
            PA.append(ga[a_]); PB.append(ga[b_]); PV.append(p_)
        ws = np.asarray(wseg, np.int64)
        SA, SB, SS, SC = WG.aggregate_arr(np.concatenate(PA), np.concatenate(PB), np.concatenate(PV), ws)
        segs_with_words = sorted(set(wseg))
        idx = {s: k for k, s in enumerate(segs_with_words)}
        sw = np.asarray(segs_with_words, np.int64)
        groups = WG.graph_clusters_arr(len(segs_with_words), np.searchsorted(sw, SA), np.searchsorted(sw, SB), SS, SC)
        seg_cls = np.zeros((len(segs), len(WG.CLASSES)), np.float32)
        np.add.at(seg_cls, np.array(wseg), cls)
        for s_ in segs_with_words:   # 11-29: each segment's own label, for nested blocks (a section heading inside a form table)
            q = seg_cls[s_].copy(); q[_PIC] = -1.0
            segs[s_].wg = WG.TO_LABEL[WG.CLASSES[int(np.argmax(q))]]
        out = []
        for g in groups:
            sids = _in_order(segs, [segs_with_words[k] for k in g])  # clusters come unordered
            p = seg_cls[sids].sum(0)
            p[_PIC] = -1.0   # words alone don't make a picture: take the best other class
            name = WG.CLASSES[int(np.argmax(p))]
            out.append(Block(WG.TO_LABEL[name], sids, union([segs[i].box for i in sids])))
        # segments without words (none in practice) become text blocks of their own
        for i, s in enumerate(segs):
            if i not in idx and s.text.strip():
                out.append(Block("text", [i], s.box.copy()))
        return out

    # ------------------------------------------------------------------ tables
    def table_html(self, segs: list[Seg]) -> str | None:
        """HTML of a table block's segments, or None when it has fewer than two words."""
        words, wseg = _words(segs, table=True)
        if len(words) < 2:
            return None
        b = np.array([w["box"] for w in words], np.float32)
        x0, y0 = float(b[:, 0].min()), float(b[:, 1].min())
        for w in words:
            w["box"] = [w["box"][0] - x0, w["box"][1] - y0, w["box"][2] - x0, w["box"][3] - y0]
            if w.get("loose") is not None:
                w["loose"] = [w["loose"][0] - x0, w["loose"][1] - y0, w["loose"][2] - x0, w["loose"][3] - y0]
        W = max(float(b[:, 2].max()) - x0, 1.0)
        H = max(float(b[:, 3].max()) - y0, 1.0)
        n = len(words)
        mw = _model_words(words)
        tab = np.zeros((n, 4), np.float32)
        # 12-01 night: the three heads' word pairs on arrays (the same pairs in dict order, the same float64 values)
        HA, HB, HV = [[], [], []], [[], [], []], [[], [], []]
        for g in _bands(words, TAB_BAND):
            _, t, el, nb, nbm = self._run([mw[i] for i in g], W, H, table_pass=True)
            tab[g] = t
            ga = np.asarray(g, np.int64)
            for h_, hd in enumerate((1, 2, 3)):
                a_, b_, p_ = WG.edge_probs_arr(nb, nbm, el, hd)
                HA[h_].append(ga[a_]); HB[h_].append(ga[b_]); HV[h_].append(p_)
        HA, HB, HV = ([np.concatenate(x) for x in X] for X in (HA, HB, HV))
        if self.tab_ens is not None:   # blend TabNet's probabilities in ((1 - e) * p + e * float(Pt), element by element)
            Pt, Nt = self.tab_ens.probs([[*w["box"], w["text"]] for w in mw])
            for k in range(3):
                HV[k] = (1 - TAB_ENS) * HV[k] + TAB_ENS * np.asarray(Pt[k, HA[k], HB[k]], np.float64)
            tab = (1 - TAB_ENS) * tab + TAB_ENS * Nt
        # cells: clusters over same-cell edges, from segment pieces
        piece = _pieces(words, wseg)
        npc = max(piece) + 1
        members = [[] for _ in range(npc)]
        for i, k in enumerate(piece):
            members[k].append(i)
        ca, cb_, cs, cc = WG.aggregate_arr(HA[0], HB[0], HV[0], np.asarray(piece, np.int64))
        cells = WG.graph_clusters_arr(npc, ca, cb_, cs, cc, 0.5, members)
        cells = [sorted(c) for c in cells if c]
        cid = np.empty(n, np.int64)
        for k, c in enumerate(cells):
            cid[c] = k
        m = len(cells)
        cb = np.array([[b[c, 0].min(), b[c, 1].min(), b[c, 2].max(), b[c, 3].max()] for c in cells], np.float32)
        flags = np.array([tab[c].mean(0) for c in cells], np.float32).reshape(-1, 4)
        row_l, col_l = ({(x, y): (sv, cv) for x, y, sv, cv in zip(*(v.tolist() for v in WG.aggregate_arr(HA[k], HB[k], HV[k], cid)))}
                        for k in (1, 2))
        rows, nrow = _axis(m, row_l, flags[:, 2] > SPANR, (cb[:, 1] + cb[:, 3]) / 2)
        cols, ncol = _axis(m, col_l, flags[:, 3] > SPANC, (cb[:, 0] + cb[:, 2]) / 2)
        cols = _resolve_overlaps(m, rows, cols, cb, 0)
        rows = _resolve_overlaps(m, cols, rows, cb, 1)
        if TN.ROW_SPLIT:
            rows, nrow = TN._split_rows(cb, rows, cols, nrow)
        st = {"cells": [(rows[k][0], rows[k][1], cols[k][0], cols[k][1], cells[k], bool(flags[k, 0] > 0.5),
                         bool(flags[k, 1] > 0.5)) for k in range(m)], "nrow": nrow, "ncol": ncol}
        tw = [[*w["box"], w["text"]] for w in words]
        st = _merge_complementary(st, cb, [bool(TN.cell_text(tw, c).strip()) for c in cells])
        return TN.html(tw, st)


def _merge_complementary(st: dict, cb: np.ndarray, has_text: list) -> dict:
    """Adjacent columns that never show text of two different cells in one row, and whose x extents (their
    one-column cells) overlap or one of which is empty, are one column: a column's values split into two
    interleaved clusters (some rows one slot off, leaving near-empty phantom columns), or a heading set off
    its values."""
    cells = [list(x) for x in st["cells"]]
    ncol = st["ncol"]

    def shows(c):   # row -> cell index, for rows where column c shows a cell's text
        out = {}
        for k, x in enumerate(cells):
            if has_text[k] and x[2] <= c <= x[3]:
                for r in range(x[0], x[1] + 1):
                    out[r] = k
        return out

    def extent(c):
        xs = [k for k, x in enumerate(cells) if x[2] == x[3] == c and has_text[k]]
        return (float(cb[xs, 0].min()), float(cb[xs, 2].max())) if xs else None

    c = 0
    while c < ncol - 1:
        a, b = shows(c), shows(c + 1)
        clash = any(r in b and b[r] != a[r] for r in a)
        own_a = sum(1 for r in a if a[r] not in b.values())
        own_b = sum(1 for r in b if b[r] not in a.values())
        ok = not clash and (min(own_a, own_b) >= 1 or not a or not b)
        if ok and a and b:
            ea, eb = extent(c), extent(c + 1)
            ok = ea is None or eb is None or min(ea[1], eb[1]) > max(ea[0], eb[0])
        if ok:
            for x in cells:
                x[2] = x[2] if x[2] <= c else x[2] - 1
                x[3] = x[3] if x[3] <= c else x[3] - 1
            ncol -= 1
            continue
        c += 1
    return {**st, "cells": [tuple(x) for x in cells], "ncol": ncol}


def _resolve_overlaps(m: int, rows: dict, cols: dict, cb: np.ndarray, axis: int) -> dict:
    """Cells sharing a row whose column ranges overlap (two spanning headings both claiming the column between
    them): each contested column goes to the cell whose centre is nearer the column's centre (the median
    centre of the one-column cells in it).  axis 0: columns within rows; 1: rows within columns."""
    lo, hi = (0, 2) if axis == 0 else (1, 3)
    ctr = (cb[:, lo] + cb[:, hi]) / 2
    single = {}
    for k in range(m):
        if cols[k][0] == cols[k][1]:
            single.setdefault(cols[k][0], []).append(float(ctr[k]))
    cc = {c: float(_fmedian(v)) for c, v in single.items()}
    out = dict(cols)
    for k in range(m):
        for j in range(k + 1, m):
            if rows[k][1] < rows[j][0] or rows[j][1] < rows[k][0]:
                continue                                       # not in a common row
            a0, a1 = out[k]; b0, b1 = out[j]
            if a1 < b0 or b1 < a0 or (a0 == a1 and b0 == b1):
                continue                                       # no overlap, or two one-column cells (merged in html)
            for c in range(max(a0, b0), min(a1, b1) + 1):
                x = cc.get(c)
                if x is None:
                    continue
                kk, other = (k, j) if abs(ctr[k] - x) <= abs(ctr[j] - x) else (j, k)
                o0, o1 = out[other]
                if o0 == o1:
                    continue                                   # never take a one-column cell's only column
                if c == o0:
                    out[other] = (o0 + 1, o1)
                elif c == o1:
                    out[other] = (o0, o1 - 1)
    return out


def _in_order(segs: list[Seg], ids: list[int]) -> list[int]:
    """A block's segments in reading order: xy_cut over the segments, so a block spanning columns is read
    column by column (fewer than three: by line)."""
    if len(ids) < 3:
        return segs_in_order(segs, ids)
    unit = float(_fmedian([segs[i].size for i in ids])) or 10.0
    rtl = rtl_text(segs[i].text for i in ids)
    order = xy_cut(np.array([segs[i].box for i in ids], np.float32), unit, rtl)
    return [ids[k] for k in order]


def _model_words(words: list[dict]) -> list[dict]:
    """Table-pass model inputs: each word with its loose (font ascent..descent) height, as PubTables /
    FinTabNet words are drawn (snapped to the full text-line height; our tight word boxes make a cell's
    wrapped lines look like rows).  Decoding keeps the true boxes."""
    return [dict(w, box=[w["box"][0], w["loose"][1], w["box"][2], w["loose"][3]]) if w.get("loose") is not None else w
            for w in words]


def _words(segs: list[Seg], table=False):
    """The segments' non-blank words as WordGraph input dicts, and each word's segment index."""
    words, wseg = [], []
    for si, s in enumerate(segs):
        lo = s.wloose
        ws = [(wb, str(wt), (lo[j] if j < len(lo) else None)) for j, (wb, wt) in enumerate(s.words) if str(wt).strip()]
        try:   # 11-30 night: the boxes of a segment converted at once (float32 values -> the same Python floats)
            bx = np.asarray([wb for wb, _, _ in ws], np.float32)[:, :4].tolist() if ws else []
            if len(bx) != len(ws) or any(len(b) != 4 for b in bx):
                raise ValueError
        except (ValueError, TypeError, IndexError):
            bx = [[float(v) for v in np.asarray(wb, np.float32)[:4]] for wb, _, _ in ws]
        for k, (wb, wt, wl) in enumerate(ws):
            words.append({"box": bx[k], "text": wt, "size": s.size, "bold": s.bold, "q": s.quarter,
                          "ocr": s.source == "ocr", "line": s.line, "seg": si, "pos": k, "nseg": len(ws),
                          "loose": None if wl is None else [float(v) for v in wl[:4]]})
            wseg.append(si)
    if OCR_ROWS and (table or not ROWS_TABLE_ONLY):
        _share_rows(segs, words, wseg)
    return words, wseg


# 12-23: only the table pass: its training rows share one id; the layout heads' scan pages have one id per detected piece (0 % shared)
ROWS_TABLE_ONLY = __import__("os").environ.get("MYNA_OCR_ROWS_TABLE", "1") == "1"
OCR_ROWS = __import__("os").environ.get("MYNA_OCR_ROWS", "0") == "1"    # 12-23: OCR segments of one printed row share a line id, as a text layer's do
OCR_SIZE = __import__("os").environ.get("MYNA_OCR_SIZE", "0") == "1"    # 12-23: OCR segments of one height (+-12 %) carry one size, as one font does


def _share_rows(segs, words, wseg) -> None:
    """The text layer gives the pieces of one printed line one id; the detector gives every piece its own.  Pieces that overlap
    vertically by at least 60 % of the smaller one, chained left to right, get the id of the first."""
    ids = [k for k, s in enumerate(segs) if s.source == "ocr"]
    if len(ids) < 2:
        return
    b = np.array([segs[k].box[:4] for k in ids], np.float32)
    row = {}; ends = []   # per open row: last piece's box, id
    for j in np.argsort(b[:, 0], kind="stable"):
        x0, y0, x1, y1 = b[j]; best = None
        for r in ends:
            q = r[0]; ov = min(y1, q[3]) - max(y0, q[1])
            if ov >= 0.6 * min(y1 - y0, q[3] - q[1]) and max(y1 - y0, q[3] - q[1]) < 1.8 * min(y1 - y0, q[3] - q[1]) and x0 >= q[2] - 0.5 * (y1 - y0) and (best is None or ov > best[1]):
                best = (r, ov)
        if best is None:
            r = [b[j], segs[ids[j]].line]; ends.append(r)
        else:
            r = best[0]; r[0] = b[j]
        row[ids[j]] = r[1]
    for w, si in zip(words, wseg):
        if si in row:
            w["line"] = row[si]


def _bands(words: list[dict], band: int) -> list[list[int]]:
    """Word indices in groups of about `band` words, cut between whole lines (top to bottom)."""
    n = len(words)
    if n <= band:
        return [list(range(n))]
    order = sorted(range(n), key=lambda i: ((words[i]["box"][1] + words[i]["box"][3]) / 2, words[i]["box"][0]))
    groups, cur, last = [], [], None
    for i in order:
        if len(cur) >= band and words[i]["line"] != last:
            groups.append(cur)
            cur = []
        cur.append(i)
        last = words[i]["line"]
    groups.append(cur)
    return groups


def _pieces(words: list[dict], wseg: list[int]) -> list[int]:
    """Word -> piece id: a segment's words, cut at whitespace gaps of KEEP x height or more."""
    out = [0] * len(words)
    by: dict[int, list[int]] = {}
    for i, s in enumerate(wseg):
        by.setdefault(s, []).append(i)
    k = 0
    for s in sorted(by):
        ids = sorted(by[s], key=lambda i: words[i]["box"][0])
        h = max(words[ids[0]]["box"][3] - words[ids[0]]["box"][1], 1.0)
        out[ids[0]] = k
        for a, b in zip(ids, ids[1:]):
            if words[b]["box"][0] - words[a]["box"][2] >= KEEP * h:
                k += 1
            out[b] = k
        k += 1
    return out


def _axis(m: int, links: dict, span: np.ndarray, centre: np.ndarray):
    """Rows (or columns) of m cells: clusters of the non-spanning cells over their links, ordered by
    centre; a spanning cell covers the clusters it links to.  -> ({cell: (first, last)}, count)."""
    base = [k for k in range(m) if not span[k]] or list(range(m))
    bi = {k: i for i, k in enumerate(base)}
    sub = {(bi[a], bi[b]): v for (a, b), v in links.items() if a in bi and b in bi}
    groups = [[base[i] for i in g] for g in WG.graph_clusters(len(base), sub)]
    groups.sort(key=lambda g: float(_fmedian(centre[g])))
    pos = {k: (i, i) for i, g in enumerate(groups) for k in g}
    gc = [float(_fmedian(centre[g])) for g in groups]
    gid = {k: i for i, g in enumerate(groups) for k in g}
    for k in range(m):
        if k in pos:
            continue
        acc: dict[int, list] = {}
        for (a, b), (s, c) in links.items():
            if k in (a, b):
                o = b if a == k else a
                if o in gid:
                    e = acc.setdefault(gid[o], [0.0, 0])
                    e[0] += s
                    e[1] += c
        rel = [i for i, (s, c) in acc.items() if s / c > 0.5]
        if not rel:
            rel = [int(np.argmin([abs(centre[k] - x) for x in gc]))] if gc else [0]
        pos[k] = (min(rel), max(rel))
    return pos, max(len(groups), 1)
