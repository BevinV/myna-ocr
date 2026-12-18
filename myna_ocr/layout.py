"""Blocks and reading order.

Reading order (xy_cut): the page's blocks are split recursively at the widest whitespace band that no
block crosses: across the page (rows of blocks, read top to bottom) or down it (columns, read left to
right); a band must be at least MIN_CUT x the median text size.  When no band separates them, the
blocks are read by top edge, then left edge.

blocks_simple: a stand-in until the layout model: segments join a paragraph block when the gap from
the one above is small, their x ranges overlap and their sizes match; short blocks in the top or
bottom margin band are page furniture; a one-line block in clearly larger or bold type is a heading.
Sideways segments are blocks of their own.
"""
from __future__ import annotations

import unicodedata

import os

import numpy as np
from .fastnp import median as _fmedian   # 11-30 night: exact, faster np.median for small 1-D inputs

from .document import Block, Seg, union

MIN_CUT = 0.6
XY_RULE = os.environ.get("MYNA_XY_RULE", "widest")        # rowfirst | widest | colfirst
XY_COLGAP = float(os.environ.get("MYNA_XY_COLGAP", "0.15"))    # column cuts from this many line heights (0: MIN_CUT)
PARA_GAP = 0.8
PARA_OVERLAP = 0.5
SIZE_RATIO = 1.3
MARGIN_BAND = 0.07
HEAD_SIZE = 1.2


def rtl_text(texts) -> bool:
    """Most letters are right-to-left (Hebrew, Arabic, ...)."""
    n = r = 0
    for t in texts:
        if t.isascii():   # 11-30 night: ASCII letters are all bidi L -- only their count matters (the same n and r)
            n += sum(map(str.isalpha, t))
            continue
        for c in t:
            if c.isalpha():
                n += 1
                r += unicodedata.bidirectional(c) in ("R", "AL")
    return n > 0 and r > 0.5 * n


def _leaf_order(b: np.ndarray, rtl: bool) -> list[int]:
    """Boxes xy_cut cannot cut further, read row by row (rows = boxes overlapping vertically by at least half
    the smaller height), each row left to right (right to left when rtl).  Sorting by top edge alone would
    read same-line boxes with different tops (a tall conjunct, a capital) out of order."""
    n = len(b)
    rows: list[list[int]] = []
    band: list[list[float]] = []    # per row: median top, bottom, height
    for i in sorted(range(n), key=lambda k: ((b[k, 1] + b[k, 3]) / 2, b[k, 0])):
        y0, y1 = float(b[i, 1]), float(b[i, 3])
        h = max(y1 - y0, 1e-3)
        best, best_ov = -1, 0.0
        for r in range(len(rows) - 1, max(-1, len(rows) - 4), -1):
            r0, r1, rh = band[r]
            ov = min(y1, r1) - max(y0, r0)
            if ov >= 0.5 * min(h, rh) and ov > best_ov:
                best, best_ov = r, ov
        if best < 0:
            rows.append([i]); band.append([y0, y1, h])
        else:
            rows[best].append(i)
            m = rows[best]
            band[best] = [float(_fmedian(b[m, 1])), float(_fmedian(b[m, 3])), float(_fmedian(b[m, 3] - b[m, 1]))]
    rows.sort(key=lambda m: float(_fmedian((b[m, 1] + b[m, 3]) / 2)))
    out = []
    for m in rows:
        out.extend(sorted(m, key=lambda k: -b[k, 2] if rtl else b[k, 0]))
    return out


def xy_cut(boxes: np.ndarray, unit: float, rtl: bool = False, splits: list | None = None) -> list[int]:
    """Indices of boxes [N, 4] in reading order (rtl: columns, and boxes along a row, right to left).
    splits: when a list, each cut made is appended to it as (first ids, second ids, axis, band width)."""
    boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
    gap = max(MIN_CUT * unit, 1.0)
    cgap = max(XY_COLGAP * unit, 1.0) if XY_COLGAP > 0 else gap   # column cuts (a gutter can be narrow)

    def rec(ids: list[int]) -> list[int]:
        if len(ids) <= 1:
            return ids
        b = boxes[ids]
        best = None  # (width of the band, axis, cut position)
        for axis in ((0, 1) if XY_RULE == "colfirst" else (1, 0)):  # rowfirst / widest: rows first, then columns
            lo, hi = b[:, axis], b[:, axis + 2]
            order = np.argsort(lo, kind="stable")
            reach = -np.inf
            g = gap if axis == 1 else cgap
            for k in order:
                if reach > -np.inf and lo[k] - reach >= g:
                    w = lo[k] - reach
                    # rowfirst: prefer row cuts, a column cut must be clearly wider to win
                    score = w if axis == 1 else w * 0.999
                    if best is None or score > best[0]:
                        best = (score, axis, (reach + lo[k]) / 2)
                reach = max(reach, hi[k])
            if best is not None and XY_RULE != "widest":
                break  # rowfirst: a row cut exists, take the widest; colfirst: a column cut exists, take it
        if best is None:
            return [ids[i] for i in _leaf_order(b, rtl)]
        _, axis, pos = best
        c = (b[:, axis] + b[:, axis + 2]) / 2
        first = [i for i, v in zip(ids, c) if v < pos]
        second = [i for i, v in zip(ids, c) if v >= pos]
        if not first or not second:
            return [ids[i] for i in _leaf_order(b, rtl)]
        if splits is not None:
            splits.append((first, second, axis, float(best[0])))
        if rtl and axis == 0:
            return rec(second) + rec(first)
        return rec(first) + rec(second)

    return rec(list(range(len(boxes))))


def _uf(n):
    """Union-find over n items: (find, join)."""
    p = list(range(n))

    def find(a):
        while p[a] != a:
            p[a] = p[p[a]]
            a = p[a]
        return a

    def join(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            p[max(ra, rb)] = min(ra, rb)

    return find, join


ROW_ORDER = os.environ.get("MYNA_ROW_ORDER", "1") == "1"   # 11-29: rows by centre chaining on the block's common size


def segs_in_order(segs: list[Seg], ids: list[int]) -> list[int]:
    """A block's segments in reading order: by text line (top to bottom), then left to right (right to
    left when most letters are).  Rows: segments sorted by vertical centre, a new row starting where the
    centre steps down by at least half the block's median text size (11-29: the former per-segment size
    grid put two stacked lines of slightly different sizes into one row, read bottom line first)."""
    sgn = -1.0 if rtl_text(segs[i].text for i in ids) else 1.0
    xkey = lambda i: sgn * (segs[i].box[2] if sgn < 0 else segs[i].box[0])  # noqa: E731
    if not ROW_ORDER:
        return sorted(ids, key=lambda i: ((segs[i].box[1] + segs[i].box[3]) / 2 // max(segs[i].size * 0.5, 1.0), xkey(i)))
    if len(ids) < 2:
        return list(ids)
    unit = max(float(_fmedian([segs[i].size for i in ids])) * 0.5, 1.0)
    cy = {i: (segs[i].box[1] + segs[i].box[3]) / 2 for i in ids}
    by_y = sorted(ids, key=lambda i: (cy[i], xkey(i)))
    rows, cur, last = [], [by_y[0]], cy[by_y[0]]
    for i in by_y[1:]:
        if cy[i] - last >= unit:
            rows.append(cur); cur = []
        cur.append(i); last = cy[i]
    rows.append(cur)
    return [i for r in rows for i in sorted(r, key=xkey)]


def blocks_simple(segs: list[Seg], W: int, H: int) -> list[Block]:
    """Blocks without a layout model (see the module docstring)."""
    n = len(segs)
    if n == 0:
        return []
    find, join = _uf(n)
    b = np.array([s.box for s in segs], np.float32)
    size = np.array([max(s.size, 1.0) for s in segs], np.float32)
    q = np.array([s.quarter for s in segs])
    for i in range(n):
        if q[i] != 0:
            continue
        for j in range(n):
            if j == i or q[j] != 0 or b[j, 1] <= b[i, 1]:
                continue
            g = b[j, 1] - b[i, 3]
            s = max(size[i], size[j])
            if g > PARA_GAP * s or g < -0.3 * s:
                continue
            if max(size[i], size[j]) / min(size[i], size[j]) > SIZE_RATIO:
                continue
            ov = min(b[i, 2], b[j, 2]) - max(b[i, 0], b[j, 0])
            if ov < PARA_OVERLAP * min(b[i, 2] - b[i, 0], b[j, 2] - b[j, 0]):
                continue
            join(i, j)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    med = float(_fmedian(size[q == 0])) if (q == 0).any() else float(_fmedian(size))
    out = []
    for g in groups.values():
        g = segs_in_order(segs, g)
        box = union([segs[i].box for i in g])
        label = "text"
        lines = {segs[i].line for i in g}
        if (box[3] <= MARGIN_BAND * H or box[1] >= (1 - MARGIN_BAND) * H) and len(lines) <= 2:
            label = "page_furniture"
        elif len(lines) == 1 and segs[g[0]].quarter == 0:
            sz = float(_fmedian([segs[i].size for i in g]))
            txt = " ".join(segs[i].text for i in g)
            bold = float(np.mean([segs[i].bold for i in g]))
            if (sz >= HEAD_SIZE * med or bold >= 0.8) and len(txt) <= 120 and any(c.isalpha() for c in txt):
                label = "heading"
        out.append(Block(label, g, box))
    return out


ORDER = os.environ.get("MYNA_ORDER", "learned")   # xycut | learned (OrderNet, order.onnx among the models)
ORDER_MAX = int(os.environ.get("MYNA_ORDER_MAX", "48"))   # more body blocks keep xy_cut: beyond the training pages (p99 36 blocks)


IMG_OBST = os.environ.get("MYNA_IMG_OBST", "1") == "1"   # 11-29: photos as obstacles for xy_cut (no cut through a picture)


def _obstacles(obstacles, segs, W, H) -> np.ndarray:
    """Picture boxes that stand in the text flow: 1 % .. 40 % of the page (not a background), at most 10 % of their area
    under text."""
    if not obstacles or not W or not H:
        return np.zeros((0, 4), np.float32)
    sb = np.array([s.box[:4] for s in segs], np.float32).reshape(-1, 4)
    keep = []
    for b in obstacles:
        b = np.asarray(b, np.float32)
        a = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
        if not (0.01 * W * H <= a <= 0.40 * W * H):
            continue
        if len(sb):
            iw = np.clip(np.minimum(sb[:, 2], b[2]) - np.maximum(sb[:, 0], b[0]), 0, None)
            ih = np.clip(np.minimum(sb[:, 3], b[3]) - np.maximum(sb[:, 1], b[1]), 0, None)
            if float((iw * ih).sum()) > 0.10 * a:
                continue
        keep.append(b)
    return np.array(keep, np.float32).reshape(-1, 4)


def order_blocks(blocks: list[Block], segs: list[Seg], W: float = 0, H: float = 0, net=None, obstacles=None) -> list[Block]:
    """Reading order: furniture at the top first and at the bottom last, the body by xy_cut, or by OrderNet
    (`net`, MYNA_ORDER=learned) given xy_cut's order as a feature (xy_cut stays on fewer than ordernet.MIN_BLOCKS
    body blocks, more than ORDER_MAX, or any error)."""
    if not blocks:
        return blocks
    sizes = [segs[i].size for bl in blocks for i in bl.segs]
    unit = float(_fmedian(sizes)) if sizes else 10.0
    top = [bl for bl in blocks if bl.label == "page_furniture" and bl.box[1] < _fmedian([x.box[1] for x in blocks])]
    bottom = [bl for bl in blocks if bl.label == "page_furniture" and not any(bl is t for t in top)]
    body = [bl for bl in blocks if bl.label != "page_furniture"]
    rtl = rtl_text(s.text for s in segs)
    splits: list = []
    ob = _obstacles(obstacles, segs, W, H) if IMG_OBST and body else np.zeros((0, 4), np.float32)
    if len(ob):
        nb = len(body)
        allb = np.concatenate([np.array([bl.box[:4] for bl in body], np.float32).reshape(-1, 4), ob])
        raw: list = []
        order = [i for i in xy_cut(allb, unit, rtl, raw) if i < nb]
        for f, sc, ax, wd in raw:
            f2, s2 = [i for i in f if i < nb], [i for i in sc if i < nb]
            if f2 and s2:
                splits.append((f2, s2, ax, wd))
    else:
        order = xy_cut(np.array([bl.box for bl in body], np.float32), unit, rtl, splits) if body else []
    if net is not None and 3 <= len(body) <= ORDER_MAX:
        try:
            order = _learned(net, body, segs, W, H, unit, rtl, order, splits)
        except Exception:  # noqa: BLE001  any failure keeps xy_cut's order
            pass
    if HEAD_BAND:
        order = _heading_first(body, list(order), rtl)
    key = lambda bl: (bl.box[1], bl.box[0])  # noqa: E731
    seq = [body[i] for i in order]
    if HEAD_BAND:
        top, seq = _furniture_after_heading(sorted(top, key=key), seq, rtl)
        return top + seq + sorted(bottom, key=key)
    return sorted(top, key=key) + seq + sorted(bottom, key=key)


HEAD_BAND = os.environ.get("MYNA_HEAD_BAND", "1") == "1"   # 11-29: heading before same-band text beside it


def _beside(hb, pb, rtl: bool) -> bool:
    """pb shares hb's row (vertical overlap >= half the smaller height) and lies wholly on its reading-later side."""
    ov = min(hb[3], pb[3]) - max(hb[1], pb[1])
    if ov < 0.5 * min(hb[3] - hb[1], pb[3] - pb[1]):
        return False
    return pb[2] <= hb[0] + 2 if rtl else pb[0] >= hb[2] - 2


def _furniture_after_heading(top: list[Block], seq: list[Block], rtl: bool):
    """A top page-furniture block beside a body heading (a form title's description or file number on its row) is read
    right after that heading instead of before the whole body."""
    heads = [b for b in seq if b.label == "heading"]
    keep, moved = [], {}
    for f in top:
        h = next((h for h in heads if _beside(h.box, f.box, rtl)), None)
        if h is None:
            keep.append(f)
        else:
            moved.setdefault(id(h), []).append(f)
    if not moved:
        return top, seq
    out = []
    for b in seq:
        out.append(b); out += moved.get(id(b), [])
    return keep, out


def _heading_first(body: list[Block], order: list[int], rtl: bool) -> list[int]:
    """A heading read after text that shares its row and stands beside it, on its reading-later side ('File # ...' at the
    top right of a form title, a description to the right of a big title): the heading moves ahead of that text.  Only
    non-heading body blocks immediately before the heading in the order, vertically overlapping it by at least half the
    smaller height and lying wholly on the later side of it, are passed."""
    out = list(order)
    for h in [i for i in order if body[i].label == "heading"]:
        j = out.index(h); hb = body[h].box
        k = j
        while k > 0:
            p = out[k - 1]; pb = body[p].box
            if body[p].label == "heading":
                break
            ov = min(hb[3], pb[3]) - max(hb[1], pb[1])
            if ov < 0.5 * min(hb[3] - hb[1], pb[3] - pb[1]):
                break
            beside = pb[2] <= hb[0] + 2 if rtl else pb[0] >= hb[2] - 2
            if not beside:
                break
            k -= 1
        if k < j:
            out.insert(k, out.pop(j))
    return out


def _learned(net, body, segs, W, H, unit, rtl, xyorder, splits=()) -> list[int]:
    boxes = np.array([bl.box for bl in body], np.float32)
    if not W or not H:
        W, H = float(boxes[:, 2].max()) * 1.08, float(boxes[:, 3].max()) * 1.08
    nl, nc, ms, tx = [], [], [], []
    for bl in body:
        ss = [segs[i] for i in bl.segs]
        tx.append(" ".join(s.text for s in ss)[:20])
        nl.append(len({s.line for s in ss}) if ss and all(s.line >= 0 for s in ss) else len(ss))
        nc.append(sum(len(s.text) for s in ss))
        ms.append(float(np.mean([s.size for s in ss])) if ss else 0.0)
    out = net(boxes, [bl.label for bl in body], nl, nc, ms, W, H, unit, rtl, xyorder, splits, tx)
    if sorted(out) != list(range(len(body))):
        return xyorder
    return out
