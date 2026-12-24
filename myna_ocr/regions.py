"""User regions (12-22, myna105): per-box instructions applied to a page after it is read.

A regions file (or dict) names boxes in the same frame as Myna's own JSON output (page pixels of the page as given,
before any turn or deskew Myna applies to read it), so `--json` output can be edited and fed back:

    {"pages": [{"index": 0, "regions": [
        {"box": [x0, y0, x1, y1]},                          # page pixels; or {"px": [...]}, {"norm": [...]}, {"pt": [...]}
        {"box": ..., "script": "cyrillic"},                 # re-read the OCR lines in the box with a script hint
        {"box": ..., "text_type": "handwritten"},           # ... or a text-type hint
        {"box": ..., "ignore": true},                       # drop every line (OCR or text layer) in the box
        {"box": ..., "add": true, "script": "latin"}        # read the box on its own (a block the page reading missed;
    ]}]}                                                    #   whatever was found inside it is replaced)

A plain list of regions applies to every page; "page" is accepted for "index".  A line belongs to a region when its
box centre is inside it.  Hints change OCR lines only (a PDF's text layer is kept); a table block keeps its own cell
HTML (to change a table, `add` its box).  Pages without regions are not touched."""
from __future__ import annotations

import html
import json
import os
import re

import numpy as np

from .document import Block


def load(regions) -> dict:
    """regions: a path, a JSON string, a dict or a list -> {page index (or None: every page): [region dict]}."""
    if regions is None:
        return {}
    if isinstance(regions, (str, os.PathLike)):
        s = str(regions)
        regions = json.load(open(s, encoding="utf-8")) if os.path.exists(s) else json.loads(s)
    if isinstance(regions, list):
        return {None: [_check(r) for r in regions]}
    if not isinstance(regions, dict) or not isinstance(regions.get("pages"), list):
        raise ValueError('regions: expected {"pages": [{"index": k, "regions": [...]}, ...]} or a list of regions')
    out: dict = {}
    for p in regions["pages"]:
        k = p.get("index", p.get("page"))
        if not isinstance(k, int) or k < 0:
            raise ValueError(f"regions: page entry without a valid index: {p!r}"[:200])
        out.setdefault(k, []).extend(_check(r) for r in p.get("regions", []))
    return out


def _check(r) -> dict:
    if not isinstance(r, dict) or "box" not in r:
        raise ValueError(f"regions: each region needs a box: {r!r}"[:200])
    if r.get("ignore") and r.get("add"):
        raise ValueError("regions: a region cannot be both ignore and add")
    from .route import SCRIPT_HINTS, TEXT_TYPES
    sc = r.get("script")
    if sc not in (None, "", "auto") and str(sc).lower() not in SCRIPT_HINTS:
        raise ValueError(f"regions: script={sc!r}: use one of auto, " + ", ".join(sorted(SCRIPT_HINTS)))
    if str(r.get("text_type") or "auto").lower() not in TEXT_TYPES:
        raise ValueError(f"regions: text_type={r.get('text_type')!r}: use one of " + ", ".join(TEXT_TYPES))
    return r


def for_page(regs: dict, index: int) -> list:
    return regs.get(index, []) + regs.get(None, [])


def _px(box, page) -> np.ndarray:
    """A region's box -> page pixels [x0, y0, x1, y1]."""
    W, H = float(page.width), float(page.height)
    if isinstance(box, dict):
        if "px" in box:
            b = box["px"]
        elif "norm" in box:
            b = [box["norm"][0] * W, box["norm"][1] * H, box["norm"][2] * W, box["norm"][3] * H]
        elif "pt" in box:
            k = (page.dpi if page.dpi >= 30 else 200.0) / 72.0
            b = [v * k for v in box["pt"]]
        else:
            raise ValueError(f"regions: box needs px, norm or pt: {box!r}"[:200])
    else:
        b = box
    b = np.asarray(b, np.float64).reshape(-1)
    if b.size != 4:
        raise ValueError(f"regions: box must have 4 numbers: {box!r}"[:200])
    x0, y0, x1, y1 = min(b[0], b[2]), min(b[1], b[3]), max(b[0], b[2]), max(b[1], b[3])
    return np.array([max(0.0, x0), max(0.0, y0), min(W, x1), min(H, y1)])


def _remove(page, drop: set) -> None:
    """Lines `drop` (indices into page.segs) taken out of the page: segs re-indexed, blocks left empty removed, a
    shrunk block's box re-fitted to its lines."""
    if not drop:
        return
    new = {}
    for si in range(len(page.segs)):
        if si not in drop:
            new[si] = len(new)
    kept = []
    for bl in page.blocks:
        segs = [new[si] for si in bl.segs if si in new]
        if not segs:
            continue
        if len(segs) != len(bl.segs):
            keep = [page.segs[si] for si in bl.segs if si in new]
            bl.box = np.array([min(x.box[0] for x in keep), min(x.box[1] for x in keep),
                               max(x.box[2] for x in keep), max(x.box[3] for x in keep)], np.float32)
            if bl.html:   # a table keeps its own HTML: take the dropped lines out of its cells too
                gone = [page.segs[si].text.strip() for si in bl.segs if si not in new and page.segs[si].text.strip()]
                h = _drop_cell_items(bl.html, gone)
                if h is None:   # a dropped line is not a whole cell item: the table cannot be kept honestly
                    bl.html, bl.label = None, "text"
                else:
                    bl.html = h
        bl.segs = segs
        kept.append(bl)
    page.blocks = kept
    page.segs = [s for si, s in enumerate(page.segs) if si not in drop]


_CELL = re.compile(r"(<t[dh][^>]*>)(.*?)(</t[dh]>)", re.S)
_BR = re.compile(r"<br\s*/?>", re.I)


def _drop_cell_items(table_html: str, texts: list):
    """table_html with each of `texts` removed as a whole cell item (a cell's content, or one <br>-separated piece of
    it, compared after unescaping); tags and attributes are never touched.  None when a text is not found that way."""
    cells = [list(m) for m in _CELL.findall(table_html)]
    if not cells:
        return None
    pieces = [_BR.split(c[1]) for c in cells]
    for t in texts:
        hit = next(((i, j) for i, ps in enumerate(pieces) for j, x in enumerate(ps)
                    if html.unescape(re.sub(r"<[^>]+>", "", x)).strip() == t), None)
        if hit is None:
            return None
        i, j = hit
        del pieces[i][j]
    it = iter(range(len(cells)))
    def put(m):
        k = next(it)
        return m.group(1) + "<br/>".join(x for x in pieces[k] if x.strip()) + m.group(3)
    return _CELL.sub(put, table_html)


def _upright_top(page):
    """box -> its top edge in the frame the page was read in (page.rotation: the page image was turned k quarters
    counter-clockwise, np.rot90, to read it), so added blocks go in reading order on turned pages too."""
    k = (int(page.rotation) // 90) % 4; W, H = float(page.width), float(page.height)
    if k == 1:
        return lambda b: W - float(b[2])
    if k == 2:
        return lambda b: H - float(b[3])
    if k == 3:
        return lambda b: float(b[0])
    return lambda b: float(b[1])


def _inside(seg_box, r) -> bool:
    cx, cy = (seg_box[0] + seg_box[2]) / 2.0, (seg_box[1] + seg_box[3]) / 2.0
    return r[0] <= cx <= r[2] and r[1] <= cy <= r[3]


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def _hint(r, default=(None, "auto")) -> tuple:
    """A region's (script, text_type); a field the region leaves out comes from the call's own hint (default)."""
    s = r.get("script", default[0])
    s = None if s in (None, "", "auto") else str(s).lower()
    return s, str(r.get("text_type") or default[1] or "auto").lower()


def apply(page, regions: list, reread, image, read_crop, default=(None, "auto")) -> dict:
    """Apply `regions` to `page` in place.  reread(script, text_type) -> the page read again with that hint;
    image() -> the page image (gray, page pixels); read_crop(gray, script, text_type) -> a Page for a crop.
    -> counts of what changed."""
    from .render import page_html
    n = {"hinted": 0, "ignored": 0, "added": 0}
    if not regions:
        return n
    boxes = [(_px(r["box"], page), r) for r in regions]
    # 1. hints: the page read again with each distinct hint; OCR lines in the region take that reading
    groups: dict = {}
    for b, r in boxes:
        if not r.get("ignore") and not r.get("add") and _hint(r, default) != default:
            groups.setdefault(_hint(r, default), []).append(b)
    for (script, tt), bs in groups.items():
        if not any(s.source != "text" and _inside(s.box, b) for s in page.segs for b in bs):
            continue   # only text-layer lines in these boxes: a hint changes nothing, no second read
        alt = reread(script, tt)
        cand = [s for s in alt.segs if s.source != "text"]
        for s in page.segs:
            if s.source == "text" or not any(_inside(s.box, b) for b in bs):
                continue
            best = max(cand, key=lambda o: _iou(s.box, o.box), default=None)
            if best is not None and _iou(s.box, best.box) >= 0.8:
                for f in ("text", "words", "conf", "hw", "alt", "alt_conf", "wspaced"):
                    setattr(s, f, getattr(best, f))
                n["hinted"] += 1
    # 2. ignore, and the old contents of add boxes
    drop = set()
    for b, r in boxes:
        if r.get("ignore") or r.get("add"):
            for si, s in enumerate(page.segs):
                if _inside(s.box, b):
                    drop.add(si)
    if drop:
        n["ignored"] = len({si for b, r in boxes if r.get("ignore") for si, s in enumerate(page.segs) if _inside(s.box, b)})
        _remove(page, drop)
    # 3. add: the box read on its own, its blocks put in reading order by their top edge
    adds = [(b, r) for b, r in boxes if r.get("add")]
    if adds:
        g = image()
        for b, r in adds:
            x0, y0, x1, y1 = (int(round(v)) for v in b)
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue
            sub = read_crop(np.ascontiguousarray(g[y0:y1, x0:x1]), *_hint(r, default))
            d = np.array([x0, y0, x0, y0], np.float32)
            ign = [b2 for b2, r2 in boxes if r2.get("ignore")]
            for s in sub.segs:   # crop pixels -> page pixels, lines and blocks alike
                s.box = np.asarray(s.box, np.float32) + d
                s.words = [(np.asarray(wb, np.float32) + d, wt) for wb, wt in s.words]
            for bl in sub.blocks:
                bl.box = np.asarray(bl.box, np.float32) + d
            _remove(sub, {j for j, s in enumerate(sub.segs) if any(_inside(s.box, b2) for b2 in ign)})   # ignore wins
            off = len(page.segs); page.segs.extend(sub.segs)
            for bl in sub.blocks:
                nb = Block(bl.label, [i + off for i in bl.segs], bl.box, bl.html)
                key = _upright_top(page)
                at = next((i for i, o in enumerate(page.blocks) if key(o.box) > key(nb.box)), len(page.blocks))
                page.blocks.insert(at, nb)
                n["added"] += 1
    page.html = page_html(page)
    return n
