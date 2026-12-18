"""Words and candidate rules from one PDF page (pypdfium2 only).

    words, rules, (W, H) = extract(pdf_path, page_index)

Coordinates are page points with y going DOWN (0 = top of page).
  word: dict(text, x0, y0, x1, y1, size, color, chars=[(x0,x1)...], line=id, link=bool)
        y0/y1 are the font's loose box (ascent to descent), so positions inside it are comparable across glyphs.
  rule: dict(x0, y0, x1, y1, thick, color, kind='path'|'rect')
        thin horizontal path or rect objects (strokes, filled bars) that could be an underline or strikeout.
"""
from __future__ import annotations

import ctypes

import pypdfium2 as pdfium
import pypdfium2.raw as c

SPACE = {0x20, 0x09, 0x0A, 0x0D, 0xA0, 0x3000}
MAX_THICK = 4.0        # points: thicker horizontal objects are bars or boxes, not decoration lines
MIN_LEN = 2.0          # points
MIN_ASPECT = 3.0       # width / thickness


def _rgba(getter, obj):
    r, g, b, a = (ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint())
    ok = getter(obj, r, g, b, a)
    return (r.value, g.value, b.value, a.value) if ok else None


def _text_color(tp, i):
    r, g, b, a = (ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint())
    return (r.value, g.value, b.value) if c.FPDFText_GetFillColor(tp, i, r, g, b, a) else (0, 0, 0)


def _links(page_raw, H):
    """Rectangles of link annotations and of web links found in the text (both mean 'hyperlink')."""
    out = []
    pos = ctypes.c_int(0)
    link = c.FPDF_LINK()
    while c.FPDFLink_Enumerate(page_raw, ctypes.byref(pos), ctypes.byref(link)):
        r = c.FS_RECTF()
        if c.FPDFLink_GetAnnotRect(link, ctypes.byref(r)):
            out.append((min(r.left, r.right), H - max(r.top, r.bottom), max(r.left, r.right), H - min(r.top, r.bottom)))
    return out


def _weblinks(tp, H):
    out = []
    wl = c.FPDFLink_LoadWebLinks(tp)
    if not wl:
        return out
    try:
        for k in range(c.FPDFLink_CountWebLinks(wl)):
            for j in range(c.FPDFLink_CountRects(wl, k)):
                l, t, r, b = (ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double())
                if c.FPDFLink_GetRect(wl, k, j, l, t, r, b):
                    out.append((l.value, H - t.value, r.value, H - b.value))
    finally:
        c.FPDFLink_CloseWebLinks(wl)
    return out


_FORM_CAP = int(__import__("os").environ.get("MYNA_SHRIKE_FORMCAP", "5000"))


def _walk(objs, H, out, depth=0, extra=None):
    for o in objs:
        t = c.FPDFPageObj_GetType(o)
        if t == c.FPDF_PAGEOBJ_FORM and depth < 6:
            n = c.FPDFFormObj_CountObjects(o)
            if _FORM_CAP and n > _FORM_CAP:
                continue   # 12-17 review: a vector figure (tens of thousands of paths) holds no struck text; walking it cost 1 s+
            _walk([c.FPDFFormObj_GetObject(o, k) for k in range(n)], H, out, depth + 1, extra)
            continue
        if t not in (c.FPDF_PAGEOBJ_PATH, c.FPDF_PAGEOBJ_IMAGE, c.FPDF_PAGEOBJ_TEXT):
            continue
        l, b, r, tp = (ctypes.c_float(), ctypes.c_float(), ctypes.c_float(), ctypes.c_float())
        if not c.FPDFPageObj_GetBounds(o, l, b, r, tp):
            continue
        if t != c.FPDF_PAGEOBJ_PATH:
            if extra is not None:
                box = (l.value, H - tp.value, r.value, H - b.value)
                if t == c.FPDF_PAGEOBJ_IMAGE:
                    extra["images"].append(box)
                elif c.FPDFTextObj_GetTextRenderMode(o) == c.FPDF_TEXTRENDERMODE_INVISIBLE:
                    extra["invisible"].append(box)
            continue
        w, h = r.value - l.value, tp.value - b.value
        fill_mode, stroke = ctypes.c_int(), ctypes.c_int()
        c.FPDFPath_GetDrawMode(o, ctypes.byref(fill_mode), ctypes.byref(stroke))
        sw = ctypes.c_float()
        c.FPDFPageObj_GetStrokeWidth(o, ctypes.byref(sw))
        thick = max(h, sw.value if stroke.value else 0.0)
        if w < MIN_LEN or thick > MAX_THICK or w < MIN_ASPECT * max(thick, 0.1):
            continue
        col = _rgba(c.FPDFPageObj_GetStrokeColor, o) if stroke.value else None
        if col is None or (col[3] == 0):
            col = _rgba(c.FPDFPageObj_GetFillColor, o)
        if col is not None and col[3] == 0:
            continue                                     # invisible
        rgb = (col or (0, 0, 0, 255))[:3]
        cy = H - (b.value + tp.value) / 2
        dash = 1 if (stroke.value and c.FPDFPageObj_GetDashCount(o) > 0) else 0
        out.append(dict(x0=l.value, x1=r.value, y0=cy - thick / 2, y1=cy + thick / 2, thick=thick, color=rgb,
                        kind="path" if stroke.value else "rect", dash=dash))


def extract(pdf_path: str, index: int = 0):
    p = extract_page(pdf_path, index)
    return p["words"], p["rules"], p["wh"]


def chars_from_raw(raw) -> tuple:
    """12-14 (Myna): the chars list and link rectangles extract_page builds, from pdfium answers Myna already read
    (same values: tight box left / right, loose box for y and size, fill colour or black, generated flag)."""
    X, H = raw["np"], raw["H"]
    uni, tb, lb, fill, fok, gen = X["uni"].tolist(), X["tb"].tolist(), X["lb"].tolist(), X["fill"].tolist(), X["fillok"].tolist(), X["gen"].tolist()
    tok, lok = X["tok"].tolist(), X["lok"].tolist()
    chars = []
    for i in range(len(uni)):
        u = int(uni[i])
        l_, r_ = (tb[i][0], tb[i][1]) if tok[i] else (0.0, 0.0)
        lft, bot, rgt, top = lb[i] if lok[i] else (0.0, 0.0, 0.0, 0.0)
        f = int(fill[i])
        chars.append(dict(u=u, ch=chr(u) if u else "", x0=l_, x1=r_, y0=H - top, y1=H - bot, size=max(top - bot, 0.1),
                          color=((f >> 16) & 255, (f >> 8) & 255, f & 255) if fok[i] else (0, 0, 0), gen=bool(gen[i])))
    return chars, list(raw["links"])


def extract_page(pdf_path: str, index: int = 0, raw=None):
    """extract() plus what the scan routing needs: dict(words, rules, wh, images=[boxes], n_visible_chars).
    Boxes are (x0, y0, x1, y1) in page points, y down. Words drawn invisibly (an OCR layer) carry invisible=True."""
    if raw is not None and "rules" in raw:   # 12-14 (Myna): characters, links and strokes all read on Myna's own page open
        chars, links = chars_from_raw(raw)
        return _finish_page(chars, links, list(raw["rules"]), {k: list(v) for k, v in raw["extra"].items()}, raw["W"], raw["H"])
    doc = pdfium.PdfDocument(pdf_path)
    try:
        page = doc[index]
        W, H = page.get_size()
        if raw is not None:   # 12-14 (Myna): characters and links already read
            chars, links = chars_from_raw(raw)
            rules, extra = [], {"images": [], "invisible": []}
            _walk([c.FPDFPage_GetObject(page.raw, k) for k in range(c.FPDFPage_CountObjects(page.raw))], H, rules, 0, extra)
            return _finish_page(chars, links, rules, extra, W, H)
        tp = c.FPDFText_LoadPage(page.raw)
        n = c.FPDFText_CountChars(tp)
        chars = []
        for i in range(n):
            u = c.FPDFText_GetUnicode(tp, i)
            l, r, b, t = (ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double())
            c.FPDFText_GetCharBox(tp, i, l, r, b, t)
            lb = c.FS_RECTF()
            c.FPDFText_GetLooseCharBox(tp, i, ctypes.byref(lb))
            chars.append(dict(u=u, ch=chr(u) if u else "", x0=l.value, x1=r.value,
                              y0=H - lb.top, y1=H - lb.bottom, size=max(lb.top - lb.bottom, 0.1),
                              color=_text_color(tp, i), gen=bool(c.FPDFText_IsGenerated(tp, i))))
        links = _links(page.raw, H) + _weblinks(tp, H)
        c.FPDFText_ClosePage(tp)
        rules, extra = [], {"images": [], "invisible": []}
        _walk([c.FPDFPage_GetObject(page.raw, k) for k in range(c.FPDFPage_CountObjects(page.raw))], H, rules, 0, extra)
    finally:
        doc.close()
    return _finish_page(chars, links, rules, extra, W, H)


def _finish_page(chars, links, rules, extra, W, H):
    words = _words(chars, links)
    inv = extra["invisible"]
    n_visible = 0
    for w in words:
        cx, cy = (w["x0"] + w["x1"]) / 2, (w["y0"] + w["y1"]) / 2
        w["invisible"] = any(b[0] - 1 <= cx <= b[2] + 1 and b[1] - 1 <= cy <= b[3] + 1 for b in inv)
        if not w["invisible"]:
            n_visible += len(w["text"])
    rules = drop_white(rules, words)
    rules = merge_segments(rules)
    rules = drop_leaders(rules, words, W)
    words = split_at_rule_ends(words, rules)
    return dict(words=words, rules=rules, wh=(W, H), images=extra["images"], n_visible_chars=n_visible)


def drop_white(rules, words):
    """Near-white lines are invisible on a white page, so they are dropped, except under or through light text
    (white text on a dark slide is underlined in white)."""
    out = []
    for r in rules:
        if min(r["color"]) > 245:
            light = any(min(w["color"]) > 200 and w["x1"] > r["x0"] and w["x0"] < r["x1"]
                        and w["y0"] - 2 <= (r["y0"] + r["y1"]) / 2 <= w["y1"] + 3 for w in words)
            if not light:
                continue
        out.append(r)
    return out


def merge_segments(rules, gap=1.0):
    """Join collinear pieces of one line drawn end to end (tables draw a row rule cell by cell, so each piece would
    look like an underline of its cell's text). Same height, thickness, colour and kind; gap <= `gap` points."""
    if len(rules) < 2:
        return rules
    key = lambda r: (r["kind"], r["color"], round(r["thick"], 1), round((r["y0"] + r["y1"]) / 2 * 2) / 2)
    groups = {}
    for r in rules:
        groups.setdefault(key(r), []).append(r)
    out = []
    for g in groups.values():
        g.sort(key=lambda r: r["x0"])
        cur = dict(g[0])
        for r in g[1:]:
            if r["x0"] - cur["x1"] <= gap and r.get("dash") == cur.get("dash"):
                cur["x1"] = max(cur["x1"], r["x1"])
            else:
                out.append(cur); cur = dict(r)
        out.append(cur)
    return out


LEADER_MIN = 4          # dashed lines sharing one right end that make a group of comment-balloon leaders


def drop_leaders(rules, words=(), W=None, tol=1.0):
    """Remove comment-balloon leader lines. Word draws a line from each tracked change or comment along the text line
    out to the markup pane; they all end at the pane's edge but start wherever the change is.
    A group of lines sharing one right end is dropped
      - if they are dashed (Word's usual leader style; colours follow the reviewer, so any colour), or
      - if they are solid stroked lines of one colour whose left ends are scattered, and the shared end has a markup pane to its
        right: it lies right of the page middle and balloon text sits beyond it. (Struck phrases on several lines
        of a paragraph can also share their right end, but have no text column beyond the margin.)"""
    cand = sorted((r["x1"], i) for i, r in enumerate(rules) if r.get("dash") or r.get("kind") == "path")
    drop, k = set(), 0
    while k < len(cand):
        j = k
        while j + 1 < len(cand) and cand[j + 1][0] - cand[k][0] <= tol:
            j += 1
        by_col = {}
        for _, i in cand[k:j + 1]:
            dash = bool(rules[i].get("dash"))
            by_col.setdefault((None if dash else rules[i]["color"], dash), []).append(i)   # leaders vary in colour
        for (_col, dash), idx in by_col.items():
            if len(idx) < LEADER_MIN:
                continue
            if not dash:
                end = cand[k][0]
                starts = {round(rules[i]["x0"] / 3) for i in idx}
                pane = sum(1 for w in words if w["x0"] >= end + 3)
                if len(starts) < 0.75 * len(idx) or W is None or end < 0.55 * W or pane < 3:
                    continue
            drop.update(idx)
        k = j + 1
    return [r for i, r in enumerate(rules) if i not in drop] if drop else rules


def split_at_rule_ends(words, rules):
    """Split a word where one mark ends and a different one begins inside it, e.g. tracked page numbers "103101" with
    "103" underlined and "101" struck. Only between characters; the line must cover one side (>= 80%) and not the other
    (<= 20%), no line at the same height may carry on over the other side (lines drawn in pieces), and the other side
    must be covered (>= 80%) by a line at a different height. Lines that merely end inside a word (table rules, chart
    lines, underlines stopping a letter short) never split it. Pieces carry glue_left / glue_right (no space to the
    neighbour), which mark_markdown respects."""
    out = []
    for w in words:
        ch = w.get("chars") or []
        if len(ch) < 4 or len(ch) != len(w["text"]):
            out.append(w); continue
        h = w["y1"] - w["y0"]
        near = [r for r in rules if w["y0"] + 0.25 * h <= (r["y0"] + r["y1"]) / 2 <= w["y1"] + 0.45 * h
                and r["x1"] > ch[0][0] and r["x0"] < ch[-1][1]]

        def cov(r, a, b):
            return max(0.0, min(r["x1"], ch[b - 1][1]) - max(r["x0"], ch[a][0])) / max(ch[b - 1][1] - ch[a][0], 0.1)

        cuts = set()
        for r in near:
            for edge in (r["x0"], r["x1"]):
                for i in range(2, len(ch) - 1):
                    cw = max(ch[i][1] - ch[i][0], 0.5)
                    if not (ch[i - 1][1] - 0.3 * cw <= edge <= ch[i][0] + 0.3 * cw):
                        continue
                    left, right = cov(r, 0, i), cov(r, i, len(ch))
                    if left >= 0.8 and right <= 0.2:
                        bare = (i, len(ch))
                    elif right >= 0.8 and left <= 0.2:
                        bare = (0, i)
                    else:
                        continue
                    ry = (r["y0"] + r["y1"]) / 2
                    level = [o for o in near if o is not r and abs((o["y0"] + o["y1"]) / 2 - ry) <= 0.15 * h]
                    if any(cov(o, *bare) > 0.2 for o in level):
                        continue                    # the same line goes on (drawn in pieces): no boundary here
                    # the other side must carry a different mark of its own (strike next to underline): lines that
                    # merely end inside a word are mostly table rules, chart lines or imprecise underlines
                    if any(o is not r and o not in level and cov(o, *bare) >= 0.8 for o in near):
                        cuts.add(i)
        if not cuts:
            out.append(w); continue
        bounds = [0] + sorted(cuts) + [len(ch)]
        for k in range(len(bounds) - 1):
            a, b = bounds[k], bounds[k + 1]
            p = dict(w, text=w["text"][a:b], chars=ch[a:b], x0=ch[a][0], x1=ch[b - 1][1])
            p["glue_left"] = k > 0 or w.get("glue_left", False)
            p["glue_right"] = k < len(bounds) - 2 or w.get("glue_right", False)
            out.append(p)
    return out


def _words(chars, links):
    words, cur = [], []
    line_id = 0

    def flush():
        if not cur:
            return
        x0 = min(ch["x0"] for ch in cur); x1 = max(ch["x1"] for ch in cur)
        y0 = min(ch["y0"] for ch in cur); y1 = max(ch["y1"] for ch in cur)
        size = sorted(ch["size"] for ch in cur)[len(cur) // 2]   # loose box height (font ascent+descent), in points
        col = cur[len(cur) // 2]["color"]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        link = any(a[0] - 1 <= cx <= a[2] + 1 and a[1] - 1 <= cy <= a[3] + 1 for a in links)
        words.append(dict(text="".join(ch["ch"] for ch in cur), x0=x0, y0=y0, x1=x1, y1=y1, size=size, color=col,
                          chars=[(ch["x0"], ch["x1"]) for ch in cur], line=line_id, link=link))
        cur.clear()

    prev = None
    for ch in chars:
        if ch["u"] in (0x0A, 0x0D) or (ch["gen"] and ch["u"] in (0x0A, 0x0D, 0x20)):
            flush()
            if ch["u"] in (0x0A, 0x0D):
                line_id += 1
            prev = None
            continue
        if ch["u"] in SPACE or ch["x1"] <= ch["x0"]:
            flush(); prev = None
            continue
        if prev is not None:
            gap = ch["x0"] - prev["x1"]
            jump = abs((ch["y0"] + ch["y1"]) / 2 - (prev["y0"] + prev["y1"]) / 2) > 0.6 * max(prev["y1"] - prev["y0"], 1)
            if jump or gap < -0.6 * max(prev["size"], 1):
                flush(); line_id += 1
            elif gap > 0.3 * max(prev["size"], 1):
                flush()
        cur.append(ch); prev = ch
    flush()
    return words
