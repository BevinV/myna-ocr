"""12-20 plan Pillar 6 (vector first; MYNA_VECCHART): de-render vector charts in born-digital PDF pages into data tables.
No weights.  PDF user space (points, y up).  v0: vertical / horizontal bars (grouped, stacked) and line series with a
numeric value axis; categories from the text under (or left of) the plot; series names from legend swatches; values from
printed data labels when present, else from the axis fit."""
from __future__ import annotations

import ctypes
import re
from collections import defaultdict

import numpy as np
import pypdfium2 as pdfium
import pypdfium2.raw as R

GUARD = True
_YEAR = re.compile(r"^(FY\s?)?(19|20)\d\d([/\-–](19|20)?\d\d)?$")


def _name_ok(t: str) -> bool:   # a legend name: not a number, unless it is a year ('2022', '2023/24', 'FY2021')
    return parse_num(t) is None or bool(_YEAR.match(t.strip()))


_NUM = re.compile(r"^[\(\-−–+]?[$€£¥]?\s*[\(\-−–+]?\d[\d,.\s]*\d?\s*[%‰]?\)?$|^[\(\-−–+]?[$€£¥]?\d+[%‰]?\)?$")   # 12-21: '+0.6' too
# 12-21 charts round 2: financial labels - a currency (US$ / R$ / CHF / EUR ...) with the sign before or after it and a magnitude
# suffix (bn / mn / m / k / B / M / x / mio / mrd): '€-1.3bn', '$1.2B', '£0.5m', 'US$3.2bn', '12k', '3.4x'.  Gold tables keep the
# printed number ('€-1.3bn' -> -1.3), so currency and suffix are stripped, the value unscaled.
_CUR = r"(?:US\$|A\$|C\$|R\$|HK\$|S\$|CHF|EUR|USD|GBP|JPY|[$€£¥₹])"
_SUF = r"(?:bn|bln|mn|mln|mio|mrd|m|k|b|B|M|K|x|×)"
_NUM2 = re.compile(r"^\(?[+\-−–]?" + _CUR + r"?\s*[+\-−–]?(\d[\d,]*(?:\.\d+)?)\s*" + _SUF + r"\)?$")


def parse_num(s: str):
    t = s.strip().replace("\u2009", "").replace("\u202f", "").replace(" ", "")
    if t and not _NUM.match(t):
        m2 = _NUM2.match(t)
        if m2 is None:
            m3 = re.match(r"^\(?[+\-−–]?" + _CUR + r"[+\-−–]?\d", t)   # a currency with the sign after it: '€-1.3'
            if m3 is None or not _NUM.match(re.sub(_CUR, "", t, count=1)):
                return None
            t = re.sub(_CUR, "", t, count=1)
        else:
            neg2 = bool(re.match(r"^\(?[+]?[\-−–]|^\(?" + _CUR + r"\s*[\-−–]", t)) or (t.startswith("(") and t.endswith(")") and not re.match(r"^\(" + _CUR + r"?\+", t))
            d = m2.group(1)
            d = d.replace(",", "") if re.fullmatch(r"\d{1,3}(,\d{3})+(\.\d+)?", d) else d.replace(",", ".") if d.count(",") == 1 and "." not in d else d.replace(",", "")
            try:
                v = float(d)
            except ValueError:
                return None
            return (-v if neg2 else v) + 0.0
    if not t:
        return None
    neg = t.startswith(("-", "−", "–")) or (t.startswith("(") and t.endswith(")") and not re.match(r"^\([$€£¥]?\+", t)) or bool(re.match(r"^\(?[$€£¥]\s*[\-−–]", t))   # '(+3)' = +3 (a signed change in brackets), '(3)' = -3
    t = t.strip("()-−–+$€£¥%‰")
    if t.count(",") and t.count(".") == 0 and re.fullmatch(r"\d{1,3}(,\d{3})+", t):
        t = t.replace(",", "")
    elif t.count(",") == 1 and t.count(".") == 0:
        t = t.replace(",", ".")   # 3,5 (decimal comma)
    else:
        t = t.replace(",", "")
    try:
        v = float(t)
    except ValueError:
        return None
    return (-v if neg else v) + 0.0   # -0.0 -> 0.0


def _mat(o):
    m = R.FS_MATRIX()
    if R.FPDFPageObj_GetMatrix(o, ctypes.byref(m)):
        return (m.a, m.b, m.c, m.d, m.e, m.f)
    return (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def _compose(p, c):   # apply c then p
    a1, b1, c1, d1, e1, f1 = c
    a2, b2, c2, d2, e2, f2 = p
    return (a1 * a2 + b1 * c2, a1 * b2 + b1 * d2, c1 * a2 + d1 * c2, c1 * b2 + d1 * d2, e1 * a2 + f1 * c2 + e2, e1 * b2 + f1 * d2 + f2)


def _ap(m, x, y):
    return (m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5])


def _color(fn, o):
    r, g, b, a = ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint()
    if fn(o, ctypes.byref(r), ctypes.byref(g), ctypes.byref(b), ctypes.byref(a)):
        return (r.value, g.value, b.value), a.value
    return None, 0


def graphics(page):
    """-> list of dicts: kind 'path', subpaths [[(x, y), ...]], closed flags, fill colour or None, stroke colour or None."""
    out = []

    def walk(objs, M, depth):
        for o in objs:
            t = R.FPDFPageObj_GetType(o)
            m = _compose(M, _mat(o))
            if t == R.FPDF_PAGEOBJ_FORM and depth < 6:
                n = R.FPDFFormObj_CountObjects(o)
                walk([R.FPDFFormObj_GetObject(o, i) for i in range(n)], m, depth + 1)
            elif t == R.FPDF_PAGEOBJ_PATH:
                fm, st = ctypes.c_int(), ctypes.c_int()
                R.FPDFPath_GetDrawMode(o, ctypes.byref(fm), ctypes.byref(st))
                fill = _color(R.FPDFPageObj_GetFillColor, o) if fm.value else (None, 0)
                stroke = _color(R.FPDFPageObj_GetStrokeColor, o) if st.value else (None, 0)
                if stroke[1] <= 0 and (fill[1] <= 0 or _light(fill[0])):
                    continue   # 12-21 speed: unpainted (clip) or near-white fill-only path - nothing downstream reads it
                subs, cur, closed, bz = [], [], [], 0
                for i in range(R.FPDFPath_CountSegments(o)):
                    sg = R.FPDFPath_GetPathSegment(o, i)
                    x, y = ctypes.c_float(), ctypes.c_float()
                    R.FPDFPathSegment_GetPoint(sg, ctypes.byref(x), ctypes.byref(y))
                    p = _ap(m, x.value, y.value)
                    st_ = R.FPDFPathSegment_GetType(sg)
                    if st_ == R.FPDF_SEGMENT_MOVETO and cur:
                        subs.append(cur); closed.append(False); cur = []
                    if st_ == R.FPDF_SEGMENT_BEZIERTO:   # a cubic curve = 2 control points + its end point: keep the end
                        bz += 1
                        if bz % 3:
                            continue
                    else:
                        bz = 0
                    cur.append(p)
                    if R.FPDFPathSegment_GetClose(sg):
                        subs.append(cur); closed.append(True); cur = []
                if cur:
                    subs.append(cur); closed.append(False)
                out.append({"subs": subs, "closed": closed, "fill": fill[0] if fill[1] > 0 else None,
                            "stroke": stroke[0] if stroke[1] > 0 else None})

    n = R.FPDFPage_CountObjects(page.raw)
    walk([R.FPDFPage_GetObject(page.raw, i) for i in range(n)], (1.0, 0.0, 0.0, 1.0, 0.0, 0.0), 0)
    return out


def text_runs(page):
    """-> [(text, x0, y0, x1, y1)] text rectangles of the page (pdfium's runs), PDF space; kerned / tracked pieces on one
    baseline with a gap under 0.25 line heights are joined ('e' 'r' 'n' -> 'ern', '(5' '0' -> '(50')."""
    tp = page.get_textpage()
    raw, holes = [], []
    cap = 2 * R.FPDFText_CountChars(tp) + 64   # UTF-16 units: astral-plane characters take 2   # 12-21 speed: one reused buffer, no page-bbox query per run (the helper's extras)
    buf = ctypes.create_string_buffer(cap * 2); bp = ctypes.cast(buf, ctypes.POINTER(ctypes.c_ushort))
    for i in range(tp.count_rects()):
        l, b, r, t = tp.get_rect(i)
        n = R.FPDFText_GetBoundedText(tp, l, t, r, b, bp, cap)   # filled: the count includes pdfium's terminating NUL
        if n >= cap:   # never expected: fall back to the helper
            s = tp.get_text_bounded(l, b, r, t)
        else:
            s = buf.raw[:max(n - 1, 0) * 2].decode("utf-16-le", errors="ignore")
        s = s.strip()
        if s and ROTSKIP and len(s) <= 2:   # 12-21 night: per-letter rects of rotated labels ('a' 'i' 'n' ...) - rotated_runs reads them
            ci = R.FPDFText_GetCharIndexAtPos(tp, (l + r) / 2, (b + t) / 2, max((r - l) / 2, 0.5), max((t - b) / 2, 0.5))
            if ci >= 0:
                ang = R.FPDFText_GetCharAngle(tp, ci)
                if ang >= 0 and abs(__import__("math").sin(ang)) >= 0.3:
                    continue
        if s:
            raw.append([" ".join(s.split()), l, b, r, t])
        elif HOLES and r - l >= 0.8 and t - b >= 0.3:   # 12-21 night: an inked blank = a glyph without a Unicode map ('-' is flat)
            holes.append((l, b, r, t))
    tp.close()
    if LINESORT:   # 12-21 night: pieces of one baseline whose bottoms differ by a rounding step ('1' at 576.8, '0' at 576.7)
        raw.sort(key=lambda z: z[2])   # were sorted apart and never joined: cluster into lines first, then left to right
        lines_, cur = [], []
        for z in raw:
            if cur and abs(z[2] - cur[0][2]) > 0.25 * max(min(cur[0][4] - cur[0][2], z[4] - z[2]), 1.0):   # the smaller height: a big title piece must not merge small lines
                lines_.append(cur); cur = []
            cur.append(z)
        if cur:
            lines_.append(cur)
        raw = [z for ln in lines_ for z in sorted(ln, key=lambda q: q[1])]
    else:
        raw.sort(key=lambda z: (round(z[2], 0), z[1]))
    out = []
    for z in raw:
        if out:
            p = out[-1]; h = max(p[4] - p[2], z[4] - z[2], 1.0)
            same_line = abs(p[2] - z[2]) <= 0.25 * h and abs(p[4] - z[4]) <= 0.35 * h
            dig = DIGJOIN and 0.25 * h < z[1] - p[3] <= 0.5 * h and bool(re.fullmatch(r"[\d.,]+", p[0]) and re.fullmatch(r"[\d.,]+%?", z[0])) and \
                not any(p[3] - 0.5 <= (hl + hr) / 2 <= z[1] + 0.5 and p[2] - 0.35 * h <= (hb + ht) / 2 <= p[4] + 0.1 * h
                        for hl, hb, hr, ht in holes + [(q[1], q[2], q[3], q[4]) for q in raw if q is not z and q is not p])   # 12-21 night: tabular figures
            # ('1' in a digit-wide cell), never across an unmapped glyph or another piece ('2019' '-' '22' sorted apart by its baseline)
            trk = TRACKJOIN and len(z[0]) <= 2 and p[5] <= 2 and z[0][:1].isalpha() and p[0][-1:].isalpha()   # 12-21 night: tracked
            if same_line and 0 <= z[1] - p[3] <= (0.5 if dig else 0.34 if trk else 0.25) * h:   # letters one rect each ('C' 'h' 'i' 'n' 'a')
                p[0] += z[0]; p[3] = max(p[3], z[3]); p[2] = min(p[2], z[2]); p[4] = max(p[4], z[4]); p[5] = len(z[0]); continue
        out.append(z + [len(z[0])])
    if TRACKJOIN:   # pass 2: a 1-2 letter piece sorted off its line (a descender 'p' rounds to another bottom) joins the run it
        bk = defaultdict(list)   # touches (one pass, left to right; runs bucketed by height band)
        for o in out:
            bk[int((o[2] + o[4]) / 8)].append(o)
        gone = set()
        for q in sorted((q for q in out if len(q[0]) <= 2 and (q[0][:1].isalpha() or q[0].isdigit())), key=lambda q: q[1]):
            hq = max(q[4] - q[2], 1.0); yb = int((q[2] + q[4]) / 8)
            for o in bk[yb - 1] + bk[yb] + bk[yb + 1]:
                if o is q or id(o) in gone:
                    continue
                ho = max(o[4] - o[2], 1.0); ov = min(o[4], q[4]) - max(o[2], q[2])
                same = (q[0].isdigit() and o[0][:1].isdigit() and o[0][-1:].isdigit()) or (q[0][:1].isalpha() and o[0][-1:].isalpha())
                if not same or ov < 0.5 * min(ho, hq):
                    continue
                if q[0][:1].isalpha() and 0 <= q[1] - o[3] <= 0.34 * max(ho, hq):
                    o[0] += q[0]; o[3] = max(o[3], q[3]); gone.add(id(q))   # x only: a descender must not move the run's row
                    break
                if q[0].isdigit() and re.fullmatch(r"[\d.,]+%?", o[0]) and 0 <= o[1] - q[3] <= 0.5 * max(ho, hq):   # '1' sorted after its '0'
                    o[0] = q[0] + o[0]; o[1] = min(o[1], q[1]); gone.add(id(q))
                    break
        if gone:
            out = [o for o in out if id(o) not in gone]
    if holes:   # a number right after an unmapped glyph ('-' / '4' drawn without a map: '-10' reads '10', '40' reads '0') is unknown
        hb_ = defaultdict(list)
        for q in holes:
            hb_[int((q[1] + q[3]) / 2 / 8)].append(q)
        for z in out:
            if parse_num(z[0]) is None:
                continue
            h = max(z[4] - z[2], 1.0); yk = int((z[2] + z[4]) / 2 / 8)
            if any(z[2] - 0.35 * h <= (hb + ht) / 2 <= z[4] + 0.1 * h and (-0.5 <= z[1] - hr <= 0.3 * h or -0.5 <= hl - z[3] <= 0.3 * h)
                   for hl, hb, hr, ht in hb_[yk - 1] + hb_[yk] + hb_[yk + 1]):
                z[0] = "\ufffd" + z[0]
    return [tuple(z[:5]) for z in out]


def rotated_runs(page):
    """12-21 charts round 2: text drawn at an angle (45 / 90 degree category labels) -> [(text, ax, ay, (x0, y0, x1, y1))], PDF
    space.  Characters of one run share an angle and follow each other; the text is read along the baseline direction
    (projection on (cos a, sin a)); the anchor is the run's top-most point (the end nearest an x axis above it)."""
    import math
    tp = page.get_textpage()
    n = tp.count_chars()
    ox, oy = ctypes.c_double(), ctypes.c_double()
    l, r_, b, t = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
    chars = []
    for i in range(n):
        a = R.FPDFText_GetCharAngle(tp, i)
        if a < 0 or abs(math.sin(a)) < 0.3:   # level text (or no angle): the horizontal runs cover it
            continue
        u = R.FPDFText_GetUnicode(tp, i)
        if not u:
            continue
        c = chr(u)
        R.FPDFText_GetCharOrigin(tp, i, ctypes.byref(ox), ctypes.byref(oy))
        R.FPDFText_GetCharBox(tp, i, ctypes.byref(l), ctypes.byref(r_), ctypes.byref(b), ctypes.byref(t))
        chars.append((i, c, a, ox.value, oy.value, (l.value, b.value, r_.value, t.value)))
    tp.close()
    runs, cur = [], []
    for ch in chars:
        if cur:
            p_ = cur[-1]
            size = max(p_[5][3] - p_[5][1], p_[5][2] - p_[5][0], 2.0)
            if ch[0] != p_[0] + 1 or abs(ch[2] - p_[2]) > 0.1 or math.hypot(ch[3] - p_[3], ch[4] - p_[4]) > 2.5 * size:
                runs.append(cur); cur = []
        cur.append(ch)
    if cur:
        runs.append(cur)
    mg = []   # 12-21 night: pieces of one label split in the char stream ('Canad' 'a') - same angle, same line, end to end
    for rn in runs:
        if mg:
            p_ = mg[-1]; a0 = p_[0][2]; nx, ny = math.sin(a0), math.cos(a0)   # normal of a clockwise angle
            size = max(max(z[5][3] - z[5][1], z[5][2] - z[5][0]) for z in p_ + rn)
            perp = abs((rn[0][3] - p_[-1][3]) * nx + (rn[0][4] - p_[-1][4]) * ny)
            if abs(rn[0][2] - a0) <= 0.1 and perp <= 0.3 * size and math.hypot(rn[0][3] - p_[-1][3], rn[0][4] - p_[-1][4]) <= 2.0 * size:
                if len("".join(z[1] for z in rn).strip()) >= 3 and "".join(z[1] for z in rn).strip() in "".join(z[1] for z in p_):
                    continue   # a piece drawn twice (fake bold / overprint): already in the label
                p_.extend(rn); continue
        mg.append(list(rn))
    runs = mg
    out = []
    for rn in runs:
        a = rn[0][2]; ux, uy = math.cos(a), -math.sin(a)   # 12-21 night: pdfium's char angle is clockwise (4.71 = reading upward)
        rn = sorted(rn, key=lambda z: z[3] * ux + z[4] * uy)
        txt = " ".join("".join(z[1] for z in rn).split())
        if not txt:
            continue
        top = max(rn, key=lambda z: z[5][3])
        bx = (min(z[5][0] for z in rn), min(z[5][1] for z in rn), max(z[5][2] for z in rn), max(z[5][3] for z in rn))
        out.append((txt, (top[5][0] + top[5][2]) / 2.0, top[5][3], bx))
    return out


def _is_rect(pts):
    q = pts[:4] if len(pts) >= 5 and abs(pts[0][0] - pts[-1][0]) < 0.01 and abs(pts[0][1] - pts[-1][1]) < 0.01 else pts
    if len(q) != 4:
        return None
    xs, ys = sorted({round(p[0], 1) for p in q}), sorted({round(p[1], 1) for p in q})
    if len(xs) != 2 or len(ys) != 2:
        return None
    return (xs[0], ys[0], xs[1], ys[1])


def _light(c):
    return c is None or min(c) >= 235


def _gray(c):
    return c is not None and max(c) - min(c) <= 12


def primitives(G, W, H):
    rects, lines, segs_by = [], [], {}
    for g in G:
        if g["fill"] is not None and not _light(g["fill"]):
            for pts, _ in zip(g["subs"], g["closed"]):
                r = _is_rect(pts)
                if r and r[2] - r[0] >= 0.6 and r[3] - r[1] >= 0.3 and (r[2] - r[0]) * (r[3] - r[1]) < 0.35 * W * H:
                    rects.append((r, g["fill"]))
        if g["stroke"] is not None and g["fill"] is None and not _light(g["stroke"]):
            for pts in g["subs"]:
                if len(pts) >= 2:
                    segs_by.setdefault(g["stroke"], []).append(list(pts))
    samples = []
    for g in G:   # small filled markers of any shape (circles, rounded squares): legend swatches
        if g["fill"] is not None and not _light(g["fill"]):
            for pts in g["subs"]:
                if len(pts) >= 3:
                    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
                    w, h = max(xs) - min(xs), max(ys) - min(ys)
                    if 1.5 <= w <= 16 and 1.5 <= h <= 16 and 0.4 <= w / h <= 2.5 and _is_rect(pts) is None:
                        samples.append(((min(xs), min(ys), max(xs), max(ys)), g["fill"]))
    if MARKERS:   # 12-21 night: hollow markers (white-filled or unfilled outlines: open diamonds / circles), by stroke colour
        for g in G:
            if g["stroke"] is not None and not _light(g["stroke"]) and (g["fill"] is None or _light(g["fill"])):
                for pts, cl_ in zip(g["subs"], g["closed"]):
                    if len(pts) >= 4 and (cl_ or (abs(pts[0][0] - pts[-1][0]) < 0.3 and abs(pts[0][1] - pts[-1][1]) < 0.3)):
                        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
                        w, h = max(xs) - min(xs), max(ys) - min(ys)
                        if 1.5 <= w <= 16 and 1.5 <= h <= 16 and 0.4 <= w / h <= 2.5 and _is_rect(pts) is None:
                            samples.append(((min(xs), min(ys), max(xs), max(ys)), g["stroke"]))
    for col, segs in segs_by.items():   # short straight horizontal strokes: legend line samples
        for s_ in segs:
            if len(s_) == 2 and abs(s_[0][1] - s_[1][1]) < 0.3 and 5 <= abs(s_[1][0] - s_[0][0]) <= 45:
                samples.append(((min(s_[0][0], s_[1][0]), s_[0][1] - 0.5, max(s_[0][0], s_[1][0]), s_[0][1] + 0.5), col))
    for col, segs in segs_by.items():   # chain a colour's pieces into polylines (endpoints within 0.6 pt)
        segs = [s_ for s_ in segs if max(p[0] for p in s_) - min(p[0] for p in s_) >= 0.3 or len(s_) > 2]
        segs.sort(key=lambda s_: min(p[0] for p in s_))
        chains = []
        for s_ in segs:
            if s_[0][0] > s_[-1][0]:
                s_ = s_[::-1]
            for ch in chains:
                if abs(ch[-1][0] - s_[0][0]) <= 0.6 and abs(ch[-1][1] - s_[0][1]) <= 0.6:
                    ch.extend(s_[1:]); break
            else:
                chains.append(list(s_))
        for pts in chains:
            xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
            obl = sum(1 for a, b in zip(pts, pts[1:]) if abs(b[0] - a[0]) > 0.3 and abs(b[1] - a[1]) > 0.3)
            if len(pts) >= 3 and max(xs) - min(xs) > 20 and max(ys) - min(ys) > 2 and obl >= max(1, 0.3 * (len(pts) - 1)) \
                    and all(b[0] >= a[0] - 0.5 for a, b in zip(pts, pts[1:])):   # oblique segments: not an axis / gridline / step
                lines.append((pts, col))   # a data line: >= 3 points, varying y (gridlines / axes are straight)
    return rects, lines, samples


def _extend_name(first, runs, swatch_xs, swatch_ys=None):
    """A legend name = the run right of its swatch plus the runs that continue it on the same line (gap < 0.6 line
    heights), stopping at the next swatch ('Not' 'important' -> 'Not important')."""
    t, x0, y0, x1, y1 = first
    h = max(y1 - y0, 1.0); parts, last = [t], x1
    for u, a, b, c, d in sorted(runs, key=lambda z: z[1]):
        if a <= last or a - last > 0.6 * h or abs((b + d) / 2 - (y0 + y1) / 2) > 0.4 * h:
            continue
        if any(last <= sx <= a for sx in swatch_xs):
            break
        parts.append(u); last = c
    if LEGWRAP and swatch_ys is not None:   # 12-21 night: a two-line legend entry ('Contracts and' / 'Professional Fees')
        for u, a, b, c, d in runs:
            hu = max(d - b, 1.0)
            if abs(a - x0) <= 1.5 and 0 <= y0 - d <= 0.5 * h and abs(hu - h) <= 0.3 * h and parse_num(u) is None and \
                    not any(b - 2 <= sy <= d + 2 for sy in swatch_ys):
                parts.append(u); break
    return " ".join(parts)


LEGEND_GAP = [8.0]   # pt between a swatch and its name (the raster path widens it: OCR word boxes are loose)


def legend(rects, runs, samples=()):
    """Small square swatches (or line samples) with text right of them -> {colour: name}, and the swatch rects to drop."""
    names, drop, unnamed = {}, set(), []
    for r, c in samples:
        yc = (r[1] + r[3]) / 2
        best = None
        for t, x0, y0, x1, y1 in runs:
            if 0 <= x0 - r[2] <= LEGEND_GAP[0] and y0 - 2 <= yc <= y1 + 2 and _name_ok(t) and (best is None or x0 < best[1]):
                best = (t, x0)
        if best:
            names.setdefault(c, []).append((best[0], r))
    for k, (r, c) in enumerate(rects):
        w, h = r[2] - r[0], r[3] - r[1]
        if not (1.5 <= w <= 24 and 1.5 <= h <= 16 and 0.4 <= w / h <= 3.0):
            continue
        yc = (r[1] + r[3]) / 2
        best = None
        if w <= 16:   # text-layer legends: square-ish swatches up to 16 pt (wider ones are often short bars with a label)
            for run in runs:
                t, x0, y0, x1, y1 = run
                if 0 <= x0 - r[2] <= LEGEND_GAP[0] and y0 - 2 <= yc <= y1 + 2 and _name_ok(t):
                    if best is None or x0 < best[1]:
                        best = (t, x0, run)
        if best:
            sw = [rr[0] for rr, _ in rects if 1.5 <= rr[2] - rr[0] <= 16 and 1.5 <= rr[3] - rr[1] <= 16]
            sy = [(rr[1] + rr[3]) / 2 for rr, _ in rects if 1.5 <= rr[2] - rr[0] <= 16 and 1.5 <= rr[3] - rr[1] <= 16]
            names.setdefault(c, []).append((_extend_name(best[2], runs, sw, sy), r)); drop.add(k)
        elif not any(0 <= x0 - r[2] <= LEGEND_GAP[0] and y0 - 2 <= yc <= y1 + 2 for t, x0, y0, x1, y1 in runs):
            unnamed.append(k)   # no text at all beside it: legend text may be glyph outlines (OCR only for a confirmed chart)
    return names, drop, unnamed


def _names_for(names: dict, box) -> dict:
    """{colour: name} for one chart: per colour, the legend entry nearest the chart's box (multi-chart pages reuse palettes)."""
    x0, y0, x1, y1 = box
    out = {}
    for c, entries in names.items():
        def dist(e):
            r = e[1]; cx, cy = (r[0] + r[2]) / 2, (r[1] + r[3]) / 2
            return max(x0 - cx, 0, cx - x1) + max(y0 - cy, 0, cy - y1)
        best = min(entries, key=dist)
        if dist(best) <= 1e9:
            out[c] = best[0]
    return out


_CAPTION_WORD = __import__("re").compile(r"^\s*(figure|fig\.|chart|graph|table|source|note|exhibit)\b", __import__("re").I)


def _full_box(box, runs, names, cols):
    """12-21: the chart's region as a reader sees it (PB2 layout grades a chart as one Picture region holding its labels):
    the plot box plus the tick numbers beside it, the category labels hugging its left edge or under its axis, and the
    legend entries of its own series (<= 160 pt away).  Body text next to the chart is not taken."""
    x0, y0, x1, y1 = box; X0, Y0, X1, Y1 = box
    caps = [(b, d) for t, a, b, c, d in runs if _CAPTION_WORD.match(t)]   # caption lines (pdfium splits them in pieces)
    for t, a, b, c, d in runs:
        cy = (b + d) / 2; cx = (a + c) / 2; num = parse_num(t) is not None
        if any(cb - 1 <= cy <= cd + 1 for cb, cd in caps):
            continue   # a piece of a caption line (its year / number pieces are not axis labels)
        left = ((num and y0 - 40 <= cy <= y1 + 40 and x0 - 35 <= c <= x0 + 3) or
                (y0 - 12 <= cy <= y1 + 12 and x0 - 25 <= c <= x0 + 3)) and a >= x0 - 220
        right = y0 - 40 <= cy <= y1 + 40 and num and x1 - 3 <= a <= x1 + 35
        under = x0 - 30 <= cx <= x1 + 30 and y0 - 48 <= b and d <= y0 + 3
        top = (x0 - 10 <= a and c <= x1 + 10 and y1 - 3 <= b <= y1 + 30 and len(t.split()) <= 8
               )   # legend row / top tick
        if left or right or under or top:
            X0, Y0, X1, Y1 = min(X0, a), min(Y0, b), max(X1, c), max(Y1, d)
    for col in cols:
        best = None
        for e in names.get(col, ()):
            r = e[1]; dd = max(x0 - r[2], 0, r[0] - x1) + max(y0 - r[3], 0, r[1] - y1)
            if dd <= 160 and (best is None or dd < best[0]):
                best = (dd, r)
        if best:   # the legend swatch (or a direct label's text) plus the name text just right of a swatch
            r = best[1]; X0, Y0, X1, Y1 = min(X0, r[0]), min(Y0, r[1]), max(X1, r[2]), max(Y1, r[3])
            for t, a, b, c, d in runs:
                if r[2] - 2 <= a <= r[2] + 12 and b <= (r[1] + r[3]) / 2 <= d:
                    X0, Y0, X1, Y1 = min(X0, a), min(Y0, b), max(X1, c), max(Y1, d)
    return (X0, Y0, X1, Y1)


def _coarse_groups(boxes, pad, W, H, cell=2.0):
    """12-21 speed: a superset of _clusters(boxes, pad) - boxes grown by pad / 2 + 2 cells drawn on a cell-pt grid,
    one group per connected component (boxes within pad of each other always share one)."""
    import cv2
    gw, gh = int(W / cell) + 8, int(H / cell) + 8
    m = np.zeros((gh, gw), np.uint8); g = pad / 2.0 + 2 * cell
    for x0, y0, x1, y1 in boxes:
        cv2.rectangle(m, (max(int((x0 - g) / cell), 0), max(int((y0 - g) / cell), 0)),
                      (min(int((x1 + g) / cell) + 1, gw - 1), min(int((y1 + g) / cell) + 1, gh - 1)), 1, -1)
    _, lab = cv2.connectedComponents(m, connectivity=8)
    out = defaultdict(list)
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        cx = min(max(int((x0 + x1) / 2 / cell), 0), gw - 1); cy = min(max(int((y0 + y1) / 2 / cell), 0), gh - 1)
        out[int(lab[cy, cx])].append(i)
    return list(out.values())


def _clusters(boxes, pad):
    n = len(boxes); parent = list(range(n))
    def f(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    if n <= 40:
        for i in range(n):
            for j in range(i + 1, n):
                a, b = boxes[i], boxes[j]
                if a[0] - pad <= b[2] and b[0] - pad <= a[2] and a[1] - pad <= b[3] and b[1] - pad <= a[3]:
                    parent[f(i)] = f(j)
    else:   # 12-21 speed: the same links, tested only between boxes sharing a grid cell (boxes grown by pad / 2 + 1)
        g = max(12.0, 2.0 * pad)
        cells = defaultdict(list)
        for i, a in enumerate(boxes):
            h = pad / 2.0 + 1.0
            for cx in range(int((a[0] - h) // g), int((a[2] + h) // g) + 1):
                for cy in range(int((a[1] - h) // g), int((a[3] + h) // g) + 1):
                    cells[(cx, cy)].append(i)
        seen = set()
        for members in cells.values():
            for x in range(len(members)):
                i = members[x]; a = boxes[i]
                for y in range(x + 1, len(members)):
                    j = members[y]
                    if (i, j) in seen:
                        continue
                    seen.add((i, j)); b = boxes[j]
                    if a[0] - pad <= b[2] and b[0] - pad <= a[2] and a[1] - pad <= b[3] and b[1] - pad <= a[3]:
                        parent[f(i)] = f(j)
    g = defaultdict(list)
    for i in range(n):
        g[f(i)].append(i)
    return list(g.values())


def _fit_axis(ticks, coord):
    """ticks [(value, coordinate)] -> (a, b) with value = a * coord + b, or None.  Robust: the worst-fitting tick is
    dropped and the fit redone (a stray number in the label column) while >= 3 ticks and >= 60 % of them remain;
    accepted when every kept tick is within 2 % of the value range."""
    if len(ticks) < 3:
        return None
    r0 = _fit_greedy(ticks)
    if r0 is not None or not RANSAC:
        return r0
    v = np.array([t[0] for t in ticks], float); c = np.array([t[1] for t in ticks], float)
    if len(v) <= 40:   # 12-21 night: consensus over tick pairs - one far stray (a footnote '3' 100 pt away) pulls the
        best = None               # least-squares line so the greedy drop removes a true tick first
        need = max(3, int(np.ceil(0.6 * len(v))))
        for i in range(len(v)):
            for j in range(i + 1, len(v)):
                if abs(c[j] - c[i]) < 2 or v[j] == v[i]:
                    continue
                a_ = (v[j] - v[i]) / (c[j] - c[i]); b_ = v[i] - a_ * c[i]
                inl = np.abs(v - (a_ * c + b_)) <= 0.02 * max(np.ptp(v), 1e-9)
                if inl.sum() >= need and (best is None or inl.sum() > best.sum()):
                    best = inl
        if best is None:
            return None
        vv, cc = v[best], c[best]
        if np.ptp(cc) < 5 or len(set(vv.tolist())) < 3 or len(vv) < 4:
            return None
        o = np.argsort(cc); dc = np.diff(cc[o]); dv = np.diff(vv[o])   # tick labels: evenly stepped (whole multiples of one
        st = float(np.min(np.abs(dc[np.abs(dc) > 1e-6]))) if np.any(np.abs(dc) > 1e-6) else 0.0   # step) - bar-top data labels are not
        if st <= 0 or np.any(np.abs(dc / st - np.round(dc / st)) > 0.1) or np.any(np.round(dc / st) < 1) or \
                np.ptp(dv / np.round(dc / st)) > 1e-6 * max(1.0, float(np.max(np.abs(dv)))):
            return None
        a, b = np.polyfit(cc, vv, 1)
        if np.abs(vv - (a * cc + b)).max() <= 0.02 * max(np.ptp(vv), 1e-9):
            return float(a), float(b)
        return None
    return None


def _fit_greedy(ticks):
    v = np.array([t[0] for t in ticks], float); c = np.array([t[1] for t in ticks], float)
    keep = np.ones(len(v), bool)
    while keep.sum() >= max(3, int(np.ceil(0.6 * len(v)))):
        vv, cc = v[keep], c[keep]
        if np.ptp(cc) < 5 or len(set(vv.tolist())) < 3:
            return None
        a, b = np.polyfit(cc, vv, 1)
        res = np.abs(vv - (a * cc + b))
        if res.max() <= 0.02 * max(np.ptp(vv), 1e-9):
            return float(a), float(b)
        keep[np.flatnonzero(keep)[int(np.argmax(res))]] = False
    return None


def _fmt(v, step):
    if step <= 0:
        return f"{v:g}"
    d = max(0, int(-np.floor(np.log10(step)))) + 1   # one decimal finer than the tick step
    return f"{v:.{d}f}"


def charts(pdf_path, page_index=0, ocr=None, skip=()):
    doc = pdfium.PdfDocument(pdf_path)
    try:
        return charts_page(doc[page_index], ocr, skip)
    finally:
        doc.close()


LOCAL_PAD = __import__("os").environ.get("MYNA_VC_LOCALPAD", "0") == "1"   # 12-21 charts round 2 (off: +0.05 net with 12 up / 11 down on PB2 charts)
MAX_OBJECTS = 20000   # a page drawn with more objects (maps, plans) is not de-rendered (speed)
MAX_SEGMENTS = 120000   # nor one whose paths have more segments (12-20: PB2 chart pages <= 94k; maps / vector art 450k+
                        # segments were 97 % of the scan time on the OPB speed set)


def _count_objects(page) -> int:
    """Objects on the page (forms opened), or MAX_OBJECTS + 1 once the objects or their path segments pass the caps."""
    n, segs, todo = 0, 0, [R.FPDFPage_GetObject(page.raw, i) for i in range(R.FPDFPage_CountObjects(page.raw))]
    while todo and n <= MAX_OBJECTS:
        o = todo.pop(); n += 1; t = R.FPDFPageObj_GetType(o)
        if t == R.FPDF_PAGEOBJ_FORM:
            todo.extend(R.FPDFFormObj_GetObject(o, i) for i in range(R.FPDFFormObj_CountObjects(o)))
        elif t == R.FPDF_PAGEOBJ_PATH:
            segs += R.FPDFPath_CountSegments(o)
            if segs > MAX_SEGMENTS:
                return MAX_OBJECTS + 1
    return n


def _confirmed(group):
    """12-21 night (MYNA_VECCHART_GLYPHOCR): a group that is surely a chart before any OCR - coloured (not table-gray) bars of
    varying length (>= 3, length CV >= 0.1), or a coloured data line (oblique by construction)."""
    if any(g[2] == "line" and not _gray(g[1]) for g in group):
        return True
    bars = [g for g in group if g[2] == "bar"]
    if len(bars) < 3 or sum(1 for g in bars if _gray(g[1])) > 0.3 * len(bars):
        return False
    ws = np.array([g[0][2] - g[0][0] for g in bars]); hs = np.array([g[0][3] - g[0][1] for g in bars])
    vert = (np.std(ws) / max(np.mean(ws), 1e-6)) <= (np.std(hs) / max(np.mean(hs), 1e-6))
    ln = hs if vert else ws
    return float(np.std(ln) / max(np.mean(ln), 1e-6)) >= 0.1


def charts_page(pg, ocr=None, skip=(), strict=False):
    """Vector charts of one pdfium page -> tables (dicts: title, head, rows, box in PDF points).
    ocr(region) -> [(text, x0, y0, x1, y1)]: words read by OCR in a PDF-space region (axis labels drawn as outlined
    glyphs have no text); called only for a chart without a fitted value axis or with < 2 categories, and only on strips
    with almost no PDF text.  skip: boxes (PDF space) of tables the layout already found - no OCR there, and only a confident chart (coloured marks, >= 3 rows,
    bars of varying length; marked over_table) is kept there."""
    if _count_objects(pg) > MAX_OBJECTS:
        return []
    W, H = pg.get_size()
    G = graphics(pg)
    rects, lines, samples = primitives(G, W, H)
    pie_out, runs_p = [], None
    _rp = []
    def _runs_once():
        if not _rp:
            _rp.append(text_runs(pg))
        return _rp[0]
    if PIES and sum(1 for g in G if g["fill"] is not None and not _light(g["fill"]) and len(g["subs"]) == 1 and len(g["subs"][0]) >= 4) >= 2:
        pie_out = [t for t in _pies(G, _runs_once, lambda: legend(rects, _runs_once(), samples)[0], W, H)
                   if not any(min(t["box"][2], s_[2]) - max(t["box"][0], s_[0]) > 0 and min(t["box"][3], s_[3]) - max(t["box"][1], s_[1]) > 0 for s_ in skip)]
        runs_p = _rp[0] if _rp else None
    if len(rects) < 3 and not lines:   # no chart can form (>= 3 bars or a line): skip the text scan
        return pie_out
    # 12-21 speed: a coarse check before the text scan.  All rects (legend swatches not yet dropped), a pad never smaller
    # than the real one: every real group lies inside one of these, so none qualifying here means none qualifies later.
    b0 = [r for r in rects if min(r[0][2] - r[0][0], r[0][3] - r[0][1]) <= 40 or max(r[0][2] - r[0][0], r[0][3] - r[0][1]) <= 0.25 * max(W, H)]
    pad0 = max(6.0, 1.6 * max((min(r[2] - r[0], r[3] - r[1]) for r, _ in b0), default=0.0))
    box0 = [r for r, _ in b0] + [(min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts)) for pts, _ in lines]
    kind0 = [1] * len(b0) + [2] * len(lines)
    def _can(cl):
        nb_ = sum(1 for i in cl if kind0[i] == 1); nl_ = sum(1 for i in cl if kind0[i] == 2)
        if nb_ < 3 and nl_ < 1:
            return False
        xs0 = min(box0[i][0] for i in cl); ys0 = min(box0[i][1] for i in cl); xs1 = max(box0[i][2] for i in cl); ys1 = max(box0[i][3] for i in cl)
        return (xs1 - xs0) * (ys1 - ys0) >= 2000
    if not any(_can(cl) for cl in _coarse_groups(box0, pad0, W, H)):
        return pie_out
    runs = runs_p if pie_out is not None and runs_p is not None else text_runs(pg)
    hlines = [(p[0][1], min(p[0][0], p[1][0]), max(p[0][0], p[1][0])) for g in G if g["stroke"] is not None
              for p in g["subs"] if len(p) == 2 and abs(p[0][1] - p[1][1]) < 0.2 and abs(p[0][0] - p[1][0]) >= 2]
    return _core(rects, lines, samples, runs, hlines, lambda: rotated_runs(pg), W, H, ocr, skip, strict, pie_out)


def _core(rects, lines, samples, runs, hlines, rot_fn, W, H, ocr=None, skip=(), strict=False, pie_out=()):
    """12-21 night: the chart builder on primitives (vector page objects, or marks segmented from a raster chart image)."""
    pie_out = list(pie_out)
    names, drop, unnamed = legend(rects, runs, samples)
    _rc = []
    def _rot():   # 12-21: rotated runs read once per page, only when a chart needs them
        if not _rc:
            _rc.append(rot_fn())
        return _rc[0]
    for pts, col in lines:   # direct labels: text just right of a line's last point names it
        if col in names and any(abs(e[1][0] - pts[-1][0]) < 200 for e in names[col]):
            continue
        lx, ly = pts[-1]
        near = [(t, a, b, c, d) for t, a, b, c, d in runs if 0 <= a - lx <= 30 and b - 6 <= ly <= d + 6 and parse_num(t) is None]
        if near:
            z = min(near, key=lambda q: q[1]); names.setdefault(col, []).append((z[0], (z[1], z[2], z[3], z[4])))
    bars = [(r, c) for k, (r, c) in enumerate(rects) if k not in drop]

    out = []
    bars = [(r, c) for r, c in bars if min(r[2] - r[0], r[3] - r[1]) <= 40 or max(r[2] - r[0], r[3] - r[1]) <= 0.25 * max(W, H)]
    if CONTAINER and 3 <= len(bars) <= 3000:   # 12-21 night: a fill holding >= 2 other fills is a panel / background, not a bar
        A_ = np.array([r for r, _ in bars], float)
        inside = ((A_[None, :, 0] >= A_[:, None, 0] - 0.5) & (A_[None, :, 1] >= A_[:, None, 1] - 0.5) &
                  (A_[None, :, 2] <= A_[:, None, 2] + 0.5) & (A_[None, :, 3] <= A_[:, None, 3] + 0.5))
        np.fill_diagonal(inside, False)
        big = inside.sum(axis=1) >= 2
        if big.any():
            bars = [b for b, k in zip(bars, big) if not k]
    bw = [min(r[2] - r[0], r[3] - r[1]) for r, _ in bars]   # panel / background fills are not bars (they would merge charts)
    pad = max(6.0, 1.6 * float(np.median(bw))) if bw else 6.0   # bars of one chart are spaced about a bar width apart
    items = [(r, c, "bar") for r, c in bars] + [((min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts),
                                                  max(p[1] for p in pts)), c, "line", pts) for pts, c in lines]
    if not items:
        return pie_out
    if LOCAL_PAD:   # 12-21: the bar spacing of each region sets its own pad (a thin-bar chart beside a wide-bar one)
        bxs = [it[0] for it in items]
        wide = max(6.0, 1.6 * max(bw)) if bw else 6.0
        cls_ = []
        for coarse in _clusters(bxs, wide):
            lbw = [min(items[i][0][2] - items[i][0][0], items[i][0][3] - items[i][0][1]) for i in coarse if items[i][2] == "bar"]
            lp = max(6.0, 1.6 * float(np.median(lbw))) if lbw else pad
            cls_ += [[coarse[j] for j in sub] for sub in _clusters([bxs[i] for i in coarse], lp)]
        cls_.sort(key=min)
    else:
        cls_ = _clusters([it[0] for it in items], pad)
    linked = set()
    if ROWLINK:
        n0 = {tuple(sorted(cl)) for cl in cls_}
        cls_ = _rowlink(items, cls_)
        linked = {tuple(sorted(cl)) for cl in cls_} - n0
    gmap = {}
    if GROUPLINK:   # fallback groups: tried after the originals, only when none of their parts made a table
        n1 = {tuple(sorted(cl)) for cl in cls_}
        for m in _grouplink(items, cls_):
            km = tuple(sorted(m))
            if km not in n1:
                gmap[km] = [k for k in n1 if set(k) <= set(km)]
        linked |= set(gmap)
    if LINEMERGE:
        cls_ = _linemerge(items, cls_)
    split_done = set(); made = set()
    cls_ = list(cls_) + [list(k) for k in gmap]
    for cl in cls_:
        kc = tuple(sorted(cl))
        if kc in gmap and any(k in made for k in gmap[kc]):
            continue
        group = [items[i] for i in cl]
        nb = sum(1 for g in group if g[2] == "bar"); nl = sum(1 for g in group if g[2] == "line")
        if nb < 3 and nl < 1 and not (nb == 2 and _two_labelled([g[0] for g in group if g[2] == "bar"], runs)):
            continue
        x0 = min(g[0][0] for g in group); y0 = min(g[0][1] for g in group); x1 = max(g[0][2] for g in group); y1 = max(g[0][3] for g in group)
        if (x1 - x0) * (y1 - y0) < 2000:
            continue
        over = any(min(x1, t[2]) - max(x0, t[0]) > 0 and min(y1, t[3]) - max(y0, t[1]) > 0 and
                   (min(x1, t[2]) - max(x0, t[0])) * (min(y1, t[3]) - max(y0, t[1])) >= 0.3 * min((x1 - x0) * (y1 - y0), (t[2] - t[0]) * (t[3] - t[1]))
                   for t in skip)
        nm = _names_for(names, (x0, y0, x1, y1))
        mk_ = [(r, c) for r, c in samples if x0 - 2 <= (r[0] + r[2]) / 2 <= x1 + 2 and r[2] - r[0] <= 12 and
               not any(r is e[1] for es in names.values() for e in es)] if MARKERS else ()   # plot markers (not legend swatches)
        tb = _table(group, runs, nm, (x0, y0, x1, y1), hlines, rot=_rot, marks=mk_)
        if GRAYSPLIT and tb is None and tuple(sorted(cl)) not in split_done:   # 12-21 night: bars clustered with a shaded table
            ng = [i for i in cl if items[i][2] == "line" or not _gray(items[i][1])]   # (gray rows link them): the coloured marks
            if sum(1 for i in ng if items[i][2] == "bar") >= 3 and len(cl) - len(ng) >= 3 and len(cl) - len(ng) >= 0.5 * len(cl):
                for sub in _clusters([items[i][0] for i in ng], pad):   # alone, re-clustered, each tried as a chart
                    sc = tuple(sorted(ng[j] for j in sub)); split_done.add(sc); cls_.append(list(sc))
        if tb is not None and SENTGUARD and float(np.median([len(r[0]) for r in tb["rows"]])) > (40 if tuple(sorted(cl)) in split_done else 80):
            tb = None   # 12-21 night: categories that are paragraphs - a table page's rows, not a chart
        if tb is not None and tuple(sorted(cl)) in linked and (len({r[0] for r in tb["rows"]}) < len(tb["rows"]) or
                                                               float(np.median([len(r[0]) for r in tb["rows"]])) > 40):
            tb = None   # a re-linked row that repeats categories is several small charts side by side, and one labelled with
                        # sentences is a column of progress gauges beside goal texts - not one chart
        if over:   # the layout found a table here: only a confident chart (fitted value axis, or coloured marks) survives it,
            # replacing that table; gray / axis-less candidates are shaded table rows.  No OCR inside a layout table.
            gshare = sum(1 for g in group if _gray(g[1])) / len(group)
            # (12-20 measured on PB2: a fitted axis alone is no evidence - table number columns fit one; row shading has
            #  equal-length or gray "bars"; junk from tables mostly has 2 rows)
            if tb is not None and gshare < 0.3 and len(tb["rows"]) >= 3 and (tb["guard"] is None or tb["guard"][1] >= 0.1):
                tb["over_table"] = True; tb["mk"] = (nb, nl, round(gshare, 2), len({g[1] for g in group}))
                tb["box"] = _full_box(tb["box"], runs, names, tb.get("cols", ())); out.append(tb); made.add(kc)
            continue
        conf = not strict or _confirmed(group)   # strict (GLYPHOCR): OCR only for a group that is surely a chart
        far = strict and tb is not None and tb.get("cgap", 0.0) > 30
        if ocr is not None and conf and (tb is None or not tb["axis"] or far or (strict and len(tb["rows"]) < 2)):   # outlined-glyph axes: OCR the label strips round the plot
            def empty(reg, side):   # a strip whose labels are glyph outlines has no usable PDF labels in it
                inside = [t for t, a, b, c, d in runs if reg[0] <= (a + c) / 2 <= reg[2] and reg[1] <= (b + d) / 2 <= reg[3]]
                if side:   # value-axis strips: fewer than 2 printed numbers (an axis title may still be text)
                    return sum(1 for t in inside if parse_num(t) is not None) < 2
                return len(inside) < 3
            have = {(round(r[1]), round(r[2])) for r in runs}
            def read(regs):
                out = []
                for reg, rot, side in regs:
                    band = (reg[0], y0 - (40 if rot == 2 else 30), reg[2], reg[3]) if strict and rot else reg   # strict: rotated label rows judged at the axis (notes further down)
                    if empty(band, side):
                        try:
                            ws = ocr(reg, rot)
                        except Exception:
                            ws = []
                        if strict and side:   # strict: a value-axis strip gives tick numbers only (not notes / body text),
                            ws = [e for e in ws if parse_num(e[0]) is not None]   # on one right edge (OCR boxes jitter)
                            if len(ws) >= 3:
                                rx = float(np.median([e[3] for e in ws]))
                                ws = [(t, a + rx - c, b, rx, d) if abs(c - rx) <= 6 else (t, a, b, c, d) for t, a, b, c, d in ws]
                        out += ws
                return [e for e in out if (round(e[1]), round(e[2])) not in have]
            sw = 70 if strict else 150
            extra = read((((x0 - sw, y0 - 40, x0 + 3, y1 + 40), 0, True), ((x0 - 30, y0 - 90, x1 + 30, y0 + 12), 0, False),
                          ((x1 - 3, y0 - 40, x1 + 55, y1 + 40), 0, True)))
            tb2 = _table(group, runs + extra, nm, (x0, y0, x1, y1), hlines, frozenset(extra), rot=_rot, marks=mk_) if extra else None
            if tb2 is None:   # vertical labels only when the plain reading gave no table
                ex2 = extra + read((((x0 - 10, y0 - 70, x1 + 10, y0 + 1), 1, False),))
                if len(ex2) > len(extra):
                    extra = ex2; tb2 = _table(group, runs + extra, nm, (x0, y0, x1, y1), hlines, frozenset(extra), rot=_rot, marks=mk_)
            if strict and tb2 is None:   # 12-21 night: slanted (+-45 degree) category labels under the plot
                ex3 = extra + read((((x0 - 45, y0 - 95, x1 + 10, y0 + 1), 2, False),))
                if len(ex3) > len(extra):
                    extra = ex3; tb2 = _table(group, runs + extra, nm, (x0, y0, x1, y1), hlines, frozenset(extra), rot=_rot, marks=mk_)
            if tb2 is not None and (tb is None or tb2["axis"]) and not (far and tb2.get("cgap", 0.0) > 30):
                tb = tb2; tb["ocr"] = True
            # (12-21 night: a far text row is kept when OCR finds no label row - dropping it lost partly right tables)
        if tb is not None and ocr is not None and conf and unnamed and "" in tb["head"][1:]:
            # a confirmed chart with unnamed series: OCR the legend text beside swatches of exactly those colours (<= 4)
            def dbox(k):
                r = rects[k][0]; cx, cy = (r[0] + r[2]) / 2, (r[1] + r[3]) / 2
                return max(x0 - cx, 0, cx - x1) + max(y0 - cy, 0, cy - y1)
            todo, seen = [], set()   # per unnamed series colour: only its nearest swatch within 160 pt of this chart
            for k in sorted(unnamed, key=dbox):
                c = rects[k][1]
                if c in tb.get("cols", ()) and c not in seen and tb["head"][1 + tb["cols"].index(c)] == "" and dbox(k) <= 160:
                    todo.append(k); seen.add(c)
            for k in todo[:4]:
                r, c = rects[k]
                try:
                    ws = sorted(ocr((r[2], r[1] - 3, r[2] + 160, r[3] + 3), 0), key=lambda z: z[1])
                except Exception:
                    ws = []
                yc = (r[1] + r[3]) / 2; nmw, last = [], r[2]
                for t, a, b, cc, d in ws:
                    if b - 3 <= yc <= d + 3 and a - last <= 10:
                        nmw.append(t); last = cc
                if nmw and _name_ok(" ".join(nmw)):
                    tb["head"][1 + tb["cols"].index(c)] = " ".join(nmw)
        if tb:
            tb["box"] = _full_box(tb["box"], runs, names, tb.get("cols", ()))
            out.append(tb); made.add(kc)
    return out + pie_out


ROTPREF = __import__("os").environ.get("MYNA_VC_ROTPREF", "1") == "1"
HOLEMINUS = __import__("os").environ.get("MYNA_VC_HOLEMINUS", "1") == "1"
RANSAC = __import__("os").environ.get("MYNA_VC_RANSAC", "1") == "1"
DIGJOIN = __import__("os").environ.get("MYNA_VC_DIGJOIN", "1") == "1"
TRACKJOIN = __import__("os").environ.get("MYNA_VC_TRACKJOIN", "1") == "1"
ROTSKIP = __import__("os").environ.get("MYNA_VC_ROTSKIP", "1") == "1"
LINESORT = __import__("os").environ.get("MYNA_VC_LINESORT", "0") == "1"   # off: junk categories on WIR p20 (the digit join covers kerned numbers)
HOLES = __import__("os").environ.get("MYNA_VC_HOLES", "1") == "1"
ROWLINK = __import__("os").environ.get("MYNA_VC_ROWLINK", "1") == "1"
LEGWRAP = __import__("os").environ.get("MYNA_VC_LEGWRAP", "1") == "1"


def _rowlink(items, cls_):
    """12-21 night: thin bars spaced wider than the pad (a 5 pt bar every 14 pt, marker-and-bar combos) each formed their own
    group and no chart qualified.  Groups that fail on their own (< 3 bars, no line) are re-linked as bar rows: bars of equal
    thickness (+-0.6 pt) sharing a baseline (the start or end of the bar - a zero line serves positive and negative bars), next
    to each other along the row within 3.5 bar thicknesses.  Groups that already qualify are never changed."""
    def bad(cl):
        return sum(1 for i in cl if items[i][2] == "bar") < 3 and not any(items[i][2] == "line" for i in cl)
    weak = [cl for cl in cls_ if bad(cl)]
    bars = [i for cl in weak for i in cl if items[i][2] == "bar"]
    if len(bars) < 3:
        return cls_
    own = {i: k for k, cl in enumerate(cls_) for i in cl}
    parent = {k: k for k in range(len(cls_))}
    def f(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]; k = parent[k]
        return k
    linked = False
    for vert in (True, False):
        def thick(r):
            return (r[2] - r[0]) if vert else (r[3] - r[1])
        cand = list(bars)   # every bar in both passes: a near-zero bar is flat whatever its chart's direction
        cand.sort(key=lambda i: items[i][0][0] if vert else items[i][0][1])
        for x, i in enumerate(cand):
            ri = items[i][0]; ti = thick(ri)
            bi = (ri[1], ri[3]) if vert else (ri[0], ri[2])
            for j in cand[x + 1:x + 7]:
                rj = items[j][0]; tj = thick(rj)
                gap = (rj[0] - ri[2]) if vert else (rj[1] - ri[3])
                if gap > 5.5 * max(ti, tj):   # 5.5: one missing (zero-value) bar in the row
                    break
                bj = (rj[1], rj[3]) if vert else (rj[0], rj[2])
                if gap >= 0 and abs(ti - tj) <= 0.6 and any(abs(u - v) <= 0.6 for u in bi for v in bj):
                    parent[f(own[i])] = f(own[j]); linked = True
                    break
    if not linked:
        return cls_
    out = defaultdict(list)
    for k, cl in enumerate(cls_):
        out[f(k)].extend(cl)
    return [sorted(v) for v in out.values()]


MARKERS = __import__("os").environ.get("MYNA_VC_MARKERS", "1") == "1"
CONTAINER = __import__("os").environ.get("MYNA_VC_CONTAINER", "1") == "1"   # on: e6 vs e7 net +0.9 (b263 p161/p163 +0.75 each, MonthlyTreasury p7 -0.58)
WRAPCAP = __import__("os").environ.get("MYNA_VC_WRAPCAP", "1") == "1"
HLABNEAR = __import__("os").environ.get("MYNA_VC_HLABNEAR", "1") == "1"
SENTGUARD = __import__("os").environ.get("MYNA_VC_SENTGUARD", "1") == "1"
GRAYSPLIT = __import__("os").environ.get("MYNA_VC_GRAYSPLIT", "1") == "1"
NEARAX = __import__("os").environ.get("MYNA_VC_NEARAX", "1") == "1"
RIGHTAX = __import__("os").environ.get("MYNA_VC_RIGHTAX", "1") == "1"
HLMERGE = __import__("os").environ.get("MYNA_VC_HLMERGE", "1") == "1"
PANELS = __import__("os").environ.get("MYNA_VC_PANELS", "1") == "1"
GROUPLINK = __import__("os").environ.get("MYNA_VC_GROUPLINK", "1") == "1"


def _grouplink(items, cls_):
    """12-21 night: grouped bars whose groups stand further apart than the pad (one category per cluster): bar-only clusters
    of >= 2 bars with one thickness (+-0.6 pt) shared across clusters, a shared baseline, a similar span (+-25 %) and a gap
    <= 2.5 spans along the row are linked (the linked-group guards then reject repeated / sentence categories)."""
    info = []
    for k, cl in enumerate(cls_):
        bs = [items[i][0] for i in cl if items[i][2] == "bar"]
        if len(bs) < 2 or len(bs) != len(cl):
            continue
        for vert in (True, False):
            th = [(r[2] - r[0]) if vert else (r[3] - r[1]) for r in bs]
            if max(th) - min(th) > 0.6:
                continue
            base = {round(r[1] if vert else r[0], 0) for r in bs} | {round(r[3] if vert else r[2], 0) for r in bs}
            lo = min(r[0] if vert else r[1] for r in bs); hi = max(r[2] if vert else r[3] for r in bs)
            info.append((k, vert, float(np.median(th)), base, lo, hi))
    if len(info) < 2:
        return cls_
    parent = list(range(len(cls_)))
    def f(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]; k = parent[k]
        return k
    linked = False
    for vert in (True, False):
        row = sorted((x for x in info if x[1] == vert), key=lambda x: x[4])
        for a, b in zip(row, row[1:]):
            sa, sb = a[5] - a[4], b[5] - b[4]
            if abs(a[2] - b[2]) <= 0.6 and abs(sa - sb) <= 0.25 * max(sa, sb) and 0 <= b[4] - a[5] <= 2.5 * max(sa, sb) and \
                    any(abs(u - v) <= 1 for u in a[3] for v in b[3]):
                parent[f(a[0])] = f(b[0]); linked = True
    if not linked:
        return cls_
    out = defaultdict(list)
    for k, cl in enumerate(cls_):
        out[f(k)].extend(cl)
    return [sorted(v) for v in out.values()]


LINEMERGE = __import__("os").environ.get("MYNA_VC_LINEMERGE", "1") == "1"


def _linemerge(items, cls_):
    """12-21 night: the lines of one line chart are one chart even when far apart vertically (an 'All' line 30 pt above two
    sub-series made two groups and two half tables).  Line-only groups whose lines start and end at the same x (+-1.5 pt,
    the shared category positions) and lie within 250 pt of each other vertically are merged."""
    info = []
    for k, cl in enumerate(cls_):
        ls = [items[i] for i in cl if items[i][2] == "line"]
        if not ls or any(items[i][2] == "bar" for i in cl):
            continue
        xs0 = {round(g[0][0], 0) for g in ls}; xs1 = {round(g[0][2], 0) for g in ls}
        if max(xs0) - min(xs0) > 1.5 or max(xs1) - min(xs1) > 1.5:
            continue
        info.append((k, min(xs0), max(xs1), min(g[0][1] for g in ls), max(g[0][3] for g in ls)))
    if len(info) < 2:
        return cls_
    parent = list(range(len(cls_)))
    def f(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]; k = parent[k]
        return k
    for a in range(len(info)):
        for b in range(a + 1, len(info)):
            p, q = info[a], info[b]
            if abs(p[1] - q[1]) <= 1.5 and abs(p[2] - q[2]) <= 1.5 and max(p[3], q[3]) - min(p[4], q[4]) <= 250:
                parent[f(p[0])] = f(q[0])
    out = defaultdict(list)
    for k, cl in enumerate(cls_):
        out[f(k)].extend(cl)
    return [sorted(v) for v in out.values()]


PIES = __import__("os").environ.get("MYNA_VC_PIES", "1") == "1"


def _pies(G, runs_fn, names_fn, W, H):
    """12-21 night: pie charts.  Wedges = filled single-subpath shapes sharing a centre vertex (+-0.6 pt) with >= 1 other wedge
    of another colour, radii within 15 %, spans summing to 360 +- 6 degrees.  Value per wedge = a printed number inside its
    sector (<= 1.5 radii from the centre), else its share of the circle; name = the legend name of its colour, else the
    nearest non-numeric text outside the circle in its direction.  -> tables like _table's."""
    import math
    W_ = []
    for g in G:
        if g["fill"] is None or _light(g["fill"]) or len(g["subs"]) != 1 or len(g["subs"][0]) < 3:
            continue
        pts = g["subs"][0]
        if len(pts) > 2 and abs(pts[0][0] - pts[-1][0]) < 0.05 and abs(pts[0][1] - pts[-1][1]) < 0.05:
            pts = pts[:-1]
        if len(pts) < 3 or len(pts) > 40 or _is_rect(pts + [pts[0]]) is not None:   # wedges: centre + a few arc end points
            continue
        W_.append((pts, g["fill"]))
    if len(W_) < 2 or len(W_) > 400:
        return []
    cand = defaultdict(list)   # centre key -> wedges having that vertex
    for k, (pts, col) in enumerate(W_):
        for p in pts:
            cand[(round(p[0] / 0.6), round(p[1] / 0.6))].append(k)
    used, out = set(), []
    for key, ks in sorted(cand.items(), key=lambda kv: -len(kv[1])):
        ks = [k for k in dict.fromkeys(ks) if k not in used]
        if len(ks) < 2 or len(ks) > 60 or len({W_[k][1] for k in ks}) < 2:
            continue
        cx, cy = key[0] * 0.6, key[1] * 0.6
        wed = []
        for k in ks:
            pts, col = W_[k]
            P_ = np.asarray(pts, float); i0 = int(np.argmin(np.hypot(P_[:, 0] - cx, P_[:, 1] - cy)))
            arc = pts[i0 + 1:] + pts[:i0]   # the outline from the centre round the arc and back
            if len(arc) < 2:
                continue
            rs = [math.hypot(p[0] - cx, p[1] - cy) for p in arc]
            r = max(rs)
            if r < 8 or min(rs) < 0.6 * r:
                continue
            an = [math.atan2(p[1] - cy, p[0] - cx) for p in arc]
            sp = 0.0
            for a0, a1 in zip(an, an[1:]):
                d = a1 - a0
                while d > math.pi: d -= 2 * math.pi
                while d < -math.pi: d += 2 * math.pi
                sp += d
            wed.append((k, col, r, abs(math.degrees(sp)), an[0], an[-1], sp))
        if len(wed) < 2:
            continue
        rmed = float(np.median([w[2] for w in wed]))
        wed = [w for w in wed if abs(w[2] - rmed) <= 0.15 * rmed]
        tot = sum(w[3] for w in wed)
        if len(wed) < 2 or abs(tot - 360) > 6 or len({w[1] for w in wed}) < 2:
            continue
        used.update(w[0] for w in wed)
        runs = runs_fn(); names = names_fn()   # text only once a pie's geometry is confirmed
        rows = []
        for k, col, r, deg, a0, a1, sp in sorted(wed, key=lambda w: -w[3]):
            mid = a0 + sp / 2
            val = None; best = None
            for t, a, b, c, d in runs:   # a printed number inside the sector
                v = parse_num(t)
                if v is None:
                    continue
                tx, ty = (a + c) / 2 - cx, (b + d) / 2 - cy; dist = math.hypot(tx, ty)
                if dist > 1.5 * rmed:
                    continue
                at = math.atan2(ty, tx); da = at - mid
                while da > math.pi: da -= 2 * math.pi
                while da < -math.pi: da += 2 * math.pi
                if abs(da) <= abs(sp) / 2 + (0.15 if dist > rmed else 0.0) and (best is None or abs(da) < best):
                    best = abs(da); val = t
            if val is None:
                val = f"{100.0 * deg / 360.0:.1f}"
            nm = names.get(col)
            if isinstance(nm, list):
                nm = nm[0][0] if nm else None
            if not nm:   # the nearest text in the wedge's direction outside the circle
                bx, by = cx + 1.25 * rmed * math.cos(mid), cy + 1.25 * rmed * math.sin(mid); bd = None
                for t, a, b, c, d in runs:
                    if parse_num(t) is not None or len(t) > 60:
                        continue
                    dd = math.hypot((a + c) / 2 - bx, (b + d) / 2 - by)
                    if dd <= 0.9 * rmed and (bd is None or dd < bd):
                        bd = dd; nm = t
            rows.append([nm or "", val])
        if sum(1 for r_ in rows if r_[0]) >= 2:
            out.append({"title": None, "head": ["", ""], "rows": rows, "box": (cx - rmed, cy - rmed, cx + rmed, cy + rmed),
                        "vertical": True, "axis": False, "guard": None, "cols": [], "cgap": 0.0, "labshare": 1.0, "pie": True})
    return out


def _two_labelled(rs, runs):
    """12-21: a 2-bar chart only when both bars carry a printed number at their outer end (top of a vertical bar, right end of
    a horizontal one), overlapping the bar across it - two plain rectangles (a legend, a button) never qualify."""
    vert = all((r[3] - r[1]) >= (r[2] - r[0]) * 0.6 for r in rs)
    for r in rs:
        ok = False
        for t, a, b, c, d in runs:
            if parse_num(t) is None:
                continue
            h = max(d - b, 4.0)
            if vert and min(c, r[2]) - max(a, r[0]) > 0 and -0.5 * h <= b - r[3] <= 1.8 * h:
                ok = True; break
            if not vert and min(d, r[3]) - max(b, r[1]) > 0 and -0.5 * h <= a - r[2] <= 3.0 * h:
                ok = True; break
        if not ok:
            return False
    return True


def _table(group, runs, names, box, hlines=(), ocr_runs=frozenset(), rot=None, marks=()):
    x0, y0, x1, y1 = box
    bars = [(g[0], g[1]) for g in group if g[2] == "bar"]
    lines = [(g[3], g[1]) for g in group if g[2] == "line"]
    ws = np.array([r[2] - r[0] for r, _ in bars]) if bars else np.zeros(0)
    hs = np.array([r[3] - r[1] for r, _ in bars]) if bars else np.zeros(0)
    vertical = True
    if len(bars) >= 3:
        vertical = (np.std(ws) / max(np.mean(ws), 1e-6)) <= (np.std(hs) / max(np.mean(hs), 1e-6))
    span = (y1 - y0) if vertical else (x1 - x0)
    # value axis: a column of numeric labels with aligned edges beside the plot (left / right), or a row under it
    axis, step, axis2, rcols = None, 1.0, None, set()
    num = [(parse_num(t), t, a, b, c, d) for t, a, b, c, d in runs if parse_num(t) is not None]
    if HOLEMINUS:   # 12-21 night: tick fit only - an unmapped glyph right before a tick number is its minus sign ('-10' read '10')
        num_ax = num + [(-parse_num(t[1:]), t, a, b, c, d) for t, a, b, c, d in runs if t.startswith("\ufffd") and parse_num(t[1:]) is not None]
    else:
        num_ax = num
    def col_shift(g, coord_of):   # a tick column's consistent offset to its gridlines (labels drawn above / below them)
        ds = []
        for it in g:
            y = coord_of(it); h = max(it[5] - it[3], 2.0)
            near = [hy - y for hy, hx0, hx1 in hlines if abs(hy - y) <= 2.5 * h and hx0 <= it[4] + 25 and hx1 >= it[2] - 25]
            if near:
                ds.append(min(near, key=abs))
        if len(ds) >= max(3, 0.6 * len(g)) and np.std(ds) <= 0.6:
            return float(np.median(ds))
        return 0.0
    def try_axis(cands, coord_of, key_of, dist_of=None):
        groups = defaultdict(list)
        for it in cands:
            groups[round(key_of(it) / 3.0)].append(it)
        best = None
        for g in groups.values():
            if len(g) >= 3:
                sh = col_shift(g, coord_of) if vertical else 0.0
                fit = _fit_axis([(it[0], coord_of(it) + sh) for it in g], None)
                if fit is None and PANELS and len(g) >= 6:   # 12-21 night: stacked panels share one tick column (-30..30
                    gs = sorted(g, key=coord_of); runs_, cur = [], [gs[0]]   # twice): split it into runs of rising values,
                    for it in gs[1:]:                                       # keep the run over this plot
                        (cur.append(it) if it[0] >= cur[-1][0] else (runs_.append(cur), cur := [it]))
                    runs_.append(cur)
                    lo_, hi_ = (y0, y1)
                    def ov(r):
                        cs = [coord_of(it) for it in r]; return min(hi_, max(cs)) - max(lo_, min(cs))
                    for r in sorted((r for r in runs_ if len(r) >= 3), key=ov, reverse=True)[:1]:
                        if ov(r) > 0:
                            fit = _fit_axis([(it[0], coord_of(it) + sh) for it in r], None)
                            if fit:
                                g = r
                if fit and (best is None or (dist_of(g) < best[4] - 6 if NEARAX and dist_of else len(g) > best[1])):
                    vs = sorted({it[0] for it in g})
                    best = (fit, len(g), float(np.median(np.diff(vs))) if len(vs) > 1 else 1.0, min(coord_of(it) for it in g) + sh,
                            dist_of(g) if dist_of else 0.0)
        return best[:4] if best else None
    if vertical:
        pad_y = max(0.6 * span, 150.0)   # a flat line's own box is short; its axis ticks reach above / below it
        lo, hi = y0 - pad_y, y1 + pad_y
        left = [it for it in num_ax if x0 - 150 <= it[4] <= x0 + 3 and lo <= (it[3] + it[5]) / 2 <= hi]
        right = [it for it in num_ax if x1 - 3 <= it[2] <= x1 + 55 and lo <= (it[3] + it[5]) / 2 <= hi]
        bl_ = try_axis(left, lambda it: (it[3] + it[5]) / 2, lambda it: it[4], lambda g: x0 - float(np.median([it[4] for it in g])))
        br_ = try_axis(right, lambda it: (it[3] + it[5]) / 2, lambda it: it[2], lambda g: float(np.median([it[2] for it in g])) - x1)
        best = bl_ or br_
        if bl_ and br_ and bars and lines:   # a combo with two value axes: bars on the left one, lines on the right
            axis2 = (br_[0], br_[2])
        if RIGHTAX and bl_ and br_:   # 12-21 night: series named '(right axis)' / '(right scale)' / 'rhs' read the right axis
            rcols = {c for c, nm_ in names.items() if nm_ and re.search(r"right|\brhs\b|r\.h\.s", nm_, re.I)}
            if rcols:
                axis2 = (br_[0], br_[2])
    else:
        under = [it for it in num if y0 - 40 <= it[5] <= y0 + 3 and x0 - 0.2 * span <= (it[2] + it[4]) / 2 <= x1 + 0.2 * span]
        best = try_axis(under, lambda it: (it[2] + it[4]) / 2, lambda it: (it[3] + it[5]) / 2)
    ticks = []
    if best:
        axis, _, step, tick_lo = best
    # categories: the nearest row of labels under the plot (vertical) / the column left of it (horizontal)
    cats = []
    if vertical:
        rows = defaultdict(list)
        floor_y = y0 + 2
        if best:   # below the fitted tick column's lowest tick (data labels inside the plot are not categories)
            floor_y = min(floor_y, tick_lo + 2)
        for t, a, b, c, d in runs:   # a label's centre under the axis (OCR boxes of labels hugging the axis reach above it)
            ref = (b + d) / 2 + 0.0 if (t, a, b, c, d) in ocr_runs else d   # text runs: top under the axis; OCR words: centre
            if (min(y0, floor_y) - 30 if ocr_runs else y0 - 200) <= d <= floor_y + 200 and ref <= floor_y + (3.0 if (t, a, b, c, d) in ocr_runs else 0.0) and x0 - 25 <= (a + c) / 2 <= x1 + 25:
                rows[round((b + d) / 2 / 3.0)].append((t, (a + c) / 2, (b + d) / 2))
        for k in sorted(rows, reverse=True):   # nearest row first
            if len(rows[k]) >= 2:
                cats = rows[k]; break
        legend_names = {v.strip() for v in names.values() if v}
        if cats and len(cats) >= 2 and sum(1 for t, _, _ in cats if t.strip() in legend_names) >= 0.8 * len(cats):
            cats = []   # 12-21: the row under the plot is the legend's own names, not categories
        if cats and ROTPREF and rot is not None:   # 12-21 night: rotated labels hugging the axis beat a farther horizontal row
            rc = [(t, ax, ay) for t, ax, ay, bx in rot() if ay <= floor_y + 2 and ay >= y0 - 200 and x0 - 25 <= ax <= x1 + 25
                  and t.strip() not in legend_names]   # (a 'Round, Cycle 1:' band under 27 country names)
            if len(rc) >= 3 and len(rc) > len(cats) and max(z[2] for z in rc) > max(z[2] for z in cats):
                cats = []
        if not cats and rot is not None:   # 12-21: rotated (45 / 90 degree) labels under the plot, anchored at their top end
            rc = [(t, ax, ay) for t, ax, ay, bx in rot() if ay <= floor_y + 2 and ay >= y0 - 200 and x0 - 25 <= ax <= x1 + 25
                  and t.strip() not in legend_names]
            if len(rc) >= 2:
                cats = sorted(rc, key=lambda z: z[1])
        if cats:   # wrapped labels: lines stacked under a label (overlapping x, within ~2 line heights) join it
            lab_runs = {(t, round((a + c) / 2, 1)): (a, b, c, d) for t, a, b, c, d in runs}
            merged = []
            for t, cx, cy in cats:
                a, b, c, d = lab_runs.get((t, round(cx, 1)), (cx - 5, cy - 4, cx + 5, cy + 4))
                lh, txt, cur_b = max(d - b, 4.0), t, b
                if any(ch.isdigit() for ch in t):   # numbers / dates / years do not wrap (lines under them: legend, source)
                    merged.append((txt, cx, cy)); continue
                nw = 0
                for t2, a2, b2, c2, d2 in sorted(runs, key=lambda r: -r[4]):
                    if WRAPCAP and (nw >= 2 or c2 - a2 > max(4.0 * (c - a), 120.0)):   # 12-21 night: no paragraph / legend chains
                        if nw >= 2:
                            break
                        continue
                    if d2 < cur_b and cur_b - d2 <= 1.2 * lh and min(c, c2) - max(a, a2) > 0.3 * min(c - a, c2 - a2) and (t2, round((a2 + c2) / 2, 1)) != (t, round(cx, 1)):
                        txt += " " + t2; cur_b = b2; nw += 1
                merged.append((txt, cx, cy))
            cats = merged
    else:
        lab = [(t, (b + d) / 2, (a + c) / 2) for t, a, b, c, d in runs if x0 - 180 <= c <= x0 + 2 and y0 - 10 <= (b + d) / 2 <= y1 + 10]
        centers = sorted({round((r[1] + r[3]) / 2, 0) for r, _ in bars})
        groups = []   # bar rows: centres within half a bar height are one category
        hmed = float(np.median([r[3] - r[1] for r, _ in bars])) if bars else 10.0
        for cy in centers:
            if groups and cy - groups[-1][-1] <= 0.6 * hmed:
                groups[-1].append(cy)
            else:
                groups.append([cy])
        gc = [float(np.mean(g)) for g in groups]
        if gc and lab:
            by = defaultdict(list)
            pitch = float(np.median(np.diff(gc))) if len(gc) > 1 else 4 * hmed
            for t, ly, lx in lab:   # each label line goes to the nearest bar row; a row's lines join top to bottom
                k = int(np.argmin([abs(ly - c) for c in gc]))
                if HLABNEAR and abs(ly - gc[k]) > max(0.6 * pitch, hmed):   # 12-21 night: a note line far from every row is no label
                    continue
                by[k].append((ly, t, lx))
            cats = [(" ".join(t for _, t, _ in sorted(v, key=lambda z: -z[0])), gc[k], float(np.mean([z[2] for z in v]))) for k, v in by.items()]
        else:
            cats = lab
    cat0 = [(c[0], round(c[1], 1)) for c in cats]   # the printed category labels (kept out of the data labels)
    yr = [(int(t), cx) for t, cx, _ in cats if re.fullmatch(r"(19|20)\d\d", t.strip())] if vertical else []
    if vertical and len(yr) >= 3 and len(yr) == len(cats):
        yr.sort(key=lambda z: z[1]); dy = np.diff([z[0] for z in yr]); dxs = np.diff([z[1] for z in yr])
        if len(set(dy.tolist())) == 1 and dy[0] >= 2 and np.std(dxs) <= 0.05 * np.mean(dxs):
            per = float(np.mean(dxs)) / dy[0]   # x per year
            pos = sorted({round((r[0] + r[2]) / 2, 0) for r, _ in bars}) or sorted({round(p[0], 0) for pts, _ in lines for p in pts})
            if len(pos) > len(yr):
                cy0 = cats[0][2]; cats = []
                for x in pos:   # every bar group / vertex gets its year from the labelled years' spacing
                    y_ = yr[0][0] + (x - yr[0][1]) / per
                    if abs(y_ - round(y_)) <= 0.3 and not any(c[0] == str(int(round(y_))) for c in cats):
                        cats.append((str(int(round(y_))), x, cy0))
    if len(cats) < 2 and not lines:
        return None
    cats.sort(key=lambda c: c[1] if vertical else -c[1])
    cpos = np.array([c[1] for c in cats]) if cats else np.zeros(0)
    # series values per category
    colours = sorted({c for _, c in bars} | {c for _, c in lines}, key=lambda c: (-sum(1 for _, cc in bars if cc == c), c))
    table = {c: {} for c in colours}
    catset = {(c[0], round(c[1], 1)) for c in cats} | set(cat0)
    labels = [(parse_num(t), t, (a + c) / 2, (b + d) / 2) for t, a, b, c, d in runs if parse_num(t) is not None
              and (t, round((a + c) / 2 if vertical else (b + d) / 2, 1)) not in catset]   # never a category label
    labset = {z[1] for z in labels}; nval, nlab = [0], [0]   # 12-21 night: how many values are printed labels (not axis reads)
    for r, col in bars:
        if not len(cpos):
            break
        ctr = (r[0] + r[2]) / 2 if vertical else (r[1] + r[3]) / 2
        k = int(np.argmin(np.abs(cpos - ctr)))
        val = None
        for v, t, lx, ly in labels:   # a printed data label on / just past the bar's end
            below_ok = axis is not None and (axis[0] * r[1] + axis[1]) < -1e-9   # a negative bar's label sits under it
            if vertical and r[0] - 1 <= lx <= r[2] + 1 and (r[1] <= ly <= r[3] or 0 <= ly - r[3] <= 12 or (below_ok and 0 <= r[1] - ly <= 12)):
                val = t; break
            if not vertical and r[1] - 1 <= ly <= r[3] + 1 and (r[0] <= lx <= r[2] or 0 <= lx - r[2] <= 25):
                val = t; break
        if val is None and axis:
            a_, b_ = axis2[0] if (axis2 and col in rcols) else axis
            lo, hi = (r[1], r[3]) if vertical else (r[0], r[2])
            v_lo, v_hi = a_ * lo + b_, a_ * hi + b_
            stacked = sum(1 for rr, cc in bars if cc != col and abs(((rr[0] + rr[2]) / 2 if vertical else (rr[1] + rr[3]) / 2) - ctr) < 1.0) > 0
            if stacked:
                v = v_hi - v_lo
            else:
                v = v_hi if abs(v_lo) <= abs(v_hi) else v_lo
            val = _fmt(v, step)
        if val is not None and cats[k][0] not in table[col]:
            table[col][cats[k][0]] = val; nval[0] += 1; nlab[0] += val in labset
    if len(cpos) and lines:
        slot = float(np.median(np.diff(np.sort(cpos)))) if len(cpos) > 1 else 40.0
        used = set()
        for pts, col in lines:   # each category: a printed value at the line point first, else the axis value there
            xs = np.array([p[0] for p in pts]); ys = np.array([p[1] for p in pts])
            for cat, cx, _ in cats:
                if not (xs[0] - 1.0 <= cx <= xs[-1] + 1.0):
                    continue
                ly = float(np.interp(cx, xs, ys))
                near = [(abs(ly2 - ly) + 0.5 * abs(lx - cx), t, (lx, ly2)) for v, t, lx, ly2 in labels
                        if abs(lx - cx) <= 0.4 * slot and abs(ly2 - ly) <= 18 and (lx, ly2) not in used]
                if near:
                    z = min(near); used.add(z[2]); nval[0] += cat not in table[col]; nlab[0] += cat not in table[col]; table[col].setdefault(cat, z[1])
                elif axis2 and (not rcols or col in rcols):
                    table[col].setdefault(cat, _fmt(axis2[0][0] * ly + axis2[0][1], axis2[1]))
                elif axis:
                    table[col].setdefault(cat, _fmt(axis[0] * ly + axis[1], step))
    markc = set()
    if MARKERS and marks and axis and len(cpos) >= 3 and vertical and bars and not lines:   # bar + marker combos only (line panels: junk)   # 12-21 night: marker series (diamonds / dots over bars)
        slot = float(np.median(np.diff(np.sort(cpos)))) if len(cpos) > 1 else 40.0
        bycol = defaultdict(list); seen_ = set()
        for r, col in marks:
            cx, cy = (r[0] + r[2]) / 2, (r[1] + r[3]) / 2
            if (col, round(cx), round(cy)) in seen_:   # a marker drawn twice (fill + outline)
                continue
            seen_.add((col, round(cx), round(cy)))
            k = int(np.argmin(np.abs(cpos - cx)))
            if abs(cpos[k] - cx) <= 0.45 * slot:
                bycol[col].append((k, cy))
        for col, pts in bycol.items():
            ks = {k for k, _ in pts}
            if len(ks) >= 3 and len(ks) >= 0.5 * len(cats) and len(ks) >= len(pts) * 0.8:
                markc.add(col)
            if len(ks) < 3 or len(ks) < 0.5 * len(cats) or len(ks) < len(pts) * 0.8:   # one marker per category, most categories
                continue
            if col not in table:
                table[col] = {}; colours.append(col)
            for k, cy in pts:
                table[col].setdefault(cats[k][0], _fmt(axis[0] * cy + axis[1], step))
    series = [c for c in colours if table[c]]
    if not series or not cats:
        return None
    _gf = None
    if bars:
        _b = np.array([r[1] if vertical else r[0] for r, _ in bars]); _l = np.array([(r[3] - r[1]) if vertical else (r[2] - r[0]) for r, _ in bars])
        _gf = (float(np.ptp(_b)), float(np.std(_l) / max(np.mean(_l), 1e-6)), sum(len(table[c]) for c in series) / max(len(bars), 1), len(bars), sum(1 for _, c in bars if _gray(c)) / len(bars))
    if GUARD and axis is None and _gf is not None:   # no value axis: printed values on most bars, bars not table-row gray
        if _gf[4] >= 0.6 or _gf[2] < 0.3 or (len(bars) < 3 and not (len(bars) == 2 and _gf[2] >= 1.0)):
            return None
    title = None
    above = [(t, b) for t, a, b, c, d in runs if 0 <= b - y1 <= 45 and a <= x1 and c >= x0 and parse_num(t) is None]
    if above:
        title = min(above, key=lambda x: x[1])[0]
    barc = {c for _, c in bars}
    ms = [c for c in series if c in barc] if (HLMERGE and markc) else series   # 12-21 night: marker series stay apart
    if len(ms) >= 2 and (not any(names.get(c) for c in ms) or (HLMERGE and bars and not lines and
                                                             len({names.get(c) for c in ms if names.get(c)}) <= 1)) and \
            sum(len(table[c]) for c in ms) == len({k for c in ms for k in table[c]}):
        # 12-21: unnamed colours that never share a category are one series drawn with highlight colours (latest year dark)
        merged = {}
        for c in ms:
            merged.update(table[c])
        keep = next((c for c in ms if names.get(c)), ms[0])   # 12-21 night: the named colour carries the series
        table = dict(table); table[keep] = merged; series = [keep] + [c for c in series if c not in ms]
    head = [""] + [names.get(c, "") for c in series]
    rows = [[cat] + [table[c].get(cat, "") for c in series] for cat, _, _ in cats]
    rows = [r for r in rows if any(r[1:])]
    if len(rows) < 2:
        return None
    if ocr_runs and (float(np.median([len(r[0]) for r in rows])) > 40 or float(np.median([len(r[0].strip()) for r in rows])) < 2
                     or len({r[0] for r in rows}) < len(rows)):   # 12-21 night: OCR-assisted tables labelled with sentences
        return None   # (notes), single characters or repeated labels (fragments read off marks) are not charts
    cgap = 0.0   # 12-21 night: how far the category labels sit from the plot (a notes paragraph 150 pt down is no label row)
    if cats and vertical:
        cgap = float(min(y0, floor_y) - max(c[2] for c in cats))
    return {"title": title, "head": head, "rows": rows, "box": box, "vertical": vertical, "axis": axis is not None, "guard": _gf,
            "cols": list(series), "cgap": cgap, "labshare": nlab[0] / max(nval[0], 1)}


def to_md(tb):
    t = (tb["title"] + "\n\n") if tb.get("title") else ""
    h = "| " + " | ".join(tb["head"]) + " |\n|" + "---|" * len(tb["head"]) + "\n"
    return t + h + "\n".join("| " + " | ".join(r) + " |" for r in tb["rows"])
