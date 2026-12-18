"""Synthetic simplified-Chinese layout pages for the WordGraph layout model, as OCR reads them.

DocLayNet (the layout model's training pages) is almost all Latin script, and on Chinese scans the model splits
paragraphs and finds tables poorly.  This builder composes Chinese pages whose layout is known exactly, renders them,
optionally degrades them like a scan, and reads them with this package's own OCR (detector + recognizer, the words
exactly as at inference).  Every OCR line and word is labelled with the layout box that holds its centre (the box
padded by part of a line height: OCR gives a line's last character an average width, which overshoots the ink).

Page content: running header and footer, title, numbered section headings, justified paragraphs (first-line indent
of two characters), list items, tables (full grid or three-line rules) with captions, figures with captions,
footnotes; one, two or three columns.  Text: simplified-Chinese FinePDFs documents (recdata/text/cmn_Hans.jsonl.gz,
already decontaminated against benchmark gold); fonts: OFL Noto Sans / Serif SC and other OFL SC faces.

Classes are DocLayNet's: 1 Caption, 2 Footnote, 4 List-item, 5 Page-footer, 6 Page-header, 7 Picture,
8 Section-header, 9 Table, 10 Text, 11 Title (0: in no box).  Output records have build_layout_ocr's schema:
{"hash", "doc", "split", "cat", "W", "H", "segs": [{"box", "text", "size", "bold", "q", "line", "words":
[[box, text, size, bold, cls, blk], ...]}], "cls", "blk", "boxes", "box_cls", "ocr": 1, "deg", "hr", "vr"}.

    python -m layoutdata.zh_pages MODELS OUT.jsonl --n 6000 [--val 0.03] [--procs 8] [--seed 0] [--text FILE]
        [--fonts DIR] [--save_images DIR]
"""
import argparse
import gzip
import hashlib
import json
import multiprocessing as mp
import os
import random
import re
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("MYNA_DATA", HERE.parent / "data"))
CAPTION, FOOTNOTE, LIST, FOOTER, HEADER, PICTURE, SECTION, TABLE, TEXT, TITLE = 1, 2, 4, 5, 6, 7, 8, 9, 10, 11
MIN_HELD = 0.5
BODY_FONTS = ("NotoSansSC", "NotoSerifSC", "ZCOOLXiaoWei", "WDXLLubrifontSC")
HEAD_FONTS = ("NotoSansSC", "NotoSerifSC", "ZCOOLQingKeHuangYou", "MaShanZheng", "ZCOOLXiaoWei")
CJK = re.compile(r"[㐀-鿿]")
_W = {}


# ---------------------------------------------------------------------------------------------- text and fonts
def load_paragraphs(path: str, limit: int = 60000) -> list:
    """Paragraphs of mostly-Chinese text (>= 60% Han characters, 20..400 characters)."""
    out = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            for p in json.loads(line).get("text", "").split("\n"):
                p = re.sub(r"\s+", "", p)
                if 20 <= len(p) <= 400 and len(CJK.findall(p)) >= 0.6 * len(p):
                    out.append(p)
            if len(out) >= limit:
                break
    return out


def fonts(fdir: str) -> dict:
    found = {}
    for f in sorted(Path(fdir).glob("*.ttf")):
        for k in set(BODY_FONTS) | set(HEAD_FONTS):
            if f.name.startswith(k):
                found.setdefault(k, str(f))
    return found


def init(models, text_path, fdir, seed, styles="plain:1", lines_per_page=0):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from myna_ocr.pipeline import Converter, limit_threads
    limit_threads(1)
    _W["conv"] = Converter(models, threads=1)
    _W["paras"] = load_paragraphs(text_path)
    _W["fonts"] = fonts(fdir)
    _W["seed"] = seed
    _W["lines"] = lines_per_page
    _W["styles"] = [(n, float(w)) for n, w in (x.split(":") for x in styles.split(","))]


def font(name: str, size: int, bold: bool = False):
    from PIL import ImageFont
    f = ImageFont.truetype(_W["fonts"][name], size)
    try:   # variable fonts: a bold weight for headings
        axes = f.get_variation_axes()
        if axes:
            f.set_variation_by_axes([min(max(700 if bold else 400, a["minimum"]), a["maximum"]) for a in axes])
    except Exception:  # noqa: BLE001  static fonts have no axes
        pass
    return f


# ---------------------------------------------------------------------------------------------- layout drawing
class Page:
    """A page being composed: column frames, a cursor, the drawn boxes."""

    def __init__(self, rng, W, H):
        from PIL import Image, ImageDraw
        self.rng, self.W, self.H = rng, W, H
        self.img = Image.new("L", (W, H), int(rng.uniform(235, 255)))
        self.dr = ImageDraw.Draw(self.img)
        self.ink = int(rng.uniform(0, 60))
        self.boxes, self.cls = [], []
        self.textlines = []   # (text, x0, x1, y, font) of every line drawn by draw_lines (recognition crops)
        m = int(W * rng.uniform(0.07, 0.11))
        self.top, self.bottom = int(H * rng.uniform(0.07, 0.10)), int(H * rng.uniform(0.90, 0.93))
        ncol = rng.choices([1, 2, 3], [0.6, 0.33, 0.07])[0]
        gap = int(W * rng.uniform(0.03, 0.05))
        cw = (W - 2 * m - (ncol - 1) * gap) // ncol
        self.cols = [(m + k * (cw + gap), m + k * (cw + gap) + cw) for k in range(ncol)]
        self.col, self.y = 0, self.top
        self.col_top = self.top   # where a column starts (below a full-width title)
        self.left, self.right = m, W - m

    def add(self, box, c):
        self.boxes.append([float(v) for v in box]); self.cls.append(c)

    def room(self, h) -> bool:
        """Move to the next column when h does not fit; False when the page is full."""
        if self.y + h <= self.bottom:
            return True
        self.col += 1
        if self.col >= len(self.cols):
            return False
        self.y = self.col_top
        return True

    def lines(self, text, f, x0, x1, indent=0, justify=True):
        """Greedy line breaking by character advance; justified lines spread the slack over the gaps."""
        out, cur, w = [], [], indent
        for ch in text:
            a = f.getlength(ch)
            if cur and w + a > x1 - x0:
                out.append(cur); cur, w = [], 0
            cur.append((ch, a)); w += a
        if cur:
            out.append(cur)
        return out

    def draw_lines(self, lines, f, x0, x1, lh, indent=0, justify=True, center=False):
        y0 = self.y
        for k, ln in enumerate(lines):
            w = sum(a for _, a in ln)
            start = x0 + (indent if k == 0 else 0)
            slack = (x1 - start) - w
            last = k == len(lines) - 1
            if center:
                x = x0 + max(0.0, ((x1 - x0) - w) / 2); step = 0.0
            else:
                x = start; step = slack / max(1, len(ln) - 1) if justify and not last and slack > 0 else 0.0
            xa, xb = None, x
            for ch, a in ln:
                self.dr.text((x, self.y), ch, font=f, fill=self.ink)
                bb = f.getbbox(ch)
                if xa is None:
                    xa = x + bb[0]
                xb = x + bb[2]
                x += a + step
            self.textlines.append(("".join(ch for ch, _ in ln), xa, xb, self.y, f))
            self.y += lh
        return y0, self.y


def ink_box(img, box):
    """The ink extent inside box (page px), or box itself when it holds no ink."""
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    a = np.asarray(img)[max(0, y0):y1, max(0, x0):x1]
    if a.size == 0:
        return box
    m = a < (int(np.median(a)) - 40)
    if not m.any():
        return box
    ys, xs = np.nonzero(m)
    return [x0 + xs.min(), y0 + ys.min(), x0 + xs.max() + 1, y0 + ys.max() + 1]


def compose(rng: random.Random, W: int, H: int):
    p = Page(rng, W, H)
    paras = _W["paras"]
    body_name = rng.choice([n for n in BODY_FONTS if n in _W["fonts"]])
    head_name = rng.choice([n for n in HEAD_FONTS if n in _W["fonts"]])
    bs = int(rng.uniform(24, 34) * W / 1654)
    body = font(body_name, bs)
    lh = int(bs * rng.uniform(1.45, 1.9))
    # running header / footer
    if rng.random() < 0.8:
        hf = font(body_name, int(bs * 0.8))
        t = rng.choice(paras)[:rng.randint(6, 18)]
        y = int(p.top * rng.uniform(0.35, 0.6))
        x = p.left if rng.random() < 0.5 else p.right - hf.getlength(t)
        p.dr.text((x, y), t, font=hf, fill=p.ink)
        p.add(ink_box(p.img, [x - 2, y - 2, x + hf.getlength(t) + 2, y + int(bs * 1.2)]), HEADER)
        if rng.random() < 0.6:
            p.dr.line([(p.left, y + int(bs * 1.3)), (p.right, y + int(bs * 1.3))], fill=p.ink, width=2)
    if rng.random() < 0.8:
        ff = font(body_name, int(bs * 0.75))
        t = rng.choice([f"{rng.randint(1, 300)}", f"第{rng.randint(1, 300)}页", f"- {rng.randint(1, 300)} -",
                        rng.choice(paras)[:rng.randint(8, 20)]])
        y = int((p.bottom + H) / 2)
        x = (W - ff.getlength(t)) / 2
        p.dr.text((x, y), t, font=ff, fill=p.ink)
        p.add(ink_box(p.img, [x - 2, y - 2, x + ff.getlength(t) + 2, y + int(bs * 1.2)]), FOOTER)
    # title (full width)
    if rng.random() < 0.5:
        tf = font(head_name, int(bs * rng.uniform(1.5, 2.2)), bold=True)
        t = rng.choice(paras)[:rng.randint(8, 24)]
        tl = p.lines(t, tf, p.left, p.right)
        y0, y1 = p.draw_lines(tl, tf, p.left, p.right, int(tf.size * 1.4), center=True)
        p.add(ink_box(p.img, [p.left, y0, p.right, y1]), TITLE)
        p.y += int(lh * 0.8)
    p.col_top = p.y
    for k in range(len(p.cols)):
        if k:
            if k < p.col:   # an earlier column already flowed into this one
                continue
            p.col, p.y = k, max(p.y if p.col == k else p.col_top, p.col_top)
        sec = 0
        while True:
            c0, c1 = p.cols[p.col]
            kind = rng.choices(["text", "section", "list", "table", "figure", "footnote"], [0.5, 0.12, 0.12, 0.12, 0.08, 0.06])[0]
            if kind == "section":
                sec += 1
                sf = font(head_name, int(bs * rng.uniform(1.1, 1.35)), bold=True)
                num = rng.choice([f"{'一二三四五六七八九十'[min(sec, 10) - 1]}、", f"{sec}. ", f"{sec}.{rng.randint(1, 5)} ", f"（{sec}）"])
                t = num + rng.choice(paras)[:rng.randint(4, 14)]
                if not p.room(sf.size * 2):
                    break
                c0, c1 = p.cols[p.col]
                y0, y1 = p.draw_lines(p.lines(t, sf, c0, c1), sf, c0, c1, int(sf.size * 1.5), justify=False)
                p.add(ink_box(p.img, [c0, y0, c1, y1]), SECTION)
            elif kind == "text":
                t = rng.choice(paras)
                ls = p.lines(t, body, c0, c1, indent=2 * bs)
                if not p.room(lh * min(len(ls), 3)):
                    break
                c0, c1 = p.cols[p.col]
                n = max(1, min(len(ls), (p.bottom - p.y) // lh))
                y0, y1 = p.draw_lines(ls[:n], body, c0, c1, lh, indent=2 * bs)
                p.add(ink_box(p.img, [c0, y0, c1, y1]), TEXT)
            elif kind == "list":
                marker = rng.choice(["{}．", "（{}）", "●", "■", "{})", "◆"])
                for i in range(rng.randint(2, 5)):
                    t = (marker.format(i + 1) if "{}" in marker else marker) + rng.choice(paras)[:rng.randint(10, 60)]
                    ls = p.lines(t, body, c0 + bs, c1)
                    if not p.room(lh * len(ls)):
                        break
                    c0, c1 = p.cols[p.col]
                    y0, y1 = p.draw_lines(ls, body, c0 + bs, c1, lh)
                    p.add(ink_box(p.img, [c0, y0, c1, y1]), LIST)
            elif kind == "table":
                if not draw_table(p, rng, body_name, bs, c0, c1):
                    break
            elif kind == "figure":
                fh = int((c1 - c0) * rng.uniform(0.35, 0.6))
                if not p.room(fh + lh * 2):
                    break
                c0, c1 = p.cols[p.col]
                x0, x1 = c0 + int((c1 - c0) * 0.1), c1 - int((c1 - c0) * 0.1)
                draw_figure(p, rng, [x0, p.y, x1, p.y + fh])
                p.add([x0, p.y, x1, p.y + fh], PICTURE)
                p.y += fh + int(lh * 0.3)
                cf = font(body_name, int(bs * 0.85))
                t = f"图{rng.randint(1, 20)} " + rng.choice(paras)[:rng.randint(6, 20)]
                y0, y1 = p.draw_lines(p.lines(t, cf, c0, c1), cf, c0, c1, int(cf.size * 1.5), center=True)
                p.add(ink_box(p.img, [c0, y0, c1, y1]), CAPTION)
            elif kind == "footnote":
                nf = font(body_name, int(bs * 0.75))
                t = f"{rng.randint(1, 9)} " + rng.choice(paras)[:rng.randint(20, 80)]
                ls = p.lines(t, nf, c0, c1)
                if not p.room(int(nf.size * 1.4) * len(ls)):
                    break
                c0, c1 = p.cols[p.col]
                y0, y1 = p.draw_lines(ls, nf, c0, c1, int(nf.size * 1.4))
                p.add(ink_box(p.img, [c0, y0, c1, y1]), FOOTNOTE)
            p.y += int(lh * rng.uniform(0.4, 1.0))
            if p.y >= p.bottom:
                break
            if p.col != k and k < len(p.cols) - 1:
                break
    return p


def draw_table(p, rng, body_name, bs, c0, c1) -> bool:
    paras = _W["paras"]
    tf = font(body_name, int(bs * rng.uniform(0.75, 0.95)))
    nr, nc = rng.randint(3, 9), rng.randint(2, 6)
    cap = font(body_name, int(bs * 0.85))
    rh = int(tf.size * rng.uniform(1.7, 2.2))
    need = rh * nr + cap.size * 2
    if not p.room(need):
        return False
    c0, c1 = p.cols[p.col]
    if rng.random() < 0.8:   # caption above
        t = f"表{rng.randint(1, 20)} " + rng.choice(paras)[:rng.randint(6, 20)]
        y0, y1 = p.draw_lines(p.lines(t, cap, c0, c1), cap, c0, c1, int(cap.size * 1.5), center=True)
        p.add(ink_box(p.img, [c0, y0, c1, y1]), CAPTION)

    def cell(r, c):
        if r == 0:
            return rng.choice(paras)[:rng.randint(2, 6)]
        if c == 0:
            return rng.choice(paras)[:rng.randint(2, 8)]
        return rng.choice([f"{rng.uniform(0, 999):.{rng.randint(0, 2)}f}", f"{rng.uniform(-50, 50):.1f}%", f"{rng.randint(1, 99999):,}",
                           rng.choice(paras)[:rng.randint(1, 5)], "—"])
    texts = [[cell(r, c) for c in range(nc)] for r in range(nr)]
    widths = [max(tf.getlength(texts[r][c]) for r in range(nr)) + tf.size for c in range(nc)]
    scale = min(1.0, (c1 - c0) / sum(widths))
    if scale < 0.6:
        return True   # too wide for this column: skip the table, keep composing
    widths = [w * scale for w in widths]
    x0 = c0 + ((c1 - c0) - sum(widths)) / 2
    xs = np.concatenate([[x0], x0 + np.cumsum(widths)])
    y0 = p.y
    grid = rng.random() < 0.5
    for r in range(nr):
        for c in range(nc):
            t = texts[r][c]
            tw = tf.getlength(t)
            x = xs[c] + (widths[c] - tw) / 2 if (c > 0 or rng.random() < 0.3) else xs[c] + tf.size * 0.3
            p.dr.text((x, p.y + (rh - tf.size) / 2), t, font=tf, fill=p.ink)
        p.y += rh
    y1 = p.y
    if grid:
        for x in xs:
            p.dr.line([(x, y0), (x, y1)], fill=p.ink, width=2)
        for r in range(nr + 1):
            p.dr.line([(xs[0], y0 + r * rh), (xs[-1], y0 + r * rh)], fill=p.ink, width=2)
    else:   # three-line table
        for yy, wd in ((y0, 3), (y0 + rh, 2), (y1, 3)):
            p.dr.line([(xs[0], yy), (xs[-1], yy)], fill=p.ink, width=wd)
    p.add([xs[0] - 2, y0 - 2, xs[-1] + 2, y1 + 2], TABLE)
    return True


def draw_figure(p, rng, box):
    x0, y0, x1, y1 = box
    p.dr.rectangle([x0, y0, x1, y1], outline=p.ink, width=2)
    n = rng.randint(4, 12)
    pts = [(x0 + (x1 - x0) * (k + 0.5) / n, y1 - (y1 - y0) * rng.uniform(0.1, 0.9)) for k in range(n)]
    if rng.random() < 0.5:
        p.dr.line(pts, fill=p.ink, width=3)
    else:
        for x, y in pts:
            p.dr.rectangle([x - (x1 - x0) / n / 3, y, x + (x1 - x0) / n / 3, y1 - 2], fill=int(rng.uniform(80, 200)))


# ---------------------------------------------------------------------------------------------- one record
def held(box, boxes):
    a = max((box[2] - box[0]) * (box[3] - box[1]), 1e-3)
    if not len(boxes):
        return -1, 0.0
    iw = np.clip(np.minimum(boxes[:, 2], box[2]) - np.maximum(boxes[:, 0], box[0]), 0, None)
    ih = np.clip(np.minimum(boxes[:, 3], box[3]) - np.maximum(boxes[:, 1], box[1]), 0, None)
    sh = iw * ih / a
    k = int(np.argmax(sh))
    return k, float(sh[k])


def owner(box, boxes, h):
    """Index of the layout box a word / segment belongs to, or -1.  OCR boxes overshoot the ink (a line's last
    character is given an average character width), so a word belongs to the box that holds its centre once the box
    is padded by part of a line height; among several, the one it overlaps most.  Otherwise the area rule (held)."""
    if not len(boxes):
        return -1
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    px, py = 0.6 * h, 0.3 * h
    inside = (boxes[:, 0] - px <= cx) & (cx <= boxes[:, 2] + px) & (boxes[:, 1] - py <= cy) & (cy <= boxes[:, 3] + py)
    if inside.any():
        iw = np.clip(np.minimum(boxes[:, 2], box[2]) - np.maximum(boxes[:, 0], box[0]), 0, None)
        ih = np.clip(np.minimum(boxes[:, 3], box[3]) - np.maximum(boxes[:, 1], box[1]), 0, None)
        return int(np.argmax(np.where(inside, iw * ih + 1e-3, -1.0)))
    k, sh = held(box, boxes)
    return k if sh >= MIN_HELD else -1


def line_crops(p, g, rng, style, did):
    """Recognition training crops of the page's drawn text lines (exact labels), cut from the degraded page with the
    synthetic lines' geometry (centre of the ascent-descent band, H = ascent + descent; myna_ocr.crop.crop_line).
    -> [(crop uint8 [rows, w], meta dict)] for at most _W["lines"] lines."""
    from myna_ocr import crop as CR
    from myna_ocr.labels import label_norm, to_classes
    out = []
    keep_h, CR.HEIGHT = CR.HEIGHT, _W.get("line_rows", 48)   # training crops' rows (the OCR itself keeps its own)
    tl = [t for t in p.textlines if t[1] is not None and len(t[0].strip()) >= 2]
    rng.shuffle(tl)
    for text, x0, x1, y, f in tl[: _W["lines"]]:
        asc, desc = f.getmetrics()
        cy, H = y + (asc + desc) / 2.0, float(asc + desc)
        if x1 - x0 < H or cy - H < 0 or cy + H > g.shape[0]:
            continue
        c = CR.crop_line(g, np.array([[x0, cy], [x1, cy]], np.float32), H)
        t = label_norm(text)
        out.append((np.round(c * 255).astype(np.uint8), {"text": t, "vis": to_classes(t), "lang": "cmn_Hans", "font": os.path.basename(f.path),
                                                          "size": int(f.size), "deg": did, "H": H, "style": style}))
    CR.HEIGHT = keep_h
    return out


def work(item):
    k, split, save = item
    from myna_ocr.rules import find_rules
    rng = random.Random(f"{_W['seed']}:{k}")
    W = int(1654 * rng.uniform(0.85, 1.15)); H = int(W * rng.uniform(1.30, 1.45))
    style = "plain"
    if _W["styles"] != [("plain", 1.0)]:
        style = rng.choices([n for n, _ in _W["styles"]], [w for _, w in _W["styles"]])[0]
    try:
        if style == "plain":
            p = compose(rng, W, H)
        else:
            # run as a script (python -m), this module is __main__ / __mp_main__: the styles module imports the
            # package copy of it, which must share this process's fonts and text
            from layoutdata import zh_pages as _zp, zh_styles
            _zp._W = _W
            p = zh_styles.STYLES[style](rng, W, H)
        W, H = p.img.size   # slides are landscape
    except Exception:  # noqa: BLE001  a composition that fails is skipped
        if os.environ.get("ZH_DEBUG"):
            raise
        return None
    if not p.boxes:
        return None
    g = np.asarray(p.img, np.uint8).copy()
    did = []
    if rng.random() < 0.6:
        from recdata.degrade import degrade
        g, did = degrade(g, np.random.default_rng(rng.randrange(1 << 30)))
        g = np.clip(g, 0, 255).astype(np.uint8)
    if save:
        import cv2
        cv2.imwrite(os.path.join(save, f"zh_{k:06d}.jpg"), g, [cv2.IMWRITE_JPEG_QUALITY, 85])
    crops = line_crops(p, g, rng, style, did) if _W.get("lines") else []
    try:
        segs = _W["conv"].ocr_segments(g)
    except Exception:  # noqa: BLE001
        return None
    boxes = np.array(p.boxes, np.float32).reshape(-1, 4)
    rnd = lambda b: [round(float(v), 1) for v in b]  # noqa: E731
    out, cls, blk = [], [], []
    for s in segs:
        lh = float(s.box[3] - s.box[1])
        kk = owner(s.box, boxes, lh)
        cls.append(int(p.cls[kk]) if kk >= 0 else 0); blk.append(kk)
        ws = []
        for wb, wt in s.words:
            k2 = owner(wb, boxes, lh)
            ws.append([rnd(wb), wt, round(float(s.size), 2), 0.0, int(p.cls[k2]) if k2 >= 0 else 0, k2])
        out.append({"box": rnd(s.box), "text": s.text, "size": round(float(s.size), 2), "bold": 0.0, "q": 0,
                    "line": int(s.line), "words": ws})
    if not out:
        return None
    sb = np.array([s.box[:4] for s in segs], np.float32).reshape(-1, 4)
    hr, vr = find_rules(g, float(np.median(sb[:, 3] - sb[:, 1])), sb)
    h = hashlib.sha1(f"zh:{_W['seed']}:{k}".encode()).hexdigest()
    return json.dumps({"hash": h, "doc": f"zh{_W['seed']}_{k}", "split": split, "cat": "zh_synth" if style == "plain" else f"zh_{style}", "W": W, "H": H,
                       "segs": out, "cls": cls, "blk": blk, "boxes": [rnd(b) for b in boxes], "box_cls": [int(c) for c in p.cls],
                       "ocr": 1, "deg": did, "hr": [rnd(b) for b in hr], "vr": [rnd(b) for b in vr]}, ensure_ascii=False), crops


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("models", help="model folder used to read the pages (as at inference)")
    ap.add_argument("out", help="output .jsonl (train records); validation records go to OUT with _val before .jsonl")
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--val", type=float, default=0.03, help="share of pages written as validation records")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--text", default=str(DATA / "text" / "cmn_Hans.jsonl.gz"))
    ap.add_argument("--fonts", default=str(DATA / "fonts" / "Hani"))
    ap.add_argument("--styles", default="plain:1", help="page style mix NAME:WEIGHT,... (plain, news, slide, exam, report, mag)")
    ap.add_argument("--hours", type=float, default=0, help="stop taking new pages after this many hours (files closed cleanly)")
    ap.add_argument("--lines", default="", help="also write recognition crops of the drawn lines here (zhl_SEED.bin / .jsonl)")
    ap.add_argument("--lines_per_page", type=int, default=40)
    ap.add_argument("--save_images", default="", help="also write each rendered page here (inspection)")
    a = ap.parse_args()
    if a.save_images:
        os.makedirs(a.save_images, exist_ok=True)
    if a.lines:
        os.makedirs(a.lines, exist_ok=True)
    nval = int(a.n * a.val)
    items = [(k, "validation" if k < nval else "train", a.save_images) for k in range(a.n)]
    vpath = a.out[:-6] + "_val.jsonl" if a.out.endswith(".jsonl") else a.out + "_val"
    done = 0
    with mp.get_context("spawn").Pool(a.procs, initializer=init, initargs=(a.models, a.text, a.fonts, a.seed, a.styles, a.lines_per_page if a.lines else 0)) as pool, \
            open(a.out, "w") as ft, open(vpath, "w") as fv:
        lb = open(os.path.join(a.lines, f"zhl_{a.seed}.bin"), "wb") if a.lines else None
        li = open(os.path.join(a.lines, f"zhl_{a.seed}.jsonl.part"), "w") if a.lines else None
        loff = nl = 0
        t0 = time.time()
        for k, res in enumerate(pool.imap(work, items, chunksize=4)):
            if a.hours and time.time() - t0 > a.hours * 3600:
                print(f"deadline after {k} pages", flush=True)
                break
            if res:
                rec, crops = res
                (fv if items[k][1] == "validation" else ft).write(rec + "\n"); done += 1
                for c, meta in crops if lb else []:
                    lb.write(c.tobytes()); meta.update(off=loff, w=int(c.shape[1]), split=items[k][1]); loff += c.size
                    li.write(json.dumps(meta, ensure_ascii=False) + "\n"); nl += 1
            if (k + 1) % 200 == 0:
                print(f"{k + 1}/{a.n} pages, {done} records", flush=True)
        if lb:
            lb.close(); li.close()
            os.replace(os.path.join(a.lines, f"zhl_{a.seed}.jsonl.part"), os.path.join(a.lines, f"zhl_{a.seed}.jsonl"))
    print(f"ZHPAGESDONE {done} records -> {a.out}, {vpath}" + (f"; {nl} line crops -> {a.lines}" if a.lines else ""), flush=True)


if __name__ == "__main__":
    main()
