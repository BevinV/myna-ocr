"""Pages with line geometry for the detector: each line as a centre line and one body height.

    python -m detector.pages SOURCE OUT_DIR [--split train] [--max 0] [--procs 6]

A line's target is the line straightened along its centre line, at one height: the crop that read
best in the GNHK geometry test (CER 48 -> 31 against the axis-aligned box).  The centre line is a
polyline through the middle of the line's ink; the height is the ink's (ascenders to descenders),
one per line.

SOURCE is one of
  gnhk           GNHK (CC BY 4.0) word quads with a line index: the centre line runs through the
                 words' centres, the height is the median word height (as the test measured).
  nb_EN / nb_RU  school notebooks (MIT): word polygons with a line group_id, the same way.
  peter          Digital Peter (MIT): one loose polygon per line.  Its midline guides an ink
                 measurement (ink_band) of the centre and height.
  pagexml:GLOB   PAGE XML (READ 2016, cBAD 2019, Bentham; CC BY): TextLine Baseline (and Coords
                 when present) guide the ink measurement.
Writes OUT_DIR/<id>.jpg (grey, long side at most 2048 px) and OUT_DIR/pages.jsonl, one page per
row: {"id", "src", "w", "h", "lines": [{"c": [[x, y], ...], "h": H, "ink": bool}], "ignore": [[x0, y0, x1, y1]]}
in the stored image's pixels; "ink": the geometry is an ink measurement rather than annotated.
A line whose measurement fails becomes an ignore region (no loss there), not a missing line.
"""
import argparse
import glob
import json
import os
import random
import re
import zipfile
from multiprocessing import Pool

import cv2
import numpy as np

MAX_SIDE = 2048
HF = os.environ.get("HF_HUB_CACHE") or os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
# Annotated word polygons differ in how much margin they draw: the straightened crop reads best at
# 0.9 x GNHK's median word height and 0.8 x the notebooks' (measured with a fixed recognizer), so the
# targets carry those heights: one crop for all sources (the ink-measured ones land at about 0.86 x
# GNHK's annotation).
HSCALE = {"gnhk": 0.9, "nb": 0.8}


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------


def centre_from_words(words, deg=2):
    """words: [(xs, ys)] polygons of one line.  The centre line: a smooth curve (a quadratic, or a
    straight line for fewer than four words) fitted to the word centres weighted by word width,
    sampled at the word centres and the line's outermost ink; the height: the median word height.
    A curve through every word centre zigzags (a word's ascenders or descenders move its centre)
    and on dense pages runs into the neighbouring lines."""
    cs = sorted((xs.mean(), ys.mean(), ys.max() - ys.min(), xs.min(), xs.max()) for xs, ys in words)
    x0 = min(c[3] for c in cs)
    x1 = max(c[4] for c in cs)
    cx = np.array([c[0] for c in cs]); cy = np.array([c[1] for c in cs])
    wt = np.array([max(1.0, c[4] - c[3]) for c in cs])
    d = min(deg if len(cs) >= 4 else 1, len(cs) - 1)
    xm = 0.5 * (x0 + x1)
    f = np.polyfit(cx - xm, cy, d, w=np.sqrt(wt)) if d > 0 else np.array([cy[0]])
    xs = np.unique(np.concatenate([[x0], cx, [x1]]))
    pts = np.stack([xs, np.polyval(f, xs - xm)], 1)
    return simplify(pts.astype(np.float32)), float(np.median([c[2] for c in cs]))


def simplify(pts, tol=1.0):
    """Drop points that are not further than tol from the straight line through their neighbours,
    and points that step backwards in x."""
    keep = [pts[0]]
    for p in pts[1:]:
        if p[0] > keep[-1][0] + 0.5:
            keep.append(p)
    pts = np.array(keep, np.float32)
    if len(pts) <= 2:
        return pts
    out = [pts[0]]
    for i in range(1, len(pts) - 1):
        a, b = out[-1], pts[i + 1]
        y = a[1] + (b[1] - a[1]) * (pts[i][0] - a[0]) / max(b[0] - a[0], 1e-3)
        if abs(pts[i][1] - y) > tol:
            out.append(pts[i])
    out.append(pts[-1])
    return np.array(out, np.float32)


def strip(gray, c, half):
    """Rows c(x) - half .. c(x) + half sampled along the polyline c, one column per x pixel."""
    xs = np.arange(int(c[0, 0]), int(np.ceil(c[-1, 0])) + 1, dtype=np.float32)
    yc = np.interp(xs, c[:, 0], c[:, 1]).astype(np.float32)
    rr = np.arange(-half, half + 1, dtype=np.float32)[:, None]
    mapy = (yc[None, :] + rr).astype(np.float32)
    mapx = np.broadcast_to(xs[None, :], mapy.shape).astype(np.float32)
    return cv2.remap(gray, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), xs, yc


def ink_mask(s):
    """Ink of a strip: darker than its local background by a margin (Sauvola-like), so paper tone,
    stains and show-through are not ink."""
    g = s.astype(np.float32)
    k = max(15, (min(s.shape) // 2) | 1)
    bg = cv2.dilate(g, np.ones((1, 9), np.uint8))  # the paper around the strokes
    bg = cv2.blur(bg, (k, k))
    contrast = np.percentile(bg - g, 99)
    return (bg - g) > max(12.0, 0.35 * contrast)


def ink_band(gray, guide, h_guess, lo=0.03, hi=0.97, rigid=True, body=0.6, scale=1.9, shift=0.0):
    """Centre line and height of the ink around a guide polyline (a baseline or a polygon midline).
    Samples a band of 1.6 x h_guess on both sides of the guide, straightened along it.  rigid: the
    guide's shape is kept, and one offset and one height come from the body of the writing: the
    rows around the profile's peak above body x the peak (the x-height band), its middle the
    centre, scale x its height the line height.  Measured on GNHK test lines from a guide off by
    up to 0.35 H and a height guess off by 0.7-1.5x, read straightened by a fixed recognizer: CER 35.7 with
    body 0.6 and scale 1.8 (annotated geometry 33.8; whole-ink quantiles 50.8, per stretch 51.5).
    Else (not rigid) per stretch of about two heights, from the ink quantiles lo and hi.
    Returns (centre, height) or None when there is too little ink."""
    half = int(round(1.6 * h_guess))
    s, xs, yc = strip(gray, guide, half)
    m = ink_mask(s)
    # keep the ink connected to the band's middle third: the lines above and below fall away
    n, lab = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
    mid = lab[half - int(h_guess / 3):half + int(h_guess / 3) + 1]
    keep = np.zeros(n, bool)
    keep[np.unique(mid)] = True
    keep[0] = False
    m = keep[lab]
    if m.sum() < 20:
        return None
    cols = np.nonzero(m.any(0))[0]
    e0, e1 = xs[0] + cols[0], xs[0] + cols[-1]
    if rigid:
        # the guide's shape is right (a baseline): one offset and one height for the whole line,
        # from the body of the writing (the x-height band, where the row profile is dense),
        # which ascenders, descenders and the neighbouring lines barely move
        prof = cv2.GaussianBlur(m.sum(1).astype(np.float32)[:, None], (1, 0), max(1.0, h_guess / 12))[:, 0]
        k = int(np.argmax(prof[half - int(h_guess / 2):half + int(h_guess / 2) + 1])) + half - int(h_guess / 2)
        thr = body * prof[k]
        t = k
        while t > 0 and prof[t - 1] >= thr:
            t -= 1
        b = k
        while b < len(prof) - 1 and prof[b + 1] >= thr:
            b += 1
        xh = float(b - t + 1)
        if xh < 2:
            return None
        H = scale * xh
        mid = (t + b) / 2 - half + shift * xh
        c = guide.copy()
        c[:, 1] += mid
        c = c[(c[:, 0] > e0) & (c[:, 0] < e1)]
        y = lambda x: float(np.interp(x, guide[:, 0], guide[:, 1])) + mid  # noqa: E731
        return simplify(np.concatenate([[[e0, y(e0)]], c, [[e1, y(e1)]]]).astype(np.float32)), H
    seg = max(8, int(2 * h_guess))
    tops, bots, cxs = [], [], []
    for x0 in range(0, m.shape[1], seg):
        col = m[:, x0:x0 + seg].sum(1).astype(np.float64)
        if col.sum() < 0.1 * h_guess:
            continue
        cdf = np.cumsum(col) / col.sum()
        t, b = np.searchsorted(cdf, lo), np.searchsorted(cdf, hi)
        tops.append(t); bots.append(b); cxs.append(x0 + min(seg, m.shape[1] - x0) / 2)
    if len(tops) < 1:
        return None
    tops, bots, cxs = np.array(tops, float), np.array(bots, float), np.array(cxs, float)
    H = float(np.median(bots - tops))
    if H < 3:
        return None
    mids = (tops + bots) / 2 - half  # offset from the guide
    xs_pts = xs[0] + cxs
    pts = np.stack([xs_pts, np.interp(xs_pts, xs, yc) + mids], 1)
    pts = np.concatenate([[[e0, pts[0, 1]]], pts[(pts[:, 0] > e0) & (pts[:, 0] < e1)], [[e1, pts[-1, 1]]]])
    return simplify(pts.astype(np.float32)), H


# ---------------------------------------------------------------------------
# sources
# ---------------------------------------------------------------------------


def drop_inside(lines, ignore):
    """A small line inside a bigger line's band (an interlinear insertion or correction) becomes an
    ignore region: a band detector cannot split it from its line, and it must not learn to."""
    keep = []
    for i, ln in enumerate(lines):
        c = np.asarray(ln["c"], np.float32)
        inside = False
        for j, o in enumerate(lines):
            if j == i or o["h"] <= ln["h"] / 0.75:
                continue
            oc = np.asarray(o["c"], np.float32)
            xs = np.linspace(c[0, 0], c[-1, 0], 9)
            within = (xs >= oc[0, 0] - 0.5 * o["h"]) & (xs <= oc[-1, 0] + 0.5 * o["h"])
            dy = np.abs(np.interp(xs, c[:, 0], c[:, 1]) - np.interp(xs, oc[:, 0], oc[:, 1]))
            if (within & (dy < 0.6 * o["h"])).mean() > 0.5:
                inside = True
                break
        if inside:
            ignore.append([float(c[:, 0].min()), float(c[:, 1].min() - ln["h"] / 2), float(c[:, 0].max()), float(c[:, 1].max() + ln["h"] / 2)])
        else:
            keep.append(ln)
    return keep, ignore


def coco_pages(repo, split):
    root = glob.glob(f"{HF}/datasets--{repo.replace('/', '--')}/snapshots/*")[0]
    d = json.load(open(f"{root}/annotations_{split}.json"))
    z = f"{root}/images.zip"
    anns = {}
    for a in d["annotations"]:
        anns.setdefault(a["image_id"], []).append(a)
    return [(z, im["file_name"], anns.get(im["id"], [])) for im in d["images"]]


def read_zip(z, name, _cache={}):
    if z not in _cache:
        zf = zipfile.ZipFile(z)
        _cache[z] = (zf, {os.path.basename(n): n for n in zf.namelist() if not n.startswith("__MACOSX")})
    zf, names = _cache[z]
    return cv2.imdecode(np.frombuffer(zf.read(names[name]), np.uint8), cv2.IMREAD_GRAYSCALE)


def poly(seg):
    p = np.array(seg, np.float32).reshape(-1, 2)
    return p[:, 0], p[:, 1]


def page_nb(item):
    z, name, anns = item
    g = read_zip(z, name)
    groups, ignore = {}, []
    for a in anns:
        xs, ys = poly(a["segmentation"][0])
        if a["category_id"] == 0 and a.get("group_id") is not None:
            groups.setdefault(a["group_id"], []).append((xs, ys, a["attributes"].get("translation") or ""))
        elif a["category_id"] in (0, 1, 2):  # comments, and words in no line: no loss there
            ignore.append([xs.min(), ys.min(), xs.max(), ys.max()])
    lines = []
    for ws in groups.values():
        c, h = centre_from_words([(xs, ys) for xs, ys, _ in ws])
        lines.append({"c": c, "h": h * HSCALE["nb"], "ink": False, "t": " ".join(t for xs, _, t in sorted(ws, key=lambda w: w[0].min()))})
    return g, *drop_inside(lines, ignore)


def page_gnhk(item):
    img, js = item
    g = cv2.imread(img, cv2.IMREAD_GRAYSCALE)
    groups = {}
    for w in json.load(open(js)):
        p = w["polygon"]
        groups.setdefault(w["line_idx"], []).append(
            (np.array([p[f"x{i}"] for i in range(4)], float), np.array([p[f"y{i}"] for i in range(4)], float), w["text"]))
    lines = []
    for ws in groups.values():
        c, h = centre_from_words([(xs, ys) for xs, ys, _ in ws])
        t = " ".join(t for xs, _, t in sorted(ws, key=lambda w: w[0].min()))
        lines.append({"c": c, "h": h * HSCALE["gnhk"], "ink": False, "t": None if "%" in t else t})  # %...%: unreadable
    return g, *drop_inside(lines, [])


def midline(xs, ys, n=12):
    """Midline of a line polygon: per x slice, the middle of the polygon's rows there."""
    pts = np.stack([xs, ys], 1).astype(np.int32)
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    m = np.zeros((int(y1 - y0) + 3, int(x1 - x0) + 3), np.uint8)
    cv2.fillPoly(m, [pts - np.array([int(x0), int(y0)])], 1)
    out = []
    for k in range(n):
        a, b = int(k * m.shape[1] / n), int((k + 1) * m.shape[1] / n)
        rows = np.nonzero(m[:, a:b].any(1))[0]
        if len(rows):
            out.append([x0 + (a + b) / 2, y0 + (rows[0] + rows[-1]) / 2, rows[-1] - rows[0]])
    if len(out) < 1:
        return None, None
    out = np.array(out, np.float32)
    return np.concatenate([[[x0, out[0, 1]]], out[:, :2], [[x1, out[-1, 1]]]]), float(np.median(out[:, 2]))


def page_peter(item):
    z, name, anns = item
    g = read_zip(z, name)
    lines, ignore = [], []
    for a in anns:
        xs, ys = poly(a["segmentation"][0])
        guide, ph = midline(xs, ys)
        r = ink_band(g, guide, 0.6 * ph) if guide is not None else None
        if r is None:
            ignore.append([xs.min(), ys.min(), xs.max(), ys.max()])
        else:
            lines.append({"c": r[0], "h": r[1], "ink": True})
    return g, lines, ignore


NS = re.compile(r"\{[^}]*\}")


def page_xml(item):
    import xml.etree.ElementTree as ET

    xml, img = item
    g = cv2.imread(img, cv2.IMREAD_GRAYSCALE)
    if g is None:
        return None
    root = ET.parse(xml).getroot()
    for el in root.iter():
        el.tag = NS.sub("", el.tag)
    lines, ignore, bls = [], [], []
    for tl in root.iter("TextLine"):
        bl = tl.find("Baseline")
        co = tl.find("Coords")
        pts = lambda e: np.array([[float(v) for v in p.split(",")] for p in e.get("points").split()], np.float32)  # noqa: E731
        b = pts(bl) if bl is not None and bl.get("points") else None
        c = pts(co) if co is not None and co.get("points") else None
        if b is None or len(b) < 2:
            if c is not None:
                ignore.append([*c.min(0), *c.max(0)])
            continue
        b = b[np.argsort(b[:, 0])]
        bls.append((b, c))
    # height guess: the polygon's height when there is one, else the page's typical baseline gap
    gaps = []
    ys = sorted(float(np.median(b[:, 1])) for b, _ in bls)
    gaps = [b - a for a, b in zip(ys, ys[1:]) if b - a > 5]
    gap = float(np.median(gaps)) if gaps else 40.0
    for b, c in bls:
        hg = min(gap, float(c[:, 1].max() - c[:, 1].min())) if c is not None else gap
        hg = max(8.0, 0.5 * hg)
        guide = b.copy()
        guide[:, 1] -= 0.5 * hg  # baseline -> roughly the body's middle
        r = ink_band(g, guide, hg)
        if r is None:
            box = c if c is not None else b
            ignore.append([*box.min(0), *box.max(0)])
        else:
            lines.append({"c": r[0], "h": r[1], "ink": True})
    return g, lines, ignore


def work(args):
    kind, item, out, pid = args
    try:
        r = {"gnhk": page_gnhk, "nb": page_nb, "peter": page_peter, "pagexml": page_xml}[kind](item)
    except Exception as e:  # noqa: BLE001
        return {"id": pid, "error": str(e)[:200]}
    if r is None:
        return {"id": pid, "error": "unreadable"}
    g, lines, ignore = r
    H, W = g.shape
    s = min(1.0, MAX_SIDE / max(H, W))
    if s < 1:
        g = cv2.resize(g, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(out, pid + ".jpg"), g, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return {"id": pid, "src": kind, "w": g.shape[1], "h": g.shape[0],
            "lines": [{"c": np.round(ln["c"] * s, 1).tolist(), "h": round(ln["h"] * s, 2), "ink": ln["ink"],
                       **({"t": ln["t"]} if "t" in ln else {})} for ln in lines],
            "ignore": [[round(float(v) * s, 1) for v in b] for b in ignore]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source"); ap.add_argument("out")
    ap.add_argument("--split", default="train"); ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--procs", type=int, default=6)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    src = a.source
    if src == "gnhk":
        d = glob.glob(f"{HF}/datasets--aryaman27--goodnotes-handwritten-dataset/snapshots/*/"
                      + ("train_data/train" if a.split == "train" else "test_data/test"))[0]
        items = [("gnhk", (p, p[:-4] + ".json"), f"gnhk_{a.split}_{os.path.basename(p)[:-4]}") for p in sorted(glob.glob(f"{d}/*.jpg"))]
    elif src.startswith("nb_"):
        items = [("nb", it, f"{src}_{a.split}_{os.path.splitext(it[1])[0]}") for it in coco_pages(f"ai-forever/school_notebooks_{src[3:]}", a.split)]
    elif src == "peter":
        items = [("peter", it, f"peter_{a.split}_{os.path.splitext(it[1])[0]}") for it in coco_pages("ai-forever/Peter", a.split)]
    elif src.startswith("pagexml:"):
        items = []
        for x in sorted(glob.glob(src[8:], recursive=True)):
            base = os.path.dirname(os.path.dirname(x)) if os.path.basename(os.path.dirname(x)) == "page" else os.path.dirname(x)
            stem = os.path.splitext(os.path.basename(x))[0]
            imgs = [p for p in glob.glob(os.path.join(glob.escape(base), glob.escape(stem) + ".*")) + glob.glob(os.path.join(glob.escape(base), "Images", glob.escape(stem) + ".*"))
                    if p.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".tiff"))]
            if imgs:
                pid = re.sub(r"[^A-Za-z0-9_-]", "_", os.path.relpath(x, src[8:].split("*")[0]))[:-4]
                items.append(("pagexml", (x, imgs[0]), f"xml_{pid}"))
    else:
        raise SystemExit(f"unknown source {src}")
    random.Random(0).shuffle(items)
    if a.max:
        items = items[: a.max]
    print(f"{src}: {len(items)} pages", flush=True)
    n_lines = n_err = 0
    with open(os.path.join(a.out, "pages.jsonl"), "a") as f, Pool(a.procs) as pool:
        for r in pool.imap_unordered(work, [(k, it, a.out, pid) for k, it, pid in items], chunksize=4):
            if "error" in r:
                n_err += 1
                continue
            n_lines += len(r["lines"])
            f.write(json.dumps(r) + "\n")
    print(f"{src}: {len(items) - n_err} pages, {n_lines} lines, {n_err} failed", flush=True)


if __name__ == "__main__":
    main()
