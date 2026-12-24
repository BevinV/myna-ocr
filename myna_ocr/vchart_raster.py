"""12-21 night (MYNA_VECCHART_RASTER): flat-colour chart images embedded in born-digital pages -> the vector chart builder.
A big image object (>= 25 % page width x 12 % height, not inside a layout table) is rendered in colour; a flat-colour test
(few dominant colours, mostly white) rejects photos; marks are segmented per dominant colour (solid components = bars, long
thin components = lines traced column by column); the image's text is OCR'd once (confident segments only) and the
strict strip OCR of vchart reads rotated labels.  Coordinates: PDF user space like vchart."""
import ctypes
from collections import Counter

import numpy as np
import pypdfium2.raw as R

from . import vchart as V

MIN_W, MIN_H = 0.25, 0.12


def _images(pg):
    W, H = pg.get_size(); out = []
    def walk(objs, d=0):
        for o in objs:
            t = R.FPDFPageObj_GetType(o)
            if t == R.FPDF_PAGEOBJ_FORM and d < 6:
                walk([R.FPDFFormObj_GetObject(o, i) for i in range(R.FPDFFormObj_CountObjects(o))], d + 1)
            elif t == R.FPDF_PAGEOBJ_IMAGE:
                l, b, r, tt = ctypes.c_float(), ctypes.c_float(), ctypes.c_float(), ctypes.c_float()
                R.FPDFPageObj_GetBounds(o, *[ctypes.byref(x) for x in (l, b, r, tt)])
                if r.value - l.value >= MIN_W * W and tt.value - b.value >= MIN_H * H:
                    out.append((l.value, b.value, r.value, tt.value))
    walk([R.FPDFPage_GetObject(pg.raw, i) for i in range(R.FPDFPage_CountObjects(pg.raw))])
    return out


def _flat(rgb):
    q = (rgb // 16).astype(np.int32); key = q[..., 0] * 256 + q[..., 1] * 16 + q[..., 2]
    cnt = np.bincount(key.ravel(), minlength=4096); n = key.size
    share = np.sort(cnt)[::-1][:12].sum() / n
    white = (cnt[4095] + cnt[15 * 256 + 15 * 16 + 14] + cnt[15 * 256 + 14 * 16 + 15] + cnt[14 * 256 + 15 * 16 + 15]) / n
    return share >= 0.85 and white >= 0.35


def _gray_flat(gray, cb, dpi, box):
    """Cheap pre-test on the page's own gray render: mostly white and a few gray levels (photos fail here)."""
    s = dpi / 72.0; l, b, r, t = box
    c0, r0 = max(0, int((l - cb[0]) * s)), max(0, int((cb[3] - t) * s)); c1, r1 = int((r - cb[0]) * s), int((cb[3] - b) * s)
    g = gray[r0:r1:2, c0:c1:2]
    if g.size < 400:
        return False
    hist = np.bincount((g // 16).ravel(), minlength=16)
    return hist[15] / g.size >= 0.35 and np.sort(hist)[::-1][:6].sum() / g.size >= 0.9


def raster_charts(pg, ocr_segments, ocr=None, skip=(), scale=150 / 72.0, gray=None, dpi=200):
    import cv2
    W, H = pg.get_size(); cb = [float(v) for v in pg.get_cropbox()]; out = []
    for l, b, r, t in _images(pg)[:3]:
        if gray is not None and not _gray_flat(gray, cb, dpi, (l, b, r, t)):
            continue
        if any(min(r, s_[2]) - max(l, s_[0]) > 0.5 * (r - l) and min(t, s_[3]) - max(b, s_[1]) > 0.5 * (t - b) for s_ in skip):
            continue   # inside a layout table
        l, b, r, t = max(l, cb[0]), max(b, cb[1]), min(r, cb[2]), min(t, cb[3])
        if r - l < 20 or t - b < 20:
            continue
        bm = pg.render(scale=scale, crop=(l - cb[0], b - cb[1], cb[2] - r, cb[3] - t)).to_numpy()[..., :3]
        if bm.shape[0] < 40 or bm.shape[1] < 40 or not _flat(bm):
            continue
        rgb = bm.astype(np.int32); hh, ww = rgb.shape[:2]
        mx, mn = rgb.max(axis=2), rgb.min(axis=2)
        mark = ((mx - mn >= 40) & (mn < 235)) | ((mx - mn < 25) & (mx >= 70) & (mx <= 215))   # coloured or mid-gray
        q = rgb // 24; key = q[..., 0] * 1024 + q[..., 1] * 32 + q[..., 2]
        toP = lambda x, y: (l + x / scale, t - y / scale)
        rects, lines = [], []
        cnt = np.bincount(key[mark].ravel(), minlength=32768)
        top = np.argsort(cnt)[::-1][:10]
        for k, c in ((int(k_), int(cnt[k_])) for k_ in top if cnt[k_] > 0):
            if c < 0.001 * hh * ww:
                continue
            m = ((key == k) & mark).astype(np.uint8)
            col = tuple(int(v) for v in np.median(rgb[key == k], axis=0))
            nlab, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
            for i in range(1, nlab):
                x, y, w, h, a = (int(v) for v in st[i])
                if w >= 3 and h >= 3 and a >= 0.85 * w * h:
                    x0, y1 = toP(x, y); x1, y0 = toP(x + w, y + h); rects.append(((x0, y0, x1, y1), col))
                elif w >= 0.2 * ww and a <= 0.25 * w * h and V._gray(col) is False:   # a data line: trace it
                    sub = lab[y:y + h, x:x + w] == i; pts = []
                    for cx in range(0, w, 3):
                        ys = np.flatnonzero(sub[:, cx])
                        if len(ys):
                            pts.append(toP(x + cx, y + float(np.median(ys))))
                    if len(pts) >= 3:
                        lines.append((pts, col))
        if len(rects) < 3 and not lines:
            continue
        gray = cv2.cvtColor(bm.astype(np.uint8), cv2.COLOR_RGB2GRAY)
        runs = []
        for sg in ocr_segments(np.ascontiguousarray(gray)):
            if float(sg.conf) < 0.85:
                continue
            for bb, tx in (sg.words or [(sg.box, sg.text)]):
                tx = tx.strip()
                if V.parse_num(tx) is None:
                    tx = tx.rstrip(" -–—").strip()   # tick marks read as dashes ('Ireland –')
                if tx and tx.strip("-–—"):
                    x0, y1 = toP(bb[0], bb[1]); x1, y0 = toP(bb[2], bb[3]); runs.append((tx, x0, y0, x1, y1))
        nums = sorted((i for i, z in enumerate(runs) if V.parse_num(z[0]) is not None), key=lambda i: runs[i][3])
        grp = []   # tick columns: OCR boxes of right-aligned numbers jitter - one right edge per column
        for i in nums:
            if grp and runs[i][3] - runs[grp[-1][-1]][3] <= 6:
                grp[-1].append(i)
            else:
                grp.append([i])
        for g in grp:
            if len(g) >= 3:
                rx = float(np.median([runs[i][3] for i in g]))
                for i in g:
                    tx, a, b_, c, d = runs[i]; runs[i] = (tx, a + rx - c, b_, rx, d)
        V.LEGEND_GAP[0] = 14.0
        try:
            res = V._core(rects, lines, [], runs, [], lambda: [], W, H, ocr, (), True)
        finally:
            V.LEGEND_GAP[0] = 8.0
        for tb in res:
            tb["raster"] = True; out.append(tb)
    return out
