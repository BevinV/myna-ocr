"""12-20 plan 1C: print-vs-handwriting micro-gate.  Four line-shape features (computed identically in training and at
inference) + a tiny CNN over the 32-row L crop (hwgate.onnx, < 80K stored weights).  Only lines it calls handwritten
are read by H."""
from __future__ import annotations

import numpy as np

GW = 384   # crop columns the CNN sees (a wider line: its first GW columns)


def line_feats(a: np.ndarray) -> np.ndarray:
    """a: one 32-row crop, ink high (uint8 0-255 or float 0-1) -> 4 features:
    slant variance over connected components, baseline undulation, stroke-orientation entropy (curvature energy proxy),
    connected-component height CV."""
    import cv2
    a = np.asarray(a, np.float32)
    if a.max() > 1.5:
        a = a / 255.0
    h, w = a.shape
    b = (a > 0.5).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    slants, heights = [], []
    for i in range(1, n):
        x, y, cw, ch, area = st[i]
        if area < 8 or ch < 4:
            continue
        heights.append(ch)
        ys, xs = np.nonzero(lab[y:y + ch, x:x + cw] == i)
        yc, xc = ys - ys.mean(), xs - xs.mean()
        mu02 = float((yc * yc).mean())
        if mu02 > 1e-3:
            slants.append(float((xc * yc).mean()) / mu02)
    f1 = float(np.var(np.clip(slants, -2, 2))) if len(slants) >= 2 else 0.0
    cols = []
    for x0 in range(0, w - 7, 16):
        rows = np.nonzero(b[:, x0:x0 + 16].any(1))[0]
        if len(rows):
            cols.append((x0 + 8.0, float(rows.max())))
    if len(cols) >= 3:
        xs_, ys_ = np.array(cols).T
        r = ys_ - np.polyval(np.polyfit(xs_, ys_, 1), xs_)
        f2 = float(r.std() / h)
    else:
        f2 = 0.0
    gx = cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy); ang = (np.arctan2(gy, gx) % np.pi)
    hist = np.bincount(np.minimum((ang / np.pi * 16).astype(int), 15).ravel(), weights=mag.ravel(), minlength=16)
    p = hist / max(hist.sum(), 1e-6)
    f3 = float(-(p[p > 0] * np.log(p[p > 0])).sum() / np.log(16))
    f4 = float(np.std(heights) / max(np.mean(heights), 1e-6)) if len(heights) >= 2 else 0.0
    return np.array([f1, f2, f3, f4], np.float32)


def windows(c) -> list:
    """A line crop (ink high) -> its GW-column windows (stride GW); windows with almost no ink are skipped unless the line
    has only one.  The gate's line score is the max over windows: a form line whose handwritten fill-in sits right of a
    printed prompt is judged on the fill-in too (the 11-26 gate missed fill-ins)."""
    c = np.asarray(c, np.float32)
    if c.max() > 1.5:
        c = c / 255.0
    ws = [c[:, x:x + GW] for x in range(0, max(c.shape[1], 1), GW)]
    keep = [w for w in ws if w.shape[1] >= 16 and float((w > 0.5).mean()) >= 0.01]
    return keep or ws[:1]


def batch_input(crops: list) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """crops (32-row, ink high) -> x (N,1,32,GW) float 0-1, widths (N,), feats (N,4)."""
    x = np.zeros((len(crops), 1, 32, GW), np.float32); wd = np.zeros(len(crops), np.int64); f = np.zeros((len(crops), 4), np.float32)
    for i, c in enumerate(crops):
        c = np.asarray(c, np.float32)
        if c.max() > 1.5:
            c = c / 255.0
        c = c[:, :GW]; x[i, 0, :, :c.shape[1]] = c; wd[i] = c.shape[1]; f[i] = line_feats(c)
    return x, wd, f
