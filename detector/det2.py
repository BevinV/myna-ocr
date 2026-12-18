"""LineNet2: a text-line detector whose lines are a centre line and one body height.

A line straightened along its centre line at one height reads far better than its axis-aligned
box (on GNHK handwriting, CER 31% against 48% with the same recognizer), so that is what the detector
outputs.  Per output pixel (stride 2):
  0  core: the band within CORE_FRAC/2 x H of the line's centre line (shrunk at the line's ends)
  1  the centre line's offset from the pixel, in line heights (y_centre - y) / H
  2  log of the line height H in input pixels
Decoding: connected regions of the core; each region's pixels vote for centre points (pixel row
plus offset), binned along x and smoothed into a polyline; the height is a high percentile of the
pixels' heights; regions that continue one another along a line are joined.

The model is numpy/cv2-free; encode() and decode() are torch-free (training and inference share them).
"""
from __future__ import annotations

import math

import numpy as np

CORE_FRAC = 0.4  # core band height, as a fraction of the line height
END_SHRINK = 0.15  # the core stops this many line heights short of each end
OUT_STRIDE = 2
INPUT_MULTIPLE = 32
H_PCT = 60  # the line height is this percentile of its core pixels' heights


# ---------------------------------------------------------------------------
# targets
# ---------------------------------------------------------------------------


def encode(lines, ignore, in_hw, valid_hw):
    """Training targets at stride OUT_STRIDE.  lines: [(centre [n, 2], H)] in input pixels;
    ignore: [[x0, y0, x1, y1]] no-loss regions.  Returns core [h, w], off [h, w], logh [h, w],
    weight [h, w] (0 on padding and ignore regions), reg [h, w] bool (pixels with regression)."""
    s = OUT_STRIDE
    h, w = in_hw[0] // s, in_hw[1] // s
    core = np.zeros((h, w), np.float32)
    off = np.zeros((h, w), np.float32)
    logh = np.zeros((h, w), np.float32)
    weight = np.zeros((h, w), np.float32)
    weight[: math.ceil(valid_hw[0] / s), : math.ceil(valid_hw[1] / s)] = 1.0
    for x0, y0, x1, y1 in ignore:
        weight[max(0, int(y0 // s)):max(0, math.ceil(y1 / s)), max(0, int(x0 // s)):max(0, math.ceil(x1 / s))] = 0.0
    xs_px = (np.arange(w, dtype=np.float32) + 0.5) * s
    ys_px = (np.arange(h, dtype=np.float32) + 0.5) * s
    # larger lines first, so a small line drawn later keeps its own band
    for c, H in sorted(lines, key=lambda t: -t[1]):
        if H < 2 or c[-1, 0] - c[0, 0] < 2:
            continue
        shrink = min(END_SHRINK * H, 0.25 * (c[-1, 0] - c[0, 0]))
        c0 = max(0, int(math.floor((c[0, 0] + shrink) / s)))
        c1 = min(w, max(c0 + 1, int(math.ceil((c[-1, 0] - shrink) / s))))
        if c0 >= w:
            continue
        yc = np.interp(xs_px[c0:c1], c[:, 0], c[:, 1])  # centre row per column
        half = 0.5 * CORE_FRAC * H
        r0 = np.clip(np.floor((yc - half) / s).astype(int), 0, h)
        r1 = np.clip(np.ceil((yc + half) / s).astype(int), 0, h)
        r1 = np.maximum(r1, np.minimum(r0 + 1, h))
        lh = math.log(H)
        for j, (a, b, y) in enumerate(zip(r0, r1, yc)):
            if a >= b:
                continue
            x = c0 + j
            core[a:b, x] = 1.0
            off[a:b, x] = (y - ys_px[a:b]) / H
            logh[a:b, x] = lh
            weight[a:b, x] = np.maximum(weight[a:b, x], 1.0)  # a line in an ignore region is still a positive
    return core, off, logh, weight, core > 0.5


# ---------------------------------------------------------------------------
# decoding
# ---------------------------------------------------------------------------


def decode(out, thresh=0.5, min_area=3, join=True):
    """One page.  out: [3, h, w] (core logit, offset, log height).  Returns a list of lines
    (centre [n, 2] float32, H, score) in input pixels."""
    import cv2

    prob = 1.0 / (1.0 + np.exp(-out[0]))
    mask = (prob > thresh).astype(np.uint8)
    n, lab = cv2.connectedComponents(mask, connectivity=4)
    if n <= 1:
        return []
    s = OUT_STRIDE
    yy, xx = np.nonzero(lab)
    idx = lab[yy, xx]
    order = np.argsort(idx, kind="stable")
    yy, xx, idx = yy[order], xx[order], idx[order]
    bounds = np.searchsorted(idx, np.arange(1, n + 1))
    hh = np.exp(out[2, yy, xx])
    cy = (yy + 0.5) * s + out[1, yy, xx] * hh
    px = (xx + 0.5) * s
    sc = prob[yy, xx]
    lines = []
    for k in range(n - 1):
        a, b = bounds[k], bounds[k + 1]
        if b - a < min_area:
            continue
        H = float(np.percentile(hh[a:b], H_PCT))
        x, y = px[a:b], cy[a:b]
        lines.append(_polyline(x, y, H, float(sc[a:b].mean())))
    if join:
        lines = _join(lines)
    return lines


def _polyline(x, y, H, score):
    """Centre points binned along x (bins of about half a line height), the median per bin,
    smoothed; the ends extended by END_SHRINK x H (the core stops short of them)."""
    step = max(OUT_STRIDE * 2.0, 0.5 * H)
    x0, x1 = float(x.min()), float(x.max())
    nb = max(1, int(round((x1 - x0) / step)))
    bi = np.minimum(((x - x0) / max(x1 - x0, 1e-3) * nb).astype(int), nb - 1)
    # the median per bin, all bins at once: sort by (bin, value), take the middle of each bin's run
    cnt = np.bincount(bi, minlength=nb)
    cnt = cnt[cnt > 0]
    start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    lo, hi = start + (cnt - 1) // 2, start + cnt // 2

    def med(v):
        v = v[np.lexsort((v, bi))]
        return 0.5 * (v[lo] + v[hi])

    p = np.stack([med(x), med(y)], 1).astype(np.float32)
    if len(p) >= 3:  # a running median of three against stray votes
        p[1:-1, 1] = np.median(np.stack([p[:-2, 1], p[1:-1, 1], p[2:, 1]]), 0)
    ext = END_SHRINK * H + OUT_STRIDE / 2
    first = [x0 - ext, p[0, 1]]
    last = [x1 + ext, p[-1, 1]]
    return np.concatenate([[first], p, [last]]).astype(np.float32), H, score


def _join(lines, gap=1.0, dy=0.3, dh=0.35):
    """Join lines that continue each other: the right one starts within gap x H of the left one's
    end, at its centre height (within dy x H), with a similar height."""
    lines = sorted(lines, key=lambda t: t[0][0, 0])
    used = [False] * len(lines)
    out = []
    for i, (c, H, sc) in enumerate(lines):
        if used[i]:
            continue
        used[i] = True
        while True:
            best = None
            for j in range(i + 1, len(lines)):
                if used[j]:
                    continue
                c2, H2, _ = lines[j]
                g = c2[0, 0] - c[-1, 0]
                hm = max(H, H2)
                if g > gap * hm:
                    continue
                if g < -0.5 * hm or abs(H2 - H) > dh * hm or abs(c2[0, 1] - c[-1, 1]) > dy * hm:
                    continue
                if best is None or g < best[0]:
                    best = (g, j)
            if best is None:
                break
            j = best[1]
            used[j] = True
            c2, H2, sc2 = lines[j]
            w1, w2 = c[-1, 0] - c[0, 0], c2[-1, 0] - c2[0, 0]
            H = (H * w1 + H2 * w2) / max(w1 + w2, 1e-3)
            sc = (sc * w1 + sc2 * w2) / max(w1 + w2, 1e-3)
            c = np.concatenate([c, c2]).astype(np.float32)
        out.append((c, H, sc))
    return out


def line_box(c, H):
    """The axis-aligned box of a line's band (for layout, order and tables)."""
    return np.array([c[:, 0].min(), c[:, 1].min() - H / 2, c[:, 0].max(), c[:, 1].max() + H / 2], np.float32)


def straighten(gray, c, H, pad=0.2, padx=0.3):
    """The line resampled along its centre line: (strip, body box in the strip) for crop_line,
    which then pads by pad x H and resizes to the recognizer's height."""
    import cv2

    m = int(round(H * (0.5 + pad)))
    mx = int(round(H * (padx + 0.2)))
    c = np.concatenate([[[c[0, 0] - mx, c[0, 1]]], c, [[c[-1, 0] + mx, c[-1, 1]]]]).astype(np.float32)
    half = int(round(H / 2)) + m
    xs = np.arange(int(c[0, 0]), int(np.ceil(c[-1, 0])) + 1, dtype=np.float32)
    yc = np.interp(xs, c[:, 0], c[:, 1]).astype(np.float32)
    rr = np.arange(-half, half + 1, dtype=np.float32)[:, None]
    mapy = (yc[None, :] + rr).astype(np.float32)
    mapx = np.broadcast_to(xs[None, :], mapy.shape).astype(np.float32)
    strip = cv2.remap(gray, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return strip, np.array([mx, m, strip.shape[1] - mx, m + 2 * int(round(H / 2))], np.float32)


# ---------------------------------------------------------------------------
# the network
# ---------------------------------------------------------------------------


def build(width=1.0, fast=False):
    """fast: ReLU (fused into its conv by onnxruntime) where the maps are large (strides 2-8 and
    the head) and no expansion at stride 2; HardSwish only at strides 16 and 32."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def ch(c):
        return max(8, int(round(c * width / 4)) * 4)

    class ConvBN(nn.Sequential):
        def __init__(self, i, o, k=1, s=1, g=1, act=True, relu=False):
            super().__init__(nn.Conv2d(i, o, k, s, k // 2, groups=g, bias=False), nn.BatchNorm2d(o))
            if act:
                self.add_module("act", nn.ReLU() if relu else nn.Hardswish())

    class Block(nn.Module):
        """Inverted residual: 1x1 expand, k x k depthwise, 1x1 project."""

        def __init__(self, i, o, k, s, e, relu=False):
            super().__init__()
            m = i * e
            self.body = nn.Sequential(ConvBN(i, m, relu=relu), ConvBN(m, m, k, s, m, relu=relu), ConvBN(m, o, act=False))
            self.res = s == 1 and i == o

        def forward(self, x):
            y = self.body(x)
            return x + y if self.res else y

    class LineNet2(nn.Module):
        def __init__(self):
            super().__init__()
            c1, c2, c3, c4, c5, f = ch(16), ch(24), ch(32), ch(48), ch(64), ch(24)
            r = fast
            self.stem = nn.Sequential(ConvBN(1, c1, 3, 2, relu=r), ConvBN(c1, c1, 3, 1, c1, relu=r))  # 1/2
            if fast:  # depthwise stride 2, then 1x1: nothing wide at stride 2
                self.s2 = nn.Sequential(ConvBN(c1, c1, 3, 2, c1, act=False), ConvBN(c1, c2, relu=True))  # 1/4
            else:
                self.s2 = Block(c1, c2, 3, 2, 2)                                            # 1/4
            self.s3 = nn.Sequential(Block(c2, c3, 3, 2, 2, r), Block(c3, c3, 3, 1, 2, r))   # 1/8
            self.s4 = nn.Sequential(Block(c3, c4, 5, 2, 2), Block(c4, c4, 5, 1, 2))         # 1/16
            self.s5 = nn.Sequential(Block(c4, c5, 5, 2, 2), Block(c5, c5, 5, 1, 2))         # 1/32
            self.l5, self.l4, self.l3, self.l2 = (nn.Conv2d(c, f, 1) for c in (c5, c4, c3, c2))
            self.fuse = nn.Sequential(ConvBN(f, f, 3, 1, f, relu=r), ConvBN(f, f, relu=r))
            # stride-2 detail, folded into the stride-4 head (pixel unshuffle) and the outputs
            # unfolded back to stride 2 (depth to space): the head runs at stride 4
            self.skip = ConvBN(c1, 4, relu=r)
            k = f + 16
            self.head = nn.Sequential(ConvBN(k, k, 3, 1, k, relu=r), ConvBN(k, f, relu=r), nn.Conv2d(f, 3 * 4, 1))

        def forward(self, x):
            x1 = self.stem(x)
            x2 = self.s2(x1)
            x3 = self.s3(x2)
            x4 = self.s4(x3)
            x5 = self.s5(x4)
            up = lambda a, b: F.interpolate(a, size=b.shape[-2:], mode="nearest")  # noqa: E731
            p = self.l5(x5)
            p = up(p, x4) + self.l4(x4)
            p = up(p, x3) + self.l3(x3)
            p = up(p, x2) + self.l2(x2)
            p = self.fuse(p)
            p = torch.cat([p, F.pixel_unshuffle(self.skip(x1), 2)], 1)
            return F.pixel_shuffle(self.head(p), 2)

    return LineNet2()


def page_to_input(gray, long_side):
    """A page as the detector's input: (float32 [H, W] ink map, long side scaled to long_side and padded to a
    multiple of INPUT_MULTIPLE, scale)."""
    import cv2

    h, w = gray.shape
    scale = long_side / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    if (nh, nw) != (h, w):
        gray = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    ph = math.ceil(nh / INPUT_MULTIPLE) * INPUT_MULTIPLE
    pw = math.ceil(nw / INPUT_MULTIPLE) * INPUT_MULTIPLE
    out = np.zeros((ph, pw), np.float32)
    out[:nh, :nw] = 1.0 - gray.astype(np.float32) / 255.0
    return out, scale
