"""Line-refine net: a detector line's (centre, H) -> the font box's (centre, H).

A second, higher-resolution look at each line (train/refine_train.py).  Its output replaces the
recognizer's fixed h_scale/dy correction, so the crop is cut at the font box the recognizer was
trained on."""
from __future__ import annotations

import cv2
import numpy as np

from . import crop as C
from .ortsess import session
from .recognize import ISOLATE, isolated_batches

RH, RW, CUT = 48, 320, 1.6  # must match train/refine_data.py
BATCH = 64


def refine_crop(gray, centre, H):
    strip = C.strip_ink(gray, centre, H * CUT)[0]
    h, w = strip.shape
    ow = max(8, round(w * RH / max(h, 1)))
    im = cv2.resize(strip, (ow, RH), interpolation=cv2.INTER_AREA if h > RH else cv2.INTER_LINEAR)
    if ow > RW:
        s = (ow - RW) // 2
        im = im[:, s:s + RW]
    return np.round(np.clip(im, 0, 1) * 255).astype(np.uint8)


class Refiner:
    def __init__(self, onnx_path: str, threads: int = 1):
        self.sess = session(onnx_path, threads)

    def __call__(self, gray, lines_cen_H):
        if ISOLATE:   # line-isolated padding (recognize.ISOLATE): a line's refinement does not depend on its batch-mates
            xs = [refine_crop(gray, c, H) for c, H in lines_cen_H]
            res = [None] * len(xs)
            for ids, W in isolated_batches([x.shape[1] for x in xs], ISOLATE, BATCH, 1 << 62, RH):
                X = np.zeros((len(ids), 1, RH, W), np.float32)
                for j, k in enumerate(ids):
                    X[j, 0, :, :xs[k].shape[1]] = xs[k] / 255.0
                out = self.sess.run(None, {"x": X, "w": np.array([xs[k].shape[1] for k in ids], np.int64)})[0]
                for k, (th, ty) in zip(ids, out):
                    c, H = lines_cen_H[k]
                    c2 = np.asarray(c, np.float32).copy()
                    c2[:, 1] += float(np.clip(ty, -0.5, 0.5)) * H
                    res[k] = (c2, H * float(np.exp(np.clip(th, -0.7, 0.7))))
            return res
        res = []
        for i in range(0, len(lines_cen_H), BATCH):
            part = lines_cen_H[i:i + BATCH]
            xs = [refine_crop(gray, c, H) for c, H in part]
            W = max(x.shape[1] for x in xs)
            X = np.zeros((len(xs), 1, RH, W), np.float32)
            for j, x in enumerate(xs):
                X[j, 0, :, :x.shape[1]] = x / 255.0
            out = self.sess.run(None, {"x": X, "w": np.array([x.shape[1] for x in xs], np.int64)})[0]
            for (c, H), (th, ty) in zip(part, out):
                c2 = np.asarray(c, np.float32).copy()
                c2[:, 1] += float(np.clip(ty, -0.5, 0.5)) * H
                res.append((c2, H * float(np.exp(np.clip(th, -0.7, 0.7)))))
        return res
