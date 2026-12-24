"""12-22 route_v2: one page-level model over all OCR lines of a page (runs_rec/b26/rv2/train_rv2.py).  Per line: the first
256 columns of the 32-row crop, the whole line at 16 x 128, its box on the page -> logits for nontext, handwriting, script
group (L C wina winb woth wsea), math line and layout role."""
from __future__ import annotations

import numpy as np
import cv2

from .ortsess import session

SW, NG = 256, 12


def _u8(c: np.ndarray) -> np.ndarray:
    return c if c.dtype == np.uint8 else np.clip(c * 255.0, 0, 255).astype(np.uint8)


def geom(box: np.ndarray, wh, cw: np.ndarray) -> np.ndarray:
    W, H = float(wh[0]), float(wh[1])
    x0, y0, x1, y1 = box[:, 0] / W, box[:, 1] / H, box[:, 2] / W, box[:, 3] / H
    h = np.maximum(box[:, 3] - box[:, 1], 1.0); w = np.maximum(box[:, 2] - box[:, 0], 1.0)
    mh = float(np.median(h))
    return np.stack([x0, y0, x1, y1, (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, (y1 - y0) * 10, np.log(h / mh),
                     np.log(w / h) / 4, np.minimum(cw, 2048) / 512.0, np.full(len(box), min(len(box), 400) / 200.0)], 1).astype(np.float32)


class RouteV2:
    def __init__(self, path: str, threads: int = 1):
        self.sess = session(path, threads)

    def __call__(self, crops: list[np.ndarray], boxes: np.ndarray, wh) -> dict:
        n = len(crops)
        s = np.zeros((1, n, 32, SW), np.float32); t = np.zeros((1, n, 16, 128), np.float32)
        cw = np.zeros(n, np.float32)
        for i, c in enumerate(crops):
            c8 = _u8(c)
            w = min(c8.shape[1], SW)
            s[0, i, :, :w] = c8[:32, :w] / 255.0
            t[0, i] = cv2.resize(c8, (128, 16), interpolation=cv2.INTER_AREA) / 255.0
            cw[i] = c8.shape[1]
        g = geom(np.asarray(boxes, np.float32).reshape(-1, 4), wh, cw)[None]
        lg = self.sess.run(None, {"strip": s, "thumb": t, "geom": g})[0][0]
        sig = lambda z: 1.0 / (1.0 + np.exp(-z))   # noqa: E731
        gz = lg[:, 2:8] - lg[:, 2:8].max(1, keepdims=True); ge = np.exp(gz); ge /= ge.sum(1, keepdims=True)
        rz = lg[:, 9:18] - lg[:, 9:18].max(1, keepdims=True); re_ = np.exp(rz); re_ /= re_.sum(1, keepdims=True)
        return {"nontext": sig(lg[:, 0]), "hw": sig(lg[:, 1]), "group": ge, "math": sig(lg[:, 8]), "role": re_}
