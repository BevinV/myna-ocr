"""Math on scans: the glyph detector (train/train_mathdet.py, mathdet.onnx) finds every glyph of a crop as
a PDF text layer would hold it (char as pdfium reads it, font family, size, box, baseline origin) and the rules;
GlyphTree (mathread.MathReader) then reads them as it reads a text layer.

    MathScan(models_dir).glyphs(gray, unit) -> Glyphs (a Chars-like object) and rules [M, 4], crop pixels
    MathScan.read(gray, unit) -> [(glyph ids, latex)], Glyphs, rules
unit: the crop's body font size in pixels (a text line's height is ~1.0-1.2 x it).

Optional models in the models folder, used when present: glyphcls.onnx (stage 2: each glyph renamed from its
own crop) and glyphtree_scan.onnx (a GlyphTree trained on this detector's output, in place of the text-layer
one).  MYNA_SCANMATH_MAXPX caps the detector input (scaled pixels, default 6e6): a page that would scale past
it (a big drawing with tiny text) is taken to hold no math."""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .onnxlora import exists as _lora_exists
from .mathread import MathReader
from .ortsess import session as _ortsess

MAX_PX = float(os.environ.get("MYNA_SCANMATH_MAXPX", "6e6"))   # detector input cap (scaled pixels)
THR = 0.3        # glyph centre heat threshold
GC_W = 1.0       # stage 2: detector log-probs + GC_W x classifier log-probs (-1: the classifier's alone)
GC_CONF = 0.9    # stage 2 only for glyphs whose top detector probability is below this (1: all)


def _glyph_crop(img, box, unit_px, S, ctx):
    """= train_glyphcls.glyph_crop without the noise."""
    x0, y0, x1, y1 = box
    w, h = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
    side = max(w, h) + 2 * max(ctx * max(w, h), 0.25 * unit_px)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    kk = S / side
    M = np.float32([[kk, 0, S / 2 - kk * cx], [0, kk, S / 2 - kk * cy]])
    out = cv2.warpAffine(img, M, (S, S), flags=cv2.INTER_AREA if kk < 1 else cv2.INTER_LINEAR, borderValue=255)
    return (255.0 - out.astype(np.float32)) / 255.0, [math.log(w / unit_px), math.log(h / unit_px)]


@dataclass
class Glyphs:
    """The fields of pdfpage.Chars that mathread uses."""
    text: list
    font: list
    flags: np.ndarray
    size: np.ndarray
    tight: np.ndarray
    origin: np.ndarray
    generated: np.ndarray
    invisible: np.ndarray
    score: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))

    def __len__(self):
        return len(self.text)


class MathScan:
    def __init__(self, models_dir: str, threads: int = 1, reader=None):
        m = Path(models_dir)
        self.sess = _ortsess(str(m / "mathdet.onnx"), threads)
        meta = json.loads((m / "mathdet.json").read_text(encoding="utf-8"))
        self.inv = {i: c for c, i in meta["vocab"].items()}
        self.font_names = {i: f for f, i in meta["fonts"].items()}
        self.flags = meta.get("flags", {})
        self.unit, self.stride = float(meta["unit"]), int(meta["stride"])
        self.feat = "feat" in [o.name for o in self.sess.get_outputs()]   # class head applied at the centres only (numpy)
        if self.feat:
            z = np.load(m / "mathdet_cls.npz")
            self.cls_w, self.cls_b = z["w"].astype(np.float32), z["b"].astype(np.float32)
        self.rule_id = meta["vocab"]["<rule>"]
        self.unk_id = meta["vocab"]["<unk>"]
        self.cls_sess = None   # stage 2 (train/train_glyphcls.py): each glyph renamed from its own crop
        if (m / "glyphcls.onnx").exists():
            self.cls_sess = _ortsess(str(m / "glyphcls.onnx"), threads)
            gm = json.loads((m / "glyphcls.json").read_text(encoding="utf-8"))
            self.cls_S, self.cls_ctx = int(gm["S"]), float(gm["ctx"])
        if _lora_exists(str(m / "glyphtree_scan.onnx")):
            # a GlyphTree trained on this detector's real output (mathdata/make_detlab.py) reads scans; the
            # text-layer reader stays as it is
            reader = MathReader(str(m / "glyphtree_scan.onnx"), str(m / "glyphtree_scan.json"), threads)
        if reader is None:
            reader = MathReader(str(m / "glyphtree.onnx"), str(m / "glyphtree.json"), threads)
        self.reader = reader

    def glyphs(self, gray: np.ndarray, unit: float, thr: float = -1.0):
        thr = THR if thr < 0 else thr
        k = self.unit / max(unit, 1.0)
        H, W = gray.shape
        nh, nw = max(16, int(round(H * k))), max(16, int(round(W * k)))
        if nh * nw > MAX_PX:   # a big drawing with tiny text would scale to >100 MP: not a math page
            return Glyphs(text=[], font=[], flags=np.zeros(0, np.int32), size=np.zeros(0, np.float32), tight=np.zeros((0, 4), np.float32),
                          origin=np.zeros((0, 2), np.float32), generated=np.zeros(0, bool), invisible=np.zeros(0, bool)), np.zeros((0, 4), np.float32)
        img = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
        ph, pw = int(math.ceil(nh / 16) * 16), int(math.ceil(nw / 16) * 16)
        x = np.zeros((1, 1, ph, pw), np.float32)
        x[0, 0, :nh, :nw] = (255.0 - img.astype(np.float32)) / 255.0
        if self.feat:
            heat, reg, feat, font = self.sess.run(None, {"x": x})
        else:
            heat, reg, cls, clsp, font = self.sess.run(None, {"x": x})
        hm = heat[0, 0]
        mx = cv2.dilate(hm, np.ones((3, 3), np.uint8))
        ys, xs = np.nonzero((hm >= mx) & (hm >= thr))
        if self.feat:   # logits = W f + b at each centre
            cls = np.zeros((1,) + hm.shape, np.int64)
            if len(ys):
                lg = feat[0][:, ys, xs].T @ self.cls_w.T + self.cls_b
                cls[0, ys, xs] = lg.argmax(1)
                lg = lg - lg.max(1, keepdims=True)
                lg = lg - np.log(np.exp(lg).sum(1, keepdims=True))     # detector log-probs, row j = centre j
                det_lp = {(int(y), int(x_)): lg[j] for j, (y, x_) in enumerate(zip(ys, xs))}
        S = self.stride
        txt, fonts, flags, size, tight, origin, score, rules = [], [], [], [], [], [], [], []
        lps = []
        for y, xx in zip(ys, xs):
            r = reg[0, :, y, xx]
            cx, cy = (xx + r[0]) * S / k, (y + r[1]) * S / k
            w, h, s = math.exp(r[2]) / k, math.exp(r[3]) / k, math.exp(r[4]) / k
            box = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
            ci = int(cls[0, y, xx])
            if ci == self.rule_id:
                rules.append(box)
                continue
            c = self.inv.get(ci, "")
            if ci == self.unk_id or c.startswith("<"):
                continue
            fam = self.font_names.get(int(font[0, y, xx]), "")
            txt.append(c); fonts.append(fam + "10" if fam else ""); flags.append(int(self.flags.get(fam, 0)))
            size.append(s); tight.append(box); origin.append((box[0] + r[6] * s, cy + r[5] * s)); score.append(float(hm[y, xx]))
            lps.append(det_lp.get((int(y), int(xx))) if self.feat else None)
        # stage 2 on the detector-scale image (boxes back to its pixels, x k); with GC_CONF < 1 only on the glyphs the
        # detector is unsure of (top prob < GC_CONF): ~2 ms / glyph on one thread
        sel = [j for j in range(len(txt)) if GC_CONF >= 1 or lps[j] is None or float(np.exp(lps[j].max())) < GC_CONF]
        if self.cls_sess is not None and sel:
            xs_, ss_ = [], []
            for j in sel:
                xx_, sv = _glyph_crop(img, [v * k for v in tight[j]], self.unit, self.cls_S, self.cls_ctx)
                xs_.append(xx_); ss_.append(sv)
            outs = self.cls_sess.run(None, {"x": np.stack(xs_)[:, None].astype(np.float32), "s": np.array(ss_, np.float32)})
            ci, cp, fi = outs[:3]
            if len(outs) > 3 and self.feat and GC_W >= 0:   # fusion: detector log-probs + GC_W x classifier log-probs
                for q, j in enumerate(sel):
                    if lps[j] is not None:
                        ci[q] = int(np.argmax(lps[j] + GC_W * outs[3][q]))
            for q, j in enumerate(sel):
                c2 = self.inv.get(int(ci[q]), "")
                if c2 and not c2.startswith("<"):
                    txt[j] = c2
                fam = self.font_names.get(int(fi[q]), "")
                fonts[j] = fam + "10" if fam else ""
                flags[j] = int(self.flags.get(fam, 0))
        order = sorted(range(len(txt)), key=lambda i: (tight[i][0], tight[i][1]))
        n = len(order)
        g = Glyphs(text=[txt[i] for i in order], font=[fonts[i] for i in order],
                   flags=np.array([flags[i] for i in order], np.int32).reshape(-1),
                   size=np.array([size[i] for i in order], np.float32).reshape(-1),
                   tight=np.array([tight[i] for i in order], np.float32).reshape(-1, 4),
                   origin=np.array([origin[i] for i in order], np.float32).reshape(-1, 2),
                   generated=np.zeros(n, bool), invisible=np.zeros(n, bool),
                   score=np.array([score[i] for i in order], np.float32).reshape(-1))
        return g, np.array(rules, np.float32).reshape(-1, 4)

    def read(self, gray: np.ndarray, unit: float):
        g, rules = self.glyphs(gray, unit)
        if not len(g):
            return [], g, rules
        H, W = gray.shape
        forms, _ = self.reader.read(g, list(range(len(g))), rules, (0.0, 0.0, float(W), float(H)), force=True)
        return forms, g, rules
