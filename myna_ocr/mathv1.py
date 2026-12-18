"""Scanned-math v1 at inference (SPEC_v1): formula-region detector + crop reader, ONNX Runtime only (no torch).
Model folder files: formdet.onnx, mathenc.onnx, mathdec.onnx, mathv1.json (export_mathv1.py).
  MathV1(folder, threads).detect(gray)            -> [[x0, y0, x1, y1, score, cls]] in page pixels (cls 0 display, 1 inline)
  MathV1.read(gray_crop, ink_map)                 -> (latex, mean token probability, tokens)
Input contracts (= parity_v1.py / eval_reader_bs1.py, which the ONNX files were verified against):
  detector: ink = 1 - gray / 255 at long side 896, zero-padded to a multiple of 32
  reader:   ink_map(crop) resized to height 128 (aspect < 2.5) or 80, width <= 768 (else shrunk and centred vertically),
            zero-padded to a multiple of 32; the decoder's additive mask hides key columns past ceil(Wt / 8) on every row"""
import json
import math
import os
import re

import numpy as np
from PIL import Image


def _iou(a, b):
    iw = min(a[2], b[2]) - max(a[0], b[0]); ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    return iw * ih / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - iw * ih)


def decode(heat, box, thr, stride=8, nms=0.5):
    """heat [C, h, w] probabilities, box [4, h, w] -> [[x0, y0, x1, y1, score, cls]] (per-class peaks, per-class NMS).
    thr: one value or one per class (a class with thr > 1 is off)."""
    C, h, w = heat.shape
    thr = list(thr) if isinstance(thr, (list, tuple)) else [thr] * C
    pad = np.pad(heat, ((0, 0), (1, 1), (1, 1)), constant_values=0)
    mx = np.max(np.stack([pad[:, dy:dy + h, dx:dx + w] for dy in range(3) for dx in range(3)]), 0)
    out = []
    for c in range(C):
        ys, xs = np.nonzero((heat[c] >= mx[c]) & (heat[c] >= thr[c]))
        for y, x in zip(ys, xs):
            ox, oy, lw, lh = box[:, y, x]
            cx, cy = (x + float(ox)) * stride, (y + float(oy)) * stride
            bw, bh = math.exp(float(lw)) * stride, math.exp(float(lh)) * stride
            out.append([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, float(heat[c, y, x]), c])
    keep = []
    for z in sorted(out, key=lambda z: -z[4]):
        if all(_iou(z, k) < nms for k in keep if k[5] == z[5]):
            keep.append(z)
    return keep


def detokenize(toks):
    out = []
    for t in toks:
        if out and re.match(r"\\[A-Za-z]+$", out[-1]) and t[:1].isalpha():
            out.append(" ")
        out.append(t)
    return "".join(out)


_WRAP = re.compile(r"\\(operatorname\*?|text|textrm|textit|textbf|mathrm|mathit|mathbf|mathsf|mathtt|mathfrak|mathcal|mathbb|boldsymbol|bm)"
                   r"\s*\{([^{}]*)\}")
_STRONG = re.compile(r"\\(frac|dfrac|sqrt|int|iint|oint|sum|prod|lim|begin)\b")
CONF_FLOOR = 0.70   # 12-04 calib_fallback_v1.txt (our val only): with math_content, keeps 90.8 % of img_val / sup_val formula
#                     reads (95.2 % of exact ones) and accepts 5.0 % of DocLayNet header / footer / title / text-line crops


def math_content(latex: str) -> bool:
    """12-04 (guard v4, calib_fallback_v1.txt): False for a read that is a title / running header / text line, which the
    reader turns into letter runs inside \\operatorname / \\text / \\mathsf ...: unwrap those, drop script contents, and reject
    when 3+-letter words make up half the letters; \\frac \\sqrt \\int \\sum \\prod \\lim \\begin always pass; else math needs an
    operator / relation (not '-'), a script, a command, or letters mostly in one-letter runs."""
    if _STRONG.search(latex):
        return True
    s = latex
    for _ in range(3):
        s = _WRAP.sub(r" \2 ", s)
    s = re.sub(r"[_^]\s*\{[^{}]*\}", " ^ ", s)
    cmds = re.findall(r"\\[A-Za-z]+", s)
    s2 = re.sub(r"\\[A-Za-z]+", " ", s)
    runs = re.findall(r"[A-Za-z]+", s2)
    L = sum(len(r) for r in runs); W = sum(len(r) for r in runs if len(r) >= 3)
    if W >= 4 and W >= 0.5 * L:
        return False
    if re.search(r"[=<>+*/^_|]", s2) or cmds:
        return True
    return L > 0 and sum(len(r) for r in runs if len(r) >= 2) < 0.7 * L


SYNTAX = os.environ.get("MYNA_MATHV1_SYNTAX", "1") == "1"      # 12-14 Q5: { } / \\left \\right / \\begin \\end kept balanced while decoding
LOOPSTOP = os.environ.get("MYNA_MATHV1_LOOPSTOP", "0") == "1"  # 12-14 Q5: stop a repetition loop early (it is never trusted anyway)
MAXW = int(os.environ.get("MYNA_MATHV1_MAXW", "768"))           # 12-14 Q5: widest reader input (trained at 768)
BGNORM = os.environ.get("MYNA_MATHV1_BGNORM", "0") == "1"      # 12-14 Q5: divide out uneven paper (grey closing) before ink_map


def _looping(out):
    """True when the token tail repeats one n-gram (n <= 8) over >= 24 tokens and >= 4 times (spacing runs such as
    '~{}~{}~{}~{}' are legitimate)."""
    for n in range(1, 9):
        r = max(4, -(-24 // n))
        if len(out) >= n * r and out[-n * r:] == out[-n:] * r:
            return True
    return False


def bg_norm(gray):
    """Paper estimate = grey closing (max then min filter) with a kernel ~ 1/3 of the crop height; gray / paper * 255."""
    import cv2
    k = max(7, (min(gray.shape) // 3) | 1)
    paper = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    return np.clip(gray.astype(np.float32) * 255.0 / np.maximum(paper.astype(np.float32), 1.0), 0, 255).astype(np.uint8)


class MathV1:
    def __init__(self, folder, threads=1):
        import onnxruntime as ort
        so = ort.SessionOptions(); so.intra_op_num_threads = threads; so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        mk = lambda f: ort.InferenceSession(f"{folder}/{f}", so, providers=["CPUExecutionProvider"])  # noqa: E731
        self.det, self.enc, self.dec = mk("formdet.onnx"), mk("mathenc.onnx"), mk("mathdec.onnx")
        cfg = json.load(open(f"{folder}/mathv1.json"))
        self.vocab = cfg["vocab"]; self.L, self.h, self.d = cfg["dec_layers"], cfg["heads"], cfg["d"]
        self.dh = self.d // self.h; self.max_len = min(160, cfg["max_len"] - 1); self.long = cfg.get("detector_long_side", 896)
        ix = {t: i for i, t in enumerate(self.vocab)}
        self.i_open, self.i_close = ix.get("{"), ix.get("}")
        self.i_left, self.i_right = ix.get("\\left"), ix.get("\\right")
        self.i_begin = {t[7:-1]: i for t, i in ix.items() if t.startswith("\\begin{")}
        self.i_end = {t[5:-1]: i for t, i in ix.items() if t.startswith("\\end{")}
        self._end_ids = set(self.i_end.values())

    def detect(self, gray, thr=(0.2, 2.0), nms=0.5):
        H0, W0 = gray.shape
        s = self.long / max(H0, W0)
        g2 = np.asarray(Image.fromarray(gray).resize((max(1, round(W0 * s)), max(1, round(H0 * s))), Image.BILINEAR), np.float32)
        H, W = math.ceil(g2.shape[0] / 32) * 32, math.ceil(g2.shape[1] / 32) * 32
        x = np.zeros((1, 1, H, W), np.float32); x[0, 0, :g2.shape[0], :g2.shape[1]] = 1 - g2 / 255
        hl, bx = self.det.run(None, {"x": x})
        heat = 1 / (1 + np.exp(-hl[0]))
        return [[z[0] / s, z[1] / s, z[2] / s, z[3] / s, z[4], z[5]] for z in decode(heat, bx[0], thr, 8, nms)]

    @staticmethod
    def to_input(ink):
        hh, ww = ink.shape
        Ht = 128 if ww / max(hh, 1) < 2.5 else 80
        Wt = max(16, int(round(ww * Ht / hh))); Ht2 = Ht
        if Wt > MAXW:
            Ht2 = max(16, int(round(Ht * MAXW / Wt))); Wt = MAXW
        im = np.asarray(Image.fromarray((ink * 255).astype(np.uint8)).resize((Wt, Ht2), Image.BILINEAR), np.float32) / 255.0
        if Ht2 < Ht:
            full = np.zeros((Ht, Wt), np.float32); top = (Ht - Ht2) // 2; full[top:top + Ht2] = im; im = full
        W32 = int(math.ceil(Wt / 32) * 32)
        x = np.zeros((1, 1, Ht, W32), np.float32); x[0, 0, :, :Wt] = im
        wm = np.zeros((1, W32 // 8), bool); wm[0, :int(math.ceil(Wt / 8))] = True
        return x, wm

    def _mask(self, z, stack):
        """Closers only for the innermost open item: '}' for '{', \\right for \\left, \\end{X} for \\begin{X}."""
        top = stack[-1] if stack else None
        if top != "{" and self.i_close is not None:
            z[self.i_close] = -np.inf
        if top != "left" and self.i_right is not None:
            z[self.i_right] = -np.inf
        for name, i in self.i_end.items():
            if top != ("env", name):
                z[i] = -np.inf

    def _push(self, tok, stack):
        if tok == self.i_open:
            stack.append("{")
        elif tok == self.i_left:
            stack.append("left")
        elif tok == self.i_close or tok == self.i_right or tok in self._end_ids:
            if stack:
                stack.pop()
        else:
            t = self.vocab[tok]
            if t.startswith("\\begin{"):
                stack.append(("env", t[7:-1]))

    def _close(self, stack):
        tail = []
        for it in reversed(stack):
            tail += ["}"] if it == "{" else ["\\right", "."] if it == "left" else ["\\end{" + it[1] + "}"]
        return tail

    def read(self, gray_crop, ink_map):
        g = np.ascontiguousarray(gray_crop)
        if BGNORM and g.dtype == np.uint8 and min(g.shape) >= 8:
            g = bg_norm(g)
        x, wm = self.to_input(ink_map(g).astype(np.float32))
        ck, cv = self.enc.run(None, {"x": x})
        Hh = x.shape[2] // 8
        mm = (~np.repeat(wm[:, None, :], Hh, 1).reshape(1, 1, 1, -1)).astype(np.float32) * -1e4
        past = np.zeros((self.L, 2, 1, self.h, 0, self.dh), np.float32); tok, out, lp, stack = 1, [], [], []
        for t in range(self.max_len):
            lg, past = self.dec.run(None, {"tok": np.array([[tok]], np.int64), "step": np.array([t], np.int64), "past": past,
                                           "ck": ck, "cv": cv, "mmask": mm})
            z = lg[0].astype(np.float64); z -= z.max(); p = np.exp(z); p /= p.sum()
            if SYNTAX:
                zm = p.copy(); self._mask(zm, stack); tok = int(zm.argmax())
            else:
                tok = int(p.argmax())
            lp.append(float(p[tok]))   # the unmasked probability: a forced closer lowers the confidence
            if tok == 2:
                break
            out.append(tok)
            if SYNTAX:
                self._push(tok, stack)
            if LOOPSTOP and _looping(out):
                return detokenize([self.vocab[i] for i in out]), 0.0, [self.vocab[i] for i in out]
        else:   # no <eos> within max_len: a repetition loop (borders, shaded headers) -> never trusted
            return detokenize([self.vocab[i] for i in out]), 0.0, [self.vocab[i] for i in out]
        toks = [self.vocab[i] for i in out]
        if SYNTAX and stack:
            toks = toks + self._close(stack)
        return detokenize(toks), float(np.mean(lp)) if lp else 0.0, toks
