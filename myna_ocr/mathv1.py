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
    if LETTERRUNS:   # 12-22: a word spelt one wrapped letter at a time ({\\mathrm{a}}{\\mathrm{m}}...) is a word: join the letters
        s = re.sub(r"\{?\\math(?:rm|it|sf|bf|tt)\s*\{([A-Za-z])\}\}?", r"\1", s)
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


LETTERRUNS = os.environ.get("MYNA_MATHV1_LETTERRUNS", "1") == "1"   # 12-22: see math_content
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


def _clear_col(ink, x, y0, y1, h, reach):
    """The ink-free column (a gap >= .1 h) nearest to x within +- reach, else x."""
    a, b = max(0, int(y0)), min(ink.shape[0], int(math.ceil(y1)) + 1)
    g = max(2, int(round(0.1 * h))); r = int(math.ceil(reach)); c0 = max(0, int(x) - r - g); c1 = min(ink.shape[1], int(x) + r + g + 1)
    if b <= a or c1 - c0 < g:
        return x
    clear = ink[a:b, c0:c1].max(0) < 0.3
    run = np.convolve(clear.astype(np.int32), np.ones(g, np.int32), "same") >= g
    k = np.nonzero(run)[0]
    if not len(k):
        return x
    k = k + c0; k = k[np.abs(k - x) <= reach]
    return float(k[np.argmin(np.abs(k - x))]) if len(k) else x


def join_parts(B, mask, gap=3):
    """12-24: a wide displayed formula gives two or three part boxes that overlap on the same rows: one formula, their hull,
    when the mask runs through it (at most `gap` cells in a row not formula: two formulas side by side stay two)."""
    def through(x0, y0, x1, y1):
        h = y1 - y0; r0 = min(mask.shape[1] - 1, max(0, int((y0 + 0.3 * h) // 8))); r1 = max(r0 + 1, min(mask.shape[1], int((y1 - 0.3 * h) // 8) + 1)); n = 0
        for v in mask[0, r0:r1, max(0, int(x0 // 8) + 1):int(x1 // 8)].max(0):
            n = 0 if v > 0.5 else n + 1
            if n > gap:
                return False
        return True

    D = [list(z) for z in B if int(z[5]) == 0]; k = True
    while k:
        k = False
        for i in range(len(D)):
            for j in range(i + 1, len(D)):
                a, b = D[i], D[j]
                if min(a[3], b[3]) - max(a[1], b[1]) > 0.6 * max(a[3] - a[1], b[3] - b[1]) and min(a[2], b[2]) - max(a[0], b[0]) > 0.2 * min(a[2] - a[0], b[2] - b[0]) \
                        and through(min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])):
                    D[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]), max(a[4], b[4]), 0]; del D[j]; k = True
                    break
            if k:
                break
    return [z for z in B if int(z[5]) != 0] + D


def grow_ends(B, mask, ink, on=0.5):
    """12-23: an inline box never shrinks.  Its ends move out to the mask run around it (when there is a mask; at most to the next
    box on its line), then out of any symbol they cut: to the first ink-free column within .6 h.  A box inside another is dropped."""
    out = []; B = join_parts(B, mask) if GROW_DISP and mask is not None else B
    for z in B:
        if int(z[5]) != 1 and not GROW_DISP:
            out.append(z); continue
        x0, y0, x1, y1, sc, c = z; h = max(y1 - y0, 4.0); inl = [q for q in B if int(q[5]) == int(c)]
        mates = [q for q in inl if q is not z and min(y1, q[3]) - max(y0, q[1]) > 0.4 * min(h, q[3] - q[1])]
        lo = max([q[2] for q in mates if (q[0] + q[2]) / 2 < (x0 + x1) / 2] + [0.0]); hi = min([q[0] for q in mates if (q[0] + q[2]) / 2 > (x0 + x1) / 2] + [float(ink.shape[1])])
        if mask is not None:
            r0 = min(mask.shape[1] - 1, max(0, int((y0 + 0.3 * h) // 8))); r1 = min(mask.shape[1], int((y1 - 0.3 * h) // 8) + 1); p = mask[int(c), r0:max(r1, r0 + 1)].max(0)
            l, e = min(len(p) - 1, max(0, int(x0 // 8))), min(len(p) - 1, max(0, int(x1 // 8)))
            if p[l] > on:
                while l > 0 and p[l - 1] > on:
                    l -= 1
                x0 = min(x0, max(lo, l * 8.0))
            if p[e] > on:
                while e < len(p) - 1 and p[e + 1] > on:
                    e += 1
                x1 = max(x1, min(hi, (e + 1) * 8.0))
        a, b = max(0, int(y0)), min(ink.shape[0], int(math.ceil(y1)) + 1); r = int(0.6 * (h if int(c) == 1 else min(h, max(ink.shape) / 50)))
        if b > a:
            col = ink[a:b].max(0) > 0.3
            i = min(len(col) - 1, max(0, int(x0))); k = 0
            while k < r and i - k > 0 and col[i - k]:
                k += 1
            if 0 < k < r:
                x0 = min(x0, float(i - k))
            i = min(len(col) - 1, max(0, int(x1))); k = 0
            while k < r and i + k < len(col) - 1 and col[i + k]:
                k += 1
            if 0 < k < r:
                x1 = max(x1, float(i + k + 1))
        out.append([x0, y0, x1, y1, sc, c])
    return out


GROW_DISP = os.environ.get("MYNA_GROW_DISP", "1") == "1"   # 12-24: displayed formulas too: their width is learnt at the centre cell, which cannot see the ends of a wide one; the mask can
GROW = os.environ.get("MYNA_GROW", "sm")   # 12-23: "s" = out of cut symbols, "sm" = first out to the mask run


def mask_ends(B, mask, ink, classes="1", on=0.5):
    """12-23: the left and right end of a formula from the mask head (share of each stride-8 cell inside a formula) instead of the
    width regressed at its centre: the run of formula cells on the box's middle rows, its end cells counted by their share, each
    end moved to the nearest ink-free column so no symbol is cut.  Boxes that end up on the same run are one formula."""
    out = []
    for z in sorted(B, key=lambda z: -z[4]):
        x0, y0, x1, y1, sc, c = z
        if str(int(c)) not in classes:
            out.append(z); continue
        h = max(y1 - y0, 4.0)
        r0 = max(0, int((y0 + 0.3 * h) // 8)); r1 = min(mask.shape[1], int((y1 - 0.3 * h) // 8) + 1)
        p = mask[int(c), r0:max(r1, r0 + 1)].max(0) if r0 < mask.shape[1] else None
        if p is None:
            out.append(z); continue
        i0, i1 = max(0, int(x0 // 8)), min(len(p) - 1, int(x1 // 8))
        k = [i for i in range(i0, i1 + 1) if p[i] > on] if x1 - x0 >= MASK_MINASP * h else []   # a short box's own width is good
        if k:
            m = int((x0 + x1) / 16); l = e = min(k, key=lambda i: abs(i - m))
            while l > 0 and p[l - 1] > on:
                l -= 1
            while e < len(p) - 1 and p[e + 1] > on:
                e += 1
            nx0 = l * 8.0 + (0.0 if p[l] > 0.9 else (1 - float(p[l])) * 8) - (float(p[l - 1]) * 8 if l else 0.0)
            nx1 = (e + 1) * 8.0 - (0.0 if p[e] > 0.9 else (1 - float(p[e])) * 8) + (float(p[e + 1]) * 8 if e < len(p) - 1 else 0.0)
            if nx1 - nx0 >= 4:
                x0, x1 = nx0, nx1
        x0, x1 = _clear_col(ink, x0, y0, y1, h, 0.4 * h), _clear_col(ink, x1, y0, y1, h, 0.4 * h)
        if any(q[5] == c and min(x1, q[2]) - max(x0, q[0]) > 0.5 * min(x1 - x0, q[2] - q[0])
               and min(y1, q[3]) - max(y0, q[1]) > 0.5 * min(y1 - y0, q[3] - q[1]) for q in out):
            continue
        out.append([x0, y0, x1, y1, sc, c])
    return out


MASK_MINASP = float(os.environ.get("MYNA_MASK_MINASP", "0"))   # mask ends only for boxes at least this many heights wide
MASK_ENDS = os.environ.get("MYNA_MASK_ENDS", "1")   # 12-23: classes whose ends come from the mask head ("": none, "1" inline, "01" both)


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
        o = self.det.run(None, {"x": x}); hl, bx = o[0], o[1]
        heat = 1 / (1 + np.exp(-hl[0])); B = decode(heat, bx[0], thr, 8, nms)
        if GROW:
            B = grow_ends(B, 1 / (1 + np.exp(-o[2][0])) if len(o) > 2 and "m" in GROW else None, x[0, 0])
        elif len(o) > 2 and MASK_ENDS:
            B = mask_ends(B, 1 / (1 + np.exp(-o[2][0])), x[0, 0], MASK_ENDS)
            return [[z[0] / s, z[1] / s, z[2] / s, z[3] / s, z[4], z[5]] for z in B]
        return [[z[0] / s, z[1] / s, z[2] / s, z[3] / s, z[4], z[5]] for z in B]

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
