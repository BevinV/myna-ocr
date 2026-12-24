"""The line recognizer: batches of ink-map crops [32, W] -> (text, confidence, char positions) per line.

The ONNX model takes x [B, 1, 32, W] (ink, padded with 0 to a common width) and widths [B]; it gives
per-frame greedy class ids (0 = blank, k = chars[k - 1]), their confidences and the valid frame
count per line.  Text is the CTC collapse: repeats merged, blanks dropped.  Each character's position
is the centre of the frame it was emitted at, in crop pixels (frames span the crop's width evenly).  Lines are
batched by width (sorted), at most BATCH lines and BATCH_PIXELS padded pixels per batch.

Optional passes over the top-k export of the same model (rec_topk*.onnx, which also gives the blank and the K best
classes per frame): lexicon rescoring (lexicon.py), the CJK character LM (charlm.py) and Hangul repair (hangul.py).
"""
from __future__ import annotations

import json
import os

import numpy as np

from .charlm import CharLM
from .hangul import ON as HANGUL_ON, Repair
from .labels import from_classes_aligned, to_logical
from .lexicon import Lexicon
from .ortsess import session

# small batches keep a batch's activations in the core's cache (several times faster per line than large batches
# when many single-threaded processes share a machine)
BATCH = int(os.environ.get("MYNA_BATCH", "8"))
BATCH_PIXELS = int(os.environ.get("MYNA_BATCH_PIXELS", str(32 * 1200)))
WIDTH_MULTIPLE = 8
PLAIN_OUTPUTS = ["ids", "conf", "lengths"]
STYLE_DEFAULT = float(os.environ.get("MYNA_HW_STYLE_DEFAULT", "1.0"))   # FiLM reader style when none is given (1: manuscript)
CTC_NP = os.environ.get("MYNA_CTC_NP", "1") == "1"   # 12-17 review: vectorised greedy CTC collapse (same output as the loop)
TOPK_OUTPUTS = ["ids", "conf", "lengths", "blank", "topv", "topi"]
# MYNA_LINE_ISOLATE=G (> 0): every line is padded to its OWN width rounded up to a multiple of G pixels and batched only
# with lines of that same padded width, so a line's input tensor -- and so its reading -- does not depend on which other
# lines share its page or batch.  0 (default): pad each batch to its widest line (a multiple of WIDTH_MULTIPLE).
ISOLATE = int(os.environ.get("MYNA_LINE_ISOLATE", "0"))


def isolated_batches(widths: list[int], g: int, batch: int, pixels: int, rows: int = 32):
    """Batches of line indices for line-isolated padding: lines sorted by (padded width, index), a batch holds lines of
    one padded width only (at most `batch` lines, `pixels` padded pixels).  -> [(indices, padded width)]."""
    pw = [max(g, int(np.ceil(w / g) * g)) for w in widths]
    order = sorted(range(len(widths)), key=lambda i: (pw[i], i))
    out, i = [], 0
    while i < len(order):
        j = i + 1
        while (j < len(order) and j - i < batch and pw[order[j]] == pw[order[i]]
               and pw[order[i]] * (j - i + 1) * rows <= pixels):
            j += 1
        out.append((order[i:j], pw[order[i]]))
        i = j
    return out


class Recognizer:
    def __init__(self, onnx_path: str, meta_path: str, threads: int = 1):
        if not os.path.exists(onnx_path):   # a slim model folder ships only the top-k export (it gives ids / conf / lengths too)
            tk = os.path.join(os.path.dirname(onnx_path), os.path.basename(onnx_path).replace("rec", "rec_topk", 1))
            if os.path.exists(tk):
                onnx_path = tk
        self._onnx_path, self._threads = onnx_path, threads
        self._sess = None   # created on first use: never, when a top-k model serves every line
        with open(meta_path) as f:
            meta = json.load(f)
        v = meta["vocab"]
        v = json.loads(v) if isinstance(v, str) else v
        self.chars = v["chars"]
        self.blank = int(v.get("blank", 0))
        self.rec_height = int(meta.get("rec_height", 32))   # crop rows the model was trained on
        self.narrow = bool(meta.get("narrow", False))   # taller crop at the 32-row crop's width (48-row L)
        # 12-20: character-position correction, in 32-row crop columns (C v2's CTC peaks sit ~one Han glyph left of
        # the 1.0.0 C's, and the layout model reads word boxes built from these positions)
        self.x_shift = (float(meta.get("x_shift_first", meta.get("x_shift", 0.0))), float(meta.get("x_shift", 0.0)))
        # models trained on our own data: labels in class form (Hangul jamo, RTL visual order) and
        # font-box line geometry (a detector line's H scaled, its centre moved; see train/export_rec.py)
        self.classes_v1 = meta.get("labels") == "classes-v1"
        self.visual = meta.get("order") == "visual"   # Indic vowel signs emitted where drawn (labels.to_visual)
        fontbox = meta.get("geometry") == "fontbox"
        self.h_scale = float(meta.get("h_scale", 1.0)) if fontbox else 1.0
        self.dy = float(meta.get("dy", 0.0)) if fontbox else 0.0
        self.sess_topk = None   # top-k export, set by enable_lexicon / enable_charlm
        self.lex: Lexicon | None = None
        self.clm: CharLM | None = None
        self.hg: Repair | None = None
        self.want_pooled = False   # 2026-11-26: keep the pooled line features (handwriting gate) in self.last_pooled / last_stats
        self.next_style = None     # 2026-11-26: FiLM reader: per-crop style for the next call (1 manuscript, 0 print), consumed once

    @property
    def sess(self):
        if self._sess is None:
            self._sess = session(self._onnx_path, self._threads)
        return self._sess

    def line_geometry(self, centre: np.ndarray, H: float):
        """A detector line -> (centre, H) in the geometry this model was trained on."""
        if self.h_scale == 1.0 and self.dy == 0.0:
            return centre, H
        H2 = H * self.h_scale
        c = np.asarray(centre, np.float32).copy()
        c[:, 1] += self.dy * H2
        return c, H2

    def enable_charlm(self, topk_onnx: str, lm_path: str, threads: int = 1):
        """CJK look-alike correction (charlm.py) and Hangul repair (hangul.py) from the top-k model's scores."""
        self.sess_topk = session(topk_onnx, threads)
        self.clm = CharLM(lm_path, self.chars)
        self.hg = Repair(self.chars) if HANGUL_ON else None

    def enable_lexicon(self, topk_onnx: str, lex_path: str, threads: int = 1, script: str = "latin"):
        """Lexicon rescoring (lexicon.py) of lines with an out-of-vocabulary word."""
        self.sess_topk = session(topk_onnx, threads)
        self.lex = Lexicon(lex_path, self.chars, script)

    def __call__(self, crops: list[np.ndarray]) -> list[tuple[str, float, list[float]]]:
        """-> (text, mean confidence, character x positions in crop pixels) per crop."""
        if not crops:
            return []
        out: list = [None] * len(crops)
        topk: list = [None] * len(crops)   # per line: the top-k scores the lexicon pass rescores, or None
        cls: list = [None] * len(crops)
        style, self.next_style = self.next_style, None
        self.last_pooled = [None] * len(crops) if self.want_pooled else None
        self.last_stats = [None] * len(crops) if self.want_pooled else None
        self._pool_buf = []
        if ISOLATE:
            for ids, w in isolated_batches([c.shape[1] for c in crops], ISOLATE, BATCH, BATCH_PIXELS):
                self._pool_buf = []
                for k, (r, tk, cl) in zip(ids, self._run([crops[k] for k in ids], w, None if style is None else [style[k] for k in ids])):
                    out[k], topk[k], cls[k] = r, tk, cl
                if self.want_pooled and self._pool_buf:
                    for k, (pv, st) in zip(ids, self._pool_buf):
                        self.last_pooled[k], self.last_stats[k] = pv, st
            if self.lex is not None:
                self._lex_pass(out, topk, cls)
            self.last_cs = cls
            return out
        order = sorted(range(len(crops)), key=lambda i: crops[i].shape[1])
        i = 0
        while i < len(order):
            j = i + 1
            while j < len(order) and j - i < BATCH and crops[order[j]].shape[1] * (j - i + 1) * 32 <= BATCH_PIXELS:
                j += 1
            self._pool_buf = []
            for k, (r, tk, cl) in zip(order[i:j], self._run([crops[k] for k in order[i:j]], 0,
                                                             None if style is None else [style[k] for k in order[i:j]])):
                out[k], topk[k], cls[k] = r, tk, cl
            if self.want_pooled and self._pool_buf:
                for k, (pv, st) in zip(order[i:j], self._pool_buf):
                    self.last_pooled[k], self.last_stats[k] = pv, st
            i = j
        if self.lex is not None:
            self._lex_pass(out, topk, cls)
        self.last_cs = cls   # 2026-11-25: per line, per-character confidences aligned with the text (None: no exact alignment)
        return out

    def _text(self, seq: list[str], xs: list[float]) -> tuple[str, list[float]]:
        """Emitted classes in drawing order -> (text, xs) in logical order."""
        if self.visual and seq:
            seq, xs = to_logical(seq, xs)
        if self.classes_v1:
            return from_classes_aligned(seq, xs)
        return "".join(seq), xs

    def _run(self, crops: list[np.ndarray], w: int = 0, style: list | None = None) -> list[tuple[tuple[str, float, list[float]], tuple | None]]:
        """One batch -> per line ((text, conf, xs), top-k scores for the lexicon pass or None).  `w`: the padded width
        (0: the widest crop, rounded up to WIDTH_MULTIPLE)."""
        if not w:
            w = max(c.shape[1] for c in crops)
            w = int(np.ceil(w / WIDTH_MULTIPLE) * WIDTH_MULTIPLE)
        x = np.zeros((len(crops), 1, crops[0].shape[0], w), np.float32)
        for i, c in enumerate(crops):
            x[i, 0, :, : c.shape[1]] = c
        feed = {"x": x, "widths": np.array([c.shape[1] for c in crops], np.int64)}
        lex, clm = self.lex, self.clm
        sess = self.sess_topk if (lex is not None or clm is not None) else self.sess
        names = TOPK_OUTPUTS if sess is self.sess_topk else PLAIN_OUTPUTS
        io = getattr(self, "_io", None)
        if io is None or io[0] is not sess:
            io = self._io = (sess, {i.name for i in sess.get_inputs()}, {o.name for o in sess.get_outputs()})
        if "style" in io[1]:   # FiLM reader: print mode unless the caller set a style
            feed["style"] = np.array(style if style is not None else [STYLE_DEFAULT] * len(crops), np.float32)
        pool = self.want_pooled and "pooled" in io[2]
        if pool:
            names = names + ["pooled"]
        out = dict(zip(names, sess.run(names, feed)))
        ids, conf, lengths = out["ids"], out["conf"], out["lengths"]
        res = []
        T = ids.shape[1]
        fw = w / max(T, 1)   # frames cover the padded width w evenly; a frame's centre in crop pixels
        for b in range(len(crops)):
            n = int(min(lengths[b], T))
            if CTC_NP:   # 12-17 review (speed): the same greedy collapse, vectorised (identical output)
                ib = ids[b, :n].astype(np.int64)
                keep = ib != self.blank
                if n > 1:
                    keep[1:] &= ib[1:] != ib[:-1]
                tt = np.flatnonzero(keep)
                nch = len(self.chars)
                seq = [self.chars[k - 1] if 0 < k <= nch else "" for k in ib[tt].tolist()]
                cs = [float(v) for v in conf[b, tt]]
                xs = [(t + 0.5) * fw for t in tt.tolist()]
                fr = tt.tolist()
            else:
                seq, cs, xs, fr, prev = [], [], [], [], -1
                for t in range(n):
                    k = int(ids[b, t])
                    if k != prev and k != self.blank:
                        seq.append(self.chars[k - 1] if 0 < k <= len(self.chars) else "")
                        cs.append(float(conf[b, t]))
                        xs.append((t + 0.5) * fw)
                        fr.append(t)
                    prev = k
            if clm is not None and seq:   # CJK look-alikes, then malformed Hangul jamo runs
                seq, _ = clm.fix(seq, cs, fr, out["topv"][b], out["topi"][b])
                if self.hg is not None:
                    seq, cs, xs, fr = self.hg.fix(seq, cs, xs, fr, out["topv"][b], out["topi"][b])
            emitted, xs0 = "".join(seq), xs
            text, xs = self._text(seq, xs)
            cs_text = cs
            if text != emitted:   # reordered (RTL / Indic visual order) or merged (Hangul): confidences follow the positions
                at = dict(zip(xs0, cs))
                cs_text = [at.get(x) for x in xs]
                if len(cs_text) != len(text) or any(c is None for c in cs_text):
                    cs_text = None   # no exact correspondence: the lexicon treats the line as unaligned
            tk = None
            if lex is not None and text and lex.line_needs(text, cs_text):
                tk = (out["blank"][b].copy(), out["topv"][b].copy(), out["topi"][b].copy(), n, fw)
            if pool:   # gate features: pooled + (mean, min, 10th pct of emitted conf, blank share of frames, n emitted)
                em = np.array(cs if cs else [0.0], np.float32)
                bl = float(np.mean(ids[b, :n] == self.blank)) if n else 1.0
                self._pool_buf.append((out["pooled"][b].copy(), [float(em.mean()), float(em.min()), float(np.percentile(em, 10)), bl, float(len(cs))]))
            res.append(((text, float(np.mean(cs)) if cs else 0.0, xs), tk, cs_text))
        return res

    def _lex_pass(self, out: list, topk: list, cls: list | None = None) -> None:
        """Lines with top-k scores: the lexicon's rescoring replaces the text (and positions) where it changes them."""
        for k, tk in enumerate(topk):
            if tk is None:
                continue
            blank, topv, topi, n, fw = tk
            labels, changed = self.lex.fix(blank, topv, topi, n)
            if not changed:
                continue
            seq = [self.chars[c - 1] for c, _ in labels]
            xs = [(t + 0.5) * fw for _, t in labels]
            text, xs = self._text(seq, xs)
            out[k] = (text, out[k][1], xs)
            if cls is not None:   # rescored text: per-character confidences unknown, each character gets the line's mean
                cls[k] = [float(out[k][1])] * len(text)
