"""Recognizer diagnostics on held-out DocLayNet pages (text-layer truth), CPU only.

Each page is rendered (200 dpi) clean and with the scan look (recdata.degrade, fixed seed).  Every
text-layer segment (quarter 0, >= 4 characters) is matched to the detector line that runs through it;
the segment's span is cut along that line's centre.  Read with:
  old      the current production recognizer (its geometry: detector H as is)
  new@s    a font-box recognizer with the detector H scaled by s (dy as its meta), several s
  new@box  the same recognizer on the training geometry (the segment's font box: no detector)
CER (%) per reader and condition, lookalike quotes / dashes folded.  MYNA_DIAG_HARD=1 adds a third
condition, 'hard' (recdata.degrade.degrade_hard: old-scan / tiny-print look).

    python -m tools.rec_diag OLD_MODELS NEW_MODELS PDF_LIST OUT.json [--pages 400] [--procs 4]
"""
import argparse
import os
import json
import zlib
import multiprocessing as mp
from pathlib import Path

import numpy as np

from train.common import edit_distance

SCALES = (0.9, 1.0, 1.1, 1.18, 1.3)
FOLD = str.maketrans({"‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "‘": "'", "’": "'", "“": '"', "”": '"', "­": "-"})
_R = {}


def norm(s):
    return " ".join(s.translate(FOLD).split())


def init(old, new):
    from myna_ocr.detect import Detector
    from myna_ocr.recognize import Recognizer
    _R["det"] = Detector(str(Path(old, "det.onnx")), 1)
    _R["old"] = Recognizer(str(Path(old, "rec.onnx")), str(Path(old, "meta.json")), 1)
    _R["new"] = Recognizer(str(Path(new, "rec.onnx")), str(Path(new, "meta.json")), 1)
    if os.environ.get("MYNA_REFINE"):
        import onnxruntime as ort
        so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
        _R["refine"] = ort.InferenceSession(os.environ["MYNA_REFINE"], so, providers=["CPUExecutionProvider"])


def _refine(gray, lines_cen_H):
    """Line-refine net (MYNA_REFINE=refine.onnx): detector (centre, H) -> font-box (centre, H)."""
    from train.refine_data import refine_crop
    xs = [refine_crop(gray, c, H) for c, H in lines_cen_H]
    if not xs:
        return []
    W = max(x.shape[1] for x in xs)
    X = np.zeros((len(xs), 1, 48, W), np.float32)
    for i, x in enumerate(xs):
        X[i, 0, :, :x.shape[1]] = x / 255.0
    out = _R["refine"].run(None, {"x": X, "w": np.array([x.shape[1] for x in xs], np.int64)})[0]
    res = []
    for (c, H), (th, ty) in zip(lines_cen_H, out):
        c2 = np.asarray(c, np.float32).copy(); c2[:, 1] += float(ty) * H
        res.append((c2, H * float(np.exp(th))))
    return res


def page(path):
    import pypdfium2 as pdfium
    from myna_ocr import crop as C
    from myna_ocr.labels import label_norm
    from myna_ocr.pdfpage import load_page
    from myna_ocr.textlines import segments, words
    from recdata.degrade import degrade, degrade_hard
    pdf = pdfium.PdfDocument(path)
    try:
        pg = load_page(pdf, 0, float(os.environ.get("MYNA_DIAG_DPI", "200")))
    finally:
        pdf.close()
    segs = [s for s in segments(words(pg.chars)) if s.quarter == 0 and len(s.text.strip()) >= 4]
    if not segs:
        return []
    old, new = _R["old"], _R["new"]
    out = []
    seed = zlib.crc32(path.encode())          # stable across runs (hash() is salted per process)
    conds = ("clean", "scan", "hard") if os.environ.get("MYNA_DIAG_HARD") else ("clean", "scan")
    if os.environ.get("MYNA_DIAG_CONDS"):
        conds = tuple(os.environ["MYNA_DIAG_CONDS"].split(","))
    decomp = bool(os.environ.get("MYNA_DIAG_DECOMP"))
    for cond in conds:
        if cond == "clean":
            gray = pg.gray
        elif cond == "scan":
            gray = degrade(pg.gray, np.random.default_rng(seed))[0]
        else:                                   # old-scan / tiny-print look, scaled to the page's median line height
            size = float(np.median([s.loose[3] - s.loose[1] for s in segs]))
            gray = degrade_hard(pg.gray, np.random.default_rng(seed + 1), size)[0]
        lines = _R["det"](gray)
        jobs = {k: [] for k in ["old", "new@box"] + [f"new@{s}" for s in SCALES]
                + (["box/geo-crop", "box-centre+det-H", "det-centre+box-H", "det-own-ends", "det-ends-stat"] if decomp else [])
                + (["refined"] if os.environ.get("MYNA_REFINE") else [])}
        truth = []
        ends = []
        refine_in = []
        for s in segs:
            lx0, ly0, lx1, ly1 = (float(v) for v in s.loose[:4])
            cyf, Hf = (ly0 + ly1) / 2, ly1 - ly0
            best = None
            for ln in lines:
                if min(ln.box[2], lx1) - max(ln.box[0], lx0) < 0.8 * (lx1 - lx0):
                    continue
                cy = float(np.interp((lx0 + lx1) / 2, ln.centre[:, 0], ln.centre[:, 1]))
                if abs(cy - cyf) < 0.5 * Hf and (best is None or abs(cy - cyf) < abs(best[1] - cyf)):
                    best = (ln, cy)
            if best is None:
                continue
            ln = best[0]
            xs = np.linspace(lx0, lx1, max(2, int((lx1 - lx0) / max(ln.H, 4)) + 1))
            cen = np.stack([xs, np.interp(xs, ln.centre[:, 0], ln.centre[:, 1])], 1).astype(np.float32)
            truth.append(norm(label_norm(s.text)))
            refine_in.append((cen, ln.H))
            jobs["old"].append(C.crop_line_geo(gray, *old.line_geometry(cen, ln.H))[0])
            for sc in SCALES:
                H2 = ln.H * sc
                c2 = cen.copy(); c2[:, 1] += new.dy * H2
                jobs[f"new@{sc}"].append(C.crop_line_geo(gray, c2, H2)[0])
                if sc == 1.0:
                    c2_10 = c2
            jobs["new@box"].append(C.crop_line(gray, np.array([[lx0, cyf], [lx1, cyf]], np.float32), Hf))
            if decomp:   # one factor of the detector's geometry at a time (x extent is the segment's in all)
                flat = np.stack([xs, np.full_like(xs, cyf)], 1).astype(np.float32)
                jobs["box/geo-crop"].append(C.crop_line_geo(gray, flat, Hf)[0])            # crop routine only
                c3 = flat.copy(); c3[:, 1] += new.dy * ln.H
                jobs["box-centre+det-H"].append(C.crop_line_geo(gray, c3, ln.H)[0])
                c4 = cen.copy(); c4[:, 1] += new.dy * Hf
                jobs["det-centre+box-H"].append(C.crop_line_geo(gray, c4, Hf)[0])
                # the detector's own line ends (as at inference) where its line is this segment alone;
                # other lines (merged with a neighbour segment) get the segment-end crop as in new@1.0
                own = ln.box[0] >= lx0 - 1.5 * Hf and ln.box[2] <= lx1 + 1.5 * Hf
                cc, HH = new.line_geometry(ln.centre, ln.H) if own else (c2_10, ln.H)
                jobs["det-own-ends"].append(C.crop_line_geo(gray, cc, HH * (1.0 / new.h_scale if own else 1.0))[0])
                ends.append((own, (float(ln.box[0]) - lx0) / Hf, (float(ln.box[2]) - lx1) / Hf))
        if os.environ.get("MYNA_REFINE") and refine_in:
            for cc, HH in _refine(gray, refine_in):
                jobs["refined"].append(C.crop_line_geo(gray, cc, HH)[0])
        if decomp and ends:
            ow = [e for e in ends if e[0]]
            out.append((cond, "det-ends-stat", sum(1 for e in ow if e[1] > 0.3 or e[2] < -0.3), len(ow)))
        jobs.pop("det-ends-stat", None)
        for k, crops in jobs.items():
            if not crops:
                continue
            reads = (old if k == "old" else new)(crops)
            for t, (r, _, _) in zip(truth, reads):
                out.append((cond, k, edit_distance(norm(r), t), len(t)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("old"); ap.add_argument("new"); ap.add_argument("pdfs"); ap.add_argument("out")
    ap.add_argument("--pages", type=int, default=400); ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    paths = [l.strip() for l in open(a.pdfs) if l.strip()][: a.pages]
    agg = {}
    with mp.get_context("spawn").Pool(a.procs, initializer=init, initargs=(a.old, a.new)) as pool:
        for rows in pool.imap_unordered(page, paths, chunksize=4):
            for cond, k, e, n in rows:
                v = agg.setdefault(f"{cond} {k}", [0, 0, 0]); v[0] += e; v[1] += n; v[2] += 1
    res = {k: {"cer": round(100 * v[0] / max(v[1], 1), 3), "lines": v[2]} for k, v in sorted(agg.items())}
    json.dump(res, open(a.out, "w"), indent=1)
    for k, v in res.items():
        print(f"{k:16s} CER {v['cer']:6.2f}%  ({v['lines']} lines)")


if __name__ == "__main__":
    main()
