"""GlyphTree training records from the scanned-math detector's REAL output.

Synthetic detector noise (train_glyphtree.Noise) teaches GlyphTree to read noisy text-layer glyphs, but the real
detector's errors are not distributed like the noise table's, so records are also built from its actual output.
Each typeset_img crop is
  1. labelled on its TRUE glyphs (label_records.label_record: rel / parent / sym / var, round-trip checked);
  2. read by the deployed glyph front end (MathScan.glyphs: detector + stage-2 classifier), the nodes built exactly as
     at inference (MathReader.nodes);
  3. detected glyphs matched to true ones (IoU >= 0.4, greedy best), detected rules to true rules (x overlap, y near);
     a matched node takes its true node's targets (parent mapped; an undetected parent -> rel -100), an unmatched
     detection is a decoy (rel -100), so the targets stay the true structure.
Records whose formulas have no labelled node are dropped.

    python -m mathdata.make_detlab MODELS IMG_DIR OUT_DIR [--first 0] [--n 2000] [--procs 12]
-> OUT_DIR/part-XXXXX.jsonl.gz in label_records' format (nodes, rel, parent, sym, var, fid, mode, font)
"""
import argparse
import collections
import glob
import gzip
import json
import multiprocessing as mp
import os
import pickle
from pathlib import Path

import numpy as np

_W = {}


def init(models):
    os.environ["OMP_NUM_THREADS"] = "1"
    from mathdata.katexpy import KaTeX
    from myna_ocr.mathscan import MathScan
    _W["ms"] = MathScan(models, threads=1)
    _W["kx"] = KaTeX()


def _iou(a, b):
    iw = min(a[2], b[2]) - max(a[0], b[0]); ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-6)


def convert(rec, stats):
    import cv2
    from mathdata import label_records as LR
    ms, kx = _W["ms"], _W["kx"]
    rec = dict(rec); rec.setdefault("pt", 0)
    lab = LR.label_record(rec, kx, stats)
    tn = lab["nodes"]
    from mathdata import slt
    if not any(r >= 0 and r != slt.R["TEXT"] for r in lab["rel"]):   # no formula labelled
        stats["no_label"] += 1
        return None
    img = cv2.imdecode(np.frombuffer(rec["png"], np.uint8), 0)
    H, W = img.shape
    g, rules = ms.glyphs(img, rec["unit"])
    if not len(g):
        stats["no_det"] += 1
        return None
    dn, _ = ms.reader.nodes(g, list(range(len(g))), rules, (0.0, 0.0, float(W), float(H)))
    t_gl = [i for i, n in enumerate(tn) if not n[10]]
    t_ru = [i for i, n in enumerate(tn) if n[10]]
    match = {}                       # detected node -> true node
    used = set()
    unit = float(rec["unit"])
    for j, n in enumerate(dn):
        best, bi = 0.0, -1
        if not n[10]:
            for i in t_gl:
                if i in used:
                    continue
                v = _iou(n[4:8], tn[i][4:8])
                if v > best:
                    best, bi = v, i
            if best < 0.4:
                continue
        else:
            for i in t_ru:
                if i in used:
                    continue
                a, b = n[4:8], tn[i][4:8]
                ov = min(a[2], b[2]) - max(a[0], b[0])
                v = ov / max(a[2] - a[0], b[2] - b[0], 1e-6)
                if v > best and abs((a[1] + a[3]) - (b[1] + b[3])) / 2 < 0.3 * unit:
                    best, bi = v, i
            if best < 0.6:
                continue
        used.add(bi); match[j] = bi
    inv = {i: j for j, i in match.items()}
    rel, par, sym, var, fid = [], [], [], [], []
    for j in range(len(dn)):
        i = match.get(j)
        if i is None:
            rel.append(-100); par.append(-1); sym.append(""); var.append(0); fid.append(0)
            stats["decoy"] += 1
            continue
        r, p = lab["rel"][i], lab["parent"][i]
        if r >= 0 and p >= 0 and p not in inv:
            r, pj = -100, -1
            stats["orphan"] += 1
        else:
            pj = inv[p] if p >= 0 else -1
        rel.append(r); par.append(pj); sym.append(lab["sym"][i]); var.append(lab["var"][i]); fid.append(lab["fid"][i])
        stats["matched"] += 1
    stats["true_nodes"] += len(tn); stats["det_nodes"] += len(dn); stats["recs"] += 1
    return {"mode": rec["mode"], "font": rec["font"], "n_glyph": sum(1 for n in dn if not n[10]), "nodes": dn,
            "rel": rel, "parent": par, "sym": sym, "var": var, "fid": fid}


def work(args):
    src, out_dir = args
    stats = collections.Counter()
    out = Path(out_dir, Path(src).name.replace(".pkl.gz", ".jsonl.gz"))
    if out.exists():
        return stats
    recs = pickle.load(gzip.open(src))
    rows = []
    for r in recs:
        try:
            d = convert(r, stats)
        except Exception as e:  # noqa: BLE001
            stats["err:" + type(e).__name__] += 1
            continue
        if d is not None:
            rows.append(json.dumps(d, ensure_ascii=False))
    tmp = str(out) + ".tmp"
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        f.write("\n".join(rows) + ("\n" if rows else ""))
    os.replace(tmp, out)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models"); ap.add_argument("src"); ap.add_argument("out")
    ap.add_argument("--first", type=int, default=0); ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--procs", type=int, default=12)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(a.src + "/*.pkl.gz"))[a.first:a.first + a.n]
    tot = collections.Counter()
    with mp.get_context("spawn").Pool(a.procs, initializer=init, initargs=(a.models,)) as pool:
        for k, s in enumerate(pool.imap_unordered(work, [(f, a.out) for f in files]), 1):
            tot.update(s)
            if k % 50 == 0 or k == len(files):
                print(k, "/", len(files), {x: tot[x] for x in ("recs", "kept", "formulas", "matched", "decoy", "orphan", "no_label", "no_det")},
                      {x: v for x, v in tot.items() if x.startswith("err:")}, flush=True)


if __name__ == "__main__":
    main()
