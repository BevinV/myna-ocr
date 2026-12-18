"""Recognizer-optimal line geometry: targets for detector training.

For every text-layer segment of a DocLayNet page (rendered clean, with the scan look, or with the hard
old-scan / tiny-print look), the line is cut on a grid of geometries around its font box —
height x S (scales) and centre shifted by D x font-box height — and each crop is scored by the FROZEN
recognizer's CTC loss of the TRUE text (per character).  Stored per line: the whole loss grid, the best
cell, and a soft target  (log s*, d*) = sum_i w_i (log s_i, d_i),  w = softmax(-loss / TAU),  which is
less noisy than the single best cell.  The detector is then trained to predict the line at
centre + d* x H, height s* x H (line membership from the font boxes as before), so its crops are the
ones the recognizer reads best, not the typographically "right" ones (measured: the best of 9 crops reads
hard pages at 3.51% CER against 4.50% for the font box and 4.90% for the current detector).

Pages are re-creatable: (pdf, dpi, cond, seed) give the same image again (render + degrade with that seed).

    python -m train.geo_targets REC_PT VOCAB CODES PDF_LIST OUT.jsonl [--pages 30] [--conds clean,scan,hard]
           [--dpi 120,220] [--device cpu|cuda] [--seed 0]
"""
import argparse
import json
import math
import os
import random
import zlib

import numpy as np
import torch
import torch.nn.functional as F

from myna_ocr.recmodel import Recognizer
from train.train_rec import KW

S = (0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.45)      # height scale of the font box
D = (-0.12, -0.06, 0.0, 0.06, 0.12)           # centre shift, in font-box heights (+ = down)
TAU = 0.15                                    # softmax temperature on the per-character CTC loss
MIN_CHARS = 4
MAX_W = 1600


def load_rec(pt, vocab, codes, dev):
    V = len(json.load(open(vocab))["classes"])
    net = Recognizer(vocab=V, act="relu", head="composed", up=2, mask_pad="1d", zero2d=True,
                     codes=torch.tensor(np.load(codes)), n_free=1000, **KW)
    sd = torch.load(pt, map_location="cpu")
    sd = sd.get("net", sd)
    if "zone.weight" in sd:
        net.set_zone()
    if "head.Gb" in sd:
        from myna_ocr.recmodel import accent_codes
        net.head.set_accents(*accent_codes([c["char"] for c in json.load(open(vocab))["classes"]]))
    net.load_state_dict(sd)
    return net.to(dev).eval()


@torch.no_grad()
def ctc_losses(net, crops, target, dev, bs=40):
    """Per-character CTC loss of target (class ids 1..V) for each crop [32, w] float -> np [n]."""
    out = []
    tgt = torch.tensor(target, dtype=torch.long)
    for i in range(0, len(crops), bs):
        cs = [c[:, :MAX_W] for c in crops[i:i + bs]]
        W = max(c.shape[1] for c in cs)
        x = torch.zeros(len(cs), 1, 32, W)
        for j, c in enumerate(cs):
            x[j, 0, :, :c.shape[1]] = torch.from_numpy(c)
        w = torch.tensor([c.shape[1] for c in cs])
        logp = net(x.to(dev), w.to(dev))[0].float()                      # [B, 2T, V+1]
        n = torch.div(w + 3, 4, rounding_mode="floor") * 2
        L = torch.full((len(cs),), len(target), dtype=torch.long)
        loss = F.ctc_loss(logp.transpose(0, 1), tgt.repeat(len(cs)).to(dev), n.to(dev), L.to(dev),
                          blank=0, reduction="none", zero_infinity=True)
        out.append((loss / len(target)).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec"); ap.add_argument("vocab"); ap.add_argument("codes"); ap.add_argument("pdfs"); ap.add_argument("out")
    ap.add_argument("--pages", type=int, default=30); ap.add_argument("--conds", default="clean,scan,hard")
    ap.add_argument("--dpi", default="120,220"); ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--per_page", type=int, default=40)
    ap.add_argument("--skip", type=int, default=0, help="start at this line of PDF_LIST")
    a = ap.parse_args()
    import pypdfium2 as pdfium
    from myna_ocr.crop import crop_line
    from myna_ocr.labels import label_norm, to_classes
    from myna_ocr.pdfpage import load_page
    from myna_ocr.textlines import segments, words
    from recdata.degrade import degrade, degrade_hard
    vocab = {c["char"]: i + 1 for i, c in enumerate(json.load(open(a.vocab))["classes"])}
    if a.device == "cuda" and os.environ.get("MYNA_GPU_GB"):   # shared GPU: hard cap on this process
        torch.cuda.set_per_process_memory_fraction(min(1.0, float(os.environ["MYNA_GPU_GB"]) * 2**30
                                                       / torch.cuda.get_device_properties(0).total_memory))
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    net = load_rec(a.rec, a.vocab, a.codes, a.device)
    lo, hi = (float(v) for v in a.dpi.split(","))
    conds = a.conds.split(",")
    paths = [l.strip() for l in open(a.pdfs) if l.strip()][a.skip:a.skip + a.pages]
    rng = random.Random(a.seed)
    done = set()
    if os.path.exists(a.out):
        done = {(json.loads(l)["pdf"], json.loads(l)["cond"]) for l in open(a.out)}
    fo = open(a.out, "a")
    for k, p in enumerate(paths):
        cond = conds[k % len(conds)]
        if (p, cond) in done:
            continue
        dpi = round(rng.uniform(lo, hi))
        seed = zlib.crc32(f"{p}|{cond}|{a.seed}".encode())
        try:
            pdf = pdfium.PdfDocument(p)
            pg = load_page(pdf, 0, dpi)
            pdf.close()
        except Exception:  # noqa: BLE001
            continue
        segs = [s for s in segments(words(pg.chars)) if s.quarter == 0 and len(s.text.strip()) >= MIN_CHARS]
        if not segs:
            continue
        size = float(np.median([s.loose[3] - s.loose[1] for s in segs]))
        g = pg.gray
        if cond == "scan":
            g = degrade(g, np.random.default_rng(seed))[0]
        elif cond == "hard":
            g = degrade_hard(g, np.random.default_rng(seed), size)[0]
        random.Random(seed).shuffle(segs)
        lines = []
        for s in segs[:a.per_page]:
            text = label_norm(s.text.strip())
            cls = to_classes(text)
            ids = [vocab.get(c) for c in cls]
            if any(i is None for i in ids) or len(ids) < MIN_CHARS:
                continue
            x0, y0, x1, y1 = (float(v) for v in s.loose[:4])
            H, cy = y1 - y0, (y0 + y1) / 2
            if H < 3 or x1 - x0 < 2 * H:
                continue
            crops = [crop_line(g, np.array([[x0, cy + d * H], [x1, cy + d * H]], np.float32), H * sc)
                     for sc in S for d in D]
            loss = ctc_losses(net, crops, ids, a.device).reshape(len(S), len(D))
            w = np.exp(-(loss - loss.min()) / TAU); w /= w.sum()
            ls = float((w.sum(1) * np.log(S)).sum()); ds = float((w.sum(0) * np.array(D)).sum())
            bi, bj = np.unravel_index(int(loss.argmin()), loss.shape)
            lines.append({"box": [round(v, 1) for v in (x0, y0, x1, y1)], "text": text,
                          "s": round(math.exp(ls), 4), "d": round(ds, 4), "best": [S[bi], D[bj]],
                          "loss_fb": round(float(loss[S.index(1.0), D.index(0.0)]), 4), "loss_min": round(float(loss.min()), 4),
                          "grid": np.round(loss, 3).tolist()})
        fo.write(json.dumps({"pdf": p, "dpi": dpi, "cond": cond, "seed": seed, "size": round(size, 1), "lines": lines},
                            ensure_ascii=False) + "\n")
        fo.flush()
        print(f"{k + 1}/{len(paths)} {cond} dpi {dpi}: {len(lines)} lines", flush=True)
    print("GEODONE", flush=True)


if __name__ == "__main__":
    main()
