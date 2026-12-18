"""Real printed training lines from PDFs with a text layer (DocLayNet v1.2, CDLA-Permissive-1.0):
the page rendered at 200 dpi (myna_ocr.pdfpage), its text layer cut into segments (myna_ocr.textlines),
each segment cut from the page image with myna_ocr.crop and labelled with its own text.

Geometry as for the synthetic lines: centre line through the middle of the segment's font box
(the union of its characters' loose boxes), H = that box's height.  With P_DEGRADE the whole page
first gets a scan look (recdata.degrade), so the same text is seen clean and degraded across pages.

    python -m recdata.real_lines PDF_LIST OUT_DIR [--procs 14] [--per_page 40] [--seed 0]
PDF_LIST: one PDF path per line.  -> OUT_DIR/real_<k>.bin / .jsonl (as synth_lines; plus src, page)
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import random
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

P_DEGRADE = 0.6
TASK = 50          # pages per task
MIN_VIS = 30
H_RATIO = (0.9, 2.6)   # font box height / ink height: outside it the font box is not trustworthy


def bad(c):
    cat = unicodedata.category(c)
    return c == "�" or cat in ("Co", "Cn", "Cc", "Cs")


def page_lines(path, rng, per_page):
    import pypdfium2 as pdfium
    from myna_ocr.crop import crop_line
    from myna_ocr.pdfpage import load_page
    from myna_ocr.textlines import segments, words
    from recdata.degrade import degrade, degrade_hard
    from myna_ocr.labels import label_norm, to_classes
    pdf = pdfium.PdfDocument(path)
    try:
        lo, hi = (float(v) for v in os.environ.get("MYNA_REAL_DPI", "200,200").split(","))
        pg = load_page(pdf, 0, rng.uniform(lo, hi))   # MYNA_REAL_DPI lo,hi: low resolution = small print
    finally:
        pdf.close()
    ch = pg.chars
    vis = [i for i in range(len(ch)) if not ch.invisible[i] and not ch.text[i].isspace()]
    if len(vis) < MIN_VIS or sum(bad(ch.text[i]) for i in vis) > 0.02 * len(vis):
        return []
    segs = [s for s in segments(words(ch)) if s.quarter == 0]
    rng.shuffle(segs)
    gray = pg.gray
    deg = []
    if rng.random() < float(os.environ.get("MYNA_REAL_PDEG", P_DEGRADE)):   # low-dpi runs use less: small AND degraded is unreadable
        if rng.random() < float(os.environ.get("MYNA_REAL_HARD", "0")) and segs:   # old-scan / tiny-print look
            size = float(np.median([s.loose[3] - s.loose[1] for s in segs]))
            gray, deg = degrade_hard(gray, np.random.default_rng(rng.randrange(1 << 30)), size)
        else:
            gray, deg = degrade(gray, np.random.default_rng(rng.randrange(1 << 30)))
    out = []
    for s in segs:
        if len(out) >= per_page:
            break
        text = label_norm(s.text.strip())
        if len(text) < 2 or any(bad(c) for c in text):
            continue
        lx0, ly0, lx1, ly1 = (float(v) for v in s.loose[:4])
        th = float(s.box[3] - s.box[1])
        H = ly1 - ly0
        if th <= 2 or not (H_RATIO[0] <= H / th <= H_RATIO[1]) or lx1 - lx0 < 4:
            continue
        cy = (ly0 + ly1) / 2
        crop = crop_line(gray, np.array([[lx0, cy], [lx1, cy]], np.float32), H)
        out.append((np.round(crop * 255).astype(np.uint8),
                    {"text": text, "vis": to_classes(text), "src": "dln", "page": os.path.basename(path), "deg": deg,
                     "size": round(float(s.size), 1), "H": round(H, 1)}))
    return out


def work(task):
    """-> (lines written, Counter of skipped PDFs by exception type)."""
    k, paths, seed, out, per_page = task
    rng = random.Random(seed)
    n = 0
    skipped = Counter()
    idx = Path(out, f"real_{k}.jsonl")
    with open(Path(out, f"real_{k}.bin"), "wb") as fb, open(str(idx) + ".part", "w") as fi:
        off = 0
        for p in paths:
            try:
                lines = page_lines(p, rng, per_page)
            except Exception as e:  # noqa: BLE001  a broken or unreadable PDF is skipped, and counted
                skipped[type(e).__name__] += 1
                continue
            for c, r in lines:
                fb.write(c.tobytes())
                r.update(off=off, w=int(c.shape[1]))
                off += c.size
                fi.write(json.dumps(r, ensure_ascii=False) + "\n")
                n += 1
    os.replace(str(idx) + ".part", idx)
    return n, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdfs"); ap.add_argument("out")
    ap.add_argument("--procs", type=int, default=14)
    ap.add_argument("--per_page", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    paths = [l.strip() for l in open(a.pdfs) if l.strip()]
    tasks = [(k, paths[k * TASK:(k + 1) * TASK], a.seed * 1_000_003 + k, a.out, a.per_page)
             for k in range(math.ceil(len(paths) / TASK)) if not Path(a.out, f"real_{k}.jsonl").exists()]
    tot = 0
    skipped = Counter()
    with mp.get_context("spawn").Pool(a.procs) as pool:
        for i, (n, sk) in enumerate(pool.imap_unordered(work, tasks), 1):
            tot += n
            skipped.update(sk)
            if i % 20 == 0:
                print(f"{i}/{len(tasks)} tasks, {tot} lines, {sum(skipped.values())} PDFs skipped", flush=True)
    if skipped:
        print(f"skipped {sum(skipped.values())} PDFs that failed to load: {dict(skipped.most_common())}", flush=True)
    print("REALDONE", tot, flush=True)


if __name__ == "__main__":
    main()
