"""Training data for the line-refine net (detector geometry correction): every detector line matched to its text-layer segment
-> a generous cut around the DETECTOR's line (centre, 1.6 x its H; 48 rows, at most 320 columns from the middle)
and the targets  th = log(H_fontbox / H_det),  ty = (centre_fontbox - centre_det) / H_det.
Pages rotate through clean / scan / hard looks at 120-220 dpi.

    python -m train.refine_data DET_ONNX PDF_LIST OUT_PREFIX [--pages 3000] [--skip 0] [--procs 6]
-> OUT_PREFIX_<k>.npz: x uint8 [N, 48, 320] (zero = paper beyond the line), w int16, th, ty float32, cond, hpx
"""
import argparse, zlib, random, multiprocessing as mp
import numpy as np
RH, RW, CUT = 48, 320, 1.6
_R = {}

def refine_crop(gray, centre, H):
    """The refine net's input for a detector line (also used at inference)."""
    import cv2
    from myna_ocr import crop as C
    strip = C.ink_map(C.straighten(gray, centre, H * CUT))
    h, w = strip.shape
    ow = max(8, round(w * RH / max(h, 1)))
    im = cv2.resize(strip, (ow, RH), interpolation=cv2.INTER_AREA if h > RH else cv2.INTER_LINEAR)
    if ow > RW:
        s = (ow - RW) // 2; im = im[:, s:s + RW]
    return np.round(np.clip(im, 0, 1) * 255).astype(np.uint8)

def init(det):
    from myna_ocr.pipeline import limit_threads; limit_threads(1)
    from myna_ocr.detect import Detector
    _R["det"] = Detector(det, 1)

def page(task):
    path, k = task
    import pypdfium2 as pdfium
    from myna_ocr.pdfpage import load_page
    from myna_ocr.textlines import segments, words
    from recdata.degrade import degrade, degrade_hard
    seed = zlib.crc32(path.encode()); rng = random.Random(seed)
    cond = ("clean", "scan", "hard")[k % 3]
    try:
        pdf = pdfium.PdfDocument(path)
        try: pg = load_page(pdf, 0, float(rng.randint(120, 220)))
        finally: pdf.close()
    except Exception:  # noqa: BLE001
        return []
    segs = [s for s in segments(words(pg.chars)) if s.quarter == 0 and len(s.text.strip()) >= 2]
    if not segs: return []
    size = float(np.median([s.loose[3] - s.loose[1] for s in segs]))
    gray = pg.gray
    if cond == "scan": gray = degrade(gray, np.random.default_rng(seed))[0]
    if cond == "hard": gray = degrade_hard(gray, np.random.default_rng(seed + 1), size)[0]
    lines = _R["det"](gray); out = []
    rng.shuffle(segs)
    for s in segs[:40]:
        lx0, ly0, lx1, ly1 = (float(v) for v in s.loose[:4]); cyf, Hf = (ly0 + ly1) / 2, ly1 - ly0
        if Hf < 4: continue
        best = None
        for ln in lines:
            if min(ln.box[2], lx1) - max(ln.box[0], lx0) < 0.8 * (lx1 - lx0): continue
            if ln.box[2] - ln.box[0] > 1.3 * (lx1 - lx0) + 2 * Hf: continue          # merged with other text
            cy = float(np.interp((lx0 + lx1) / 2, ln.centre[:, 0], ln.centre[:, 1]))
            if abs(cy - cyf) < 0.5 * Hf and (best is None or abs(cy - cyf) < abs(best[1] - cyf)): best = (ln, cy)
        if best is None: continue
        ln, cy = best
        x = refine_crop(gray, ln.centre, ln.H)
        out.append((x, float(np.log(Hf / ln.H)), float((cyf - cy) / ln.H), cond, Hf))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("det"); ap.add_argument("pdfs"); ap.add_argument("out")
    ap.add_argument("--pages", type=int, default=3000); ap.add_argument("--skip", type=int, default=0); ap.add_argument("--procs", type=int, default=6)
    a = ap.parse_args()
    paths = [l.strip() for l in open(a.pdfs) if l.strip()][a.skip:a.skip + a.pages]
    buf, shard, n = [], 0, 0
    def flush():
        nonlocal buf, shard
        if not buf: return
        X = np.zeros((len(buf), RH, RW), np.uint8); W = np.zeros(len(buf), np.int16)
        for i, b in enumerate(buf): X[i, :, :b[0].shape[1]] = b[0]; W[i] = b[0].shape[1]
        np.savez(f"{a.out}_{shard}.npz", x=X, w=W, th=np.array([b[1] for b in buf], np.float32), ty=np.array([b[2] for b in buf], np.float32),
                 cond=np.array([b[3] for b in buf]), hpx=np.array([b[4] for b in buf], np.float32))
        shard += 1; buf = []
    with mp.get_context("spawn").Pool(a.procs, initializer=init, initargs=(a.det,)) as pool:
        for i, rows in enumerate(pool.imap_unordered(page, [(p, k) for k, p in enumerate(paths)], chunksize=4), 1):
            buf += rows; n += len(rows)
            if len(buf) >= 20000: flush()
            if i % 200 == 0: print(f"{i}/{len(paths)} pages, {n} lines", flush=True)
    flush(); print(f"REFINEDATADONE {n} lines", flush=True)

if __name__ == "__main__":
    main()
