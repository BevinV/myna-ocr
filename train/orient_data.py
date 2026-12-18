"""Orientation net data: our own training pages (DocLayNet PDFs), turned k quarter turns (k = page index % 4),
clean / scan / hard look, our detector's lines on the turned page cut exactly as Converter.orient's probe
cuts them (recognizer line geometry, first ORIENT_CROP columns).  Label: 0 upright (k = 0), 1 sideways
(k = 1, 3: the detector's lines on a page turned a quarter), 2 upside down (k = 2).
    python -m train.orient_data DET.onnx PDF_LIST OUT_PREFIX --pages 3000 --skip 7000 --procs 6
-> OUT_PREFIX.npz: x [N, 32, ORIENT_CROP] uint8 (ink 0..255), w [N], y [N], cond [N], page [N] (index in the list)"""
import argparse, multiprocessing as mp, random, zlib
import numpy as np
ORIENT_CROP = 384
H_SCALE, DY = 1.18, -0.033      # the recognizers' line geometry (meta.json h_scale / dy)
PER_PAGE = 24
_R = {}


def init(det):
    from myna_ocr.pipeline import limit_threads; limit_threads(1)
    from myna_ocr.detect import Detector
    _R["det"] = Detector(det, 1)


def sample(lines, rng):
    """The probe's choice: wide lines (the widest tenth left out), then up to PER_PAGE from the wider half."""
    lines = sorted(lines, key=lambda ln: -(ln.box[2] - ln.box[0]))
    if len(lines) > 16:
        lines = lines[len(lines) // 10:]
        lines = lines[: max(16, len(lines) // 2)]
    rng.shuffle(lines)
    return lines[:PER_PAGE]


def page(task):
    path, k = task
    import pypdfium2 as pdfium
    from myna_ocr import crop as C
    from myna_ocr.pdfpage import load_page
    from recdata.degrade import degrade, degrade_hard
    seed = zlib.crc32(path.encode()); rng = random.Random(seed)
    rot, cond = k % 4, ("clean", "scan", "hard")[(k // 4) % 3]
    try:
        pdf = pdfium.PdfDocument(path)
        try: pg = load_page(pdf, 0, float(rng.randint(120, 220)))
        finally: pdf.close()
    except Exception:  # noqa: BLE001
        return []
    gray = pg.gray
    if cond == "scan": gray = degrade(gray, np.random.default_rng(seed))[0]
    if cond == "hard": gray = degrade_hard(gray, np.random.default_rng(seed + 1), 30.0)[0]
    gray = np.ascontiguousarray(np.rot90(gray, rot))
    y = {0: 0, 1: 1, 2: 2, 3: 1}[rot]
    out = []
    for ln in sample(_R["det"](gray), rng):
        H2 = ln.H * H_SCALE
        c = np.asarray(ln.centre, np.float32).copy(); c[:, 1] += DY * H2
        x = C.crop_line_geo(gray, c, H2)[0][:, :ORIENT_CROP]
        out.append((np.round(np.clip(x, 0, 1) * 255).astype(np.uint8), y, cond, k))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("det"); ap.add_argument("pdfs"); ap.add_argument("out")
    ap.add_argument("--pages", type=int, default=3000); ap.add_argument("--skip", type=int, default=7000); ap.add_argument("--procs", type=int, default=6)
    a = ap.parse_args()
    paths = [l.strip() for l in open(a.pdfs) if l.strip()][a.skip:a.skip + a.pages]
    buf, n = [], 0
    with mp.get_context("spawn").Pool(a.procs, initializer=init, initargs=(a.det,)) as pool:
        for i, rows in enumerate(pool.imap_unordered(page, [(p, k) for k, p in enumerate(paths)], chunksize=4), 1):
            buf += rows; n += len(rows)
            if i % 200 == 0: print(f"{i}/{len(paths)} pages, {n} lines", flush=True)
    X = np.zeros((len(buf), 32, ORIENT_CROP), np.uint8); W = np.zeros(len(buf), np.int16)
    for i, b in enumerate(buf): X[i, :, :b[0].shape[1]] = b[0]; W[i] = b[0].shape[1]
    np.savez(f"{a.out}.npz", x=X, w=W, y=np.array([b[1] for b in buf], np.int8), cond=np.array([b[2] for b in buf]),
             page=np.array([b[3] for b in buf], np.int32))
    print(f"ORIENTDATADONE {n} lines, labels {np.bincount([b[1] for b in buf], minlength=3).tolist()}", flush=True)


if __name__ == "__main__":
    main()
