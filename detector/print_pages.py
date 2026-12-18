"""Printed pages with line geometry for the detector, from FinePDFs documents (Common Crawl PDFs), built only with
myna_ocr's own PDF reader (pdfpage, textlines).

    python -m detector.print_pages OUT_DIR SCAN_DIR META.parquet [META.parquet ...] --docs 1500 [--per_meta 0] [--pages 2]
                             [--scan_frac 0.35] [--procs 12] [--seed 0]

Per document: up to --pages random pages rendered at 200 dpi.  A page is used when its text layer can be trusted:
enough visible characters, few hidden ones (an OCR layer under a scan), few unmapped ones, little image area and
upright text.  Its lines are textlines' segments (runs of words cut at column / cell gaps).  A line's geometry is
its ink: a horizontal centre line through the middle of the ink rows under its characters, the ink's height
(ascenders to descenders), the characters' x extent.

Ignore regions (no loss there): segments in another orientation, segments whose ink cannot be measured, the image
area when no line lies in it, and text-like ink that no text-layer line accounts for (drawn text, logos, text in
pictures).  Pages whose text shares a 24-character shingle with the benchmark's gold are skipped.

A --scan_frac share of the pages is also written to SCAN_DIR with a scan / photocopy look (recdata.degrade),
geometry unchanged, so the labels stay exact.

Writes pages.py's format: <dir>/<id>.jpg (grey, long side <= 2048 px) and <dir>/pages.jsonl, one page per row:
{"id", "src", "w", "h", "lines": [{"c": [[x, y], ...], "h": H, "ink": true}], "ignore": [[x0, y0, x1, y1]]}.
"""
import argparse
import hashlib
import json
import os
import random
from multiprocessing import Pool

import cv2
import numpy as np

from detector.ccfetch import fetch_pdf
from detector.pages import MAX_SIDE, ink_mask

DPI = 200.0
MIN_CHARS = 150          # visible non-space characters a page needs
MAX_HIDDEN = 0.2         # share of invisible characters (an OCR text layer under a scanned image)
MAX_UNMAPPED = 0.05      # share of characters pdfium cannot map to Unicode
MAX_IMAGE = 0.5          # share of the page covered by images
MIN_UPRIGHT = 0.9        # share of characters in upright text
MIN_LINES = 3
_G = {}


def init(seed):
    from recdata.fetch_text import gold_shingles
    _G["gold"] = gold_shingles()
    _G["seed"] = seed


def measure(gray, s):
    """Ink rows of one line (x0, y0, x1, y1, h): (top, bottom) of the ink connected to its characters' rows, or
    None when the neighbouring lines cannot be told apart from it."""
    x0, y0, x1, y1, h = s
    H, W = gray.shape
    a, b = int(max(0, y0 - 0.4 * h)), int(min(H, y1 + 0.4 * h + 1))
    c0, c1 = int(max(0, x0)), int(min(W, x1 + 1))
    if b - a < 3 or c1 - c0 < 2:
        return None
    m = ink_mask(gray[a:b, c0:c1])
    n, lab = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
    core = lab[int(y0 - a + 0.25 * h):int(y1 - a - 0.25 * h) + 1]
    keep = np.zeros(n, bool)
    keep[np.unique(core)] = True
    keep[0] = False
    rows = np.nonzero(keep[lab].any(1))[0]
    if len(rows) < 2:
        return None
    t, bt = a + rows[0], a + rows[-1] + 1
    if bt - t < 0.5 * h or bt - t > 2.2 * h:
        return None
    return float(t), float(bt)


def stray_ink(gray, covered, med_h):
    """Text-like ink outside every covered box (lines, ignore regions): components a line high, at a quarter scale."""
    s = 0.25
    small = cv2.resize(gray, (max(1, int(gray.shape[1] * s)), max(1, int(gray.shape[0] * s))), interpolation=cv2.INTER_AREA)
    m = ink_mask(small).astype(np.uint8)
    for x0, y0, x1, y1 in covered:
        m[max(0, int(y0 * s) - 1):int(y1 * s) + 2, max(0, int(x0 * s) - 1):int(x1 * s) + 2] = 0
    m = cv2.dilate(m, np.ones((1, max(1, int(med_h * s))), np.uint8))   # letters into words
    n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for x, y, w, h, area in st[1:]:
        if 0.4 * med_h * s <= h <= 4 * med_h * s and w >= h:
            out.append([x / s, y / s, (x + w) / s, (y + h) / s])
    return out


def page_rows(pdf, pi, doc_id, scan_frac, rng, st):
    from recdata.fetch_text import hits
    from myna_ocr.pdfpage import load_page
    from myna_ocr.textlines import segments, words
    pg = load_page(pdf, pi, DPI)
    gray, ch = pg.gray, pg.chars
    vis = np.array([not t.isspace() for t in ch.text], bool) & ~ch.invisible
    n_all = int(sum(not t.isspace() for t in ch.text))
    if vis.sum() < MIN_CHARS:
        return None, "few_chars"
    if (n_all - vis.sum()) / max(n_all, 1) > MAX_HIDDEN or ch.unmapped / max(n_all, 1) > MAX_UNMAPPED \
            or pg.image_area > MAX_IMAGE or (ch.quarter[vis] == 0).mean() < MIN_UPRIGHT:
        return None, "untrusted"
    text = "".join(t for t, v in zip(ch.text, vis) if v)
    if hits(text, _G["gold"]):
        return None, "gold_overlap"
    lines, ignore = [], []
    for sg in segments(words(ch)):
        ids = [c for w in sg.words for c in w.chars if not ch.text[c].isspace()]
        if not ids:
            continue
        tb = ch.tight[ids]
        if sg.quarter != 0:
            ignore.append([float(tb[:, 0].min()), float(tb[:, 1].min()), float(tb[:, 2].max()), float(tb[:, 3].max())])
            continue
        h = float(np.median(tb[:, 3] - tb[:, 1]))
        cy = float(np.median((tb[:, 1] + tb[:, 3]) / 2))
        s = [float(tb[:, 0].min()), cy - h / 2, float(tb[:, 2].max()), cy + h / 2, h]
        r = measure(gray, s) if h >= 2 else None
        if r is None:
            ignore.append(s[:4])
            continue
        lines.append({"c": [[s[0], (r[0] + r[1]) / 2], [s[2], (r[0] + r[1]) / 2]], "h": r[1] - r[0]})
    if len(lines) < MIN_LINES:
        return None, "few_lines"
    if pg.image_box is not None:
        x0, y0, x1, y1 = pg.image_box
        if not any(x0 <= l["c"][0][0] <= x1 and y0 <= l["c"][0][1] <= y1 for l in lines):
            ignore.append([float(v) for v in pg.image_box])
    med_h = float(np.median([l["h"] for l in lines]))
    covered = [[l["c"][0][0], l["c"][0][1] - 0.8 * l["h"], l["c"][1][0], l["c"][0][1] + 0.8 * l["h"]] for l in lines] + ignore
    ignore += stray_ink(gray, covered, med_h)
    pid = f"own_{hashlib.sha1(doc_id.encode()).hexdigest()[:16]}_{pi}"   # a URL is no file name (length, % and spaces)
    k = min(1.0, MAX_SIDE / max(gray.shape))
    g = cv2.resize(gray, (round(gray.shape[1] * k), round(gray.shape[0] * k)), interpolation=cv2.INTER_AREA) if k < 1 else gray
    row = {"id": pid, "src": "pdf", "w": g.shape[1], "h": g.shape[0],
           "lines": [{"c": np.round(np.array(l["c"]) * k, 1).tolist(), "h": round(l["h"] * k, 2), "ink": True} for l in lines],
           "ignore": [[round(float(v) * k, 1) for v in b] for b in ignore]}
    scan = None
    if rng.random() < scan_frac:
        from recdata.degrade import degrade, degrade_hard
        nrng = np.random.default_rng(rng.randrange(1 << 30))
        sg_, _ = degrade_hard(g, nrng, med_h * k) if rng.random() < 0.3 else degrade(g, nrng)
        scan = (dict(row, id="scan" + pid[3:], src="scan"), np.clip(sg_, 0, 255).astype(np.uint8))
    return (row, g, scan), "used"


def process(item):
    import pypdfium2 as pdfium
    doc_id, file_path, offset, out, scan_out, n_pages, scan_frac = item
    st = {"docs": 1}
    try:
        data = open(file_path, "rb").read() if offset is None else fetch_pdf(file_path, offset)
    except Exception:  # noqa: BLE001  network / file errors: the document is skipped and counted
        data = None
    if data is None:
        return [], [], {"fetch_fail": 1}
    rows, scans = [], []
    rng = random.Random(f"{_G['seed']}:{doc_id}")
    try:
        pdf = pdfium.PdfDocument(data)
        for pi in sorted(rng.sample(range(len(pdf)), min(len(pdf), n_pages))):
            st["pages"] = st.get("pages", 0) + 1
            try:
                res, why = page_rows(pdf, pi, doc_id, scan_frac, rng, st)
            except Exception:  # noqa: BLE001  a broken page is skipped and counted
                res, why = None, "page_error"
            st[why] = st.get(why, 0) + 1
            if res is None:
                continue
            row, g, scan = res
            if not cv2.imwrite(os.path.join(out, row["id"] + ".jpg"), g, [cv2.IMWRITE_JPEG_QUALITY, 90]):
                st["write_error"] = st.get("write_error", 0) + 1
                continue
            rows.append(row)
            if scan is not None:
                if cv2.imwrite(os.path.join(scan_out, scan[0]["id"] + ".jpg"), scan[1], [cv2.IMWRITE_JPEG_QUALITY, 85]):
                    scans.append(scan[0])
                else:
                    st["write_error"] = st.get("write_error", 0) + 1
        pdf.close()
    except Exception:  # noqa: BLE001  an unreadable PDF is skipped and counted
        st["pdf_error"] = st.get("pdf_error", 0) + 1
    return rows, scans, st


def main():
    import pyarrow.parquet as pq
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("scan_out"); ap.add_argument("metas", nargs="*")
    ap.add_argument("--pdf_list", default="", help="local PDFs (one path per line) instead of Common Crawl documents")
    ap.add_argument("--docs", type=int, default=1500); ap.add_argument("--per_meta", type=int, default=0)
    ap.add_argument("--pages", type=int, default=2); ap.add_argument("--scan_frac", type=float, default=0.35)
    ap.add_argument("--procs", type=int, default=12); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.scan_out, exist_ok=True)
    rng = random.Random(a.seed)
    items = []
    for m in a.metas:
        t = pq.read_table(m, columns=["url", "file_path", "offset"]).to_pylist()
        rng.shuffle(t)
        take = t[:a.per_meta] if a.per_meta else t
        items += [(r["url"], r["file_path"], r["offset"], a.out, a.scan_out, a.pages, a.scan_frac) for r in take]
    if a.pdf_list:
        paths = [l.strip() for l in open(a.pdf_list) if l.strip()]
        rng.shuffle(paths)
        items += [("local:" + os.path.splitext(os.path.basename(q))[0][:24], q, None, a.out, a.scan_out, a.pages, a.scan_frac)
                  for q in paths[:a.docs]]
    rng.shuffle(items)
    items = items[:a.docs]
    tot = {}
    with Pool(a.procs, initializer=init, initargs=(a.seed,)) as pool, \
            open(os.path.join(a.out, "pages.jsonl"), "a") as f, open(os.path.join(a.scan_out, "pages.jsonl"), "a") as fs:
        for i, (rows, scans, st) in enumerate(pool.imap_unordered(process, items), 1):
            for r in rows:
                f.write(json.dumps(r) + "\n")
            for r in scans:
                fs.write(json.dumps(r) + "\n")
            for k, v in st.items():
                tot[k] = tot.get(k, 0) + v
            if i % 100 == 0 or i == len(items):
                print(f"{i}/{len(items)} docs", tot, flush=True)
    print("PRINTPAGESDONE", tot, flush=True)


if __name__ == "__main__":
    main()
