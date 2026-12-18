"""Char boxes land on ink: for OmniParseBench PDF pages, the share of visible non-space characters whose glyph
box holds dark pixels; by suite, with rotated pages listed.

    python -m tools.check_pdfpage N_PAGES"""
import argparse, collections, random, time
from pathlib import Path
import numpy as np


def main():
    ap = argparse.ArgumentParser(description="Share of PDF char boxes that land on ink (OmniParseBench pages)")
    ap.add_argument("n_pages", type=int)
    n = ap.parse_args().n_pages
    import pypdfium2 as pdfium
    from omni_parse_bench import data

    from myna_ocr.pdfpage import load_page
    root, pages = data.read_manifest(data.DEFAULT_DATASET)
    pages = [p for p in pages if str(p.doc_path).endswith(".pdf")]
    random.Random(0).shuffle(pages)
    stat = collections.defaultdict(lambda: [0, 0, 0])
    rot = []
    t_all = 0.0
    for p in pages[:n]:
        t = time.perf_counter()
        pdf = pdfium.PdfDocument(str(Path(root, p.doc_path)))
        pg = load_page(pdf, 0)
        pdf.close()
        t_all += time.perf_counter() - t
        ch = pg.chars
        ok = tot = 0
        for i, c in enumerate(ch.text):
            if c.isspace() or ch.generated[i] or ch.invisible[i]:
                continue
            x0, y0, x1, y1 = ch.tight[i]
            x0, y0 = max(int(x0) - 1, 0), max(int(y0) - 1, 0)
            x1, y1 = min(int(np.ceil(x1)) + 1, pg.gray.shape[1]), min(int(np.ceil(y1)) + 1, pg.gray.shape[0])
            if x1 <= x0 or y1 <= y0:
                continue
            tot += 1
            ok += pg.gray[y0:y1, x0:x1].min() < 160
        s = stat[p.suite]
        s[0] += ok; s[1] += tot; s[2] += 1
        if pg.rotation or (tot and ok / tot < 0.8):
            rot.append((p.page_id, pg.rotation, ok, tot, round(pg.image_area, 2), int(ch.invisible.sum())))
    for k, (ok, tot, np_) in sorted(stat.items()):
        print(f"{k:22s} pages {np_:3d} chars {tot:7d} on ink {100 * ok / max(tot, 1):5.1f}%")
    print("rotated or low pages:")
    for r in rot[:30]: print("  ", r)
    print(f"{t_all / n * 1000:.0f} ms per page (load+render+chars)")


if __name__ == "__main__":
    main()
