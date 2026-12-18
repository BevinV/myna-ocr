"""Crop + recognizer against the text layer on OmniParseBench PDF pages: text-layer segments (level lines,
quarter 0) cropped with crop_box, read by the recognizer, CER against the segment text.

    python -m tools.check_rec MODELS N_PAGES SUITE[,SUITE ...] [latin]
MODELS: a model folder holding rec.onnx and meta.json.  "latin": score Latin-only lines only."""
import argparse, random, time, unicodedata
from pathlib import Path
from train.common import edit_distance as ed


def main():
    ap = argparse.ArgumentParser(description="Crop + recognizer CER against the PDF text layer (OmniParseBench pages)")
    ap.add_argument("models", help="model folder holding rec.onnx and meta.json"); ap.add_argument("n_pages", type=int)
    ap.add_argument("suites", help="SUITE[,SUITE ...]")
    ap.add_argument("latin", nargs="?", choices=["latin"], help='"latin": score Latin-only lines only')
    a = ap.parse_args()
    M, n, suites = Path(a.models), a.n_pages, set(a.suites.split(","))
    LATIN = a.latin == "latin"
    import pypdfium2 as pdfium
    from omni_parse_bench import data

    from myna_ocr.crop import crop_box
    from myna_ocr.pdfpage import load_page
    from myna_ocr.recognize import Recognizer
    from myna_ocr.textlines import segments, words
    rec = Recognizer(str(M / "rec.onnx"), str(M / "meta.json"), threads=4)
    root, pages = data.read_manifest(data.DEFAULT_DATASET)
    pages = [p for p in pages if p.suite in suites and str(p.doc_path).endswith(".pdf")]
    random.Random(1).shuffle(pages)
    E = N = lines = 0; t_rec = 0.0; worst = []
    for p in pages[:n]:
        pdf = pdfium.PdfDocument(str(Path(root, p.doc_path))); pg = load_page(pdf, 0); pdf.close()
        ss = [s for s in segments(words(pg.chars)) if s.quarter == 0 and len(s.text) >= 2]
        if not ss: continue
        crops = [crop_box(pg.gray, s.box) for s in ss]
        t = time.perf_counter(); out = rec(crops); t_rec += time.perf_counter() - t
        for s, (txt, cf) in zip(ss, out):
            gt = unicodedata.normalize("NFKC", s.text); pr = unicodedata.normalize("NFKC", txt)
            if LATIN and any(c.isalpha() and not ("LATIN" in unicodedata.name(c, "")) for c in gt):
                continue
            e = ed(pr, gt); E += e; N += len(gt); lines += 1
            if e: worst.append((e / max(len(gt), 1), gt[:60], pr[:60]))
    print(f"{lines} lines, CER {100 * E / max(N, 1):.2f}%  rec {1000 * t_rec / max(lines, 1):.2f} ms/line")
    worst.sort(reverse=True)
    for w in worst[:12]: print(f"  {w[0]:.2f} | {w[1]!r} | {w[2]!r}")


if __name__ == "__main__":
    main()
