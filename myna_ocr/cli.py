"""myna_ocr command line: read PDFs and images; write HTML, JSON with boxes, overlay images and a searchable PDF.

    python -m myna_ocr.cli INPUT [INPUT ...] --models DIR [--out DIR] [--json] [--html] [--overlay] [--pdf]
                         [--pages N] [--threads 4] [--dpi 300]

With none of --json / --html / --overlay / --pdf given, all four are written:
  OUT/<name>.json            pages -> blocks (label, box, order, text, table HTML) -> lines -> words, boxes in px / 0..1 / pt
  OUT/<name>.html            the reading-order HTML
  OUT/<name>.p<k>.png        overlay of page k: blocks by label, lines grey
  OUT/<name>.searchable.pdf  page images with the recognised text as an invisible, selectable layer
Inputs that share a file name get a numeric suffix (<name>-2, ...).  An input that cannot be read is reported and
skipped; the exit code is then 1.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pypdfium2 as pdfium

from . import pipeline
from .export import SearchablePDF, overlay, page_json
from .pdfpage import MAX_PIXELS


def _page_images(path: str, dpi: float, n: int):
    """The pages as gray images, one at a time, in order; the first n (0: all).  PDF pages are rendered as the
    pipeline renders them (dpi, capped at MAX_PIXELS, annotations drawn); images are read as the pipeline reads them."""
    if pipeline.is_pdf(path):
        pdf = pdfium.PdfDocument(path)
        try:
            for i in range(len(pdf) if not n else min(n, len(pdf))):
                page = pdf[i]
                w_pt, h_pt = page.get_size()
                scale = min(dpi / 72.0, math.sqrt(MAX_PIXELS / max(w_pt * h_pt, 1.0)))
                bmp = page.render(scale=scale, grayscale=True, draw_annots=True)
                g = np.array(bmp.to_numpy(), copy=True)
                bmp.close()
                page.close()
                yield g[..., 0] if g.ndim == 3 else g
        finally:
            pdf.close()
    else:
        frames = pipeline._tiff_frames(path) or [pipeline.read_image(path)]
        yield from (frames[:n] if n else frames)


def _convert_one(conv, path: str, a, out: Path, name: str) -> int:
    """Convert one input and write its outputs as OUT/<name>.*; returns the number of pages."""
    pages = [p for _, p in conv.convert(path, max_pages=a.pages, script=a.script, text_type=a.text_type,
                                        regions=a.regions)]
    for p in pages:   # an image that declares no resolution: --dpi
        if not p.dpi and a.dpi:
            p.dpi = a.dpi
    if a.json:
        doc = {"file": str(path), "pages": [page_json(p, k) for k, p in enumerate(pages)]}
        (out / f"{name}.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    if a.html:
        (out / f"{name}.html").write_text("\n".join(p.html for p in pages), encoding="utf-8")
    if a.md:
        (out / f"{name}.md").write_text("\n".join(p.markdown for p in pages), encoding="utf-8")
    if a.overlay or a.pdf:
        for old in out.glob(f"{name}.p*.png"):   # overlays of an earlier run with more pages
            if old.name[len(name) + 2:-4].isdigit():
                old.unlink()
        w = SearchablePDF() if a.pdf else None
        for k, (p, g) in enumerate(zip(pages, _page_images(path, pipeline.DPI, a.pages))):
            if a.overlay:
                cv2.imwrite(str(out / f"{name}.p{k + 1}.png"), cv2.cvtColor(overlay(p, g), cv2.COLOR_RGB2BGR))
            if w is not None:
                w.add(g, p)
        if w is not None:
            w.save(str(out / f"{name}.searchable.pdf"))
    return len(pages)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="myna-ocr", description="Convert PDFs and images to HTML, JSON with boxes, "
                                 "overlay images and searchable PDFs.")
    ap.add_argument("inputs", nargs="+", help="PDF or image files (the type is read from the file's bytes)")
    ap.add_argument("--models", required=True, help="folder with the models (det.onnx, recognizer, ...)")
    ap.add_argument("--out", default=".", help="output folder (created if missing; default: the current folder)")
    ap.add_argument("--json", action="store_true", help="write <name>.json: blocks, lines and words with boxes")
    ap.add_argument("--html", action="store_true", help="write <name>.html: the reading-order HTML")
    ap.add_argument("--md", action="store_true", help="write <name>.md: the reading-order Markdown (tables stay HTML)")
    ap.add_argument("--overlay", action="store_true", help="write <name>.p<k>.png: each page with its blocks and lines drawn")
    ap.add_argument("--pdf", action="store_true", help="write <name>.searchable.pdf: page images with invisible text")
    ap.add_argument("--pages", type=int, default=0, help="first N pages only (0: all)")
    ap.add_argument("--script", default="auto", help="script of the text read from images: auto (default), latin, "
                    "cyrillic, greek, cjk, chinese, japanese, korean, devanagari, tamil, arabic, hebrew, thai, khmer, ... "
                    "(every line is read as that script; a PDF's own text layer is kept as it is)")
    ap.add_argument("--regions", default=None, help="JSON file of per-box instructions in the --json output's pixel frame: "
                    "script / text_type hints, ignore boxes, add boxes (read on their own); see myna_ocr/regions.py")
    ap.add_argument("--text-type", default="auto", choices=("auto", "printed", "handwritten"),
                    help="auto (default); printed: never use the handwriting reader; handwritten: read every Latin line "
                    "with it")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads per model (default 4)")
    ap.add_argument("--dpi", type=float, default=0, help="resolution of image inputs that declare none, for the "
                    "point sizes in JSON and the searchable PDF (default 200; PDFs always use their real size)")
    a = ap.parse_args(argv)
    if a.pages < 0 or a.dpi < 0 or a.threads < 1:
        ap.error("--pages and --dpi must be >= 0 and --threads >= 1")
    if not (Path(a.models) / "det.onnx").is_file():
        ap.error(f"--models {a.models}: not a model folder (no det.onnx)")
    if not (a.json or a.html or a.md or a.overlay or a.pdf):
        a.json = a.html = a.md = a.overlay = a.pdf = True
    conv = pipeline.Converter(a.models, threads=a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    failed = 0
    used: dict[str, int] = {}
    for path in a.inputs:
        stem = Path(path).stem
        used[stem] = used.get(stem, 0) + 1
        name = stem if used[stem] == 1 else f"{stem}-{used[stem]}"
        try:
            n = _convert_one(conv, path, a, out, name)
        except Exception as e:  # noqa: BLE001  one bad input must not stop the batch
            failed += 1
            msg = str(e) or type(e).__name__
            print(msg if path in msg else f"{path}: {msg}", file=sys.stderr)
            continue
        print(f"{path}: {n} pages -> {out}", file=sys.stderr)
    if failed:
        print(f"{failed} of {len(a.inputs)} inputs failed", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
