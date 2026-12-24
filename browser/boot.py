import json, os, time
os.environ["MYNA_NO_NATIVE"] = "1"      # the C helpers are not built for browsers; the Python versions give the same output

# numpy indexes are 32-bit in a browser: textlines.py must use the platform's index type (in the package after 1.1.0)
import importlib.util
p = os.path.join(os.path.dirname(importlib.util.find_spec("myna_ocr").origin), "textlines.py")
s = open(p).read()
for a, b in (("in pend], np.int64)", "in pend], np.intp)"), ("for i in c), np.int64,", "for i in c), np.intp,"),
             ("st = np.zeros(len(pend), np.int64)", "st = np.zeros(len(pend), np.intp)")):
    s = s.replace(a, b)
open(p, "w").write(s)
# empty stand-ins: the package looks for these names, shim/marisa_trie.py reads the sorted lists beside them
for f in ("lexicon_L.lx.marisa", "lexicon_L.lx.common150000.marisa", "lexicon_W.marisa"):
    open("/m/" + f, "w").close()

import cv2, js, numpy as np, pypdfium2 as pdfium
from pyodide.ffi import run_sync, to_js
from myna_ocr import Converter, pipeline
from myna_ocr.cli import _page_images
from myna_ocr.export import page_json
from myna_ocr.markdown import html_to_markdown

C = Converter("/m", threads=1)
STOP = []


def picture(path, i):
    """Page i as the pipeline sees it, as JPEG bytes at most 1800 pixels high."""
    if pipeline.is_pdf(path):
        pdf = pdfium.PdfDocument(path); page = pdf[i]
        w, h = page.get_size()
        bmp = page.render(scale=min(1800 / max(h, 1), 1800 / max(w, 1), pipeline.DPI / 72), draw_annots=True)
        g = np.array(bmp.to_numpy(), copy=True); bmp.close(); page.close(); pdf.close()
    else:
        for k, g in enumerate(_page_images(path, pipeline.DPI, i + 1)):
            if k == i: break
    s = 1800 / max(g.shape[:2])
    if s < 1: g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]


def count(path):
    if pipeline.is_pdf(path):
        pdf = pdfium.PdfDocument(path); n = len(pdf); pdf.close(); return n
    return len(pipeline._tiff_frames(path) or [0])


def read(path, maxp):
    STOP.clear(); total = count(path); t = time.perf_counter()
    for i, (_, p) in enumerate(C.convert(path, max_pages=maxp)):
        ms = (time.perf_counter() - t) * 1000
        d = page_json(p, i); d["markdown"] = html_to_markdown(p.html)
        js.pageDone(json.dumps(d, ensure_ascii=False), to_js(picture(path, i).reshape(-1)), ms, total)
        run_sync(js.nap())          # lets a Stop message in
        if STOP: break
        t = time.perf_counter()
