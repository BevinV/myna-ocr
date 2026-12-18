"""Where a page's time goes: every component of the pipeline wrapped with a timer, on a sample of
OmniParseBench pages, same conditions as the speed runs (PROCS processes x 1 thread).

    python -m tools.time_breakdown MODELS OUT.jsonl [--every 6] [--procs 8]
Prints mean ms per page for each component, overall and by page source (text / ocr / hybrid).
"""
import argparse
import json
import multiprocessing as mp
import time
from collections import defaultdict
from pathlib import Path

_CONV = None
_ACC = defaultdict(float)


def _timed(fn, key):
    def w(*a, **k):
        t0 = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            _ACC[key] += 1000 * (time.perf_counter() - t0)
    return w


class _TimedModel:
    """A model object (detector, recognizer) whose calls are timed under `key`; every other attribute is the
    wrapped object's own (the pipeline also calls e.g. rec.line_geometry).  count: also tally the recognizer's
    lines and crop width (thousands of pixels)."""

    def __init__(self, obj, key, count=False):
        self._obj, self._key, self._count = obj, key, count

    def __call__(self, crops, *a, **k):
        if self._count:
            _ACC["rec_lines"] += len(crops)
            _ACC["rec_px"] += sum(int(getattr(c, "shape", (0, 0))[-1]) for c in crops) / 1000.0
        t0 = time.perf_counter()
        try:
            return self._obj(crops, *a, **k)
        finally:
            _ACC[self._key] += 1000 * (time.perf_counter() - t0)

    def __getattr__(self, name):
        return getattr(self._obj, name)


def init(models):
    global _CONV
    from myna_ocr import pipeline as P
    from myna_ocr import layout as L
    _CONV = P.Converter(models, threads=1)
    c = _CONV
    c.det = _TimedModel(c.det, "det")
    c.rec = _TimedModel(c.rec, "rec", count=True)
    c.orient = _timed(c.orient, "orient")
    if c.structure is not None:
        c.structure.blocks = _timed(c.structure.blocks, "layout_net")
        c.structure.table_html = _timed(c.structure.table_html, "table_net")
    if c.math is not None:
        c.math.read = _timed(c.math.read, "math")
    P.find_rules = _timed(P.find_rules, "rules")
    P.text_segments = _timed(P.text_segments, "textlines")
    P.text_words = _timed(P.text_words, "textlines")
    L.order_blocks = _timed(L.order_blocks, "order")
    P.page_html = _timed(P.page_html, "html")
    P.load_page = _timed(P.load_page, "pdf_load")   # pipeline imports load_page into its own namespace


def run(item):
    page_id, path = item
    _ACC.clear()
    t0 = time.perf_counter()
    try:
        _, page = next(_CONV.convert(path, max_pages=1))
        src = page.source
    except Exception as e:  # noqa: BLE001
        src = f"error: {e}"[:80]
    tot = 1000 * (time.perf_counter() - t0)
    return {"page_id": page_id, "source": src, "total": tot, **dict(_ACC)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models"); ap.add_argument("out")
    ap.add_argument("--every", type=int, default=6); ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    from omni_parse_bench import data
    root, pages = data.read_manifest(data.DEFAULT_DATASET)
    items = [(p.page_id, str(Path(root, p.doc_path))) for p in pages][:: a.every]
    with mp.get_context("spawn").Pool(a.procs, initializer=init, initargs=(a.models,)) as pool:
        rows = list(pool.imap_unordered(run, items, chunksize=2))
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    keys = ["total", "pdf_load", "textlines", "det", "rec", "rules", "layout_net", "table_net", "math", "order", "html"]
    extra = ["orient", "rec_lines", "rec_px"]
    groups = {"all": rows}
    for r in rows:
        groups.setdefault(r["source"].split(":")[0], []).append(r)
    print(f"{'':10s}" + "".join(f"{k:>11s}" for k in keys + ["other"]))
    for g, rs in groups.items():
        n = len(rs)
        m = {k: sum(r.get(k, 0.0) for r in rs) / n for k in keys}
        other = m["total"] - sum(m[k] for k in keys[1:])
        print(f"{g:7s}{n:4d}" + "".join(f"{m[k]:11.0f}" for k in keys) + f"{other:11.0f}"
              + " | " + " ".join(f"{k} {sum(r.get(k, 0.0) for r in rs) / n:.0f}" for k in extra))


if __name__ == "__main__":
    main()
