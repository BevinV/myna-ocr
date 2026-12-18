"""OmniParseBench predictions from myna_ocr (needs the `bench` extra: pip install -e .[bench]).

    python -m tools.run_opb MODELS OUT [--procs 8] [--limit N] [--suites a,b] [--pages LIST]
    opb grade OUT --unsupported

Per page: Converter.convert on the page file (200 DPI), html = the page's HTML, blocks = each block's
label and box divided by the page's size (the page as rendered, i.e. as displayed), and its text.
Writes OUT/predictions/<page_id>.json and OUT/pages.jsonl (per page: ms, source).
"""
import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

_CONV = None


def init(models):
    global _CONV
    from myna_ocr.pipeline import Converter
    _CONV = Converter(models, threads=1)


def run_page(item):
    from myna_ocr.render import block_text
    page_id, path, outputs, out = item
    t0 = time.perf_counter()
    try:
        _, page = next(_CONV.convert(str(path), max_pages=1))
        ms = 1000 * (time.perf_counter() - t0)
        pred = {}
        if "html" in outputs:
            pred["html"] = page.html
        if "blocks" in outputs:
            W, H = page.width, page.height
            nb = lambda box: [min(1.0, max(0.0, float(v) / n)) for v, n in zip(box, (W, H, W, H))]   # noqa: E731
            pred["blocks"] = [{"label": b.label, "bbox": nb(b.box), "text": " ".join(block_text(page, b.segs).split())}
                              for b in page.blocks]
            # 11-29: nested blocks: a segment WordGraph itself labels a heading, inside a table block (a form's section
            # heading row), is also given as a heading block of its own (the table block keeps it too)
            for b in page.blocks:
                if b.label == "table" and len(b.segs) > 1:
                    for s in b.segs:
                        if getattr(page.segs[s], "wg", None) == "heading":
                            pred["blocks"].append({"label": "heading", "bbox": nb(page.segs[s].box[:4]),
                                                   "text": " ".join(page.segs[s].text.split())})
        source = page.source
    except Exception as e:  # noqa: BLE001  a failed page fails its tests
        ms, pred, source = 1000 * (time.perf_counter() - t0), {k: None for k in outputs}, f"error: {type(e).__name__}: {e}"[:200]
    Path(out, "predictions", f"{page_id}.json").write_text(json.dumps(pred, ensure_ascii=False))
    return {"page_id": page_id, "ms": round(ms, 1), "source": source}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models"); ap.add_argument("out")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--suites", default="")
    ap.add_argument("--pages", default="", help="file with one page_id per line: only these")
    a = ap.parse_args()
    from omni_parse_bench import data
    root, pages = data.read_manifest(data.DEFAULT_DATASET)
    if a.suites:
        pages = [p for p in pages if p.suite in set(a.suites.split(","))]
    if a.pages:
        keep = {l.strip() for l in open(a.pages) if l.strip()}
        pages = [p for p in pages if p.page_id in keep]
    pages = pages[: a.limit or None]
    Path(a.out, "predictions").mkdir(parents=True, exist_ok=True)
    items = [(p.page_id, str(Path(root, p.doc_path)), p.outputs, a.out) for p in pages]
    t0, rows = time.time(), []
    with mp.get_context("spawn").Pool(a.procs, initializer=init, initargs=(a.models,)) as pool:
        for k, r in enumerate(pool.imap_unordered(run_page, items, chunksize=4), 1):
            rows.append(r)
            if k % 200 == 0:
                print(f"{k}/{len(items)} pages, {time.time() - t0:.0f} s", flush=True)
    with open(Path(a.out, "pages.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    ms = sorted(r["ms"] for r in rows)
    err = [r for r in rows if r["source"].startswith("error")]
    print(f"{len(rows)} pages, {len(err)} errors, median {ms[len(ms) // 2]:.0f} ms/page (1 thread), "
          f"{time.time() - t0:.0f} s", flush=True)
    for r in err[:10]:
        print("  ", r["page_id"], r["source"])


if __name__ == "__main__":
    main()
