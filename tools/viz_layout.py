"""Draw myna_ocr's layout on OmniParseBench pages: segments (thin grey), blocks (coloured by label, with label text).

    python -m tools.viz_layout MODELS OUTDIR PAGE_ID [PAGE_ID ...]
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

COL = {"text": (0, 120, 255), "table": (230, 0, 0), "heading": (0, 170, 0), "page_furniture": (160, 0, 200),
       "list": (255, 140, 0), "caption": (0, 170, 170), "footnote": (120, 80, 0), "equation": (255, 0, 180),
       "figure": (90, 90, 90)}


def main():
    ap = argparse.ArgumentParser(description="Draw myna_ocr's layout (segments, blocks) on OmniParseBench pages")
    ap.add_argument("models"); ap.add_argument("outdir"); ap.add_argument("page_ids", nargs="+", metavar="PAGE_ID")
    a = ap.parse_args()
    from omni_parse_bench import data
    from myna_ocr.pipeline import Converter
    models, out, ids = a.models, Path(a.outdir), set(a.page_ids)
    out.mkdir(parents=True, exist_ok=True)
    root, pages = data.read_manifest(data.DEFAULT_DATASET)
    conv = Converter(models, threads=4)
    for p in pages:
        if p.page_id not in ids:
            continue
        _, page = next(conv.convert(str(Path(root, p.doc_path)), max_pages=1))
        path = str(Path(root, p.doc_path))
        W, H = int(page.width), int(page.height)
        if path.lower().endswith(".pdf"):
            import pypdfium2 as pdfium
            from myna_ocr.pdfpage import load_page
            g = load_page(pdfium.PdfDocument(path), 0).gray
        else:
            g = np.array(Image.open(path).convert("L"))
        im = Image.fromarray(np.ascontiguousarray(g)).convert("RGB")
        if im.size != (W, H):
            im = im.resize((W, H))
        d = ImageDraw.Draw(im)
        for s in page.segs:
            d.rectangle([float(v) for v in s.box[:4]], outline=(170, 170, 170))
        from myna_ocr.rules import find_rules
        sb = np.array([sg.box[:4] for sg in page.segs], np.float32).reshape(-1, 4)
        unit = float(np.median(sb[:, 3] - sb[:, 1])) if len(sb) else 20.0
        hr, vr = find_rules(np.ascontiguousarray(g), unit, sb)
        for r in list(hr) + list(vr):
            d.rectangle([float(v) for v in r], outline=(255, 0, 255), width=4)
        print("rules", len(hr), len(vr))
        for b in page.blocks:
            c = COL.get(b.label, (0, 0, 0))
            d.rectangle([float(v) for v in b.box[:4]], outline=c, width=3)
            d.text((float(b.box[0]) + 2, float(b.box[1]) - 11), b.label, fill=c)
        im.save(out / f"{p.page_id}.png")
        print(p.page_id, page.source, len(page.segs), "segs", len(page.blocks), "blocks", flush=True)


if __name__ == "__main__":
    main()
