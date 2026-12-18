"""Real handwriting training lines from page images with line / word polygons (COCO style):
  ai-forever Peter (line polygons, text in attributes.translation)
  ai-forever school_notebooks_EN / _RU (word polygons; words of one line share a group_id)
Each line is cut with myna_ocr.crop along its own centre: the line polygon (or the union of its words'
polygons) is rasterised, per column its top and bottom give the centre line (smoothed) and H (the
median column height x H_FRAC, matching the print lines' font box, which is a little shorter than
the ink of loops and flourishes).

    python -m recdata.hand_lines SNAPSHOT_DIR OUT_DIR --split train [--kind peter|notebooks] [--procs 12]
-> OUT_DIR/<name>_<k>.bin / .jsonl (as synth_lines)
"""
import argparse
import ast
import json
import math
import multiprocessing as mp
import os
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

H_FRAC = {"peter": 0.85, "notebooks": 1.0}   # line polygons include flourishes; word polygons hug the ink
TASK = 10   # images per task


def parse(v):
    return ast.literal_eval(v) if isinstance(v, str) else v


def lines_of(ann, kind):
    """-> {image_id: [(polygons [[x, y, ...], ...], text)]}"""
    out = defaultdict(list)
    if kind == "peter":
        for a in ann["annotations"]:
            t = parse(a.get("attributes", "{}")).get("translation", "")
            if t and t.strip():
                out[str(a["image_id"])].append((parse(a["segmentation"]), t.strip()))
    else:
        groups = defaultdict(list)
        for a in ann["annotations"]:
            if str(a["category_id"]) not in ("0", "1", "2"):   # words (pupil text and comments)
                continue
            t = parse(a.get("attributes", "{}")).get("translation", "")
            if not t or not t.strip() or "group_id" not in a:
                continue
            seg = parse(a["segmentation"])
            xs = [p for poly in seg for p in poly[0::2]]
            groups[(str(a["image_id"]), str(a["group_id"]))].append((min(xs) + max(xs), seg, t.strip()))
        for (im, _), ws in groups.items():
            ws.sort(key=lambda w: w[0])
            out[im].append(([p for _, seg, _ in ws for p in seg], " ".join(t for _, _, t in ws)))
    return out


def cut(gray, polys, frac=0.85):
    import cv2
    from myna_ocr.crop import crop_line
    pts = [np.array(p, np.float32).reshape(-1, 2) for p in polys if len(p) >= 6]
    if not pts:
        return None
    allp = np.concatenate(pts)
    x0, y0 = np.floor(allp.min(0)).astype(int)
    x1, y1 = np.ceil(allp.max(0)).astype(int)
    if x1 - x0 < 8 or y1 - y0 < 4:
        return None
    m = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
    for p in pts:
        cv2.fillPoly(m, [np.round(p - [x0, y0]).astype(np.int32)], 1)
    cols = np.nonzero(m.any(0))[0]
    if len(cols) < 8:
        return None
    top = np.array([np.argmax(m[:, c]) for c in cols], np.float32)
    bot = np.array([m.shape[0] - 1 - np.argmax(m[::-1, c]) for c in cols], np.float32)
    H = float(np.median(bot - top + 1)) * frac
    if H < 6:
        return None
    mid = (top + bot) / 2
    k = max(3, int(H) | 1)                                 # smooth the centre over ~one line height
    mid = np.convolve(np.pad(mid, k // 2, mode="edge"), np.ones(k) / k, mode="valid")
    step = max(4, int(H / 2))
    sel = list(range(0, len(cols), step)) + [len(cols) - 1]
    centre = np.stack([cols[sel] + x0, mid[sel] + y0], 1).astype(np.float32)
    return crop_line(gray, centre, H), H


def work(task):
    import cv2
    from myna_ocr.labels import label_norm, to_classes
    name, zpath, k, items, out, frac = task
    n = 0
    idx = Path(out, f"{name}_{k}.jsonl")
    z = zipfile.ZipFile(zpath)
    names = {os.path.basename(x): x for x in z.namelist()}
    with open(Path(out, f"{name}_{k}.bin"), "wb") as fb, open(str(idx) + ".part", "w") as fi:
        off = 0
        for fname, lines in items:
            if fname not in names:
                continue
            gray = cv2.imdecode(np.frombuffer(z.read(names[fname]), np.uint8), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue
            for polys, text in lines:
                r = cut(gray, polys, frac)
                if r is None:
                    continue
                c, H = r
                c = np.round(c * 255).astype(np.uint8)
                fb.write(c.tobytes())
                t = label_norm(text)
                fi.write(json.dumps({"off": off, "w": int(c.shape[1]), "text": t, "vis": to_classes(t), "src": name,
                                     "page": fname, "H": round(H, 1)}, ensure_ascii=False) + "\n")
                off += c.size
                n += 1
    os.replace(str(idx) + ".part", idx)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("snap"); ap.add_argument("out")
    ap.add_argument("--split", default="train"); ap.add_argument("--kind", default="peter")
    ap.add_argument("--name", default=""); ap.add_argument("--procs", type=int, default=12)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ann = json.load(open(os.path.join(a.snap, f"annotations_{a.split}.json")))
    files = {str(im["id"]): im["file_name"] for im in ann["images"]}
    by = lines_of(ann, a.kind)
    items = [(files[i], v) for i, v in by.items() if i in files]
    name = a.name or f"{a.kind}_{a.split}"
    zpath = os.path.join(a.snap, "images.zip")
    tasks = [(name, zpath, k, items[k * TASK:(k + 1) * TASK], a.out, H_FRAC[a.kind]) for k in range(math.ceil(len(items) / TASK))]
    with mp.get_context("spawn").Pool(a.procs) as pool:
        tot = sum(pool.imap_unordered(work, tasks))
    print(f"{name}: {tot} lines from {len(items)} pages", flush=True)


if __name__ == "__main__":
    main()
