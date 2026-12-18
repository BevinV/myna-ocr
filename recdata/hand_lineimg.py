"""Real handwriting training lines from line-image datasets (Teklia's Hugging Face uploads of NorHand v3,
Belfort and POPP; only the repositories in ALLOWED are accepted, see DATA.md for their licences): each line
image is cut with
myna_ocr.crop along a level centre line through its ink band; H = the band's height (rows holding
most of the ink, BAND of the ink mass), like the polygon lines in hand_lines.py.

    python -m recdata.hand_lineimg REPO_ID OUT_DIR --split train [--name norhand] [--procs 8]
"""
import argparse
import io
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

# The line sets this builder is cleared for.  Others on the Hub in the same format (e.g. IAM, RIMES) carry
# research-only or unclear licences and are refused rather than silently mixed into training data.
ALLOWED = ("Teklia/NorHand-v3-line", "Teklia/Belfort-line", "Teklia/POPP-line")
BAND = (0.04, 0.96)
TASK = 400


def cut(gray):
    from myna_ocr.crop import crop_line
    ink = 255.0 - gray.astype(np.float32)
    ink -= np.percentile(ink, 50)
    prof = np.clip(ink, 0, None).sum(1)
    if prof.sum() <= 0:
        return None
    c = np.cumsum(prof) / prof.sum()
    y0, y1 = int(np.searchsorted(c, BAND[0])), int(np.searchsorted(c, BAND[1]))
    H = float(max(y1 - y0 + 1, 6))
    cy = (y0 + y1) / 2.0
    W = gray.shape[1]
    return crop_line(gray, np.array([[0, cy], [W - 1, cy]], np.float32), H), H


def work(task):
    from PIL import Image
    import pyarrow.parquet as pq
    from myna_ocr.labels import label_norm, to_classes
    path, name, k, rg, out = task
    tb = pq.ParquetFile(path).read_row_group(rg).to_pylist()   # one row group per task: workers never hold the whole table
    idx = Path(out, f"{name}_{k}.jsonl")
    n = 0
    with open(Path(out, f"{name}_{k}.bin"), "wb") as fb, open(str(idx) + ".part", "w") as fi:
        off = 0
        for r in tb:
            text = (r.get("text") or "").strip()
            im = r.get("image")
            if not text or not im:
                continue
            b = im.get("bytes") if isinstance(im, dict) else im
            gray = np.array(Image.open(io.BytesIO(b)).convert("L"))
            res = cut(gray)
            if res is None:
                continue
            crop, H = res
            crop = np.round(crop * 255).astype(np.uint8)
            fb.write(crop.tobytes())
            t = label_norm(text)
            fi.write(json.dumps({"off": off, "w": int(crop.shape[1]), "text": t, "vis": to_classes(t), "src": name,
                                 "H": round(H, 1)}, ensure_ascii=False) + "\n")
            off += crop.size
            n += 1
    os.replace(str(idx) + ".part", idx)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo"); ap.add_argument("out")
    ap.add_argument("--split", default="train"); ap.add_argument("--name", default="")
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    if a.repo not in ALLOWED:
        raise SystemExit(f"{a.repo} is not an allowed source (licence not cleared); allowed: {', '.join(ALLOWED)}")
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    path = hf_hub_download(a.repo, f"data/{a.split}.parquet", repo_type="dataset")
    md = pq.ParquetFile(path).metadata
    n = md.num_rows
    name = a.name or a.repo.split("/")[-1].lower()
    os.makedirs(a.out, exist_ok=True)
    tasks = [(path, name, k, k, a.out) for k in range(md.num_row_groups)]
    print(f"{name} {a.split}: {n} rows in {md.num_row_groups} row groups", flush=True)
    with mp.get_context("spawn").Pool(a.procs) as pool:
        tot = sum(pool.imap_unordered(work, tasks))
    print(f"{name} {a.split}: {tot} of {n} lines", flush=True)


if __name__ == "__main__":
    main()
