"""Wikisource pages (wikisource.py fetch) -> labelled real line crops.

Each page: our detector finds the lines, our recognizer reads each one (crops cut exactly as at
inference: Recognizer.line_geometry + crop_line_geo).  Each read is located in the page's proofread
transcription (best partial match); the span's ends are moved to word boundaries when that brings it
closer to the read (a hyphenated word split over two lines stays split, with its "-").  A line is kept
when the span is long enough and close to the read (CER <= MAX_CER) — the LABEL is the proofread span,
so the reader's slips are corrected, and lines that do not match their text (running heads, page
numbers, footnotes, figures, wrong reading order) are dropped.

    python -m recdata.wikisource_align MODELS PAGES_DIR OUT_DIR [--procs 4] [--max_cer 0.25]
PAGES_DIR: wikisource/<lang> (*.json + *.jpg).  -> OUT_DIR/ws_<lang>_<run>_<k>.bin / .jsonl (as real_lines:
off, w, text, vis, src, page, plus read = our read, cer = its distance to the label).
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

TASK = 40
MIN_LEN = 8
_R = {}


def init(models):
    from myna_ocr.pipeline import limit_threads
    limit_threads(1)
    from myna_ocr.detect import Detector
    from myna_ocr.recognize import Recognizer
    _R["det"] = Detector(str(Path(models, "det.onnx")), 1)
    g = os.environ.get("MYNA_WS_REC", "")   # "W": read with the world-script recognizer (rec_W.onnx, meta_W.json; Indic visual order)
    _R["rec"] = Recognizer(str(Path(models, f"rec_{g}.onnx" if g else "rec.onnx")), str(Path(models, f"meta_{g}.json" if g else "meta.json")), 1)


def locate(read, text):
    """Best span of text for read -> (start, end, cer) or None."""
    from rapidfuzz import fuzz
    from rapidfuzz.distance import Levenshtein
    if len(read) < MIN_LEN:
        return None
    al = fuzz.partial_ratio_alignment(read, text, score_cutoff=60)
    if al is None:
        return None
    s0, e0 = al.dest_start, al.dest_end

    def ws_left(i):
        while i > 0 and not text[i - 1].isspace():
            i -= 1
        return i

    def ws_right(i):
        while i < len(text) and not text[i].isspace():
            i += 1
        return i
    starts = {s0, ws_left(s0), max(0, s0 - 1), min(len(text), s0 + 1)}
    ends = {e0, ws_right(e0), max(0, e0 - 1), min(len(text), e0 + 1)}
    best = None
    for s in starts:
        for e in ends:
            if e - s < MIN_LEN:
                continue
            lab = " ".join(text[s:e].split())
            cand = [lab]
            if read.endswith("-") and not lab.endswith("-"):
                cand.append(lab + "-")   # hyphen at the line end, joined in the transcription
            for c in cand:
                d = Levenshtein.distance(read, c) / max(len(c), 1)
                if best is None or d < best[2]:
                    best = (s, e, d, c)
    return best


def page_lines(js_path, max_cer):
    from PIL import Image
    from myna_ocr import crop as C
    from myna_ocr.labels import label_norm, to_classes
    meta = json.load(open(js_path))
    gray = np.array(Image.open(Path(js_path).with_name(meta["img"])).convert("L"))
    text = label_norm(meta["text"].replace("\n", " "))
    det, rec = _R["det"], _R["rec"]
    lines = det(gray)
    crops = [C.crop_line_geo(gray, *rec.line_geometry(ln.centre, ln.H))[0] for ln in lines]
    reads = rec(crops) if crops else []
    out, used, pool = [], [], []
    for li, (crop, (rd, conf, _)) in enumerate(zip(crops, reads)):
        rd = " ".join(rd.split())
        b = locate(rd, text)
        if b is None or b[2] > max_cer:   # kept for later relabelling (better model / neighbour anchors)
            pool.append((np.round(np.clip(crop, 0, 1) * 255).astype(np.uint8),
                         {"page": meta["title"], "idx": li, "box": [round(float(v), 1) for v in lines[li].box[:4]], "read": rd, "conf": round(float(np.mean(conf)) if np.size(conf) else 0.0, 4)}))
            continue
        s, e, d, lab = b
        if any(min(e, e2) - max(s, s2) > 0.5 * (e - s) for s2, e2 in used):   # one span, one line
            continue
        used.append((s, e))
        lab = label_norm(lab)
        out.append((np.round(np.clip(crop, 0, 1) * 255).astype(np.uint8),
                    {"text": lab, "vis": to_classes(lab), "src": "ws_" + meta["lang"], "page": meta["title"],
                     "read": rd, "cer": round(d, 3), "q": meta["quality"], "idx": li, "box": [round(float(v), 1) for v in lines[li].box[:4]], "span": [int(s), int(e)]}))
    return out, len(lines), pool, {"page": meta["title"], "lang": meta["lang"], "q": meta["quality"], "text": text,
                                   "n_lines": len(lines)}


def work(task):
    k, paths, out, lang, max_cer = task
    n = tot = 0
    idx = Path(out, f"ws_{lang}_{k}.jsonl")
    pdir = Path(out).parent / "ws_pool"
    pdir.mkdir(exist_ok=True)
    pidx = Path(pdir, f"pool_{lang}_{k}.jsonl")
    with open(Path(out, f"ws_{lang}_{k}.bin"), "wb") as fb, open(str(idx) + ".part", "w") as fi, \
            open(Path(pdir, f"pool_{lang}_{k}.bin"), "wb") as pb, open(str(pidx) + ".part", "w") as pi, \
            open(Path(pdir, f"pages_{lang}_{k}.jsonl"), "w") as pt:
        off = poff = 0
        for p in paths:
            try:
                lines, nl, pool, pmeta = page_lines(p, max_cer)
            except Exception as e:  # noqa: BLE001
                print("page failed", p, str(e)[:80], flush=True)
                continue
            tot += nl
            pt.write(json.dumps(pmeta, ensure_ascii=False) + "\n")
            for c, r in pool:
                pb.write(c.tobytes())
                r.update(off=poff, w=int(c.shape[1]))
                poff += c.size
                pi.write(json.dumps(r, ensure_ascii=False) + "\n")
            for c, r in lines:
                fb.write(c.tobytes())
                r.update(off=off, w=int(c.shape[1]))
                off += c.size
                fi.write(json.dumps(r, ensure_ascii=False) + "\n")
                n += 1
    os.replace(str(idx) + ".part", idx)
    os.replace(str(pidx) + ".part", pidx)
    return n, tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models"); ap.add_argument("pages"); ap.add_argument("out")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--max_cer", type=float, default=0.25)
    ap.add_argument("--lock", default="", help="optional lock file: wait for an exclusive lock on it before starting "
                    "(serialises CPU-heavy jobs that share a machine)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    lang = Path(a.pages).name
    # pages whose scan is still here (scans may be deleted once aligned); shards named per run
    paths = sorted(str(p) for p in Path(a.pages).glob("*.json") if Path(p).with_suffix(".jpg").exists())
    run = time.strftime("%m%d%H%M%S")
    tasks = [(f"{run}_{k}", paths[k * TASK:(k + 1) * TASK], a.out, lang, a.max_cer) for k in range(math.ceil(len(paths) / TASK))]
    kept = seen = 0
    if a.lock:
        import fcntl
        lock = open(a.lock, "w")
        fcntl.flock(lock, fcntl.LOCK_EX)
    with mp.get_context("spawn").Pool(a.procs, initializer=init, initargs=(a.models,)) as pool:
        for i, (n, t) in enumerate(pool.imap_unordered(work, tasks), 1):
            kept += n; seen += t
            if i % 10 == 0:
                print(f"{lang} {i}/{len(tasks)} tasks: kept {kept} of {seen} detected lines", flush=True)
    print(f"ALIGNDONE {lang}: kept {kept} of {seen} detected lines", flush=True)


if __name__ == "__main__":
    main()
