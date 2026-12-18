"""Labels for the Wikisource lines our reader could not match (wikisource_align.py's pool): a line that sits
between two matched lines (in the detector's reading order) is labelled with the transcription text between
their spans.  This reaches the lines that matter most (hard scans the current reader misreads) without trusting
the read: the read only has to be roughly right (CER <= MAX_CER, default 0.6) and the length must fit.

    python -m recdata.wikisource_anchor LINES_DIR POOL_DIR OUT_DIR [--check] [--max_cer 0.6]
--check: precision test only - every matched line with matched neighbours on both sides is labelled from the
neighbours alone and compared with its real label.
"""
import argparse, glob, json, os
from collections import defaultdict
from pathlib import Path
import numpy as np
from rapidfuzz.distance import Levenshtein

def load(lines_dir, pool_dir):
    texts = {}
    for f in glob.glob(f"{pool_dir}/pages_*.jsonl"):
        for l in open(f):
            r = json.loads(l); texts[r["page"]] = r["text"]
    kept, pool = defaultdict(list), defaultdict(list)
    for f in glob.glob(f"{lines_dir}/ws_*.jsonl"):
        for l in open(f):
            r = json.loads(l)
            if "span" in r and r["page"] in texts:
                kept[r["page"]].append(r)
    for f in glob.glob(f"{pool_dir}/pool_*.jsonl"):
        for l in open(f):
            r = json.loads(l); r["_bin"] = f[:-6] + ".bin"
            if r["page"] in texts:
                pool[r["page"]].append(r)
    return texts, kept, pool

def monotone(anchors):
    """Longest run of anchors whose spans increase with reading order (drops out-of-order matches)."""
    a = sorted(anchors, key=lambda r: r["idx"])
    n = len(a); best = [1] * n; prev = [-1] * n
    for i in range(n):
        for j in range(i):
            if a[j]["span"][1] <= a[i]["span"][0] + 2 and best[j] + 1 > best[i]:
                best[i], prev[i] = best[j] + 1, j
    if not n:
        return []
    i = int(np.argmax(best)); out = []
    while i >= 0:
        out.append(a[i]); i = prev[i]
    return out[::-1]

def split(gap, lines, cpp):
    """Gap text over k lines (reading order) at word boundaries, in proportion to the lines' widths."""
    words = gap.split()
    if len(lines) == 1:
        return [" ".join(words)]
    want = np.array([l["w"] for l in lines], float); want = want / want.sum() * len(" ".join(words))
    out, i = [], 0
    for k, l in enumerate(lines):
        if k == len(lines) - 1:
            out.append(" ".join(words[i:])); break
        cur = []
        while i < len(words) and (not cur or abs(len(" ".join(cur + [words[i]])) - want[k]) < abs(len(" ".join(cur)) - want[k])):
            cur.append(words[i]); i += 1
        out.append(" ".join(cur))
    return out

def _column_pairs(kept, pool):
    """For every pooled line: the nearest matched line above and below in its column (x overlap >= half the
    narrower line) -> {(above, below): [pooled lines between them, top to bottom]}; only when every line between
    them in that column is pooled (none unmatched-and-missing, none matched)."""
    allx = [(r, True) for r in kept] + [(r, False) for r in pool]
    def ov(r, q):
        a, b = r["box"], q["box"]
        return min(a[2], b[2]) - max(a[0], b[0]) >= 0.5 * min(a[2] - a[0], b[2] - b[0])
    groups = {}
    for p in pool:
        col = sorted([(r, k) for r, k in allx if ov(r, p)], key=lambda t: t[0]["box"][1])
        i = next(j for j, (r, _) in enumerate(col) if r is p)
        lo = i - 1
        while lo >= 0 and not col[lo][1]:
            lo -= 1
        hi = i + 1
        while hi < len(col) and not col[hi][1]:
            hi += 1
        if lo < 0 or hi >= len(col):
            continue
        a, b = col[lo][0], col[hi][0]
        groups.setdefault((id(a), id(b)), (a, b, [r for r, _ in col[lo + 1:hi]]))
    return groups.values()

def label_page(text, kept, pool, max_cer):
    kept = [k for k in kept if "box" in k]; pool = [p for p in pool if "box" in p]
    if len(kept) < 2 or not pool:
        return []
    cpp = np.median([len(a["text"]) / max(a["w"], 1) for a in kept])   # characters per crop pixel on this page
    out = []
    for a, b, between in _column_pairs(kept, pool):
        if not a["span"][1] <= b["span"][0] or b["span"][0] - a["span"][1] > 3 * sum(p["w"] for p in between) * cpp:
            continue                     # the two anchors are not consecutive text (other block / column order)
        gap = text[a["span"][1]:b["span"][0]].strip()
        if not gap:
            continue
        for p, lab in zip(between, split(gap, between, cpp)):
            if not lab:
                continue
            ratio = len(lab) / max(p["w"] * cpp, 1)
            cer = Levenshtein.distance(p["read"], lab) / max(len(lab), 1)
            if 0.7 <= ratio <= 1.4 and cer <= max_cer:
                out.append((p, lab, cer, ratio))
    return out

def check(texts, kept, max_cer):
    """Hide each matched line that has matched neighbours on both sides; label it from them."""
    n = ok = 0; cers = []
    for page, ks in kept.items():
        for m in ks:
            if "box" not in m:
                continue
            fake = dict(m); fake.pop("span")
            got = label_page(texts[page], [k for k in ks if k is not m], [fake], max_cer)
            n += 1
            if got:
                lab = got[0][1]; c = Levenshtein.distance(lab, m["text"]) / max(len(m["text"]), 1)
                cers.append(c); ok += lab == m["text"]
    cers = np.array(cers)
    print(f"check: {n} hidden lines, labelled {len(cers)} ({100*len(cers)/max(n,1):.0f}%); label == real label in "
          f"{100*ok/max(len(cers),1):.1f}%, label CER vs real: mean {100*cers.mean():.2f}%, >5% in {100*(cers>0.05).mean():.1f}%")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lines"); ap.add_argument("pool"); ap.add_argument("out")
    ap.add_argument("--check", action="store_true"); ap.add_argument("--max_cer", type=float, default=0.6)
    a = ap.parse_args()
    texts, kept, pool = load(a.lines, a.pool)
    print(f"{len(texts)} pages, {sum(map(len, kept.values()))} matched lines, {sum(map(len, pool.values()))} pooled lines")
    if a.check:
        check(texts, kept, a.max_cer); return
    from myna_ocr.labels import label_norm, to_classes
    os.makedirs(a.out, exist_ok=True)
    by_lang = defaultdict(list)
    for page, t in texts.items():
        for p, lab, cer, ratio in label_page(t, kept.get(page, []), pool.get(page, []), a.max_cer):
            by_lang[Path(p["_bin"]).name.split("_")[1]].append((p, label_norm(lab), cer, ratio))
    for lang, rows in by_lang.items():
        with open(Path(a.out, f"wsa_{lang}.bin"), "wb") as fb, open(Path(a.out, f"wsa_{lang}.jsonl"), "w") as fi:
            off = 0; cache = {}
            for p, lab, cer, ratio in rows:
                raw = cache.setdefault(p["_bin"], np.fromfile(p["_bin"], np.uint8))
                c = raw[p["off"]:p["off"] + 32 * p["w"]]
                fb.write(c.tobytes())
                fi.write(json.dumps({"text": lab, "vis": to_classes(lab), "src": f"ws_{lang}_anchor", "page": p["page"],
                                     "read": p["read"], "cer": round(cer, 3), "len_ratio": round(ratio, 2), "off": off,
                                     "w": p["w"]}, ensure_ascii=False) + "\n")
                off += c.size
        print(f"{lang}: {len(rows)} anchored lines -> {a.out}/wsa_{lang}.*")

if __name__ == "__main__":
    main()
