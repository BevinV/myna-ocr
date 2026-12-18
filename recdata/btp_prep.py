"""Library of Congress "By the People" pages (public-domain transcriptions and page images, downloaded
beforehand into IMG_DIR as <AssetId>.jpg) -> page folders in wikisource_align.py's format (<id>.json +
<id>.jpg link), so the lines are labelled with this project's own detector and recognizer only.
Items dated after --max_year are skipped, and so are the items the benchmark's handwriting suite draws pages from
(recdata/benchmark_btp_items.txt); 3% of items (by a hash of the item id) go to validation.

    python -m recdata.btp_prep IMG_DIR OUT_TRAIN OUT_VAL CSV [CSV ...] [--max_pages N]
"""
import argparse, csv, hashlib, json, os, random, re
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("img"); ap.add_argument("out_train"); ap.add_argument("out_val"); ap.add_argument("csv", nargs="+")
    ap.add_argument("--max_year", type=int, default=1929); ap.add_argument("--max_pages", type=int, default=0)
    a = ap.parse_args()
    csv.field_size_limit(10**9)
    bench = {l.strip() for l in open(Path(__file__).with_name("benchmark_btp_items.txt"))
             if l.strip() and not l.startswith("#")}
    rows, skipped = [], 0
    for f in a.csv:
        camp = Path(f).stem.rsplit("_", 1)[0]
        for r in csv.DictReader(open(f, encoding="utf-8")):
            t = (r["Transcription"] or "").strip()
            if r["AssetStatus"] != "completed" or not t or t == "nan":
                continue
            if r["ItemId"] in bench:
                skipped += 1
                continue
            ys = re.findall(r"\b(1[6-9]\d\d)\b", r["Item"])
            if not ys or int(ys[-1]) > a.max_year:
                continue
            pid = r.get("AssetId") or re.sub(r"[^\w.-]", "_", r["Asset"])
            img = Path(a.img, pid + ".jpg")
            if not img.exists():
                continue
            val = int(hashlib.md5(r["ItemId"].encode()).hexdigest(), 16) % 100 < 3
            rows.append((val, pid, img, t, camp, r["ItemId"]))
    print(f"{skipped} pages of benchmark items skipped", flush=True)
    random.Random(0).shuffle(rows)   # campaigns interleaved, so a page cap keeps the mix
    n = {True: 0, False: 0}
    for val, pid, img, t, camp, item in rows:
        if a.max_pages and not val and n[False] >= a.max_pages:
            continue
        d = Path(a.out_val if val else a.out_train); d.mkdir(parents=True, exist_ok=True)
        j = d / f"{pid}.jpg"
        if not j.exists():
            os.symlink(img.resolve(), j)
        json.dump({"img": j.name, "title": f"btp:{item}/{pid}", "lang": "en", "quality": camp, "text": t},
                  open(d / f"{pid}.json", "w"), ensure_ascii=False)
        n[val] += 1
    print(f"train pages {n[False]}, val pages {n[True]}")


if __name__ == "__main__":
    main()
