"""Font families in GlyphTree training labels (with counts), for the model meta: at inference a font
outside this set is read as unknown.
    python -m train.font_families LAB_DIR OUT.json [MIN_COUNT]"""
import collections
import glob
import gzip
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

from myna_ocr.glyphtree import font_family


def count(path):
    c = collections.Counter()
    with (gzip.open(path, "rt") if path.endswith(".gz") else open(path)) as f:
        for line in f:
            for nd in json.loads(line)["nodes"]:
                if not nd[10]:
                    c[font_family(nd[1])] += 1
    return c


def main():
    ap = argparse.ArgumentParser(description="Font families in GlyphTree training labels (for the model meta)")
    ap.add_argument("lab_dir", help="folder of *.jsonl[.gz] label files"); ap.add_argument("out", help="OUT.json")
    ap.add_argument("min_count", nargs="?", type=int, default=50, help="keep families with at least this many glyphs")
    a = ap.parse_args()
    files = sorted(glob.glob(a.lab_dir + "/*.jsonl*"))
    total = collections.Counter()
    with Pool(8) as p:
        for c in p.imap_unordered(count, files):
            total.update(c)
    m = a.min_count
    keep = {f: n for f, n in total.most_common() if n >= m}
    Path(a.out).write_text(json.dumps(keep, indent=0, ensure_ascii=False))
    print(len(total), "families,", len(keep), "with >=", m, "glyphs")


if __name__ == "__main__":
    main()
