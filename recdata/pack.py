"""Pack line shards (synth_lines.py / real_lines.py output: *.bin + *.jsonl) into one training source:
crops zlib-compressed one by one, labels mapped to class ids of the vocabulary.

    python -m recdata.pack VOCAB.json OUT_PREFIX SHARD_DIR [SHARD_DIR ...] [--glob 'Thai_*'] [--limit N]
-> OUT_PREFIX.bin (compressed crops back to back) and OUT_PREFIX.npz:
   off int64, nbytes int32, w int32 (crop width, 32 rows), lab_off int64 [N+1], lab int32 (class ids 1..V)
Lines with characters outside the vocabulary, or too many characters for their width (CTC needs a
frame per character and one between repeats), are left out and counted.
"""
import argparse
import glob
import json
import os
import zlib

import numpy as np


def frames(w):
    return (w + 3) // 4 * 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vocab"); ap.add_argument("out"); ap.add_argument("dirs", nargs="+")
    ap.add_argument("--glob", default="*"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--height", type=int, default=32, help="rows of the raw crops (synth MYNA_CROP_H)")
    ap.add_argument("--resize", type=int, default=0, help="store crops resized to this many rows (area filter; width in proportion)")
    ap.add_argument("--book_split", default="", help="N:train|val - hold out whole books (crc32(book) %% N == 0 -> val; "
                    "book = the line's page title up to its last '/')")
    a = ap.parse_args()
    cid = {c["char"]: i + 1 for i, c in enumerate(json.load(open(a.vocab))["classes"])}
    off, nb, ws, lab_off, lab = [], [], [], [0], []
    drop_oov = drop_long = n = 0
    pos = 0
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out + ".bin", "wb") as fo:
        for d in a.dirs:
            for idx in sorted(glob.glob(os.path.join(d, a.glob + ".jsonl"))):
                raw = np.fromfile(idx[:-6] + ".bin", np.uint8)
                for line in open(idx):
                    r = json.loads(line)
                    if a.book_split:
                        k, part = a.book_split.split(":")
                        val = zlib.crc32(r["page"].rsplit("/", 1)[0].encode()) % int(k) == 0
                        if val != (part == "val"):
                            continue
                    ids = [cid.get(c, 0) for c in r["vis"]]
                    if not ids or 0 in ids:
                        drop_oov += 1
                        continue
                    rep = sum(1 for x, y in zip(ids, ids[1:]) if x == y)
                    crop = raw[r["off"]:r["off"] + a.height * r["w"]]
                    if a.resize and a.resize != a.height:
                        import cv2
                        cw = max(1, round(r["w"] * a.resize / a.height))
                        crop = cv2.resize(crop.reshape(a.height, r["w"]), (cw, a.resize), interpolation=cv2.INTER_AREA)
                    cw = crop.size // (a.resize or a.height)
                    if len(ids) + rep > frames(cw):
                        drop_long += 1
                        continue
                    z = zlib.compress(np.ascontiguousarray(crop).tobytes(), 3)
                    fo.write(z)
                    off.append(pos); nb.append(len(z)); ws.append(cw); pos += len(z)
                    lab.extend(ids); lab_off.append(len(lab))
                    n += 1
                    if a.limit and n >= a.limit:
                        break
                if a.limit and n >= a.limit:
                    break
            if a.limit and n >= a.limit:
                break
    np.savez(a.out + ".npz", off=np.array(off, np.int64), nbytes=np.array(nb, np.int32), w=np.array(ws, np.int32),
             lab_off=np.array(lab_off, np.int64), lab=np.array(lab, np.int32))
    print(f"{a.out}: {n} lines, {pos / 2**20:.0f} MiB, dropped {drop_oov} (characters outside the vocabulary), "
          f"{drop_long} (too long for the width)", flush=True)


if __name__ == "__main__":
    main()
