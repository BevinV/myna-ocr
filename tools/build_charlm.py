"""Character bigram LM for CJK rescoring (myna_ocr/charlm.py), from the project's FinePDFs text (fetch_text.py output: cmn_Hans, cmn_Hani,
jpn_Jpan; benchmark-overlap documents already dropped).  Ideographs only (U+3400-U+9FFF): unigram counts + bigram counts of
adjacent ideograph pairs seen >= MIN times.  -> OUT.npz (uni_k, uni_c, bi_k = ord(a) << 21 | ord(b), bi_c)
    python -m tools.build_charlm OUT [MIN]      (text folder: $MYNA_TEXT_DIR, default $MYNA_DATA/recdata/text)"""
import argparse, os, gzip, json, collections
import numpy as np
from train.common import data_dir


def ideo(c):
    return 0x3400 <= ord(c) <= 0x9FFF


def main():
    ap = argparse.ArgumentParser(description="Character bigram LM for CJK rescoring (myna_ocr/charlm.py)")
    ap.add_argument("out", help="OUT.npz"); ap.add_argument("min", nargs="?", type=int, default=2, help="keep bigrams seen at least MIN times")
    a = ap.parse_args()
    OUT, MIN = a.out, a.min
    D = os.path.join(os.environ.get("MYNA_TEXT_DIR") or str(data_dir("recdata", "text")), "")
    uni, bi = collections.Counter(), collections.Counter()
    for f in ("cmn_Hans", "cmn_Hani", "jpn_Jpan"):
        for line in gzip.open(D + f + ".jsonl.gz", "rt"):
            t = json.loads(line)["text"]
            uni.update(c for c in t if ideo(c))
            bi.update((x, y) for x, y in zip(t, t[1:]) if ideo(x) and ideo(y))
    bk = [(ord(x) << 21 | ord(y), c) for (x, y), c in bi.items() if c >= MIN]
    bk.sort()
    uk = sorted((ord(c), n) for c, n in uni.items())
    np.savez(OUT, uni_k=np.array([k for k, _ in uk], np.int64), uni_c=np.array([n for _, n in uk], np.int64),
             bi_k=np.array([k for k, _ in bk], np.int64), bi_c=np.array([c for _, c in bk], np.int32))
    print(f"{len(uk)} ideographs ({sum(uni.values())} tokens), {len(bk)} bigrams >= {MIN} (of {len(bi)}) -> {OUT}")


if __name__ == "__main__":
    main()
