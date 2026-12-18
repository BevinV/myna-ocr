"""A group pack (remap_pack.py output, labels in the group's vocabulary) with its labels put in Indic VISUAL
order (myna_ocr.labels.to_visual: pre-base vowel signs before their consonant cluster, two-part vowels split).
Lines whose label does not survive the round trip (to_logical(to_visual(s)) != s: malformed source text,
e.g. a vowel sign with no consonant, two vowel signs on one consonant) are dropped.  Crops are shared:
OUT.bin is a symlink to the source's .bin.
    python -m recdata.visual_pack VOCAB.json PREFIX OUT_PREFIX"""
import argparse, json, os
import numpy as np

from myna_ocr.labels import to_logical, to_visual


def main():
    ap = argparse.ArgumentParser(description="A group pack with its labels in Indic visual order")
    ap.add_argument("vocab", help="the group's VOCAB.json"); ap.add_argument("src", help="source pack PREFIX")
    ap.add_argument("dst", help="output pack OUT_PREFIX")
    a = ap.parse_args()
    vocab, src, dst = a.vocab, a.src, a.dst
    chars = [c["char"] for c in json.load(open(vocab))["classes"]]
    idx = {c: i + 1 for i, c in enumerate(chars)}
    z = np.load(src + ".npz")
    lab, lo = z["lab"], z["lab_off"]
    keep, labs, changed, dropped = [], [], 0, 0
    for i in range(len(z["w"])):
        cl = [chars[k - 1] for k in lab[lo[i]:lo[i + 1]]]
        s = "".join(cl)
        v = to_visual(s)
        if v != s:
            if "".join(to_logical(list(v))) != s or any(c not in idx for c in v):
                dropped += 1
                continue
            changed += 1
            ids = [idx[c] for c in v]
        else:
            ids = list(lab[lo[i]:lo[i + 1]])
        keep.append(i)
        labs.append(np.asarray(ids, np.int32))
    keep = np.asarray(keep, np.int64)
    nlo = np.concatenate([[0], np.cumsum([len(x) for x in labs])]).astype(np.int64)
    nlab = np.concatenate(labs) if labs else np.zeros(0, np.int32)
    assert (nlab > 0).all()
    np.savez(dst + ".npz", off=z["off"][keep], nbytes=z["nbytes"][keep], w=z["w"][keep], lab_off=nlo, lab=nlab.astype(np.int32))
    if os.path.lexists(dst + ".bin"):
        os.remove(dst + ".bin")
    os.symlink(os.path.relpath(os.path.realpath(src + ".bin"), os.path.dirname(os.path.abspath(dst))), dst + ".bin")
    print(f"{os.path.basename(dst)}: {len(keep)} of {len(z['w'])} kept, {changed} reordered, {dropped} dropped (malformed)")


if __name__ == "__main__":
    main()
