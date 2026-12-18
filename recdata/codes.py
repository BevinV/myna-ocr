"""Composed-head codes for the vocabulary: (script, family, member) per class.

Free classes (the first n_free) need none (row 0, 0, 0).  The other classes of each script are
rendered (one font of that script, 32 px) and clustered into visual families of at most
MAX_MEMBER members with balanced k-means on a 12x12 ink thumbnail, so a family holds lookalike
glyphs and its members are told apart by the member table.  Family ids are per script (the
script vector makes every (script, family, member) triple distinct).

    python -m recdata.codes VOCAB.json OUT.npy [--n_free 1000]
"""
import argparse
import json
import math
import subprocess

import numpy as np

from recdata.scripts import FC_LANG

MAX_MEMBER = 120
FAMILY_SIZE = 48     # target members per family


def font_for(script):
    lang = FC_LANG.get(script, "en")
    out = subprocess.run(["fc-list", f":lang={lang}", "file", "family"], capture_output=True, text=True).stdout.splitlines()
    noto = [l.split(":")[0] for l in out if "Noto Sans" in l and "Mono" not in l]
    return (noto or [l.split(":")[0] for l in out] or [None])[0]


def thumbs(chars, font_path):
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype(font_path, 32) if font_path else ImageFont.load_default()
    out = np.zeros((len(chars), 144), np.float32)
    for i, c in enumerate(chars):
        im = Image.new("L", (48, 48), 0)
        ImageDraw.Draw(im).text((24, 24), c, font=font, fill=255, anchor="mm")
        a = np.asarray(im, np.float32)
        ys, xs = np.nonzero(a > 40)
        if len(ys):
            a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        t = np.asarray(Image.fromarray(a.astype(np.uint8)).resize((12, 12), Image.BILINEAR), np.float32) / 255.0
        out[i] = t.ravel() / (np.linalg.norm(t) + 1e-6)
    return out


def balanced_kmeans(x, k, cap, iters=12, seed=0):
    rng = np.random.default_rng(seed)
    n = len(x)
    cent = x[rng.choice(n, k, replace=False)]
    lab = np.zeros(n, np.int64)
    for _ in range(iters):
        d = ((x[:, None, :] - cent[None]) ** 2).sum(-1)          # [n, k]
        order = np.argsort(d.min(1))                             # most certain first
        count = np.zeros(k, np.int64)
        pref = np.argsort(d, 1)
        for i in order:
            for c in pref[i]:
                if count[c] < cap:
                    lab[i] = c; count[c] += 1
                    break
        for c in range(k):
            m = lab == c
            if m.any():
                cent[c] = x[m].mean(0)
    return lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vocab"); ap.add_argument("out")
    ap.add_argument("--n_free", type=int, default=1000)
    a = ap.parse_args()
    cls = json.load(open(a.vocab))["classes"]
    V = len(cls)
    codes = np.zeros((V, 3), np.int64)
    scripts = sorted({c["script"] for c in cls})
    sid = {s: i for i, s in enumerate(scripts)}
    for i, c in enumerate(cls):
        codes[i, 0] = sid[c["script"]]
    for s in scripts:
        idx = [i for i in range(a.n_free, V) if cls[i]["script"] == s]
        if not idx:
            continue
        k = max(1, math.ceil(len(idx) / FAMILY_SIZE))
        cap = max(MAX_MEMBER // 2, math.ceil(len(idx) / k * 1.25))
        cap = min(cap, MAX_MEMBER)
        k = max(k, math.ceil(len(idx) / cap))
        x = thumbs([cls[i]["char"] for i in idx], font_for(s or "Latn"))
        lab = balanced_kmeans(x, k, cap) if k > 1 else np.zeros(len(idx), np.int64)
        for f in range(k):
            mem = [idx[j] for j in np.nonzero(lab == f)[0]]
            for m, i in enumerate(mem):
                codes[i] = (sid[s], f, m)
        print(f"{s or 'shared'}: {len(idx)} composed classes, {k} families (cap {cap})", flush=True)
    np.save(a.out, codes)
    assert len({tuple(r) for r in codes[a.n_free:]}) == V - a.n_free, "codes not unique"
    print("codes", codes.shape, "max", codes.max(0))


if __name__ == "__main__":
    main()
