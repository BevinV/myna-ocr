"""Scanned-math glyph classifier: stage 2 of the scanned-math reader.  The detector (train_mathdet.py) finds
glyph boxes well but names them less well (~700 classes from a shared stride-4 head); this net looks at each glyph's own
crop and names it (GlyphTree vocabulary + <unk>) and its font family.

Input: the glyph's box, jittered as the detector's boxes are (shift / scale noise), widened by context, cut from the
crop scaled to UNIT px font size, letterboxed into S x S (ink 0..1); plus log(w / unit), log(h / unit) (size tells
o / O, . / dot, sub / full).  Data: mathdata/typeset_img.py shards (the detector's own training data).

    python -m train.train_glyphcls OUT.pt --train DIR --val DIR --vocab glyphtree.json --fonts mathdet.json [--deadline H] [--seed 0]
    python -m train.train_glyphcls OUT.pt --export OUT.onnx   (x [N,1,S,S], s [N,2] -> cls, clsp, font)
"""
import argparse
import collections
import glob
import gzip
import json
import math
import os
import pickle
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train.common import seed_everything

S = 48
UNIT = 24.0
CTX = 0.35      # context around the box (share of its larger side, at least 0.25 unit)


def cbr(i, o, s=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.a, self.b = cbr(c, c), nn.Sequential(nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c))

    def forward(self, x):
        return F.relu(x + self.b(self.a(x)))


class GlyphCls(nn.Module):
    def __init__(self, n_cls, n_font):
        super().__init__()
        self.f = nn.Sequential(cbr(1, 32), Res(32), cbr(32, 64, 2), Res(64), cbr(64, 96, 2), Res(96), cbr(96, 128, 2), Res(128))
        self.fc = nn.Sequential(nn.Linear(128 * 2 + 2, 192), nn.ReLU(inplace=True))
        self.cls = nn.Linear(192, n_cls)
        self.font = nn.Linear(192, n_font)
        self.export = False

    def forward(self, x, s):
        h = self.f(x)
        h = torch.cat([h.mean((2, 3)), h.amax((2, 3)), s], 1)
        h = self.fc(h)
        c, f = self.cls(h), self.font(h)
        if self.export:
            p = F.softmax(c, 1)
            clsp, clsi = p.max(1)
            return clsi, clsp, f.argmax(1)
        return c, f


def glyph_crop(img, box, unit_px, rng=None):
    """img: uint8 gray of the whole crop (any scale); box (x0, y0, x1, y1) in img px; unit_px: font size in img px.
    -> (S x S float32 ink, [log w/unit, log h/unit])."""
    import cv2
    x0, y0, x1, y1 = box
    w, h = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
    if rng is not None:   # detector-like box noise
        cx, cy = (x0 + x1) / 2 + rng.gauss(0, 0.06) * w, (y0 + y1) / 2 + rng.gauss(0, 0.06) * h
        w, h = w * math.exp(rng.gauss(0, 0.08)), h * math.exp(rng.gauss(0, 0.08))
        x0, x1, y0, y1 = cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2
    side = max(w, h) + 2 * max(CTX * max(w, h), 0.25 * unit_px)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    k = S / side
    M = np.float32([[k, 0, S / 2 - k * cx], [0, k, S / 2 - k * cy]])
    out = cv2.warpAffine(img, M, (S, S), flags=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR, borderValue=255)
    return (255.0 - out.astype(np.float32)) / 255.0, [math.log(w / unit_px), math.log(h / unit_px)]


def _fam(name):
    import re
    return re.sub(r"\d+", "", name or "")


def load_shards(d):
    fs = sorted(glob.glob(os.path.join(d, "*.pkl.gz")) + glob.glob(os.path.join(d, "*.pkl")))
    recs = []
    for f in fs:
        with open(f, "rb") as fh:
            gz = fh.read(2) == b"\x1f\x8b"
        recs += pickle.load(gzip.open(f) if gz else open(f, "rb"))
    return recs


class Packed:
    def __init__(self, recs):
        pngs = [r["png"] for r in recs]
        metas = [pickle.dumps({k: v for k, v in r.items() if k != "png"}, protocol=4) for r in recs]
        self.po = np.cumsum([0] + [len(x) for x in pngs]).astype(np.int64)
        self.mo = np.cumsum([0] + [len(x) for x in metas]).astype(np.int64)
        self.pb = np.frombuffer(b"".join(pngs), np.uint8)
        self.mb = np.frombuffer(b"".join(metas), np.uint8)

    def __len__(self):
        return len(self.po) - 1

    def __getitem__(self, i):
        r = pickle.loads(self.mb[self.mo[i]:self.mo[i + 1]].tobytes())
        r["png"] = self.pb[self.po[i]:self.po[i + 1]].tobytes()
        return r


class DS(torch.utils.data.Dataset):
    """One sample = up to G glyphs of one record (decoding a PNG once for several glyphs)."""
    G = 8

    def __init__(self, recs, vocab, fonts, train=True, seed=0):
        self.r, self.v, self.fonts, self.train, self.seed = recs, vocab, fonts, train, seed
        self.unk = vocab["<unk>"]

    def __len__(self):
        return len(self.r)

    def __getitem__(self, i):
        import cv2
        rec = self.r[i]
        # training: a fresh draw per visit from --seed, the item and the process's `random` (seeded by
        # seed_everything, and in each DataLoader worker by torch from the seeded base seed)
        rng = random.Random((self.seed << 96) ^ (i << 64) ^ random.getrandbits(64)) if self.train else random.Random(i)
        img = cv2.imdecode(np.frombuffer(rec["png"], np.uint8), 0)
        gl = rec["glyphs"]
        pick = rng.sample(range(len(gl)), min(self.G, len(gl))) if gl else []
        xs, ss, cs, fs = [], [], [], []
        for j in pick:
            g = gl[j]
            x, s = glyph_crop(img, g[4:8], max(rec["unit"], 1.0), rng if self.train else None)
            xs.append(x); ss.append(s); cs.append(self.v.get(g[0], self.unk)); fs.append(self.fonts.get(_fam(g[1]), len(self.fonts)))
        return xs, ss, cs, fs


def collate(b):
    xs = [x for s in b for x in s[0]]
    if not xs:
        xs = [np.zeros((S, S), np.float32)]; ss = [[0.0, 0.0]]; cs = [-100]; fs = [-100]
    else:
        ss = [x for s in b for x in s[1]]; cs = [x for s in b for x in s[2]]; fs = [x for s in b for x in s[3]]
    return (torch.from_numpy(np.stack(xs)[:, None]), torch.tensor(ss, dtype=torch.float32),
            torch.tensor(cs, dtype=torch.int64), torch.tensor(fs, dtype=torch.int64))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--train"); ap.add_argument("--val"); ap.add_argument("--vocab"); ap.add_argument("--fonts")
    ap.add_argument("--steps", type=int, default=150000); ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--deadline", type=float, default=0); ap.add_argument("--val_every", type=int, default=10000)
    ap.add_argument("--export")
    ap.add_argument("--seed", type=int, default=0, help="seed for Python / NumPy / torch random generators")
    a = ap.parse_args()
    seed_everything(a.seed)
    t0 = time.time()
    if a.export:
        ck = torch.load(a.out, map_location="cpu")
        net = GlyphCls(len(ck["vocab"]), len(ck["fonts"]) + 1)
        net.load_state_dict(ck["model"]); net.eval(); net.export = True
        torch.onnx.export(net, (torch.zeros(2, 1, S, S), torch.zeros(2, 2)), a.export, input_names=["x", "s"],
                          output_names=["cls", "clsp", "font"], dynamic_axes={"x": {0: "N"}, "s": {0: "N"}}, opset_version=17)
        json.dump({"vocab": ck["vocab"], "fonts": ck["fonts"], "S": S, "ctx": CTX, "params": sum(p.numel() for p in net.parameters())},
                  open(os.path.splitext(a.export)[0] + ".json", "w"), ensure_ascii=False)
        print("exported", a.export, sum(p.numel() for p in net.parameters()), "params")
        return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    md = json.load(open(a.fonts))             # the detector's meta: the same class / font indices
    vocab, fonts = md["vocab"], md["fonts"]
    tr = Packed(load_shards(a.train))
    va = load_shards(a.val)[:400] if a.val else []
    net = GlyphCls(len(vocab), len(fonts) + 1).to(dev)
    print(len(tr), "train crops", len(vocab), "classes", sum(p.numel() for p in net.parameters()), "params", flush=True)
    dl = torch.utils.data.DataLoader(DS(tr, vocab, fonts, seed=a.seed), batch_size=a.batch // DS.G, shuffle=True, num_workers=a.workers,
                                     collate_fn=collate, drop_last=True, persistent_workers=a.workers > 0)
    vdl = DS(va, vocab, fonts, train=False)
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=1e-4)

    def lr_at(step):
        prog = step / a.steps
        if a.deadline:
            prog = max(prog, (time.time() - t0) / 3600 / a.deadline)
        prog = min(prog, 1.0)
        return a.lr * (0.04 + 0.96 * prog / 0.03) if prog < 0.03 else a.lr * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (prog - 0.03) / 0.97)))

    def evaluate():
        net.eval(); ok = n = fok = 0
        with torch.no_grad():
            for i in range(len(vdl)):
                X, Sx, C, Fn = collate([vdl[i]])
                c, f = net(X.to(dev), Sx.to(dev))
                m = C >= 0
                ok += int((c.argmax(1).cpu()[m] == C[m]).sum()); fok += int((f.argmax(1).cpu()[m] == Fn[m]).sum()); n += int(m.sum())
        net.train()
        return ok / max(n, 1), fok / max(n, 1)

    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    best = [-1.0]

    def save(acc=None):   # keep the best validated weights (a later, worse or diverged state never overwrites them)
        if acc is not None and acc <= best[0]:
            return
        if acc is not None:
            best[0] = acc
        torch.save({"model": net.state_dict(), "vocab": vocab, "fonts": fonts, "step": step, "val_acc": acc}, a.out)
    step, run, done = 0, collections.deque(maxlen=200), False
    while not done:
        for X, Sx, C, Fn in dl:
            X, Sx, C, Fn = X.to(dev), Sx.to(dev), C.to(dev), Fn.to(dev)
            with torch.autocast(dev, enabled=dev == "cuda"):
                c, f = net(X, Sx)
            loss = F.cross_entropy(c.float(), C, ignore_index=-100) + 0.5 * F.cross_entropy(f.float(), Fn, ignore_index=-100)
            if not torch.isfinite(loss):   # skip a non-finite fp16 step rather than corrupt the weights
                opt.zero_grad(set_to_none=True); continue
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            scaler.step(opt); scaler.update()
            step += 1
            for pg in opt.param_groups:
                pg["lr"] = lr_at(step)
            run.append(loss.item())
            if step % 1000 == 0:
                print(f"step {step} loss {np.mean(run):.3f} | {(time.time() - t0) / 60:.0f} min", flush=True)
            stop = step >= a.steps or (a.deadline and ((time.time() - t0) / 3600 > a.deadline or lr_at(step) <= a.lr * 0.021))
            if step % a.val_every == 0 or stop:
                acc, facc = evaluate()
                print(f"VAL step {step}: class acc {acc:.4f} font acc {facc:.4f} (best {max(best[0], acc):.4f})", flush=True)
                save(acc)
            if stop:
                done = True
                break
    print("saved", a.out, "best val class acc", best[0], flush=True)


if __name__ == "__main__":
    main()
