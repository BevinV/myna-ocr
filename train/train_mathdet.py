"""Scanned-math glyph detector: a small CenterNet over a math crop -> every glyph the PDF text layer
would hold (char as pdfium reads it, font family, size, box, baseline origin) plus the rules (fraction / radical
bars), so GlyphTree (myna_ocr/mathread.py) reads a scan's formula as it reads a PDF's.

Data: mathdata/typeset_img.py shards (degraded renders of our own CC-licensed corpus formulas, exact glyph labels).
Input: the crop scaled so its font size is UNIT px (x jitter), ink 0..1.  Grid stride 4.
Heads: centre heatmap (focal loss); regression at centres: sub-cell offset x / y, log w, log h, log size, baseline
(origin y - centre y) / size, origin x (origin x - box x0) / size; class (GlyphTree vocabulary + <rule> + <unk>);
font family (the data's top families + other).

    python -m train.train_mathdet OUT.pt --train DIR --val DIR --vocab glyphtree.json [--steps N] [--deadline H] [--seed 0]
    python -m train.train_mathdet OUT.pt --export OUT.onnx      (ONNX: x [1,1,H,W] -> heat, reg, cls, clsp, font)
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

UNIT = 24.0
MAX_W, MAX_H = 1024, 512
STRIDE = 4
N_FONT = 40


# ----------------------------------------------------------------------------------------------- model
def cbr(i, o, s=1, k=3, g=1, d=1):
    return nn.Sequential(nn.Conv2d(i, o, k, s, d * (k // 2), dilation=d, groups=g, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Block(nn.Module):
    def __init__(self, c, d=1):
        super().__init__()
        self.dw = nn.Sequential(nn.Conv2d(c, c, 3, 1, d, dilation=d, groups=c, bias=False), nn.BatchNorm2d(c))
        self.pw = nn.Sequential(nn.Conv2d(c, 2 * c, 1, bias=False), nn.BatchNorm2d(2 * c), nn.ReLU(inplace=True),
                                nn.Conv2d(2 * c, c, 1, bias=False), nn.BatchNorm2d(c))

    def forward(self, x):
        return F.relu(x + self.pw(self.dw(x)))


class MathDet(nn.Module):
    def __init__(self, n_cls, n_font=N_FONT):
        super().__init__()
        self.s2 = cbr(1, 24, 2)
        self.s4 = nn.Sequential(cbr(24, 48, 2), Block(48), Block(48))
        self.s8 = nn.Sequential(cbr(48, 96, 2), Block(96), Block(96), Block(96, 2))
        self.s16 = nn.Sequential(cbr(96, 160, 2), Block(160), Block(160, 2), Block(160, 4), Block(160, 2))
        self.l16 = nn.Conv2d(160, 96, 1)
        self.f8 = Block(96)
        self.l8 = nn.Conv2d(96, 64, 1)
        self.l4 = nn.Conv2d(48, 64, 1)
        self.f4 = nn.Sequential(Block(64), Block(64, 2))
        self.trunk = cbr(64, 96, 1)
        self.heat = nn.Conv2d(96, 1, 1)
        self.reg = nn.Conv2d(96, 7, 1)
        self.cls = nn.Conv2d(96, n_cls, 1)
        self.font = nn.Conv2d(96, n_font, 1)
        nn.init.constant_(self.heat.bias, -2.19)
        self.export = False

    def forward(self, x):
        a = self.s4(self.s2(x))
        b = self.s8(a)
        c = self.s16(b)
        b = self.f8(b + F.interpolate(self.l16(c), size=b.shape[2:], mode="nearest"))
        a = self.f4(self.l4(a) + F.interpolate(self.l8(b), size=a.shape[2:], mode="nearest"))
        t = self.trunk(a)
        if self.training and not self.export:   # class / font heads only where a glyph is (memory: 700 classes x full map)
            return self.heat(t), self.reg(t), t, None
        heat, reg, cls, font = self.heat(t), self.reg(t), self.cls(t), self.font(t)
        if self.export == "feat":   # the class head is applied only at the detected centres (myna_ocr/mathscan.py, numpy)
            return torch.sigmoid(heat), reg, t, font.argmax(1)
        if self.export:
            p = F.softmax(cls, 1)
            clsp, clsi = p.max(1)
            return torch.sigmoid(heat), reg, clsi, clsp, font.argmax(1)
        return heat, reg, cls, font


# ----------------------------------------------------------------------------------------------- data
def load_shards(d, max_files=0):
    fs = sorted(glob.glob(os.path.join(d, "*.pkl.gz")) + glob.glob(os.path.join(d, "*.pkl")))
    if max_files:
        fs = fs[:max_files]
    recs = []
    for f in fs:
        try:
            with open(f, "rb") as fh:
                gz = fh.read(2) == b"\x1f\x8b"
            recs += pickle.load(gzip.open(f) if gz else open(f, "rb"))
        except Exception:   # noqa: BLE001  a shard still being written
            pass
    return recs


class Packed:
    """The records as two flat byte buffers + offsets (PNG bytes; the rest pickled): DataLoader workers read them without
    touching per-record Python objects, so forked workers share the memory (a list of dicts would be copied into every
    worker by reference counting)."""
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
    def __init__(self, recs, vocab, fonts, train=True, seed=0):
        self.r, self.v, self.fonts, self.train = recs, vocab, fonts, train
        self.unk = vocab["<unk>"]; self.rule = vocab["<rule>"]
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.r)

    def item(self, rec, rng):
        import cv2
        img = cv2.imdecode(np.frombuffer(rec["png"], np.uint8), 0)
        k = UNIT / max(rec["unit"], 1.0) * (rng.uniform(0.85, 1.18) if self.train else 1.0)
        H, W = img.shape
        nh, nw = max(8, int(round(H * k))), max(8, int(round(W * k)))
        if nh > MAX_H:
            return None
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
        ox0 = 0
        if nw > MAX_W:
            ox0 = rng.randrange(0, nw - MAX_W + 1) if self.train else 0
            img = img[:, ox0:ox0 + MAX_W]; nw = MAX_W
        x = (255.0 - img.astype(np.float32)) / 255.0
        objs = []
        for g in rec["glyphs"]:
            c, font, flags, sz, a0, b0, a1, b1, gx, gy, fid = g
            a0, a1, b0, b1 = a0 * k - ox0, a1 * k - ox0, b0 * k, b1 * k
            cx, cy = (a0 + a1) / 2, (b0 + b1) / 2
            if not (0 <= cx < nw and 0 <= cy < nh):
                continue
            s = max(sz * k, 1.0)
            objs.append((cx, cy, max(a1 - a0, 1.0), max(b1 - b0, 1.0), self.v.get(c, self.unk), self.fonts.get(_fam(font), N_FONT - 1),
                         s, None if gy is None else (gy * k - cy) / s, None if gx is None else (gx * k - ox0 - a0) / s))
        for r in rec["rules"]:
            a0, b0, a1, b1 = r[0] * k - ox0, r[1] * k, r[2] * k - ox0, r[3] * k
            cx, cy = (a0 + a1) / 2, (b0 + b1) / 2
            if 0 <= cx < nw and 0 <= cy < nh:
                objs.append((cx, cy, max(a1 - a0, 1.0), max(b1 - b0, 1.0), self.rule, N_FONT - 1, UNIT, None, None))
        return x, objs

    def __getitem__(self, i):
        rng = random.Random(self.rng.random() * 1e9 + i) if self.train else random.Random(i)
        for _ in range(10):
            out = self.item(self.r[i], rng)
            if out is not None:
                return out
            i = rng.randrange(len(self.r))
        return np.zeros((32, 32), np.float32), []


def _fam(name):
    import re
    return re.sub(r"\d+", "", name or "")


def collate(batch):
    H = max(int(math.ceil(x.shape[0] / 16)) * 16 for x, _ in batch)
    W = max(int(math.ceil(x.shape[1] / 16)) * 16 for x, _ in batch)
    B = len(batch); h4, w4 = H // STRIDE, W // STRIDE
    X = np.zeros((B, 1, H, W), np.float32)
    heat = np.zeros((B, 1, h4, w4), np.float32)
    reg = np.zeros((B, 7, h4, w4), np.float32); rmask = np.zeros((B, 7, h4, w4), np.float32)
    cls = np.full((B, h4, w4), -100, np.int64); font = np.full((B, h4, w4), -100, np.int64)
    yy, xx = np.mgrid[0:h4, 0:w4]
    for b, (x, objs) in enumerate(batch):
        X[b, 0, :x.shape[0], :x.shape[1]] = x
        for cx, cy, w, h, ci, fi, s, base, orx in sorted(objs, key=lambda o: -o[2] * o[3]):   # small last: they win shared cells
            gx, gy = cx / STRIDE, cy / STRIDE
            ix, iy = min(int(gx), w4 - 1), min(int(gy), h4 - 1)
            sig = max(0.5, min(w, h) / STRIDE / 4.0)
            r = int(3 * sig) + 1
            y0, y1, x0, x1 = max(0, iy - r), min(h4, iy + r + 1), max(0, ix - r), min(w4, ix + r + 1)
            gss = np.exp(-((xx[y0:y1, x0:x1] - ix) ** 2 + (yy[y0:y1, x0:x1] - iy) ** 2) / (2 * sig * sig))
            heat[b, 0, y0:y1, x0:x1] = np.maximum(heat[b, 0, y0:y1, x0:x1], gss)
            heat[b, 0, iy, ix] = 1.0
            reg[b, :, iy, ix] = [gx - ix, gy - iy, math.log(w), math.log(h), math.log(s), base or 0.0, orx or 0.0]
            rmask[b, :5, iy, ix] = 1.0
            rmask[b, 5, iy, ix] = float(base is not None)
            rmask[b, 6, iy, ix] = float(orx is not None)
            cls[b, iy, ix] = ci
            font[b, iy, ix] = fi
    return (torch.from_numpy(X), torch.from_numpy(heat), torch.from_numpy(reg), torch.from_numpy(rmask),
            torch.from_numpy(cls), torch.from_numpy(font))


def focal(pred, gt):
    p = torch.sigmoid(pred).clamp(1e-4, 1 - 1e-4)
    pos = gt.eq(1).float()
    neg = 1 - pos
    pl = -torch.log(p) * (1 - p) ** 2 * pos
    nl = -torch.log(1 - p) * p ** 2 * (1 - gt) ** 4 * neg
    n = pos.sum().clamp(min=1)
    return (pl.sum() + nl.sum()) / n


def losses(out, heat, reg, rmask, cls, font, net=None):
    h, r, c, f = out
    lh = focal(h, heat)
    lr = (F.l1_loss(r, reg, reduction="none") * rmask).sum() / rmask.sum().clamp(min=1)
    if f is None:   # c = trunk features: the 1x1 heads applied at the labelled cells only
        m = cls >= 0
        tv = c.permute(0, 2, 3, 1)[m]
        lc = F.cross_entropy(F.linear(tv, net.cls.weight.flatten(1).float(), net.cls.bias.float()), cls[m])
        lf = F.cross_entropy(F.linear(tv, net.font.weight.flatten(1).float(), net.font.bias.float()), font[m])
    else:
        lc = F.cross_entropy(c, cls, ignore_index=-100)
        lf = F.cross_entropy(f, font, ignore_index=-100)
    return lh + lr + lc + 0.5 * lf, (lh.item(), lr.item(), lc.item(), lf.item())


# ----------------------------------------------------------------------------------------------- decode / eval
def decode(heat, reg, clsi, clsp, font, thr=0.3):
    """numpy outputs of one image -> [(x0, y0, x1, y1, cls, clsp, font, size, base_y, origin_x, score)] input px."""
    import cv2
    hm = heat[0]
    mx = cv2.dilate(hm, np.ones((3, 3), np.uint8))
    ys, xs = np.nonzero((hm >= mx) & (hm >= thr))
    out = []
    for y, x in zip(ys, xs):
        cx, cy = (x + reg[0, y, x]) * STRIDE, (y + reg[1, y, x]) * STRIDE
        w, h, s = math.exp(reg[2, y, x]), math.exp(reg[3, y, x]), math.exp(reg[4, y, x])
        x0 = cx - w / 2
        out.append((x0, cy - h / 2, cx + w / 2, cy + h / 2, int(clsi[y, x]), float(clsp[y, x]), int(font[y, x]), s,
                    cy + reg[5, y, x] * s, x0 + reg[6, y, x] * s, float(hm[y, x])))
    return out


def evaluate(net, ds, dev, n=300):
    net.eval()
    tp = fp = fn = cok = 0
    with torch.no_grad():
        for i in range(min(n, len(ds))):
            x, objs = ds[i]
            X, *_ = collate([(x, objs)])
            h, r, c, f = net(X.to(dev))
            p = F.softmax(c, 1)
            clsp, clsi = p.max(1)
            dets = decode(torch.sigmoid(h)[0].cpu().numpy(), r[0].cpu().numpy(), clsi[0].cpu().numpy(), clsp[0].cpu().numpy(),
                          f.argmax(1)[0].cpu().numpy())
            used = set()
            for cx, cy, w, hh, ci, *_ in objs:
                gb = (cx - w / 2, cy - hh / 2, cx + w / 2, cy + hh / 2)
                best, bi = 0.0, -1
                for j, d in enumerate(dets):
                    if j in used:
                        continue
                    iw = min(gb[2], d[2]) - max(gb[0], d[0]); ih = min(gb[3], d[3]) - max(gb[1], d[1])
                    if iw <= 0 or ih <= 0:
                        continue
                    inter = iw * ih
                    iou = inter / ((gb[2] - gb[0]) * (gb[3] - gb[1]) + (d[2] - d[0]) * (d[3] - d[1]) - inter)
                    if iou > best:
                        best, bi = iou, j
                if best >= 0.4:
                    used.add(bi); tp += 1; cok += int(dets[bi][4] == ci)
                else:
                    fn += 1
            fp += len(dets) - len(used)
    net.train()
    return tp / max(tp + fp, 1), tp / max(tp + fn, 1), cok / max(tp, 1)


# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--train"); ap.add_argument("--val"); ap.add_argument("--vocab")
    ap.add_argument("--steps", type=int, default=200000); ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--deadline", type=float, default=0, help="hours of training at most")
    ap.add_argument("--val_every", type=int, default=5000); ap.add_argument("--init")
    ap.add_argument("--export"); ap.add_argument("--max_files", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0, help="seed for Python / NumPy / torch random generators")
    a = ap.parse_args()
    seed_everything(a.seed)
    t0 = time.time()
    if a.export:
        ck = torch.load(a.out, map_location="cpu")
        net = MathDet(len(ck["vocab"]))
        net.load_state_dict(ck["model"]); net.eval(); net.export = "feat"
        torch.onnx.export(net, torch.zeros(1, 1, 128, 256), a.export, input_names=["x"], output_names=["heat", "reg", "feat", "font"],
                          dynamic_axes={"x": {2: "H", 3: "W"}}, opset_version=17)
        np.savez(os.path.splitext(a.export)[0] + "_cls.npz", w=net.cls.weight.detach().numpy().reshape(net.cls.out_channels, -1),
                 b=net.cls.bias.detach().numpy())
        meta = {"vocab": ck["vocab"], "fonts": ck["fonts"], "flags": ck["flags"], "unit": UNIT, "stride": STRIDE,
                "params": sum(p.numel() for p in net.parameters())}
        json.dump(meta, open(os.path.splitext(a.export)[0] + ".json", "w"), ensure_ascii=False)
        print("exported", a.export, meta["params"], "params")
        return
    if not a.val:   # (validating on training crops would report training fit, not generalisation)
        ap.error("--val DIR is required for training: held-out shards (e.g. typeset_img.py on the val split)")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gv = json.load(open(a.vocab))["vocab"]
    vocab = {c: i for i, c in enumerate(sorted(k for k in gv if k not in ("<pad>",)))}
    for t in ("<unk>", "<rule>"):
        vocab.setdefault(t, len(vocab))
    tr = load_shards(a.train, a.max_files)
    va = load_shards(a.val)
    fc = collections.Counter(_fam(g[1]) for r in tr[:20000] for g in r["glyphs"])
    fonts = {f: i for i, (f, _) in enumerate(fc.most_common(N_FONT - 1))}
    flags = {}
    for r in tr[:20000]:
        for g in r["glyphs"]:
            flags.setdefault(_fam(g[1]), collections.Counter())[g[2]] += 1
    flags = {f: c.most_common(1)[0][0] for f, c in flags.items() if f in fonts}
    if a.init:   # a warm start keeps the checkpoint's font classes (their order follows the shard order it was built from)
        ck0 = torch.load(a.init, map_location="cpu")
        fonts, flags = ck0["fonts"], ck0["flags"]
    print(f"{len(tr)} train, {len(va)} val crops; {len(vocab)} classes; fonts {list(fonts)[:12]}...", flush=True)
    import gc
    tr = Packed(tr); gc.collect()
    net = MathDet(len(vocab)).to(dev)
    print(sum(p.numel() for p in net.parameters()), "params", flush=True)
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location=dev)["model"])
    dl = torch.utils.data.DataLoader(DS(tr, vocab, fonts, seed=a.seed), batch_size=a.batch, shuffle=True, num_workers=a.workers,
                                     collate_fn=collate, drop_last=True, persistent_workers=a.workers > 0)
    vds = DS(va, vocab, fonts, train=False)
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=1e-4)
    # schedule by progress = max(step share, time share of the deadline): it always anneals before the run is cut off
    def lr_at(step):
        prog = step / a.steps
        if a.deadline:
            prog = max(prog, (time.time() - t0) / 3600 / a.deadline)
        prog = min(prog, 1.0)
        warm = 0.03
        if prog < warm:
            return a.lr * (0.04 + 0.96 * prog / warm)
        return a.lr * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (prog - warm) / (1 - warm))))
    scaler = torch.cuda.amp.GradScaler(enabled=dev == "cuda")
    step, run = 0, collections.deque(maxlen=200)
    save = lambda: torch.save({"model": net.state_dict(), "vocab": vocab, "fonts": fonts, "flags": flags, "step": step}, a.out)
    done = False
    while not done:
        for X, heat, reg, rmask, cls, font in dl:
            X, heat, reg, rmask, cls, font = (t.to(dev, non_blocking=True) for t in (X, heat, reg, rmask, cls, font))
            with torch.autocast(dev, enabled=dev == "cuda"):
                out = net(X)
            loss, parts = losses([None if o is None else o.float() for o in out], heat, reg, rmask, cls, font, net)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            scaler.step(opt); scaler.update()
            for pg in opt.param_groups:
                pg["lr"] = lr_at(step + 1)
            run.append(parts); step += 1
            if step % 500 == 0:
                m = np.mean(run, 0)
                print(f"step {step} heat {m[0]:.3f} reg {m[1]:.3f} cls {m[2]:.3f} font {m[3]:.3f} | {(time.time() - t0) / 60:.0f} min", flush=True)
            out_of_time = a.deadline and ((time.time() - t0) / 3600 > a.deadline or lr_at(step) <= a.lr * 0.021)
            if step % a.val_every == 0 or step >= a.steps or out_of_time:
                P, R, C = evaluate(net, vds, dev)
                print(f"VAL step {step}: glyph precision {P:.3f} recall {R:.3f} class acc {C:.3f}", flush=True)
                save()
            if step >= a.steps or out_of_time:
                done = True
                break
    save()
    print("saved", a.out, "step", step, flush=True)


if __name__ == "__main__":
    main()
