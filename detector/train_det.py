"""Train LineNet2 on detpages directories.

    python -m detector.train_det OUT.pt --data DIR:WEIGHT[,DIR:WEIGHT ...] [--steps 40000] [--width 1.0] [--seed 1]

Each step draws a batch of 512 x 512 crops: a source by its weight, a page, a scale around the
pipeline's (long side 1024, x0.7-1.4 log-uniform; 15% at the second pass's 1.5-2.2x), a small turn,
a crop centred on a line most of the time, then scan and camera damage (contrast, gamma, blur,
noise, low resolution, JPEG, shading).  Loss: core BCE + soft dice (no loss on ignore regions),
L1 on the centre offset and the log height over core pixels.
Device: cuda when available, else cpu; the DEV environment variable overrides.
"""
import argparse
import json
import math
import os
import random
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from detector import det2
from train.common import seed_everything

S = 512
cv2.setNumThreads(1)


def load_pages(spec):
    """spec: DIR:WEIGHT or DIR@PREFIX:WEIGHT (the pages whose id starts with PREFIX), comma-separated."""
    srcs = []
    for part in spec.split(","):
        d, w = part.rsplit(":", 1)
        d, pre = d.rsplit("@", 1) if "@" in d and "/" not in d.rsplit("@", 1)[1] else (d, "")  # a path may hold "@"
        rows = [json.loads(l) for l in open(os.path.join(d, "pages.jsonl"))]
        rows = [r for r in rows if r["lines"] and r["id"].startswith(pre)]
        srcs.append((d, float(w), rows))
        print(f"{d}@{pre}: {len(rows)} pages, weight {w}", flush=True)
    return srcs


def read_scaled(path, f):
    """The page at scale f (JPEG's own reduced decode when f is small: much faster)."""
    red = 1
    if f <= 0.25:
        red = 4
    elif f <= 0.5:
        red = 2
    g = cv2.imread(path, {1: cv2.IMREAD_GRAYSCALE, 2: cv2.IMREAD_REDUCED_GRAYSCALE_2, 4: cv2.IMREAD_REDUCED_GRAYSCALE_4}[red])
    f2 = f * red
    if abs(f2 - 1) > 1e-3:
        g = cv2.resize(g, (max(1, round(g.shape[1] * f2)), max(1, round(g.shape[0] * f2))),
                       interpolation=cv2.INTER_AREA if f2 < 1 else cv2.INTER_LINEAR)
    return g


def damage(g, rng):
    g = g.astype(np.float32)
    if rng.random() < 0.7:  # contrast and paper tone
        paper = rng.uniform(170, 255)
        inkv = rng.uniform(0, 110)
        g = inkv + (g / 255.0) * (paper - inkv)
    if rng.random() < 0.3:
        g = 255 * (g / 255.0).clip(0, 1) ** rng.uniform(0.6, 1.6)
    if rng.random() < 0.25:  # shading: a camera page, a fold
        h, w = g.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        a = rng.uniform(0, 2 * math.pi)
        ramp = (np.cos(a) * xx + np.sin(a) * yy) / max(h, w)
        g = g * (1 - rng.uniform(0.1, 0.45) * (ramp - ramp.min()) / max(float(np.ptp(ramp)), 1e-3))
    if rng.random() < 0.2:  # low resolution
        f = rng.uniform(0.4, 0.8)
        h, w = g.shape
        g = cv2.resize(cv2.resize(g, (max(8, int(w * f)), max(8, int(h * f))), interpolation=cv2.INTER_AREA), (w, h))
    if rng.random() < 0.3:
        g = cv2.GaussianBlur(g, (0, 0), rng.uniform(0.3, 1.3))
    if rng.random() < 0.35:
        g = g + np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(2, 14), g.shape)
    g = np.clip(g, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        ok, enc = cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(25, 90)])
        g = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    return g


def sample(d, r, rng):
    """One training crop: (ink map [S, S], core, off, logh, weight, reg)."""
    W0, H0 = r["w"], r["h"]
    base = 1024 / max(W0, H0)
    f = base * math.exp(rng.uniform(math.log(0.7), math.log(1.4)))
    if rng.random() < 0.15:
        f = base * rng.uniform(1.5, 2.2)
    f = min(f, 1.0) if max(W0, H0) * f > 2048 else f
    g = read_scaled(os.path.join(d, r["id"] + ".jpg"), f)
    f = g.shape[1] / W0  # the scale actually used
    ang = rng.uniform(-1.5, 1.5) if rng.random() < 0.5 else (rng.uniform(-5, 5) if rng.random() < 0.2 else 0.0)
    # crop centre: on a line (80%) or anywhere
    if rng.random() < 0.8:
        ln = rng.choice(r["lines"])
        c = np.array(ln["c"])
        t = rng.random()
        cx, cy = (c[0] + t * (c[-1] - c[0])) * f
        cx += rng.uniform(-S / 3, S / 3); cy += rng.uniform(-S / 3, S / 3)
    else:
        cx, cy = rng.uniform(0, g.shape[1]), rng.uniform(0, g.shape[0])
    M = cv2.getRotationMatrix2D((float(cx), float(cy)), ang, 1.0)
    M[0, 2] += S / 2 - cx
    M[1, 2] += S / 2 - cy
    crop = cv2.warpAffine(g, M, (S, S), flags=cv2.INTER_LINEAR, borderValue=255)
    crop = damage(crop, rng)
    tf = lambda p: (np.asarray(p, np.float32) * f) @ M[:, :2].T + M[:, 2]  # noqa: E731
    lines = []
    for ln in r["lines"]:
        c = tf(ln["c"])
        if c[-1, 0] < -50 or c[0, 0] > S + 50 or c[:, 1].max() < -50 or c[:, 1].min() > S + 50:
            continue
        c = c[np.argsort(c[:, 0])]
        lines.append((c, ln["h"] * f))
    ignore = []
    for b in r["ignore"]:
        q = tf([[b[0], b[1]], [b[2], b[1]], [b[0], b[3]], [b[2], b[3]]])
        ignore.append([q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()])
    core, off, logh, weight, reg = det2.encode(lines, ignore, (S, S), (S, S))
    x = 1.0 - crop.astype(np.float32) / 255.0
    return x, core, off, logh, weight, reg


class Pages(torch.utils.data.IterableDataset):
    def __init__(self, srcs, seed):
        self.srcs, self.seed = srcs, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = random.Random(self.seed * 1000 + (info.id if info else 0))
        ws = [w for _, w, _ in self.srcs]
        while True:
            d, _, rows = rng.choices(self.srcs, weights=ws)[0]
            try:
                yield sample(d, rng.choice(rows), rng)
            except Exception as e:  # noqa: BLE001  a bad page is skipped
                print("skip:", e, flush=True)


def loss_fn(out, core, off, logh, weight, reg):
    logit = out[:, 0]
    bce = (F.binary_cross_entropy_with_logits(logit, core, reduction="none") * weight).sum() / weight.sum().clamp(min=1)
    p = torch.sigmoid(logit) * weight
    t = core * weight
    dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)
    m = reg.float()
    n = m.sum().clamp(min=1)
    l_off = (F.smooth_l1_loss(out[:, 1], off, reduction="none", beta=0.05) * m).sum() / n
    l_h = (F.smooth_l1_loss(out[:, 2], logh, reduction="none", beta=0.1) * m).sum() / n
    return bce + dice + 2 * l_off + l_h, (bce.item(), dice.item(), l_off.item(), l_h.item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--data", required=True)
    ap.add_argument("--val", default="")
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--width", type=float, default=1.0)
    ap.add_argument("--fast", action="store_true", help="det2.build's fast variant")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--deadline", type=float, default=0, help="hours: stop and save before this")
    ap.add_argument("--init", default="")
    ap.add_argument("--seed", type=int, default=1, help="seed for the page sampler and torch")
    a = ap.parse_args()
    seed_everything(a.seed)
    dev = os.environ.get("DEV") or ("cuda" if torch.cuda.is_available() else "cpu")   # DEV overrides
    t_start = time.time()
    srcs = load_pages(a.data)
    model = det2.build(a.width, a.fast).to(dev)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location=dev)["model"])
    print(f"{sum(p.numel() for p in model.parameters())} params", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    warm = 1000

    def progress(s):
        """How far through the run: by steps, or by time when a deadline comes first (the schedule
        anneals fully either way)."""
        p = s / a.steps
        if a.deadline:
            p = max(p, (time.time() - t_start) / (a.deadline * 3600))
        return min(1.0, p)

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * progress(s))))
    dl = torch.utils.data.DataLoader(Pages(srcs, a.seed), batch_size=a.batch, num_workers=a.workers, persistent_workers=a.workers > 0,
                                     prefetch_factor=4 if a.workers else None)
    val = None
    if a.val:
        vs = load_pages(a.val)
        rng = random.Random(7)
        val = [sample(d, rng.choice(rows), rng) for d, _, rows in vs for _ in range(64)]
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    t0, acc = time.time(), np.zeros(4)
    step = 0
    for batch in dl:
        x, core, off, logh, weight, reg = (b.to(dev, non_blocking=True) for b in batch)
        model.train()
        with torch.autocast(dev, enabled=dev == "cuda"):
            out = model(x[:, None])
        loss, parts = loss_fn(out.float(), core, off, logh, weight, reg)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        acc += parts
        step += 1
        if step % 200 == 0:
            msg = f"step {step} bce {acc[0] / 200:.4f} dice {acc[1] / 200:.4f} off {acc[2] / 200:.4f} logh {acc[3] / 200:.4f} lr {sched.get_last_lr()[0]:.2e} | {1000 * (time.time() - t0) / 200:.0f} ms/step"
            acc[:] = 0
            t0 = time.time()
            if val and step % 2000 == 0:
                model.eval()
                vl = np.zeros(4)
                with torch.no_grad():
                    for i in range(0, len(val), 32):
                        vb = [torch.from_numpy(np.stack([v[k] for v in val[i:i + 32]])).to(dev) for k in range(6)]
                        o = model(vb[0][:, None])
                        vl += np.array(loss_fn(o.float(), *vb[1:])[1]) * len(val[i:i + 32])
                vl /= len(val)
                msg += f" | val bce {vl[0]:.4f} dice {vl[1]:.4f} off {vl[2]:.4f} logh {vl[3]:.4f}"
            print(msg, flush=True)
        if step % 5000 == 0 or step == a.steps:
            torch.save({"model": model.state_dict(), "width": a.width, "fast": a.fast, "step": step}, a.out)
        if step >= a.steps or progress(step) >= 1.0:
            break
    torch.save({"model": model.state_dict(), "width": a.width, "fast": a.fast, "step": step}, a.out)
    print(f"saved {a.out} at step {step}", flush=True)


if __name__ == "__main__":
    main()
