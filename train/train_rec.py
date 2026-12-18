"""Train the line recognizer (myna_ocr.recmodel, composed head) from scratch on packed sources
(recdata/pack.py): CTC, plus the fast reading at half weight and the training-only
attention decoder at 0.3 (joint CTC / attention), a scan look added on the GPU, one-cycle LR
run on the larger of step and time progress (so a deadline run still anneals).

    python -m train.train_rec OUT_DIR --vocab V.json --codes C.npy
        --train name=PATH_PREFIX:weight,... --val name=PATH_PREFIX,...
        [--steps 400000] [--hours 9.5] [--batch 48] [--n_free N] [--workers 3] [--seed 0]
OUT_DIR/rec.pt (weights), rec_ckpt.pt (resume), train.log lines on stdout.
"""
import argparse
import copy
import json
import math
import os
import random
import time
import zlib

import numpy as np
import torch
import torch.nn.functional as F

from myna_ocr.recmodel import AuxDecoder, Recognizer, accent_codes
from train.common import edit_distance, seed_everything

KW = dict(stem_full=False, depths2d=(1, 1, 2), widths2d=(24, 48, 96, 128), n_local=int(os.environ.get("MYNA_N_LOCAL", "6")), tie_refine=True)
REC_H = 32              # crop rows (--height)
MAX_W = 1600            # longer crops are cut (with their label) out of training batches


class Source:
    def __init__(self, prefix):
        z = np.load(prefix + ".npz")
        self.off, self.nb, self.w = z["off"], z["nbytes"], z["w"]
        self.lab_off, self.lab = z["lab_off"], z["lab"]
        self.path = prefix + ".bin"
        self.f = None

    def __len__(self):
        return len(self.w)

    def get(self, i):
        if self.f is None:
            self.f = open(self.path, "rb")
        self.f.seek(int(self.off[i]))
        a = np.frombuffer(zlib.decompress(self.f.read(int(self.nb[i]))), np.uint8).reshape(REC_H, int(self.w[i]))
        return a, self.lab[self.lab_off[i]:self.lab_off[i + 1]]


def make_batch(items):
    W = (max(a.shape[1] for a, _ in items) + 7) // 8 * 8
    x = np.zeros((len(items), 1, REC_H, W), np.uint8)
    for i, (a, _) in enumerate(items):
        x[i, 0, :, :a.shape[1]] = a
    return (torch.from_numpy(x), torch.tensor([a.shape[1] for a, _ in items]),
            [torch.from_numpy(np.asarray(l, np.int64)) for _, l in items])


class Stream(torch.utils.data.IterableDataset):
    """Batches of similar width: draw POOL x batch lines (source by weight), sort by width, cut."""
    POOL = 8

    def __init__(self, specs, batch, seed):
        self.specs, self.batch, self.seed = specs, batch, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = random.Random(self.seed * 7919 + (info.id if info else 0))
        srcs = [(Source(p), w) for p, w in self.specs]
        ws = [w for _, w in srcs]
        while True:
            pool = []
            for _ in range(self.POOL * self.batch):
                s = rng.choices(srcs, weights=ws)[0][0]
                a, l = s.get(rng.randrange(len(s)))
                if a.shape[1] > MAX_W:
                    continue
                pool.append((a, l))
            pool.sort(key=lambda t: t[0].shape[1])
            chunks = [pool[i:i + self.batch] for i in range(0, len(pool), self.batch)]
            rng.shuffle(chunks)
            for c in chunks:
                yield make_batch(c)


def geo_jitter(x, w, p=0.5, zoom=(0.85, 1.2), shift=0.1):
    """Detector geometry errors (flag --geo): per line with probability p, the crop is resampled as if
    cut with an H off by a factor in `zoom` and a centre off by up to `shift` x H (rows outside the crop
    are paper).  Height stays 32; the line's width is unchanged (the scale is vertical only, as an H
    error is: the detector's centre line fixes the x range)."""
    B, _, H, W = x.shape
    dev = x.device
    on = torch.rand(B, device=dev) < p
    if not on.any():
        return x
    z = torch.empty(B, device=dev).uniform_(*zoom)          # > 1: crop cut too tall, text looks smaller
    dy = torch.empty(B, device=dev).uniform_(-shift, shift)
    z = torch.where(on, z, torch.ones_like(z)); dy = torch.where(on, dy, torch.zeros_like(dy))
    theta = torch.zeros(B, 2, 3, device=dev, dtype=x.dtype)
    theta[:, 0, 0] = 1.0
    theta[:, 1, 1] = z
    theta[:, 1, 2] = dy * 2 / 1.5                          # the crop is 1.5 H tall: shift in crop units
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def end_jitter(x, w, p=0.25, cut_max=0.2):
    """Detector line-end errors (flag --ends): per line END with probability p, one of
    cut:      the margin and up to cut_max x H of the text blanked (the line found a little short: the edge
              letter partly cut; the label keeps it),
    rule:     a vertical bar in the margin (form box, table rule, page edge),
    fragment: a sliver of another line's ink in the margin (neighbour column / word).
    The crop is 1.5 H tall (32 rows) with PAD_X = 0.25 H of margin at each end."""
    B, _, Hc, W = x.shape
    hp = Hc / 1.5
    m = max(3, round(0.25 * hp))
    sel = torch.rand(B, 2) < p
    if not sel.any():
        return x
    x = x.clone()
    for b, side in sel.nonzero().tolist():
        wb = int(w[b])
        if wb < 4 * m:
            continue
        r = random.random()
        if r < 0.5:
            c = m + int(random.uniform(0, cut_max) * hp)
            if side == 0:
                x[b, :, :, :c] = 0
            else:
                x[b, :, :, wb - c:wb] = 0
        elif r < 0.75:
            k = random.randint(1, 2); col = random.randint(0, m - 1 - k)
            c0 = col if side == 0 else wb - col - k
            r0 = random.randint(0, Hc // 5); r1 = Hc - random.randint(0, Hc // 5)
            x[b, :, r0:r1, c0:c0 + k] = torch.maximum(x[b, :, r0:r1, c0:c0 + k], torch.tensor(random.uniform(0.5, 1.0), device=x.device))
        else:
            b2 = random.randrange(B); w2 = int(w[b2]); k = random.randint(2, m - 1)
            if w2 <= k + 2 * m:
                continue
            s0 = random.randint(m, w2 - m - k)
            frag = x[b2, :, :, s0:s0 + k]
            if side == 0:
                x[b, :, :, :k] = torch.maximum(x[b, :, :, :k], frag)
            else:
                x[b, :, :, wb - k:wb] = torch.maximum(x[b, :, :, wb - k:wb], frag)
    return x


def scan_aug(x, w, p=0.3, strong=False):
    """Extra scan look on the GPU per line with probability p (the crops already carry one 60-70%
    of the time): resolution loss, blur, ink spread / thinning, bitonal, fade, noise."""
    B, _, H, W = x.shape
    dev = x.device
    on = torch.rand(B, device=dev) < p
    pick = lambda q: on & (torch.rand(B, device=dev) < q)  # noqa: E731
    y = x
    for f in ((0.3, 0.4, 0.5, 0.6, 0.7) if strong else (0.5, 0.7)):   # strong: small print read through upscaling
        m = pick(0.12 if strong else 0.15)
        if m.any():
            lo = F.interpolate(y[m], size=(max(4, round(H * f)), max(8, round(W * f))), mode="area")
            y = y.clone(); y[m] = F.interpolate(lo, size=(H, W), mode="bilinear", align_corners=False)
    m = pick(0.3)
    if m.any():
        s = float(torch.empty(1).uniform_(0.5, 1.1))
        k = torch.exp(-torch.arange(-2, 3, device=dev, dtype=x.dtype) ** 2 / (2 * s * s)); k = k / k.sum()
        z = F.conv2d(y[m], k.view(1, 1, 1, 5), padding=(0, 2))
        y = y.clone(); y[m] = F.conv2d(z, k.view(1, 1, 5, 1), padding=(2, 0))
    m = pick(0.15)
    if m.any():
        y = y.clone(); y[m] = F.max_pool2d(y[m], 3, 1, 1) * 0.6 + y[m] * 0.4
    m = pick(0.15)
    if m.any():
        y = y.clone(); y[m] = -F.max_pool2d(-y[m], 3, 1, 1) * 0.6 + y[m] * 0.4
    r = lambda lo, hi: torch.empty(B, 1, 1, 1, device=dev).uniform_(lo, hi)  # noqa: E731
    on4 = on.view(B, 1, 1, 1)
    m = pick(0.1).view(B, 1, 1, 1)
    y = torch.where(m, (y > r(0.3, 0.5)).to(y.dtype), y)
    y = torch.where(on4, y * r(0.6, 1.0) + r(0.0, 0.15) * (1 - y), y)
    y = torch.where(on4, y + torch.randn_like(y) * r(0.0, 0.06), y)
    cols = torch.arange(W, device=dev)[None, None, None] < w.to(dev).view(B, 1, 1, 1)
    return (y.clamp(0, 1) * cols).to(x.dtype)


@torch.no_grad()
def evaluate(net, src, n, dev, bs=8):
    """Greedy CER (%) on the first n lines of a source no wider than MAX_W (all classes scored)."""
    net.eval()
    idx = [i for i in range(len(src)) if src.w[i] <= MAX_W][:n]
    err = tot = 0
    for i in range(0, len(idx), bs):
        x, w, tg = make_batch([src.get(j) for j in idx[i:i + bs]])
        with torch.autocast("cuda", torch.float16, enabled=dev == "cuda"):
            lp = net(x.to(dev).float() / 255.0, w.to(dev))[0]
        nfr = torch.div(w + 3, 4, rounding_mode="floor") * net.up
        for k, (seq, m) in enumerate(zip(lp.argmax(-1).cpu().numpy(), nfr.numpy())):
            out, prev = [], 0
            for c in seq[:m]:
                if c != prev and c != 0:
                    out.append(int(c))
                prev = c
            t = tg[k].tolist()
            err += edit_distance(out, t); tot += len(t)
    net.train()
    return 100.0 * err / max(tot, 1)


class Sampler:
    """Classes scored in a training step (sampled softmax): every free class, the batch's target
    classes, up to FAM_K other members of each target's visual family (its lookalikes) and N_RAND
    random others.  -> (active [A] 0-based class ids, remap [V+1] class id -> 1..A)."""
    FAM_K, N_RAND = 24, 256

    def __init__(self, codes, n_free, V, dev):
        self.V, self.n_free, self.dev = V, n_free, dev
        fam = {}
        for i in range(n_free, V):
            fam.setdefault((int(codes[i, 0]), int(codes[i, 1])), []).append(i)
        self.fam_of = {i: fam[(int(codes[i, 0]), int(codes[i, 1]))] for i in range(n_free, V)}

    def __call__(self, tgt):
        cls = set(range(self.n_free))
        t = {int(c) - 1 for x in tgt for c in x.tolist()}
        cls |= t
        for c in t:
            f = self.fam_of.get(c)
            if f:
                cls.update(random.sample(f, min(self.FAM_K, len(f))))
        cls.update(random.sample(range(self.V), self.N_RAND))
        act = torch.tensor(sorted(cls), dtype=torch.long)
        remap = torch.zeros(self.V + 1, dtype=torch.long)
        remap[act + 1] = torch.arange(1, len(act) + 1)
        return act.to(self.dev), remap


def one_cycle(opt, p, top):
    if p < 0.05:
        c, lo, hi = (1 - math.cos(math.pi * p / 0.05)) / 2, top / 25, top
    else:
        c, lo, hi = (1 - math.cos(math.pi * (p - 0.05) / 0.95)) / 2, top, top / 25 / 1e4
    for g in opt.param_groups:
        g["lr"] = lo + (hi - lo) * c
        g["betas"] = (0.85 + 0.1 * (c if p >= 0.05 else 1 - c), g["betas"][1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--vocab", required=True); ap.add_argument("--codes", required=True)
    ap.add_argument("--train", required=True); ap.add_argument("--val", default="")
    ap.add_argument("--steps", type=int, default=400000); ap.add_argument("--hours", type=float, default=0)
    ap.add_argument("--batch", type=int, default=48); ap.add_argument("--n_free", type=int, default=None,
                                                           help="free prototypes (default: the vocab's \"free\" count)")
    ap.add_argument("--lr", type=float, default=1.5e-3); ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--val_n", type=int, default=1500); ap.add_argument("--eval_every", type=int, default=10000)
    ap.add_argument("--ckpt_every", type=int, default=5000)
    ap.add_argument("--init", default="", help="weights to start from (fresh optimizer and schedule)")
    ap.add_argument("--geo", action="store_true", help="detector-geometry jitter augmentation")
    ap.add_argument("--res_strong", action="store_true", help="stronger resolution-loss augmentation")
    ap.add_argument("--aug_p", type=float, default=0.3)
    ap.add_argument("--elapsed", type=float, default=0.0, help="hours already trained (a resumed run keeps its schedule)")
    ap.add_argument("--accents", action="store_true", help="accent composition in the head (base + mark vectors)")
    ap.add_argument("--distill", type=float, default=0.0,
                    help="weight of clean-to-degraded self-distillation: an EMA copy reads the line before "
                         "the scan augmentation, the model matches it frame by frame (KL) on the augmented one")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--ends", action="store_true", help="line-end augmentation (end_jitter)")
    ap.add_argument("--geo_distill", action="store_true", help="--geo jitter after the teacher's copy (student only)")
    ap.add_argument("--zone", action="store_true", help="row-preserving height collapse (Recognizer.set_zone)")
    ap.add_argument("--bidir", action="store_true", help="a second auxiliary decoder reads the label right to left")
    ap.add_argument("--stem_v", type=int, default=2, help="vertical stride of the stem's second conv (1: finer rows)")
    ap.add_argument("--up", type=int, default=2, help="CTC slots per frame in the composed head (4: twice the label room)")
    ap.add_argument("--height", type=int, default=32, help="crop rows of the packs (all train and val packs alike)")
    # a smaller student (fewer blocks, narrower window) distilled from a fixed full-size teacher
    ap.add_argument("--n_global", type=int, default=2); ap.add_argument("--window", type=int, default=128)
    ap.add_argument("--n_local", type=int, default=0, help="local blocks (0: KW's, MYNA_N_LOCAL / 6)")
    ap.add_argument("--kd_teacher", default="", help="frozen full-size model (default architecture) whose frame distribution the student also matches")
    ap.add_argument("--kd", type=float, default=1.0, help="weight of the --kd_teacher KL")
    ap.add_argument("--seed", type=int, default=0, help="seed for Python / NumPy / torch random generators")
    a = ap.parse_args()
    seed_everything(a.seed)
    global REC_H
    REC_H = a.height
    # a batch carries one label tensor per line: with the default fd sharing each is an open file in
    # the main process, which can exhaust a low `ulimit -n`
    torch.multiprocessing.set_sharing_strategy("file_system")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda" and os.environ.get("MYNA_GPU_GB"):   # shared GPU: a hard cap on this process's memory
        gb = float(os.environ["MYNA_GPU_GB"])
        torch.cuda.set_per_process_memory_fraction(min(1.0, gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))
        print(f"GPU memory capped at {gb:.0f} GB", flush=True)
    os.makedirs(a.out, exist_ok=True)
    vj = json.load(open(a.vocab))
    V = len(vj["classes"])
    if a.n_free is None:
        a.n_free = int(vj.get("free", 1000))
        print(f"n_free {a.n_free} (from the vocab)", flush=True)
    else:
        print(f"n_free {a.n_free} (--n_free)", flush=True)
    codes = torch.tensor(np.load(a.codes))
    specs = []
    for part in a.train.split(","):
        name, rest = part.split("=", 1)
        p, w = rest.rsplit(":", 1)
        specs.append((p, float(w)))
        print(f"train {name}: {len(Source(p))} lines, weight {w}", flush=True)
    vals = {}
    for part in [p for p in a.val.split(",") if p]:
        name, p = part.split("=", 1)
        vals[name] = Source(p)
    kw = dict(KW)
    if a.n_local:
        kw["n_local"] = a.n_local
    net = Recognizer(vocab=V, act="relu", head="composed", up=a.up, mask_pad="1d", zero2d=True, codes=codes,
                     n_free=a.n_free, stem_v=a.stem_v, height=a.height, n_global=a.n_global, window=a.window, **kw).to(dev)
    if a.zone:
        net.set_zone().to(dev)
        print("zone path (row-preserving collapse)", flush=True)
    if a.accents:
        bi, mi = accent_codes([c["char"] for c in json.load(open(a.vocab))["classes"]])
        net.head.set_accents(bi.to(dev), mi.to(dev))
        net.head.to(dev)
        print(f"accent composition: {int((bi > 0).sum())} classes, {int(bi.max())} bases, {int(mi.max())} marks", flush=True)
    print(f"{sum(p.numel() for p in net.parameters()):,} params ({V} classes, {a.n_free} free prototypes)", flush=True)
    AD = AuxDecoder(net.head.norm.normalized_shape[0], V).to(dev)
    ADr = AuxDecoder(net.head.norm.normalized_shape[0], V).to(dev) if a.bidir else None
    opt = torch.optim.AdamW(list(net.parameters()) + list(AD.parameters()) + (list(ADr.parameters()) if ADr else []),
                            lr=a.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    ck = os.path.join(a.out, "rec_ckpt.pt")
    first = 1
    if a.init and not os.path.exists(ck):
        sd = torch.load(a.init, map_location=dev); sd = dict(sd.get("net", sd))
        for k in ("head.to_q.weight", "head.to_q.bias", "head.to_blank.weight", "head.to_blank.bias"):
            mine = net.state_dict()[k]
            if k in sd and sd[k].shape != mine.shape:   # init from an up=2 head: slot j of the new head starts as old slot j*up0//up
                u0, u = sd[k].shape[0] // (mine.shape[0] // a.up), a.up; r = mine.shape[0] // u
                old = sd[k].reshape(u0, r, *sd[k].shape[1:])
                sd[k] = old[[j * u0 // u for j in range(u)]].reshape(mine.shape).clone() + 0.01 * torch.randn_like(mine) * old.std()
                print(f"init {k}: slots {u0} -> {u}", flush=True)
        nl = len(net.local)
        drop = [k for k in sd if (k.startswith("glob.") and int(k.split(".")[1]) >= len(net.glob))
                or (k.startswith("local.") and int(k.split(".")[1]) >= nl)]
        if drop:   # a smaller student: the dropped blocks' weights go, the last local block takes the old last one's SE gate
            old_last = max(int(k.split(".")[1]) for k in sd if k.startswith("local."))
            for k in [k for k in sd if k.startswith(f"local.{old_last}.se.")]:
                sd[f"local.{nl - 1}.se." + k.split(".se.", 1)[1]] = sd[k]
            for k in drop:
                sd.pop(k, None)
            print(f"init: {len(drop)} tensors of dropped blocks left out", flush=True)
        miss = net.load_state_dict(sd, strict=False)
        assert not miss.unexpected_keys and all((k.startswith("head.") and k.split(".")[1] in ("Gb", "Mk", "base_idx", "mark_idx")
                                                     or k.startswith("zone.")) for k in miss.missing_keys), miss
        print(f"init from {a.init}" + (f" (new: {', '.join(miss.missing_keys)})" if miss.missing_keys else ""), flush=True)
    if os.path.exists(ck):
        s = torch.load(ck, map_location=dev)
        net.load_state_dict(s["net"]); AD.load_state_dict(s["ad"]); opt.load_state_dict(s["opt"])
        if ADr is not None and "adr" in s:
            ADr.load_state_dict(s["adr"])
        first = s["step"] + 1
        print(f"resumed at step {s['step']}", flush=True)
    dl = iter(torch.utils.data.DataLoader(Stream(specs, a.batch, first + a.seed * 1_000_003), batch_size=None, num_workers=a.workers,
                                          persistent_workers=a.workers > 0, prefetch_factor=6 if a.workers else None))
    sampler = Sampler(codes, a.n_free, V, dev)
    teacher = None
    if a.distill:
        teacher = copy.deepcopy(net).eval()
        if os.path.exists(ck) and "teacher" in torch.load(ck, map_location="cpu"):
            teacher.load_state_dict(torch.load(ck, map_location=dev)["teacher"])
        for q in teacher.parameters():
            q.requires_grad_(False)
    kd_t = None
    if a.kd_teacher:
        kd_t = Recognizer(vocab=V, act="relu", head="composed", up=a.up, mask_pad="1d", zero2d=True, codes=codes,
                          n_free=a.n_free, stem_v=a.stem_v, height=a.height, **KW).to(dev)
        st_ = torch.load(a.kd_teacher, map_location=dev); kd_t.load_state_dict(st_.get("net", st_))
        kd_t.eval()
        for q in kd_t.parameters():
            q.requires_grad_(False)
        print(f"kd teacher {a.kd_teacher}: {sum(q.numel() for q in kd_t.parameters()):,} params, weight {a.kd}", flush=True)
    t0 = time.time() - a.elapsed * 3600
    budget = a.hours * 3600 if a.hours else float("inf")
    tl, tn, tw = 0.0, 0, time.time()
    for step in range(first, a.steps + 1):
        p = max((step - 1) / a.steps, (time.time() - t0) / budget)
        if p >= 1:
            print(f"time budget used at step {step - 1}", flush=True)
            break
        one_cycle(opt, p, a.lr)
        x, w, tgt = next(dl)
        x = x.to(dev, non_blocking=True).float() / 255.0
        if a.geo and not a.geo_distill:
            x = geo_jitter(x, w)
        x_clean = x
        if a.geo and a.geo_distill:      # geometry errors on the student only: the teacher reads the exact crop
            x = geo_jitter(x, w)
        if a.ends:
            x = end_jitter(x, w)
        x = scan_aug(x, w, a.aug_p, a.res_strong)
        n = torch.div(w + 3, 4, rounding_mode="floor") * net.up
        L = torch.tensor([len(t) for t in tgt])
        act, remap = sampler(tgt)
        net.head.active = act
        tcat = remap[torch.cat(tgt)].to(dev)
        with torch.autocast("cuda", torch.float16, enabled=dev == "cuda"):
            logp, _, _ = net(x, w.to(dev))
        loss = F.ctc_loss(logp.float().transpose(0, 1), tcat, n, L, blank=0, zero_infinity=True)
        if "fast" in net.aux:
            loss = loss + 0.5 * F.ctc_loss(net.aux["fast"].float().transpose(0, 1), tcat, n, L,
                                           blank=0, zero_infinity=True)
        if teacher is not None:          # clean-to-degraded self-distillation (same frames: geometry is shared)
            teacher.head.active = act
            with torch.no_grad(), torch.autocast("cuda", torch.float16, enabled=dev == "cuda"):
                lt, _, _ = teacher(x_clean, w.to(dev))
            lt, ls = lt.float(), logp.float()
            valid = (torch.arange(ls.shape[1], device=dev)[None] < n.to(dev)[:, None]).float()
            kl = (lt.exp() * (lt - ls)).sum(-1)
            loss = loss + a.distill * (kl * valid).sum() / valid.sum().clamp(min=1)
            teacher.head.active = None
        if kd_t is not None:             # the fixed full-size teacher reads the same (augmented) line: same frames
            kd_t.head.active = act
            with torch.no_grad(), torch.autocast("cuda", torch.float16, enabled=dev == "cuda"):
                lk, _, _ = kd_t(x, w.to(dev))
            lk, ls = lk.float(), logp.float()
            valid = (torch.arange(ls.shape[1], device=dev)[None] < n.to(dev)[:, None]).float()
            kl = (lk.exp() * (lk - ls)).sum(-1)
            loss = loss + a.kd * (kl * valid).sum() / valid.sum().clamp(min=1)
            kd_t.head.active = None
        net.head.active = None
        with torch.autocast("cuda", torch.float16, enabled=dev == "cuda"):
            loss = loss + 0.3 * AD(net.aux["feats"], net.aux["keep"], tgt)
            if ADr is not None:          # right to left: the frames reversed in time, the label reversed
                fr, kr = net.aux["feats"], net.aux["keep"]
                idx = (kr.sum(1, keepdim=True) - 1 - torch.arange(fr.shape[1], device=dev)[None]).clamp(min=0)
                fr = torch.where(kr[..., None], fr.gather(1, idx[..., None].expand_as(fr)), fr)
                loss = loss + 0.3 * ADr(fr, kr, [t.flip(0) for t in tgt])
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt); scaler.update()
        if teacher is not None:
            with torch.no_grad():
                for qt, qs in zip(teacher.parameters(), net.parameters()):
                    qt.mul_(a.ema).add_(qs.detach(), alpha=1 - a.ema)
                for bt, bs in zip(teacher.buffers(), net.buffers()):
                    bt.copy_(bs)
        tl += float(loss); tn += 1
        if step % 500 == 0:
            print(f"step {step} loss {tl / tn:.3f} lr {opt.param_groups[0]['lr']:.2e} "
                  f"{1000 * (time.time() - tw) / tn:.0f} ms/step ({(time.time() - t0) / 3600:.2f} h)", flush=True)
            tl, tn, tw = 0.0, 0, time.time()
        if vals and step % a.eval_every == 0:
            print("  val CER " + " ".join(f"{k} {evaluate(net, s, a.val_n, dev):.2f}" for k, s in vals.items()), flush=True)
        if step % a.ckpt_every == 0:
            torch.save({"net": net.state_dict(), "ad": AD.state_dict(), "opt": opt.state_dict(), "step": step,
                        **({"adr": ADr.state_dict()} if ADr is not None else {}),
                        **({"teacher": teacher.state_dict()} if teacher is not None else {})}, ck + ".tmp")
            os.replace(ck + ".tmp", ck)
    torch.save(net.state_dict(), os.path.join(a.out, "rec.pt.tmp"))
    os.replace(os.path.join(a.out, "rec.pt.tmp"), os.path.join(a.out, "rec.pt"))
    if vals:
        print("final val CER " + " ".join(f"{k} {evaluate(net, s, 100000, dev):.2f}" for k, s in vals.items()), flush=True)
    print("TRAINDONE", flush=True)


if __name__ == "__main__":
    main()
