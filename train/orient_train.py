"""Orientation net: a line crop as Converter.orient's probe cuts it -> upright / sideways / upside down.
Data: orient_data.py (our pages turned 0-3 quarters, our detector's lines) + synthetic lines of every
script (packs; upright, and turned half a turn = upside down), so up / down is not learnt on Latin alone.
Pages are split by index (every 10th page's lines -> validation).
    python -m train.orient_train DATA.npz OUT_DIR [--steps 30000] [--recdata DIR] [--seed 0]
--recdata: the folder holding pack/ (default $MYNA_DATA/recdata)."""
import argparse, os, random, time
import numpy as np
import torch, torch.nn.functional as F
from train.common import data_dir, seed_everything
from train.router_train import Router, batch, TRAIN as RTRAIN
from train.train_rec import Source, scan_aug
OC = 384


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("out")
    ap.add_argument("--steps", type=int, default=30000); ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--lr", type=float, default=3e-3); ap.add_argument("--widths", default="16,32,48,64")
    ap.add_argument("--recdata", default=str(data_dir("recdata")), help="folder holding pack/")
    ap.add_argument("--seed", type=int, default=0, help="seed for the sampler (random.Random) and torch")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    seed_everything(a.seed)
    R = a.recdata.rstrip("/") + "/"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = random.Random(a.seed)
    z = np.load(a.data); X, W, Y = z["x"], z["w"].astype(int), z["y"].astype(int)
    blk = z["page"]                     # split by page
    val = (blk // 4) % 10 == 0          # blocks of 4 consecutive pages: every quarter turn (page % 4) in validation
    tr_idx, va_idx = np.flatnonzero(~val), np.flatnonzero(val)
    print(f"page lines: train {len(tr_idx)} val {len(va_idx)}; labels {np.bincount(Y, minlength=3).tolist()}", flush=True)
    # synthetic lines of every script: contiguous runs (sequential reads), first OC columns
    syn = []
    names = [n for g in ("C", "W") for n in RTRAIN[g] if n.startswith("syn_")] + ["syn_Latn", "syn_Cyrl", "syn_Grek", "syn_HndL", "syn_Lat_typ"]
    for n in names:
        s = Source(R + "pack/" + n); st = rng.randrange(0, max(1, len(s) - 1500))
        for i in range(st, min(len(s), st + 1500)):
            syn.append(np.ascontiguousarray(s.get(i)[0][:, :OC]))
        s.f.close(); s.f = None
    rng.shuffle(syn); nsv = len(syn) // 10
    syn_va, syn_tr = syn[:nsv], syn[nsv:]
    print(f"synthetic lines: train {len(syn_tr)} val {len(syn_va)} from {len(names)} packs", flush=True)
    net = Router(tuple(int(c) for c in a.widths.split(","))).to(dev)
    print(sum(p.numel() for p in net.parameters()), "params", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    t0 = time.time(); tl = tn = 0
    for step in range(1, a.steps + 1):
        items = []
        for _ in range(a.batch):
            if rng.random() < 0.7:
                i = int(rng.choice(tr_idx)); items.append((X[i, :, :W[i]], int(Y[i])))
            else:
                im = rng.choice(syn_tr)
                items.append((np.ascontiguousarray(im[::-1, ::-1]), 2) if rng.random() < 0.5 else (im, 0))
        x, w, y = batch(items); x = x.to(dev).float() / 255; w = w.to(dev); y = y.to(dev)
        x = scan_aug(x, w, 0.4, True)
        loss = F.cross_entropy(net(x, w), y)
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        tl += float(loss); tn += 1
        if step % 1000 == 0:
            print(f"step {step} loss {tl / tn:.4f} ({time.time() - t0:.0f}s)", flush=True); tl = tn = 0
    torch.save(net.state_dict(), f"{a.out}/orient.pt")
    net.eval()

    @torch.no_grad()
    def probs(items):
        out = []
        for k in range(0, len(items), 128):
            x, w, _ = batch(items[k:k + 128]); out.append(F.softmax(net(x.to(dev).float() / 255, w.to(dev)), -1).cpu().numpy())
        return np.concatenate(out)
    p = probs([(X[i, :, :W[i]], int(Y[i])) for i in va_idx]); yv = Y[va_idx]
    conf = np.zeros((3, 3), int)
    for t, q in zip(yv, p.argmax(1)): conf[t, q] += 1
    print("page-line val confusion (rows true up/side/down):\n", conf, f"\nacc {conf.trace() / conf.sum():.4f}", flush=True)
    ps = probs([(im, 0) for im in syn_va] + [(np.ascontiguousarray(im[::-1, ::-1]), 2) for im in syn_va])
    ys = np.array([0] * len(syn_va) + [2] * len(syn_va))
    print(f"synthetic all-script up/down val acc {(ps.argmax(1) == ys).mean():.4f}", flush=True)
    # page decisions on held-out pages: mean p over a page's lines (as the probe averages its sample)
    dec = []
    for b in np.unique(blk[va_idx]):
        m = blk[va_idx] == b
        if len(set(yv[m])) == 1:
            dec.append(int(p[m].mean(0).argmax() == yv[m][0]))
    print(f"held-out pages: {np.mean(dec):.4f} decided right ({len(dec)})", flush=True)
    np.savez(f"{a.out}/val_probs.npz", p=p, y=yv, blk=blk[va_idx])
    net.cpu()
    torch.onnx.export(net, (torch.rand(2, 1, 32, OC), torch.tensor([OC, 200])), f"{a.out}/orient.onnx", input_names=["x", "widths"],
                      output_names=["logits"], dynamic_axes={"x": {0: "B", 3: "W"}, "widths": {0: "B"}}, opset_version=17, dynamo=False)
    print("ORIENTTRAINDONE", flush=True)


if __name__ == "__main__":
    main()
