"""Line-refine net (detector geometry correction): a detector line's generous cut (refine_data.refine_crop, 48 rows) ->
(th, ty): log(H_fontbox / H_det) and (centre_fontbox - centre_det) / H_det.  Rows are kept apart to the end
(the answer is a vertical position), columns are averaged (one height and offset per line).

    python -m train.refine_train 'DATA_GLOB' OUT_DIR [--epochs 12] [--val VAL_GLOB] [--seed 0]
-> OUT_DIR/refine.pt, refine.onnx (inputs x [B,1,48,W] float 0..1, w [B] int64 -> out [B,2])
"""
import argparse, glob, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from train.common import seed_everything

class RefineNet(nn.Module):
    def __init__(self, c=(16, 32, 48, 64), d=64):
        super().__init__()
        def blk(i, o, s):
            return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                 nn.Conv2d(o, o, 3, 1, 1, groups=o, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
        self.f = nn.Sequential(blk(1, c[0], 2), blk(c[0], c[1], 2), blk(c[1], c[2], 2), blk(c[2], c[3], (2, 1)))  # 48 -> 3 rows, W/8
        self.col = nn.Sequential(nn.Conv1d(c[3] * 3, d, 1), nn.ReLU(inplace=True))
        self.out = nn.Linear(2 * d, 2)

    def forward(self, x, w):
        h = self.f(x)                                   # [B, C, 3, W/8]
        h = self.col(h.flatten(1, 2))                   # [B, d, T]
        T = h.shape[-1]
        n = torch.clamp(torch.div(w + 7, 8, rounding_mode="floor"), 1, T)
        m = (torch.arange(T, device=x.device)[None] < n[:, None]).to(h.dtype)[:, None]
        mean = (h * m).sum(-1) / m.sum(-1)
        mx = (h * m - (1 - m) * 1e4).amax(-1)
        return self.out(torch.cat([mean, mx], 1))

def load(pattern):
    X, W, Y, C = [], [], [], []
    for f in sorted(glob.glob(pattern)):
        z = np.load(f); X.append(z["x"]); W.append(z["w"]); Y.append(np.stack([z["th"], z["ty"]], 1)); C.append(z["cond"])
    return np.concatenate(X), np.concatenate(W).astype(np.int64), np.concatenate(Y), np.concatenate(C)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("out"); ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--val", default=""); ap.add_argument("--batch", type=int, default=256); ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0, help="seed for the epoch order, the flips and torch")
    a = ap.parse_args()
    seed_everything(a.seed)
    npr = np.random.default_rng(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    X, W, Y, C = load(a.data)
    if a.val:
        Xv, Wv, Yv, Cv = load(a.val)
    else:
        k = len(X) // 20; Xv, Wv, Yv, Cv = X[-k:], W[-k:], Y[-k:], C[-k:]; X, W, Y, C = X[:-k], W[:-k], Y[:-k], C[:-k]
    print(f"train {len(X)}  val {len(Xv)}  on {dev}", flush=True)
    mu = Y.mean(0)
    for cnd in ("clean", "scan", "hard"):
        m = Cv == cnd
        if m.any(): print(f"  baseline (fixed correction) {cnd}: |th| {np.abs(Yv[m,0]-mu[0]).mean():.4f} |ty| {np.abs(Yv[m,1]-mu[1]).mean():.4f}", flush=True)
    net = RefineNet().to(dev)
    print(f"{sum(p.numel() for p in net.parameters()):,} params", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * (len(X) // a.batch); sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
    mu_t = torch.tensor(mu, device=dev)
    def evaluate():
        net.eval(); P = []
        with torch.no_grad():
            for i in range(0, len(Xv), 512):
                x = torch.from_numpy(Xv[i:i+512]).to(dev).float()[:, None] / 255
                P.append((net(x, torch.from_numpy(Wv[i:i+512]).to(dev)) + mu_t).cpu().numpy())
        net.train(); P = np.concatenate(P)
        return " ".join(f"{c}: |th| {np.abs(P[Cv==c,0]-Yv[Cv==c,0]).mean():.4f} |ty| {np.abs(P[Cv==c,1]-Yv[Cv==c,1]).mean():.4f}" for c in ("clean", "scan", "hard") if (Cv == c).any())
    t0 = time.time(); step = 0
    for ep in range(a.epochs):
        perm = npr.permutation(len(X))
        for i in range(0, len(perm) - a.batch + 1, a.batch):
            j = np.sort(perm[i:i + a.batch])
            x = torch.from_numpy(X[j]).to(dev).float()[:, None] / 255
            if npr.random() < 0.5:   # flip left-right: a line's height does not depend on direction
                x = torch.flip(x, [-1])
                # keep the ink at the left: shift each line by its padding (one gather for the batch)
                Wt = x.shape[-1]; sh = Wt - torch.from_numpy(W[j]).to(dev)
                idx = (torch.arange(Wt, device=dev)[None] + sh[:, None]) % Wt
                x = torch.gather(x, 3, idx[:, None, None, :].expand_as(x))
            y = torch.from_numpy(Y[j]).to(dev) - mu_t
            p = net(x, torch.from_numpy(W[j]).to(dev))
            loss = F.smooth_l1_loss(p[:, 0], y[:, 0], beta=0.03) + F.smooth_l1_loss(p[:, 1], y[:, 1], beta=0.03)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); step += 1
        print(f"epoch {ep+1} loss {loss.item():.4f} ({time.time()-t0:.0f}s)  val {evaluate()}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    torch.save({"net": net.state_dict(), "mu": mu}, os.path.join(a.out, "refine.pt"))
    net.eval().cpu()
    class Exp(nn.Module):
        def __init__(s): super().__init__(); s.n = net; s.register_buffer("mu", torch.tensor(mu, dtype=torch.float32))
        def forward(s, x, w): return s.n(x, w) + s.mu
    torch.onnx.export(Exp(), (torch.rand(2, 1, 48, 200), torch.tensor([200, 120])), os.path.join(a.out, "refine.onnx"),
                      input_names=["x", "w"], output_names=["out"], dynamic_axes={"x": {0: "B", 3: "W"}, "w": {0: "B"}, "out": {0: "B"}}, opset_version=17)
    print("REFINETRAINDONE", flush=True)

if __name__ == "__main__":
    main()
