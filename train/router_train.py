"""Script router: a line crop (the recognizer's own input, first RW columns) -> group L / C / W
(recdata/subvocab.py).  Labels from each line's text: a line goes to C or W when at least 30% of its
letters are that group's own script, else L.  Balanced sampling over groups, the recognizer's scan
augmentation, random RW-column windows in training, the first RW columns at inference.
    python -m train.router_train OUT_DIR [--steps 30000] [--recdata DIR] [--seed 0]
--recdata: the folder holding vocab_v1.json and pack/ (default $MYNA_DATA/recdata)."""
import argparse, json, os, random, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from recdata.subvocab import OWN
from train.common import data_dir, seed_everything
from train.train_rec import Source, scan_aug

RW = 320
GROUPS = ("L", "C", "W")
WORLD = ["Ethi", "Arab", "Mymr", "Khmr", "Armn", "Deva", "Orya", "Thai", "Beng", "Mlym", "Telu", "Guru", "Gujr", "Knda", "Sinh", "Laoo", "Taml", "Hebr", "Geor"]
TRAIN = {
    "L": "real_train real_hard real_low syn_Latn syn_LatA syn_Cyrl syn_Grek hrd_Latn hrd_Cyrl sml_Latn sml_Cyrl sml_Grek ws_train btp_train hand_norhand hand_nbRU syn_HndR syn_HndL syn_Lat_typ syn_Lat_hist syn_Lat_eng".split(),
    "C": "syn_Hani sml_Hani syn_Jpan sml_Jpan syn_Hang sml_Hang".split(),
    "W": [f"syn_{s}" for s in WORLD] + [f"sml_{s}" for s in WORLD],
}
VAL = {"L": "real_val real_hard_val val_Latn val_Cyrl val_Grek btp_val ws_val val_HndL".split(),
       "C": "val_Hani val_Jpan val_Hang sval_Hani".split(), "W": [f"val_{s}" for s in WORLD]}


class Router(nn.Module):
    def __init__(self, c=(16, 32, 48, 64)):
        super().__init__()
        def blk(i, o, s):
            return nn.Sequential(nn.Conv2d(i, i, 3, s, 1, groups=i, bias=False), nn.BatchNorm2d(i), nn.ReLU(),
                                 nn.Conv2d(i, o, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU())
        self.f = nn.Sequential(nn.Conv2d(1, c[0], 3, 2, 1, bias=False), nn.BatchNorm2d(c[0]), nn.ReLU(),   # 16 x W/2
                               blk(c[0], c[1], 2), blk(c[1], c[1], 1),                                      # 8 x W/4
                               blk(c[1], c[2], 2), blk(c[2], c[2], 1),                                      # 4 x W/8
                               blk(c[2], c[3], (2, 1)), blk(c[3], c[3], 1))                                 # 2 x W/8
        self.out = nn.Linear(2 * c[3] * 2, 3)

    def forward(self, x, w):
        f = self.f(x)                                   # [B, C, 2, T]
        B, C, Hh, T = f.shape
        f = f.reshape(B, C * Hh, T)
        n = torch.clamp((w + 7) // 8, 1, T)
        m = (torch.arange(T, device=x.device)[None] < n[:, None]).to(f.dtype)[:, None]
        mean = (f * m).sum(-1) / m.sum(-1)
        mx = (f * m - (1 - m) * 1e4).amax(-1)
        return self.out(torch.cat([mean, mx], 1))


def label_group(ids, script_of):
    s = [script_of[int(i) - 1] for i in ids]
    nC = sum(x in OWN["C"] for x in s); nW = sum(x in OWN["W"] for x in s); nL = sum(x in ("Latn", "Cyrl", "Grek") for x in s)
    tot = nC + nW + nL
    if nC and nC >= 0.3 * tot: return 1
    if nW and nW >= 0.3 * tot: return 2
    return 0


def window(a, rng, train):
    w = a.shape[1]
    if w <= RW: return a
    s = rng.randrange(0, w - RW + 1) if train else 0
    return a[:, s:s + RW]


def batch(items):
    W = max(8, (max(a.shape[1] for a, _ in items) + 7) // 8 * 8)
    x = np.zeros((len(items), 1, 32, W), np.uint8)
    for i, (a, _) in enumerate(items): x[i, 0, :, :a.shape[1]] = a
    return torch.from_numpy(x), torch.tensor([a.shape[1] for a, _ in items]), torch.tensor([g for _, g in items])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=96); ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--widths", default="16,32,48,64", help="channels per stage")
    ap.add_argument("--recdata", default=str(data_dir("recdata")), help="folder holding vocab_v1.json and pack/")
    ap.add_argument("--seed", type=int, default=0, help="seed for the sampler (random.Random) and torch")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    seed_everything(a.seed)
    R = a.recdata.rstrip("/") + "/"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    script_of = [c["script"] for c in json.load(open(R + "vocab_v1.json"))["classes"]]
    src = {g: [Source(R + "pack/" + n) for n in names if os.path.exists(R + "pack/" + n + ".npz")] for g, names in TRAIN.items()}
    for g in GROUPS: print(g, len(src[g]), "sources", sum(len(s) for s in src[g]), "lines", flush=True)
    rng = random.Random(a.seed)
    # in memory: contiguous runs of lines from each source (sequential reads; random lines from ~60 files
    # on a spinning disk starve the GPU), crops cut to 2 x RW columns from a random start
    PER = {"L": 120000, "C": 80000, "W": 120000}
    mem = {}
    for g in GROUPS:
        items, k = [], PER[g] // len(src[g])
        for s in src[g]:
            st = rng.randrange(0, max(1, len(s) - k))
            for i in range(st, min(len(s), st + k)):
                im, lab = s.get(i)
                if im.shape[1] > 2 * RW:
                    o = rng.randrange(0, im.shape[1] - 2 * RW + 1); im = im[:, o:o + 2 * RW]
                items.append((np.ascontiguousarray(im), label_group(lab, script_of)))
            s.f.close(); s.f = None
        mem[g] = items
        print(g, len(items), "lines in memory;", "labels L/C/W", np.bincount([y for _, y in items], minlength=3).tolist(), flush=True)
    net = Router(tuple(int(c) for c in a.widths.split(","))).to(dev); print(sum(p.numel() for p in net.parameters()), "params", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    t0 = time.time(); tl = tn = 0
    for step in range(1, a.steps + 1):
        items = []
        for _ in range(a.batch):
            im, y = rng.choice(mem[GROUPS[rng.randrange(3)]])
            items.append((window(im, rng, True), y))
        x, w, y = batch(items); x = x.to(dev).float() / 255; w = w.to(dev); y = y.to(dev)
        x = scan_aug(x, w, 0.5, True)
        loss = F.cross_entropy(net(x, w), y)
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        tl += float(loss); tn += 1
        if step % 1000 == 0:
            print(f"step {step} loss {tl / tn:.4f} ({time.time() - t0:.0f}s)", flush=True); tl = tn = 0
    torch.save(net.state_dict(), f"{a.out}/router.pt")
    net.eval(); conf = np.zeros((3, 3), int)
    with torch.no_grad():
        for g, names in VAL.items():
            for n in names:
                if not os.path.exists(R + "pack/" + n + ".npz"): continue
                s = Source(R + "pack/" + n); C = np.zeros((3, 3), int)
                for k in range(0, min(len(s), 800), 64):
                    items = [(window(s.get(i)[0], rng, False), label_group(s.get(i)[1], script_of)) for i in range(k, min(k + 64, len(s), 800))]
                    x, w, y = batch(items); p = net(x.to(dev).float() / 255, w.to(dev)).argmax(-1).cpu()
                    for t, q in zip(y.tolist(), p.tolist()): C[t, q] += 1
                conf += C
                print(f"val {n:14s} acc {C.trace() / max(C.sum(), 1):.4f}  wrong {C.sum() - C.trace()} of {C.sum()}", flush=True)
    print("confusion (rows true L,C,W; cols predicted):\n", conf, flush=True)
    net.cpu()
    torch.onnx.export(net, (torch.rand(2, 1, 32, RW), torch.tensor([RW, 200])), f"{a.out}/router.onnx", input_names=["x", "widths"],
                      output_names=["logits"], dynamic_axes={"x": {0: "B", 3: "W"}, "widths": {0: "B"}}, opset_version=17, dynamo=False)
    print("ROUTERDONE", flush=True)


if __name__ == "__main__":
    main()
