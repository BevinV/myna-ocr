"""Train GlyphTree on labelled typeset blocks (mathdata/label_records.py output).

Samples: blocks packed into page-like samples of up to MAX_NODES nodes, stacked top to bottom with a
gap of 1-2 line heights (so neighbours across blocks look like a page's).  Losses: relation, parent
pointer (over the K candidates + none), variant (math symbols), symbol (math nodes that are not
pieces).  Nodes of unlabelled formulas (rel -100) are left out.  Validation: per-head node accuracy
and formula exact (every node of a labelled formula right in every head: its LaTeX decodes exactly).

    python -m train.train_glyphtree OUT.pt --train DIR --val DIR [--hours 4] [--batch 8] [--seed 0]
"""
import argparse
import collections
import gzip
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from myna_ocr import glyphtree as G
from train.common import seed_everything

MAX_NODES = 768
REL_TEXT, REL_START, REL_PIECE = 0, 1, 10
SPECIAL = ["<pad>", "<unk>", "<rule>", "<frac>"]


def open_rec(f):
    """A record file, gzipped (.gz) or plain (some dataset hosts unpack .gz files)."""
    return gzip.open(f, "rt", encoding="utf-8") if str(f).endswith(".gz") else open(f, encoding="utf-8")


def rec_files(d):
    return sorted(str(p) for p in Path(d).glob("part-*.jsonl*"))


def build_vocab(files, max_files=300, min_count=3, cap=2000):
    c = collections.Counter()
    for f in files[:max_files]:
        for line in open_rec(f):
            r = json.loads(line)
            for nd in r["nodes"]:
                if not nd[10]:
                    c[nd[0]] += 1
            for s in r["sym"]:
                if s:
                    c[s] += 1
    words = [w for w, k in c.most_common() if k >= min_count and w not in SPECIAL][: cap - len(SPECIAL)]
    return {w: i for i, w in enumerate(SPECIAL + words)}


def stack(recs, rng):
    """Concatenate blocks top to bottom (node lists and labels with parent ids shifted)."""
    nodes, rel, par, sym, var, form = [], [], [], [], [], []
    y = 0.0
    for k, r in enumerate(recs):
        nd = r["nodes"]
        if not nd:
            continue
        ys = [v for n in nd for v in (n[5], n[7])]
        y0 = min(ys)
        h = max(ys) - y0
        sz = np.median([n[3] for n in nd if not n[10] and n[3]] or [10.0])
        off = y - y0
        base = len(nodes)
        for n in nd:
            m = list(n)
            m[5] += off; m[7] += off
            if m[9] is not None:
                m[9] += off
            nodes.append(m)
        rel += r["rel"]
        par += [p + base if p >= 0 else -1 for p in r["parent"]]
        sym += r["sym"]
        var += r["var"]
        form += [(k, f) if f else (-1, 0) for f in r["fid"]]
        y += h + rng.uniform(0.6, 2.0) * sz
    return nodes, rel, par, sym, var, form


class Noise:
    """The scanned-math detector's errors (a JSON table measured by running the detector on its own validation
    crops: char / font confusions, miss and extra rates, box jitter), applied to a block's nodes so GlyphTree learns to read detected glyphs: chars and font families swapped as the detector swaps
    them, boxes / origins / sizes jittered, glyphs dropped (their children lose their parent target) and decoys added
    (no targets).  Targets stay the true ones."""
    def __init__(self, path, p=0.7):
        import re as _re
        t = json.load(open(path))
        self.p, self.miss, self.extra = p, float(t["miss_rate"]), float(t["extra_rate"])
        self.jit = [float(v) for v in t["jitter_std"]]
        def table(d):
            out = {}
            for a_, row in d.items():
                if sum(row.values()) >= 5:
                    ks = list(row); w = np.array([row[k] for k in ks], np.float64)
                    out[a_] = (ks, np.cumsum(w / w.sum()))
            return out
        self.chars, self.fonts = table(t["chars"]), table(t["fonts"])
        self.re = _re

    def _pick(self, tab, key, rng):
        e = tab.get(key)
        if e is None:
            return key
        ks, cw = e
        return ks[min(int(np.searchsorted(cw, rng.random())), len(ks) - 1)]

    def __call__(self, r, rng):
        if rng.random() >= self.p:
            return r
        nd, rel, par, sym, var, fid = r["nodes"], r["rel"], r["parent"], r["sym"], r["var"], r["fid"]
        keep = [i for i in range(len(nd)) if rng.random() >= self.miss]
        if not keep:
            return r
        new_id = {i: k for k, i in enumerate(keep)}
        N, R, P, S, V, F = [], [], [], [], [], []
        for i in keep:
            n = list(nd[i])
            sz = float(n[3]) if n[3] else 10.0
            if not n[10]:
                n[0] = self._pick(self.chars, n[0], rng)
                fam = self.re.sub(r"\d+", "", n[1] or "")
                nf = self._pick(self.fonts, fam, rng)
                if nf != fam:
                    m = self.re.search(r"\d+$", n[1] or "")
                    n[1] = nf + (m.group(0) if m else "10")
                dx, dy = rng.gauss(0, self.jit[0]) * sz, rng.gauss(0, self.jit[1]) * sz
                n[4] += dx; n[6] += dx; n[5] += dy; n[7] += dy
                if n[8] is not None:
                    n[8] += dx
                if n[9] is not None:
                    n[9] += dy
                n[3] = sz * math.exp(rng.gauss(0, self.jit[2]))
            N.append(n)
            p_ = par[i]
            if p_ >= 0 and p_ not in new_id:   # its parent was not detected: no relation / parent target
                R.append(-100); P.append(-1)
            else:
                R.append(rel[i]); P.append(new_id[p_] if p_ >= 0 else -1)
            S.append(sym[i]); V.append(var[i]); F.append(fid[i])
        n_extra = sum(rng.random() < self.extra * 0.5 for _ in range(len(N)))
        for _ in range(n_extra):   # decoys: a copy of some glyph nearby, untargeted
            src = list(N[rng.randrange(len(N))])
            if src[10]:
                continue
            sz = float(src[3]) or 10.0
            dx, dy = rng.uniform(-1.5, 1.5) * sz, rng.uniform(-0.8, 0.8) * sz
            src[4] += dx; src[6] += dx; src[5] += dy; src[7] += dy
            if src[8] is not None:
                src[8] += dx
            if src[9] is not None:
                src[9] += dy
            N.append(src); R.append(-100); P.append(-1); S.append(""); V.append(0); F.append(0)
        out = dict(r); out.update(nodes=N, rel=R, parent=P, sym=S, var=V, fid=F)
        return out


class Blocks(torch.utils.data.IterableDataset):
    def __init__(self, files, vocab, seed=0, shuffle=True, loop=True, noise=None):
        self.files, self.vocab, self.seed, self.shuffle, self.loop = files, vocab, seed, shuffle, loop
        self.noise = noise

    def samples(self, files, rng):
        buf, n = [], 0
        for f in files:
            recs = [json.loads(line) for line in open_rec(f)]
            if self.shuffle:
                rng.shuffle(recs)
            for r in recs:
                m = len(r["nodes"])
                if m == 0 or m > MAX_NODES:
                    continue
                if n + m > MAX_NODES and buf:
                    yield self.example(buf, rng)
                    buf, n = [], 0
                buf.append(r); n += m
        if buf:
            yield self.example(buf, rng)

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid, nw = (wi.id, wi.num_workers) if wi else (0, 1)
        ep = 0
        while True:
            rng = random.Random(self.seed * 1000 + ep * 97 + wid)
            files = list(self.files[wid::nw])
            if self.shuffle:
                rng.shuffle(files)
            yield from self.samples(files, rng)
            ep += 1
            if not self.loop:
                return

    def example(self, recs, rng):
        if self.noise is not None:
            recs = [self.noise(r, rng) for r in recs]
        nodes, rel, par, sym, var, form = stack(recs, rng)
        f, ids, fonts, nb, nbm, ef = G.prepare(nodes, self.vocab)
        n = len(nodes)
        rel = np.array(rel, np.int64)
        # parent target: the candidate slot of the parent, K for none (TEXT / START), -100 unknown
        pt = np.full(n, -100, np.int64)
        for i in range(n):
            r_ = rel[i]
            if r_ < 0:
                continue
            if r_ in (REL_TEXT, REL_START):
                pt[i] = G.K
            else:
                hit = np.nonzero(nbm[i] & (nb[i] == par[i]))[0]
                if len(hit):
                    pt[i] = hit[0]
        is_math = (rel >= 0) & (rel != REL_TEXT)
        st = np.full(n, -100, np.int64)
        vt = np.full(n, -100, np.int64)
        for i in range(n):
            if is_math[i] and rel[i] != REL_PIECE and sym[i]:
                st[i] = self.vocab.get(sym[i], G.UNK)
                if not nodes[i][10]:
                    vt[i] = var[i]
        fo = np.array([a * 4096 + b if a >= 0 else -1 for a, b in form], np.int64)
        return f, ids, fonts, nb, nbm, ef, rel, pt, vt, st, fo


def collate(batch):
    B = len(batch)
    N = max(len(x[0]) for x in batch)
    out = {
        "feats": torch.zeros(B, N, G.N_FEAT), "ids": torch.zeros(B, N, dtype=torch.long),
        "fonts": torch.zeros(B, N, dtype=torch.long), "nb": torch.zeros(B, N, G.K, dtype=torch.long),
        "nbm": torch.zeros(B, N, G.K, dtype=torch.bool), "ef": torch.zeros(B, N, G.K, G.N_EDGE),
        "mask": torch.zeros(B, N, dtype=torch.bool), "rel": torch.full((B, N), -100, dtype=torch.long),
        "pt": torch.full((B, N), -100, dtype=torch.long), "vt": torch.full((B, N), -100, dtype=torch.long),
        "st": torch.full((B, N), -100, dtype=torch.long), "fo": torch.full((B, N), -1, dtype=torch.long),
    }
    for b, (f, ids, fonts, nb, nbm, ef, rel, pt, vt, st, fo) in enumerate(batch):
        n = len(f)
        out["feats"][b, :n] = torch.from_numpy(f)
        out["ids"][b, :n] = torch.from_numpy(ids)
        out["fonts"][b, :n] = torch.from_numpy(fonts)
        out["nb"][b, :n] = torch.from_numpy(nb)
        out["nbm"][b, :n] = torch.from_numpy(nbm)
        out["ef"][b, :n] = torch.from_numpy(ef)
        out["mask"][b, :n] = True
        for k, v in (("rel", rel), ("pt", pt), ("vt", vt), ("st", st), ("fo", fo)):
            out[k][b, :n] = torch.from_numpy(v)
    return out


def losses(model, bt, dev, font_drop=0.0):
    x = {k: v.to(dev, non_blocking=True) for k, v in bt.items()}
    fonts = x["fonts"]
    if font_drop > 0:
        drop = torch.rand(fonts.shape, device=dev) < font_drop
        fonts = fonts.masked_fill(drop & (fonts > 0), 1)
    rl, pl, vl, sl = model(x["feats"], x["ids"], fonts, x["nb"], x["nbm"], x["ef"], x["mask"])
    ce = torch.nn.functional.cross_entropy
    L = {"rel": ce(rl.flatten(0, 1).float(), x["rel"].flatten(), ignore_index=-100),
         "par": ce(pl.flatten(0, 1).float(), x["pt"].flatten(), ignore_index=-100),
         "var": ce(vl.flatten(0, 1).float(), x["vt"].flatten(), ignore_index=-100),
         "sym": ce(sl.flatten(0, 1).float(), x["st"].flatten(), ignore_index=-100)}
    L = {k: (v if torch.isfinite(v) else torch.zeros((), device=dev)) for k, v in L.items()}
    return L, (rl, pl, vl, sl), x


@torch.no_grad()
def evaluate(model, loader, dev, max_batches=200):
    model.eval()
    hit, tot = collections.Counter(), collections.Counter()
    f_ok, f_all = 0, 0
    for k, bt in enumerate(loader):
        if k >= max_batches:
            break
        _, (rl, pl, vl, sl), x = losses(model, bt, dev)
        node_ok = torch.ones_like(x["rel"], dtype=torch.bool)
        for name, logit, tgt in (("rel", rl, x["rel"]), ("par", pl, x["pt"]), ("var", vl, x["vt"]), ("sym", sl, x["st"])):
            m = tgt != -100
            ok = (logit.argmax(-1) == tgt) | ~m
            hit[name] += int((ok & m).sum()); tot[name] += int(m.sum())
            node_ok &= ok
        fo = x["fo"]
        for b in range(fo.shape[0]):
            ids = fo[b][x["mask"][b]]
            okb = node_ok[b][x["mask"][b]]
            relb = x["rel"][b][x["mask"][b]]
            for fid in torch.unique(ids):
                if fid < 0:
                    continue
                sel = ids == fid
                if (relb[sel] < 0).any():
                    continue
                f_all += 1
                f_ok += int(okb[sel].all())
    model.train()
    return {k: hit[k] / max(tot[k], 1) for k in tot}, f_ok / max(f_all, 1), f_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--train", required=True); ap.add_argument("--val", required=True)
    ap.add_argument("--hours", type=float, default=4.0); ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--d", type=int, default=96); ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--eval_every", type=int, default=2000); ap.add_argument("--font_drop", type=float, default=0.15)
    ap.add_argument("--steps_est", type=int, default=0, help="steps for the cosine schedule (default: from --hours)")
    ap.add_argument("--init", help="warm start (its vocabulary is kept)"); ap.add_argument("--noise", help="detector error table (json)")
    ap.add_argument("--noise_p", type=float, default=0.7)
    ap.add_argument("--train2", help="a second training dir (e.g. make_detlab.py records), its files x --train2_rep")
    ap.add_argument("--train2_rep", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0, help="seed for the file order, the sample streams and torch")
    ap.add_argument("--val2", help="a second val dir; when given the checkpoint kept is the best on it (init included)")
    a = ap.parse_args()
    seed_everything(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr = rec_files(a.train)
    va = rec_files(a.val)
    if a.train2:
        tr += rec_files(a.train2) * a.train2_rep
    va2 = rec_files(a.val2) if a.val2 else []
    random.Random(a.seed).shuffle(tr)
    ck = torch.load(a.init, map_location="cpu") if a.init else None
    vocab = ck["vocab"] if ck else build_vocab(tr)
    if ck:
        a.d, a.layers = ck.get("d", a.d), ck.get("layers", a.layers)
    noise = Noise(a.noise, a.noise_p) if a.noise else None
    print(f"{len(tr)} train files, {len(va)} val files, vocab {len(vocab)}, init {a.init}, noise {a.noise}", flush=True)
    model = G.build(len(vocab), d=a.d, layers=a.layers).to(dev)
    if ck:
        model.load_state_dict(ck["model"])
    n_par = sum(p.numel() for p in model.parameters())
    print(f"{n_par} params", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    scaler = torch.cuda.amp.GradScaler(enabled=dev == "cuda")
    dl = torch.utils.data.DataLoader(Blocks(tr, vocab, seed=a.seed, noise=noise), batch_size=a.batch, collate_fn=collate,
                                     num_workers=a.workers, persistent_workers=True, prefetch_factor=4)
    vdl = torch.utils.data.DataLoader(Blocks(va, vocab, shuffle=False, loop=False), batch_size=a.batch,
                                      collate_fn=collate, num_workers=2)
    vnoise = Noise(a.noise, 1.0) if a.noise else None
    vdln = torch.utils.data.DataLoader(Blocks(va, vocab, shuffle=False, loop=False, noise=vnoise), batch_size=a.batch,
                                       collate_fn=collate, num_workers=2) if vnoise else None
    vdl2 = torch.utils.data.DataLoader(Blocks(va2, vocab, shuffle=False, loop=False), batch_size=a.batch,
                                       collate_fn=collate, num_workers=2) if va2 else None
    best = -1.0

    def keep_best(step_):
        nonlocal best
        acc3, fx3, nf3 = evaluate(model, vdl2, dev, max_batches=400)
        print(f"VAL2 step {step_} " + " ".join(f"{k} {v:.4f}" for k, v in acc3.items()) + f" | formula exact {fx3:.4f} (n={nf3}) best {max(best, fx3):.4f}", flush=True)
        if fx3 > best:
            best = fx3
            torch.save({"model": model.state_dict(), "vocab": vocab, "d": a.d, "layers": a.layers, "step": step_, "val2": fx3}, a.out)
    if vdl2 is not None:
        model.eval(); keep_best(0); model.train()
    t0 = time.time()
    deadline = t0 + a.hours * 3600
    total = a.steps_est or 10 ** 9
    step, run, gmax = 0, collections.Counter(), 0.0
    for bt in dl:
        if time.time() > deadline:
            break
        if step == 200 and not a.steps_est:  # estimate the schedule length from the first steps
            total = int(200 / (time.time() - t0) * a.hours * 3600)
            print(f"schedule: ~{total} steps", flush=True)
        frac = min(step / max(total, 1), 1.0)
        lr = a.lr * min(1.0, (step + 1) / 1000) * (0.5 * (1 + math.cos(math.pi * frac)) * 0.97 + 0.03)
        for g in opt.param_groups:
            g["lr"] = lr
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=dev == "cuda"):
            L, _, _ = losses(model, bt, dev, a.font_drop)
            loss = L["rel"] + L["par"] + 0.5 * L["var"] + L["sym"]
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        gmax = max(gmax, gn if math.isfinite(gn) else 0.0)
        scaler.step(opt)
        scaler.update()
        for k, v in L.items():
            run[k] += float(v)
        step += 1
        if step % 200 == 0:
            el = time.time() - t0
            print(f"step {step} " + " ".join(f"{k} {run[k] / 200:.4f}" for k in ("rel", "par", "var", "sym"))
                  + f" lr {lr:.2e} gnorm-max {gmax:.1f} | {1000 * el / step:.0f} ms/step", flush=True)
            run, gmax = collections.Counter(), 0.0
        if step % a.eval_every == 0:
            acc, fx, nf = evaluate(model, vdl, dev)
            print(f"VAL step {step} " + " ".join(f"{k} {v:.4f}" for k, v in acc.items()) + f" | formula exact {fx:.4f} (n={nf})", flush=True)
            if vdln is not None:
                acc2, fx2, nf2 = evaluate(model, vdln, dev)
                print(f"VAL-NOISY step {step} " + " ".join(f"{k} {v:.4f}" for k, v in acc2.items()) + f" | formula exact {fx2:.4f} (n={nf2})", flush=True)
            if vdl2 is not None:
                keep_best(step)
            else:
                torch.save({"model": model.state_dict(), "vocab": vocab, "d": a.d, "layers": a.layers, "step": step}, a.out)
            model.train()
    acc, fx, nf = evaluate(model, vdl, dev, max_batches=10 ** 9)
    print(f"FINAL step {step} " + " ".join(f"{k} {v:.4f}" for k, v in acc.items()) + f" | formula exact {fx:.4f} (n={nf})", flush=True)
    if vdl2 is not None:
        keep_best(step)
        print(f"kept best val2 {best:.4f} in {a.out}", flush=True)
    else:
        torch.save({"model": model.state_dict(), "vocab": vocab, "d": a.d, "layers": a.layers, "step": step}, a.out)
        print(f"saved {a.out} at step {step}", flush=True)


if __name__ == "__main__":
    main()
