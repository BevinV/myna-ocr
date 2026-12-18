"""Train WordGraph (myna_ocr/wordgraph.py) on two sources at once:

  pages   DocLayNet v1.2 page records (words from the PDF text layer, human-annotated layout boxes):
          word class, same-block edges
  tables  PubTables-1M / FinTabNet.c table records: same cell / row / column edges and the table
          flags (header, projected row header, spans rows, spans columns)
(The builders of both record sets are not part of this repository yet; see DATA.md.)

    python -m train.train_wordgraph OUT.pt --pages A.jsonl.gz[,..] --tables T.jsonl:w[,..] --val_pages V.jsonl.gz
        --val_tables VT.jsonl [--exclude overlap.txt] [--deadline H] [--batch 8] [--page_share 0.5] [--seed 1]

Record files may be plain .jsonl or .jsonl.gz (a .gz file is decompressed once to a temporary copy).
--exclude: lines "HASH<TAB>DOC" or "HASH"; page records whose "hash" or "doc" is listed are left out.
Device: cuda when available, else cpu; the DEV environment variable overrides.

Each batch holds page_share pages, the rest tables.  A page longer than MAX_PAGE words is cut to a
band of whole text lines; a table longer than MAX_TABLE words to a band of whole rows.  Augmentation:
pages with P_OCR are shown as OCR would give them (no bold, OCR flag, size = box height, boxes
jittered by JITTER x height); tables get their words' y ranges snapped to their line and x jittered
(as TabNet's training).  Losses: class cross-entropy (weights 1/sqrt(freq), clipped), table flags BCE,
edge BCE per head; labels that a source lacks are ignored.  fp16 autocast + GradScaler, grad clip 1.
"""
import argparse
import atexit
import gzip
import json
import math
import os
import random
import shutil
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F

from myna_ocr import tabnet as TN  # labels() for table records
from myna_ocr import wordgraph as WG
from train.common import seed_everything

MAX_PAGE = 1024
MAX_TABLE = 384
P_OCR = float(os.environ.get("WG_P_OCR", "0.3"))
P_TSHRINK = float(os.environ.get("WG_TSHRINK_P", "0"))       # tables: share of examples with shortened word boxes
TSHRINK = tuple(float(x) for x in os.environ.get("WG_TSHRINK", "0.45,1.0").split(","))
JITTER = 0.15
# ruling-line augmentation (records with "hr"/"vr"): shown without rules, each rule dropped, ruled
# notebook paper (a rule under every text line, labels unchanged), a frame round the page
P_NORULES = 0.1
P_RULE_DROP = 0.1
P_RULED_PAPER = 0.03
P_FRAME = 0.05


# --------------------------------------------------------------------------- data

_PLAIN = {}


def plain(path):
    """A record file as a plain .jsonl path: records are read by byte offset, so a .gz file is decompressed once
    to a temporary copy (removed at exit)."""
    if not path.endswith(".gz"):
        return path
    if path not in _PLAIN:
        d = tempfile.mkdtemp(prefix="wordgraph_")
        atexit.register(shutil.rmtree, d, True)
        dst = os.path.join(d, os.path.basename(path)[:-3])
        with gzip.open(path, "rb") as fi, open(dst, "wb") as fo:
            shutil.copyfileobj(fi, fo, 1 << 22)
        print(f"{path}: decompressed to {dst}", flush=True)
        _PLAIN[path] = dst
    return _PLAIN[path]


def _offsets(path):
    offs = []
    with open(path, "rb") as f:
        pos = 0
        for line in f:
            offs.append(pos)
            pos += len(line)
    return offs


def read(path, off):
    with open(path, "rb") as f:
        f.seek(off)
        return json.loads(f.readline())


def load_pages(paths, exclude):
    """[(path, offsets, weight)] of .jsonl[.gz] page records (PATH or PATH:WEIGHT, comma separated),
    without excluded pages / documents (records are read when sampled, so memory stays small).  With an
    exclusion list every record is parsed for its "hash" and "doc" fields."""
    out = []
    n_ex = n_nokey = 0
    check = bool(exclude["hash"] or exclude["doc"])
    for part in paths.split(","):
        p, w = (part.rsplit(":", 1) + ["1"])[:2] if ":" in part else (part, "1")
        p = plain(p)
        offs = []
        with open(p, "rb") as f:
            pos = 0
            for line in f:
                if check and line.strip():
                    r = json.loads(line)
                    n_nokey += "hash" not in r and "doc" not in r
                    excluded = r.get("hash") in exclude["hash"] or r.get("doc") in exclude["doc"]
                else:
                    excluded = False
                if excluded:
                    n_ex += 1
                else:
                    offs.append(pos)
                pos += len(line)
        out.append((p, offs, float(w)))
    print(f"pages: {sum(len(o) for _, o, _ in out)} kept, {n_ex} excluded ({paths})", flush=True)
    if n_nokey:
        print(f"warning: {n_nokey} page records carry neither \"hash\" nor \"doc\": the exclusion list cannot apply to them", flush=True)
    return out


def to_page(r):
    ws = []
    for si, s in enumerate(r["segs"]):
        for k, (bx, t, sz, bo, c, bk) in enumerate(s["words"]):
            ws.append((bx, t, sz, bo, s["q"], s["line"], si, k, len(s["words"]), c, bk))
    rules = (np.array(r["hr"], np.float32).reshape(-1, 4), np.array(r["vr"], np.float32).reshape(-1, 4)) if "hr" in r else None
    return r["W"], r["H"], ws, rules, bool(r.get("ocr", 0))


def sample_page(pages, rng):
    while True:
        p, offs, _ = rng.choices(pages, weights=[w for _, _, w in pages])[0]
        pg = to_page(read(p, rng.choice(offs)))
        if len(pg[2]) >= 2:
            return pg


def load_tables(spec):
    out = []
    for part in spec.split(","):
        path, w = (part.rsplit(":", 1) + ["1"])[:2]
        path = plain(path)
        out.append((path, float(w), _offsets(path)))
        print(f"{path}: {len(out[-1][2])} tables, weight {w}", flush=True)
    return out


def sample_table(tables, rng):
    while True:
        path, _, offs = rng.choices(tables, weights=[w for _, w, _ in tables])[0]
        r = read(path, rng.choice(offs))
        if len(r["words"]) >= 2:
            return r


def aug_rules(rules, ws, W, H, rng):
    if rules is None or rng.random() < P_NORULES:
        return None
    hr, vr = rules
    if len(hr):
        hr = hr[[rng.random() >= P_RULE_DROP for _ in range(len(hr))]]
    if len(vr):
        vr = vr[[rng.random() >= P_RULE_DROP for _ in range(len(vr))]]
    add = []
    if ws and rng.random() < P_RULED_PAPER:   # notebook paper: a rule under every text line, page wide
        b = np.array([w[0] for w in ws], np.float32)
        hgt = float(np.median(b[:, 3] - b[:, 1]))
        x0, x1 = float(b[:, 0].min()) - hgt, float(b[:, 2].max()) + hgt
        lines = {}
        for w in ws:
            lines.setdefault(w[5], []).append(w[0][3])
        for ys in lines.values():
            y = max(ys) + 0.15 * hgt
            add.append([x0, y, x1, y + 1])
    if rng.random() < P_FRAME:                # page edge / border frame
        m = rng.uniform(0.01, 0.05)
        add += [[m * W, m * H, (1 - m) * W, m * H + 1], [m * W, (1 - m) * H, (1 - m) * W, (1 - m) * H + 1]]
        vr = np.concatenate([vr.reshape(-1, 4), np.array([[m * W, m * H, m * W + 1, (1 - m) * H],
                                                          [(1 - m) * W, m * H, (1 - m) * W + 1, (1 - m) * H]], np.float32)])
    if add:
        hr = np.concatenate([hr.reshape(-1, 4), np.array(add, np.float32)])
    return hr, vr


def page_example(pg, rng, aug=True):
    W, H, ws, rules, real_ocr = pg
    ws = list(ws)
    if len(ws) > MAX_PAGE:
        yc = [(w[0][1] + w[0][3]) / 2 for w in ws]
        order = sorted(range(len(ws)), key=lambda i: yc[i])
        start = rng.randrange(0, len(ws) - MAX_PAGE + 1) if aug else 0
        keep = set(order[start:start + MAX_PAGE])
        ws = [w for i, w in enumerate(ws) if i in keep]
    ocr = real_ocr or (aug and rng.random() < P_OCR)
    rl = aug_rules(rules, ws, W, H, rng) if aug else rules
    words = []
    for bx, t, sz, bo, q, ln, si, k, ns, c, bk in ws:
        bx = list(bx)
        if ocr and not real_ocr:
            h = max(bx[3] - bx[1], 1.0) if q % 2 == 0 else max(bx[2] - bx[0], 1.0)
            j = JITTER * h
            bx = [bx[0] + rng.uniform(-j, j), bx[1] + rng.uniform(-j, j), bx[2] + rng.uniform(-j, j), bx[3] + rng.uniform(-j, j)]
            bx[2] = max(bx[2], bx[0] + 0.5)
            bx[3] = max(bx[3], bx[1] + 0.5)
            sz, bo = h, 0.0
        words.append({"box": bx, "text": t, "size": sz, "bold": bo, "q": q, "ocr": ocr, "line": ln, "seg": si, "pos": k, "nseg": ns})
    f, ids, nb, nbm, ef = WG.prepare(words, W, H, rl)
    cls = np.array([w[9] for w in ws], np.int64)
    blk = np.array([w[10] for w in ws], np.int64)
    n = len(ws)
    edge = np.full((n, WG.K, 4), -1.0, np.float32)
    same = (blk[nb] == blk[:, None]) & (blk[:, None] >= 0)
    edge[..., 0] = same
    edge[~nbm] = -1.0
    tab = np.full((n, 4), -1.0, np.float32)
    return f, ids, nb, nbm, ef, cls, tab, edge, blk


def table_example(r, rng, aug=True):
    words = [w[:4] + [w[5]] for w in r["words"]]
    cell = list(r["cell"])
    cells = r["cells"]
    if len(words) > MAX_TABLE:  # a band of whole rows
        rows = np.array([cells[c][0] if c >= 0 else -1 for c in cell])
        nr = max(c[1] for c in cells) + 1
        start = rng.randrange(nr) if aug else 0
        keep = []
        for r0 in list(range(start, nr)) + list(range(0, start)):
            add = np.nonzero(rows == r0)[0].tolist()
            if len(keep) + len(add) > MAX_TABLE:
                break
            keep += add
        keep = sorted(keep) or list(range(MAX_TABLE))
        words = [words[i] for i in keep]
        cell = [cell[i] for i in keep]
    b = np.array([w[:4] for w in words], np.float32)
    if aug:
        b = TN_snap(b)
        h = max(float(np.median(b[:, 3] - b[:, 1])), 1.0)
        b[:, [0, 2]] += np.random.default_rng(rng.randrange(1 << 30)).uniform(-0.15, 0.15, (len(b), 2)).astype(np.float32) * h
        b[:, 2] = np.maximum(b[:, 2], b[:, 0] + 0.5)
        if rng.random() < P_TSHRINK:   # text-layer word boxes are short for their line pitch (height / pitch ~0.5 vs ~0.7)
            g = np.random.default_rng(rng.randrange(1 << 30))
            k = rng.uniform(*TSHRINK) * g.uniform(0.92, 1.08, len(b)).astype(np.float32)
            c, h2 = (b[:, 1] + b[:, 3]) / 2, (b[:, 3] - b[:, 1]) * np.minimum(k, 1.0) / 2
            b[:, 1], b[:, 3] = c - h2, c + h2
    line, seg, pos, nseg = WG.segment_words(b)
    x0, y0 = float(b[:, 0].min()), float(b[:, 1].min())
    b = b - np.array([x0, y0, x0, y0], np.float32)
    W = max(float(b[:, 2].max()), 1.0)
    H = max(float(b[:, 3].max()), 1.0)
    wd = [{"box": bb.tolist(), "text": w[4], "size": float(bb[3] - bb[1]), "bold": 0.0, "q": 0, "ocr": False,
           "line": int(line[i]), "seg": int(seg[i]), "pos": int(pos[i]), "nseg": int(nseg[i])} for i, (bb, w) in enumerate(zip(b, words))]
    f, ids, nb, nbm, ef = WG.prepare(wd, W, H)
    pair, node = TN.labels(cell, cells)
    n = len(wd)
    edge = np.full((n, WG.K, 4), -1.0, np.float32)
    ii = np.repeat(np.arange(n)[:, None], WG.K, 1)
    for hd in range(3):
        edge[..., hd + 1] = pair[hd][ii, nb]
    edge[~nbm] = -1.0
    cls = np.full(n, -100, np.int64)
    return f, ids, nb, nbm, ef, cls, node.astype(np.float32), edge, np.array(cell, np.int64)


def TN_snap(b):
    """Each word's y range -> its text line's (as TabNet's training: overlap by half, chained)."""
    order = np.argsort((b[:, 1] + b[:, 3]) / 2)
    out = b.copy()
    line = [order[0]]
    for i in order[1:]:
        lo, hi = b[line, 1].min(), b[line, 3].max()
        ov = min(hi, b[i, 3]) - max(lo, b[i, 1])
        if ov > 0.5 * min(hi - lo, b[i, 3] - b[i, 1]):
            line.append(i)
        else:
            out[line, 1], out[line, 3] = b[line, 1].min(), b[line, 3].max()
            line = [i]
    out[line, 1], out[line, 3] = b[line, 1].min(), b[line, 3].max()
    return out


def collate(items):
    N = max(len(it[0]) for it in items)
    B = len(items)
    K = WG.K
    feats = np.zeros((B, N, WG.N_FEAT), np.float32)
    ids = np.zeros((B, N), np.int64)
    nb = np.zeros((B, N, K), np.int64)
    nbm = np.zeros((B, N, K), bool)
    ef = np.zeros((B, N, K, WG.N_EDGE), np.float32)
    cls = np.full((B, N), -100, np.int64)
    tab = np.full((B, N, 4), -1.0, np.float32)
    edge = np.full((B, N, K, 4), -1.0, np.float32)
    mask = np.zeros((B, N), bool)
    for k, (f, i, n_, m_, e_, c, t, ed, _) in enumerate(items):
        n = len(f)
        feats[k, :n], ids[k, :n], nb[k, :n], nbm[k, :n], ef[k, :n] = f, i, n_, m_, e_
        cls[k, :n], tab[k, :n], edge[k, :n], mask[k, :n] = c, t, ed, True
    return [torch.from_numpy(x) for x in (feats, ids, nb, nbm, ef, cls, tab, edge, mask)]


class Stream(torch.utils.data.IterableDataset):
    def __init__(self, pages, tables, batch, page_share, seed):
        self.pages, self.tables, self.batch, self.share, self.seed = pages, tables, batch, page_share, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = random.Random(self.seed * 1000 + (info.id if info else 0))
        while True:
            items = []
            for _ in range(self.batch):
                if rng.random() < self.share:
                    items.append(page_example(sample_page(self.pages, rng), rng))
                else:
                    items.append(table_example(sample_table(self.tables, rng), rng))
            yield collate(items)


# --------------------------------------------------------------------------- evaluation

@torch.no_grad()
def evaluate(model, vpages, vtables, dev):
    model.eval()
    C = len(WG.CLASSES)
    hit, tot = np.zeros(C), np.zeros(C)
    blk_ok = blk_n = 0
    cell_ok = cell_n = 0
    eacc = np.zeros((4, 2))
    rng = random.Random(0)

    def run(ex):
        t = [torch.from_numpy(x)[None].to(dev) for x in ex[:5]]
        mask = torch.ones(1, len(ex[0]), dtype=torch.bool, device=dev)
        cl, tb, el = model(*t, mask)
        return cl[0].float().cpu().numpy(), el[0].float().cpu().numpy()

    for pg in vpages:
        ex = page_example(pg, rng, aug=False)
        cl, el = run(ex)
        pred = cl.argmax(-1)
        for c in range(C):
            m = ex[5] == c
            tot[c] += m.sum()
            hit[c] += (pred[m] == c).sum()
        blk = ex[8]
        gold = {}
        for i, b in enumerate(blk):
            if b >= 0:
                gold.setdefault(int(b), set()).add(i)
        got = {frozenset(g) for g in WG.graph_clusters(len(ex[0]), WG.edge_probs(ex[2], ex[3], el, 0))}
        blk_n += len(gold)
        blk_ok += sum(frozenset(g) in got for g in gold.values())
        v = ex[7][..., 0] >= 0
        eacc[0] += [((el[..., 0][v] > 0) == (ex[7][..., 0][v] > 0.5)).sum(), v.sum()]
    for r in vtables:
        ex = table_example(r, rng, aug=False)
        cl, el = run(ex)
        for hd in (1, 2, 3):
            v = ex[7][..., hd] >= 0
            eacc[hd] += [((el[..., hd][v] > 0) == (ex[7][..., hd][v] > 0.5)).sum(), v.sum()]
        cell = ex[8]
        if True:
            gold = {}
            for i, c in enumerate(cell):
                if c >= 0:
                    gold.setdefault(c, set()).add(i)
            got = {frozenset(g) for g in WG.graph_clusters(len(ex[0]), WG.edge_probs(ex[2], ex[3], el, 1))}
            cell_n += len(gold)
            cell_ok += sum(frozenset(g) in got for g in gold.values())
    model.train()
    acc = {WG.CLASSES[c]: hit[c] / tot[c] for c in range(C) if tot[c] > 0}
    return acc, blk_ok / max(blk_n, 1), cell_ok / max(cell_n, 1), eacc[:, 0] / np.maximum(eacc[:, 1], 1)


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--pages", required=True)
    ap.add_argument("--tables", required=True)
    ap.add_argument("--val_pages", required=True)
    ap.add_argument("--val_tables", required=True)
    ap.add_argument("--exclude", default="", help='page records to leave out: lines "HASH<TAB>DOC" or "HASH"')
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--page_share", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--d", type=int, default=96)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--deadline", type=float, default=0)
    ap.add_argument("--val_n", type=int, default=300)
    ap.add_argument("--val_ocr", default="", help="scan-domain val pages (reported separately)")
    ap.add_argument("--val_every", type=int, default=2000)
    ap.add_argument("--init", default="", help="warm start; inputs added since are zero-initialised")
    ap.add_argument("--seed", type=int, default=1, help="seed for the sample stream and torch")
    a = ap.parse_args()
    seed_everything(a.seed)
    dev = os.environ.get("DEV") or ("cuda" if torch.cuda.is_available() else "cpu")
    t_start = time.time()
    exclude = {"hash": set(), "doc": set()}
    if a.exclude:
        for line in open(a.exclude):
            p = line.rstrip("\n").split("\t")
            if len(p) >= 2:
                exclude["hash"].add(p[0]); exclude["doc"].add(p[1])
            elif p and p[0]:
                exclude["hash"].add(p[0])
    pages = load_pages(a.pages, exclude)
    tables = load_tables(a.tables)
    vp = load_pages(a.val_pages, exclude)
    vpages = [to_page(read(vp[0][0], o)) for o in vp[0][1][: a.val_n]]
    vocr = []
    if a.val_ocr:
        vo = load_pages(a.val_ocr, exclude)
        vocr = [to_page(read(vo[0][0], o)) for o in vo[0][1][: a.val_n]]
    vtables = [json.loads(l) for _, l in zip(range(a.val_n), gzip.open(a.val_tables, "rt") if a.val_tables.endswith(".gz") else open(a.val_tables))]
    print(f"exclusion list: {len(exclude['hash'])} hashes / {len(exclude['doc'])} docs; val {len(vpages)} pages {len(vtables)} tables", flush=True)
    rng0 = random.Random(5)
    freq = np.bincount([w[9] for _ in range(3000) for w in sample_page(pages, rng0)[2]], minlength=len(WG.CLASSES)).astype(np.float64) + 1
    w = 1 / np.sqrt(freq)
    w = np.clip(w / (w * freq).sum() * freq.sum(), 0.25, 8.0)
    print("class weights", {WG.CLASSES[i]: round(float(x), 2) for i, x in enumerate(w)}, flush=True)
    cw = torch.tensor(w, dtype=torch.float32, device=dev)
    model = WG.build(a.d, a.layers).to(dev)
    if a.init:
        sd = torch.load(a.init, map_location="cpu")["model"]
        own = model.state_dict()
        for k, v in sd.items():
            if k in own and own[k].shape != v.shape and own[k].dim() == v.dim() == 2 and own[k].shape[0] == v.shape[0]:
                nv = torch.zeros_like(own[k]); nv[:, : v.shape[1]] = v; sd[k] = nv   # widened input layer
                print(f"init: {k} {tuple(v.shape)} -> {tuple(nv.shape)}", flush=True)
        print("init", a.init, model.load_state_dict(sd, strict=True), flush=True)
    print(sum(p.numel() for p in model.parameters()), "params", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler(dev, enabled=dev == "cuda")

    def progress(s):
        p = s / a.steps
        if a.deadline:
            p = max(p, (time.time() - t_start) / (a.deadline * 3600))
        return min(1.0, p)

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 1000) * 0.5 * (1 + math.cos(math.pi * progress(s))))
    dl = torch.utils.data.DataLoader(Stream(pages, tables, a.batch, a.page_share, a.seed), batch_size=None, num_workers=a.workers,
                                     persistent_workers=a.workers > 0, prefetch_factor=4 if a.workers else None)
    acc_l, step, gmax, t0 = np.zeros(3), 0, 0.0, time.time()
    for batch in dl:
        feats, ids, nb, nbm, ef, cls, tab, edge, mask = (x.to(dev, non_blocking=True) for x in batch)
        with torch.autocast(dev, enabled=dev == "cuda"):
            cl, tb, el = model(feats, ids, nb, nbm, ef, mask)
        lc = F.cross_entropy(cl.float().reshape(-1, cl.shape[-1]), cls.reshape(-1), weight=cw, ignore_index=-100) \
            if (cls >= 0).any() else cl.sum() * 0
        vt = tab >= 0
        lt = F.binary_cross_entropy_with_logits(tb.float()[vt], tab[vt]) if vt.any() else tb.sum() * 0
        ve = edge >= 0
        le = F.binary_cross_entropy_with_logits(el.float()[ve], edge[ve]) if ve.any() else el.sum() * 0
        loss = lc + lt + le
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        scaler.step(opt)
        scaler.update()
        sched.step()
        if math.isfinite(gn):
            gmax = max(gmax, gn)
        acc_l += [float(lc), float(lt), float(le)]
        step += 1
        if step % 200 == 0:
            msg = (f"step {step} cls {acc_l[0] / 200:.4f} tab {acc_l[1] / 200:.4f} edge {acc_l[2] / 200:.4f} "
                   f"lr {sched.get_last_lr()[0]:.2e} gnorm-max {gmax:.1f} | {1000 * (time.time() - t0) / 200:.0f} ms/step")
            acc_l[:] = 0
            gmax = 0.0
            t0 = time.time()
            if step % a.val_every == 0:
                acc, bk, ck, ea = evaluate(model, vpages, vtables, dev)
                msg += (" | val " + " ".join(f"{k[:6]} {v:.3f}" for k, v in acc.items())
                        + f" | blocks exact {bk:.3f} cells exact {ck:.3f} edge acc " + " ".join(f"{x:.3f}" for x in ea))
                if vocr:
                    acc, bk, _, _ = evaluate(model, vocr, [], dev)
                    msg += " | OCR val " + " ".join(f"{k[:6]} {v:.3f}" for k, v in acc.items()) + f" | blocks exact {bk:.3f}"
            print(msg, flush=True)
        if step % 5000 == 0:
            torch.save({"model": model.state_dict(), "d": a.d, "layers": a.layers, "step": step}, a.out)
        if step >= a.steps or progress(step) >= 1.0:
            break
    torch.save({"model": model.state_dict(), "d": a.d, "layers": a.layers, "step": step}, a.out)
    acc, bk, ck, ea = evaluate(model, vpages, vtables, dev)
    print(f"saved {a.out} at step {step} | final val " + " ".join(f"{k} {v:.3f}" for k, v in acc.items())
          + f" | blocks exact {bk:.3f} cells exact {ck:.3f} edge acc " + " ".join(f"{x:.3f}" for x in ea), flush=True)
    if vocr:
        acc, bk, _, _ = evaluate(model, vocr, [], dev)
        print("final OCR val " + " ".join(f"{k} {v:.3f}" for k, v in acc.items()) + f" | blocks exact {bk:.3f}", flush=True)


if __name__ == "__main__":
    main()
