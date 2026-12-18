"""Image math data: typeset corpus math as typeset.py does, render the page and cut each block (one
display / inline formula, or a paragraph with inline math) out as a degraded scan-like crop, with every glyph the
PDF draws (char as pdfium reads it, font, flags, size, tight box, origin) and every rule (fraction / radical bars)
in crop pixels.  Training data for the scanned-math glyph detector (train/train_mathdet.py), whose glyphs feed
GlyphTree exactly as a text layer's do.

Scale: the page is rendered at 200 dpi, the crop then scaled by s in [S_MIN, S_MAX] (an old book scan is ~100 dpi);
"unit" = the document's font size in crop pixels (pt * 200 / 72 * s).  Half the crops get degrade(), a quarter
degrade_hard() (old print), the rest stay clean.

    python -m mathdata.typeset_img CORPUS_DIR OUT_DIR --jobs N [--first 0] [--procs 12] [--seed 0] --split train|val|all
-> OUT_DIR/part-XXXXX.pkl.gz: list of {"png": bytes, "glyphs": [[char, font, flags, size, x0, y0, x1, y1, ox, oy,
   fid]...], "rules": [[x0, y0, x1, y1, fid]...], "tex": [...], "fids": [...], "mode", "font", "unit"}
"""
import argparse
import gzip
import math
import multiprocessing as mp
import pickle
import random
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from mathdata import typeset as TS

S_MIN, S_MAX = 0.45, 1.1
MAX_H = 700          # crop height cap (pixels after scaling): taller paragraphs are skipped
PARA_KEEP = 0.35     # share of paragraph blocks kept (formulas are the point; paragraphs teach text glyphs)


def _crop_blocks(gray, blocks, rng):
    """blocks: {bi: {"glyphs": [...], "rules": [...]}} (page px) -> list of (png, glyphs, rules, s)."""
    import cv2
    from recdata.degrade import degrade, degrade_hard
    H, W = gray.shape
    out = []
    for bi, b in blocks.items():
        g = b["glyphs"]
        if not g:
            continue
        xs0 = [x[4] for x in g] + [r[0] for r in b["rules"]]
        ys0 = [x[5] for x in g] + [r[1] for r in b["rules"]]
        xs1 = [x[6] for x in g] + [r[2] for r in b["rules"]]
        ys1 = [x[7] for x in g] + [r[3] for r in b["rules"]]
        size = float(np.median([x[3] for x in g])) or 20.0
        m = size * rng.uniform(0.3, 1.0)
        x0, y0 = max(0, int(min(xs0) - m)), max(0, int(min(ys0) - m))
        x1, y1 = min(W, int(math.ceil(max(xs1) + m))), min(H, int(math.ceil(max(ys1) + m)))
        if x1 - x0 < 8 or y1 - y0 < 8:
            continue
        s = rng.uniform(S_MIN, S_MAX)
        if (y1 - y0) * s > MAX_H:
            continue
        crop = gray[y0:y1, x0:x1]
        nw, nh = max(8, int(round((x1 - x0) * s))), max(8, int(round((y1 - y0) * s)))
        sx, sy = nw / (x1 - x0), nh / (y1 - y0)
        img = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
        u = rng.random()
        if u < 0.5:
            img, _ = degrade(img, np.random.default_rng(rng.randrange(1 << 30)))
        elif u < 0.75:
            img, _ = degrade_hard(img, np.random.default_rng(rng.randrange(1 << 30)), size * s)
        img = np.clip(img, 0, 255).astype(np.uint8)
        ok, png = cv2.imencode(".png", img)
        if not ok:
            continue
        gl = []
        for c, font, flags, sz, a0, b0, a1, b1, ox, oy, fid in g:
            gl.append([c, font, flags, round(sz * s, 2), round((a0 - x0) * sx, 2), round((b0 - y0) * sy, 2),
                       round((a1 - x0) * sx, 2), round((b1 - y0) * sy, 2),
                       None if ox is None else round((ox - x0) * sx, 2), None if oy is None else round((oy - y0) * sy, 2), fid])
        rl = [[round((r[0] - x0) * sx, 2), round((r[1] - y0) * sy, 2), round((r[2] - x0) * sx, 2), round((r[3] - y0) * sy, 2), r[4]]
              for r in b["rules"]]
        out.append((bi, png.tobytes(), gl, rl, s))
    return out


def run_job(args):
    job, out_dir, seed, per_job = args
    corpus = TS._CORPUS
    out_path = Path(out_dir, f"part-{job:05d}.pkl.gz")
    if out_path.exists():
        return job, -1
    import pypdfium2 as pdfium
    from myna_ocr.pdfpage import load_page
    rng = random.Random(seed * 1_000_003 + job + 7)
    mode = rng.choices(list(TS.MODES), list(TS.MODES.values()))[0]
    src = corpus["paras"] if mode == "para" else corpus["formulas"]
    n_items = per_job if mode != "para" else max(per_job // 4, 10)
    pick = [src[rng.randrange(len(src))] for _ in range(n_items)]
    if mode == "display":
        pick = [f for f in pick if len(f) >= 6] or pick
    font, tu, pt, doc, tex_list, blocks = TS.build_doc(rng, pick if mode != "para" else [], pick if mode == "para" else [], mode)
    tmp = Path(tempfile.mkdtemp(prefix="tsi_"))
    try:
        (tmp / "d.tex").write_text(doc, encoding="utf-8")
        env = TS.tex_env()
        try:
            subprocess.run(["pdflatex", "-interaction=nonstopmode", "d.tex"], cwd=tmp, env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300)
        except subprocess.TimeoutExpired:
            return job, 0
        if not (tmp / "d.pdf").exists():
            return job, 0
        bad, cur = set(), None
        for line in (tmp / "d.log").read_text(errors="replace").splitlines():
            mm = re.match(r"@@F (\d+)", line)
            if mm:
                cur = int(mm[1])
            elif line.startswith("!") and cur is not None:
                bad.add(cur)
        bad_blocks = set()
        for bi, ks in enumerate(blocks):
            if ks[0] in bad:
                bad_blocks.update({bi, bi + 1})
        fid_block = {k: bi for bi, ks in enumerate(blocks) for k in ks}
        recs = []
        pdf = pdfium.PdfDocument(str(tmp / "d.pdf"))
        try:
            for pi in range(len(pdf)):
                pg = load_page(pdf, pi, 200.0)
                ch = pg.chars
                per_block: dict = {}
                cur_block = None
                for i, c in enumerate(ch.text):
                    if c.isspace() or ch.generated[i]:
                        continue
                    fill = int(ch.fill[i])
                    fid = fill & 0xFFFF if fill >= 0 and (fill >> 16) == 0 else 0
                    if fid:
                        cur_block = fid_block.get(fid)
                    if cur_block is None or cur_block in bad_blocks:
                        continue
                    t = ch.tight[i]; o = ch.origin[i]
                    per_block.setdefault(cur_block, {"glyphs": [], "rules": []})["glyphs"].append(
                        [c, ch.font[i], int(ch.flags[i]), round(float(ch.size[i]), 2), *[round(float(v), 2) for v in t],
                         *[None if math.isnan(v) else round(float(v), 2) for v in o], fid])
                for r, fill in zip(pg.rules, pg.rule_fill):
                    fid = int(fill) & 0xFFFF if fill >= 0 and (int(fill) >> 16) == 0 else 0
                    if fid and fid in fid_block and fid_block[fid] in per_block:
                        per_block[fid_block[fid]]["rules"].append([*[round(float(v), 2) for v in r], fid])
                if mode == "para":
                    per_block = {k: v for k, v in per_block.items() if rng.random() < PARA_KEEP}
                for bi, png, gl, rl, s in _crop_blocks(pg.gray, per_block, rng):
                    ks = blocks[bi]
                    if not any(x[-1] in ks for x in gl):
                        continue
                    recs.append({"png": png, "glyphs": gl, "rules": rl, "tex": [tex_list[k - 1] for k in ks], "fids": ks,
                                 "mode": mode, "font": font, "unit": round(pt * 200 / 72 * s, 2)})
        finally:
            pdf.close()
        with gzip.open(out_path, "wb") as g:
            pickle.dump(recs, g, protocol=4)
        return job, len(recs)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus"); ap.add_argument("out")
    ap.add_argument("--jobs", type=int, required=True); ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--procs", type=int, default=12); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per_job", type=int, default=80)
    ap.add_argument("--split", required=True, choices=("train", "val", "all"),
                    help="papers to draw from (typeset.split_of): train, val, or all (no split: only for data never trained on)")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    corpus = TS.load_corpus(a.corpus, 0, 0, a.seed, "" if a.split == "all" else a.split)
    print(f"{len(corpus['formulas'])} formulas, {len(corpus['paras'])} paragraphs", flush=True)
    TS._CORPUS.update(corpus)
    jobs = [(j, a.out, a.seed, a.per_job) for j in range(a.first, a.first + a.jobs)]
    done = recs = 0
    with mp.get_context("fork").Pool(a.procs, maxtasksperchild=20) as pool:
        for j, n in pool.imap_unordered(run_job, jobs):
            done += 1; recs += max(n, 0)
            if done % 25 == 0:
                print(f"{done}/{len(jobs)} jobs, {recs} crops", flush=True)
    print(f"done: {done} jobs, {recs} crops", flush=True)


if __name__ == "__main__":
    main()
