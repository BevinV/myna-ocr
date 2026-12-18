"""Typeset corpus math with pdflatex and read it back with myna_ocr's own PDF reader.

Each job is one LaTeX document with a random math font family, size and layout, in one of three modes:
  inline   one formula per line, as \\mbox{$...$} (no line break inside), now and then inside a few
           words of text
  display  \\[ ... \\] equations
  para     corpus paragraphs (text with inline math), one or two columns; inline math may break
           across lines as TeX breaks it
Formula k of the document is drawn in colour RGB(0, k >> 8, k & 255) (k >= 1; text stays black), so
every glyph and rule read back from the PDF carries its formula's id exactly.  A formula whose
typesetting raised a TeX error (from the log, between \\typeout markers) is dropped, with the one after it.

    python -m mathdata.typeset CORPUS_DIR OUT_DIR --jobs N --split train|val|all [--procs 12] [--seed 0] [--per_job 150]
-> OUT_DIR/part-XXXXX.jsonl.gz, one record per block: {"mode", "font", "pt", "tex": [formula LaTeX, ...],
   "glyphs": [[char, font, flags, size, tight x4, origin x2, fid], ...], "rules": [[x0, y0, x1, y1, fid]...]}
   geometry in pixels at 200 dpi; fid 0 = text, k = tex[k - 1].
"""
import argparse
import gzip
import json
import math
import multiprocessing as mp
import os
import random
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

TEX_BIN = os.environ.get("MYNA_TEX_BIN", "")   # folder holding pdflatex (e.g. a TinyTeX bin dir); empty: PATH


def tex_env() -> dict:
    """The environment pdflatex runs in: PATH with $MYNA_TEX_BIN first when it is set."""
    env = dict(os.environ)
    if TEX_BIN:
        env["PATH"] = TEX_BIN + os.pathsep + env.get("PATH", "")
    return env

FONTS = {  # name: (preamble, weight); weights roughly follow how often arXiv papers use them
    "cm": ("", 5.0),
    "cmt1": (r"\usepackage[T1]{fontenc}", 2.5),  # cm-super text (SFRM, SFTI), CM math
    "lm": (r"\usepackage{lmodern}\usepackage[T1]{fontenc}", 1.2),
    "newtx": (r"\usepackage{newtxtext,newtxmath}", 1.2),
    "mathptmx": (r"\usepackage{mathptmx}", 0.8),
    "txfonts": (r"\usepackage{txfonts}", 0.6),
    "newpx": (r"\usepackage{newpxtext,newpxmath}", 0.6),
    "mathpazo": (r"\usepackage{mathpazo}", 0.5),
    "kp": (r"\usepackage{kpfonts}", 0.4),
    "stix2": (r"\usepackage{stix2}", 0.5),
    "libertinus": (r"\usepackage{libertine}\usepackage{libertinust1math}", 0.4),
    "fourier": (r"\usepackage{fourier}", 0.4),
    "mathabx": (r"\usepackage{mathabx}", 0.7),
    "mathabx_t1": (r"\usepackage[T1]{fontenc}\usepackage{mathabx}", 0.4),
    "charter": (r"\usepackage{charter}", 0.5),
    "xcharter": (r"\usepackage{XCharter}\usepackage[xcharter]{newtxmath}", 0.3),
    "libertine": (r"\usepackage{libertine}\usepackage[libertine]{newtxmath}", 0.5),
    "stix1": (r"\usepackage{stix}", 0.6),
    "mnsymbol": (r"\usepackage{MnSymbol}", 0.3),
    "euler": (r"\usepackage{eulervm}", 0.3),
    "erewhon": (r"\usepackage{erewhon}\usepackage[erewhon]{newtxmath}", 0.3),
    "fbb": (r"\usepackage{fbb}", 0.3),
    "times": (r"\usepackage{times}", 0.4),
    "helvet": (r"\usepackage{helvet}\renewcommand\familydefault{\sfdefault}", 0.2),
    "mlmodern": (r"\usepackage{mlmodern}", 0.3),
    "cmbright": (r"\usepackage{cmbright}", 0.2),
    "mathdesign": (r"\usepackage[charter]{mathdesign}", 0.3),
}
PKGS = r"\usepackage{amsmath,amssymb,amsfonts,mathrsfs,bm,xcolor}"
PKGS_STIX = r"\usepackage{amsmath,bm,xcolor}"
PKGS_NO_AMSSYMB = r"\usepackage{amsmath,mathrsfs,bm,xcolor}"  # setups whose own symbols clash with amssymb
NO_TOUNICODE = 0.5  # share of documents typeset with \pdfgentounicode=0: raw font codes in the text layer
ITALIC_PARA = 0.15  # share of paragraphs set in italic (theorem statements)


def pkgs_for(font: str) -> str:
    if font == "stix2":
        return PKGS_STIX
    if font in ("stix1", "mnsymbol", "mathabx", "mathabx_t1", "mathdesign"):
        return PKGS_NO_AMSSYMB
    return PKGS
MODES = {"inline": 0.45, "display": 0.2, "para": 0.35}
WORDS = ("where", "and", "for all", "with", "if", "then", "such that", "we have", "let", "since", "i.e.", "so")
TEXT_ESC = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "#": r"\#", "%": r"\%", "&": r"\&",
            "_": r"\_", "^": r"\^{}", "~": r"\~{}", "$": r"\$"}


def esc(s: str) -> str:
    return "".join(TEXT_ESC.get(c, c) for c in s if c.isprintable())


def colour(k: int) -> str:
    return r"\color[RGB]{0,%d,%d}" % (k >> 8, k & 255)


def build_doc(rng: random.Random, formulas: list[str], paras: list[list], mode: str):
    font = rng.choices(list(FONTS), [w for _, w in FONTS.values()])[0]
    pt = rng.choice([9, 10, 10, 11, 11, 12])
    two = mode == "para" and rng.random() < 0.4
    width = rng.choice([30, 34]) if mode != "para" else rng.choice([21, 21, 21.6])
    tu = 0 if rng.random() < NO_TOUNICODE else 1
    head = (r"\pdfgentounicode=%d" "\n" % tu) + (r"\documentclass[%dpt%s]{article}" "\n" r"\usepackage[paperwidth=%.1fcm,paperheight=29.7cm,margin=%.1fcm]{geometry}"
            "\n%s\n%s\n"
            r"\pagestyle{empty}\setlength{\parindent}{%s}\setlength{\parskip}{%dpt}\sloppy" "\n"
            r"\begin{document}" "\n") % (pt, ",twocolumn" if two else "", width, rng.choice([1.5, 2.0, 2.5]),
                                          pkgs_for(font), FONTS[font][0], rng.choice(["0pt", "1em"]), rng.choice([2, 4, 6]))
    items, tex_list, blocks = [], [], []
    if mode in ("inline", "display"):
        for f in formulas:
            k = len(tex_list) + 1
            tex_list.append(f)
            if mode == "inline":
                pre = esc(rng.choice(WORDS)) + " " if rng.random() < 0.3 else ""
                post = " " + esc(rng.choice(WORDS)) if rng.random() < 0.3 else ""
                body = r"%s{%s\mbox{$%s$}}%s" % (pre, colour(k), f, post)
            else:
                body = r"{%s\[ %s \]}" % (colour(k), f)
            items.append((r"\typeout{@@F %d}" % k) + "\n" + body + "\n\\par\n")
            blocks.append([k])
    else:
        for parts in paras:
            ks, body = [], []
            for is_math, s in parts:
                if is_math:
                    k = len(tex_list) + 1
                    tex_list.append(s); ks.append(k)
                    body.append(r"{%s$%s$}" % (colour(k), s))
                else:
                    body.append(esc(s))
            it = r"\itshape " if rng.random() < ITALIC_PARA else ""
            items.append((r"\typeout{@@F %d}" % ks[0]) + "\n{" + it + "".join(body) + "\n\\par}\n")
            blocks.append(ks)
    return font, tu, pt, head + "".join(items) + "\\end{document}\n", tex_list, blocks


_CORPUS: dict = {}  # set in the parent before the pool forks; workers read it, jobs never carry it


def run_job(args):
    job, out_dir, seed, per_job = args
    corpus = _CORPUS
    out_path = Path(out_dir, f"part-{job:05d}.jsonl.gz")
    if out_path.exists():
        return job, -1
    import pypdfium2 as pdfium
    from myna_ocr.pdfpage import load_page
    rng = random.Random(seed * 1_000_003 + job)
    mode = rng.choices(list(MODES), list(MODES.values()))[0]
    src = corpus["paras"] if mode == "para" else corpus["formulas"]
    n_items = per_job if mode != "para" else max(per_job // 4, 10)
    pick = [src[rng.randrange(len(src))] for _ in range(n_items)]
    if mode == "display":  # displays: prefer formulas with some structure
        pick = [f for f in pick if len(f) >= 6] or pick
    font, tu, pt, doc, tex_list, blocks = build_doc(rng, pick if mode != "para" else [], pick if mode == "para" else [], mode)
    tmp = Path(tempfile.mkdtemp(prefix="ts_"))
    try:
        (tmp / "d.tex").write_text(doc, encoding="utf-8")
        env = tex_env()
        try:
            subprocess.run(["pdflatex", "-interaction=nonstopmode", "d.tex"], cwd=tmp, env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300)
        except subprocess.TimeoutExpired:
            return job, 0
        if not (tmp / "d.pdf").exists():
            log = (tmp / "d.log").read_text(errors="replace") if (tmp / "d.log").exists() else ""
            errs = [l for l in log.splitlines() if l.startswith("!")][:3]
            Path(out_dir, f"fail-{job:05d}.txt").write_text(f"{mode} {font}\n" + "\n".join(errs) + "\n")
            return job, 0
        bad, cur = set(), None
        for line in (tmp / "d.log").read_text(errors="replace").splitlines():
            m = re.match(r"@@F (\d+)", line)
            if m:
                cur = int(m[1])
            elif line.startswith("!") and cur is not None:
                bad.add(cur)
        # an error spoils its block and possibly the next one
        bad_blocks = set()
        for bi, ks in enumerate(blocks):
            if ks[0] in bad:
                bad_blocks.update({bi, bi + 1})
        fid_block = {k: bi for bi, ks in enumerate(blocks) for k in ks}
        per_block: dict[int, dict] = {}
        pdf = pdfium.PdfDocument(str(tmp / "d.pdf"))
        try:
            for pi in range(len(pdf)):
                pg = load_page(pdf, pi, 200.0, render=False)
                ch = pg.chars
                cur_block = None
                for i, c in enumerate(ch.text):
                    if c.isspace() or ch.generated[i]:
                        continue
                    fill = int(ch.fill[i])
                    fid = fill & 0xFFFF if fill >= 0 and (fill >> 16) == 0 else 0
                    if fid:
                        cur_block = fid_block.get(fid)
                    if cur_block is None:
                        continue  # text before the first formula of a page: placed by order below
                    b = per_block.setdefault(cur_block, {"glyphs": [], "rules": [], "page": pi})
                    if b["page"] != pi:
                        continue  # a block split over pages: keep its first page only
                    t = ch.tight[i]; o = ch.origin[i]
                    b["glyphs"].append([c, ch.font[i], int(ch.flags[i]), round(float(ch.size[i]), 2),
                                        *[round(float(v), 2) for v in t],
                                        *[None if math.isnan(v) else round(float(v), 2) for v in o], fid])
                for r, fill in zip(pg.rules, pg.rule_fill):
                    fid = int(fill) & 0xFFFF if fill >= 0 and (int(fill) >> 16) == 0 else 0
                    if fid and fid in fid_block:
                        b = per_block.get(fid_block[fid])
                        if b is not None and b["page"] == pi:
                            b["rules"].append([*[round(float(v), 2) for v in r], fid])
        finally:
            pdf.close()
        n = 0
        with gzip.open(out_path, "wt", encoding="utf-8") as g:
            for bi, ks in enumerate(blocks):
                if bi in bad_blocks or bi not in per_block:
                    continue
                b = per_block[bi]
                present = {gl[-1] for gl in b["glyphs"]}
                if not any(k in present for k in ks):
                    continue
                rec = {"job": job, "page": b["page"], "mode": mode, "font": font, "tu": tu, "pt": pt, "fids": ks, "tex": [tex_list[k - 1] for k in ks],
                       "glyphs": b["glyphs"], "rules": b["rules"]}
                g.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1
        return job, n
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


VAL_PCT = 2  # papers whose crc32(id) % 100 < VAL_PCT are validation only


def split_of(paper: str) -> str:
    import zlib
    return "val" if zlib.crc32(paper.encode()) % 100 < VAL_PCT else "train"


def load_corpus(d: str, max_f: int, max_p: int, seed: int, split: str = ""):
    rng = random.Random(seed)
    fs, ps = [], []
    for sub in sorted(p for p in Path(d).glob("corpus_*") if p.is_dir()):
        for name, dst, key in (("formulas.jsonl", fs, "tex"), ("paragraphs.jsonl", ps, "parts")):
            for line in open(sub / name, encoding="utf-8"):
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:  # a corpus still being written ends mid-line
                    continue
                if split and split_of(r.get("paper", "")) != split:
                    continue
                dst.append(r[key])
    if split == "val":  # a formula also written in a training paper is not a validation formula
        train_f = set()
        for sub in sorted(p for p in Path(d).glob("corpus_*") if p.is_dir()):
            for line in open(sub / "formulas.jsonl", encoding="utf-8"):
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if split_of(r.get("paper", "")) == "train":
                    train_f.add(r["tex"])
        fs = [f for f in fs if f not in train_f]
        ps = [p for p in ps if not any(m and t in train_f for m, t in p)]
    rng.shuffle(fs); rng.shuffle(ps)
    return {"formulas": fs[:max_f] if max_f else fs, "paras": ps[:max_p] if max_p else ps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus"); ap.add_argument("out")
    ap.add_argument("--jobs", type=int, required=True); ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--procs", type=int, default=12); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per_job", type=int, default=150)
    ap.add_argument("--max_formulas", type=int, default=0); ap.add_argument("--max_paras", type=int, default=0)
    ap.add_argument("--split", required=True, choices=("train", "val", "all"),
                    help="papers to draw from (split_of): train, val, or all (no split: only for data never trained on)")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    corpus = load_corpus(a.corpus, a.max_formulas, a.max_paras, a.seed, "" if a.split == "all" else a.split)
    print(f"{len(corpus['formulas'])} formulas, {len(corpus['paras'])} paragraphs", flush=True)
    _CORPUS.update(corpus)
    jobs = [(j, a.out, a.seed, a.per_job) for j in range(a.first, a.first + a.jobs)]
    done = recs = 0
    ctx = mp.get_context("fork")  # workers inherit _CORPUS copy-on-write
    with ctx.Pool(a.procs, maxtasksperchild=40) as pool:  # fresh forks keep copy-on-write pages shared
        for j, n in pool.imap_unordered(run_job, jobs):
            done += 1; recs += max(n, 0)
            if done % 50 == 0:
                print(f"{done}/{len(jobs)} jobs, {recs} blocks", flush=True)
    print(f"done: {done} jobs, {recs} blocks", flush=True)


if __name__ == "__main__":
    main()
