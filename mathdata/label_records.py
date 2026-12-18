"""Per-node labels for typeset blocks (typeset.py output), checked by round trip.

Nodes of a block: its glyphs (skipping slt.skip_glyph characters) in drawing order, then its rules.
Each formula of the block is aligned and labelled (slt.align / slt.label); a formula whose inline
math TeX broke across lines gets START again on the first glyph of each new line (TeX breaks only
between top-level items, after a relation or operator).  A formula is kept only when its labels
decode (myna_ocr.mathtree.decode) to LaTeX with the same structure tokens as the original; the nodes of any other
formula get rel -100 (left out of the loss).  Text glyphs: TEXT.
Glyph characters are compared through decode_table.json (calibrate.py) where the text layer gives raw
font codes (no ToUnicode) or wrong characters (mathabx); the nodes keep the characters as read.

    python -m mathdata.label_records TYPESET_DIR OUT_DIR [--procs 12] [--limit N]
-> OUT_DIR/part-XXXXX.jsonl.gz {"mode", "font", "n_glyph", "nodes": [[char, font, flags, size, x0, y0, x1, y1,
   ox, oy, is_rule], ...], "rel", "parent", "sym", "var", "fid"}; stats on stdout.
"""
import argparse
import collections
import gzip
import json
import multiprocessing as mp
from pathlib import Path

from mathdata import slt
from mathdata.katexpy import KaTeX
from myna_ocr.mathtree import decode

_KX = None
_DECODE = json.loads((Path(__file__).parent / "decode_table.json").read_text(encoding="utf-8")) \
    if (Path(__file__).parent / "decode_table.json").exists() else {}


def real_char(ch: str, font: str) -> str:
    from myna_ocr.glyphtree import font_family
    return _DECODE.get(font_family(font), {}).get(ch, ch)


def nodes_of(rec):
    nodes, fid = [], []
    for g in rec["glyphs"]:
        ch = g[0]
        if slt.skip_glyph(ch):
            continue
        nodes.append([ch, g[1], g[2], g[3], g[4], g[5], g[6], g[7], g[8], g[9], 0])
        fid.append(g[10])
    ng = len(nodes)
    for r in rec["rules"]:
        nodes.append(["", "", 0, 0.0, r[0], r[1], r[2], r[3], None, None, 1])
        fid.append(r[4])
    return nodes, fid, ng


def label_record(rec, kx, stats):
    nodes, fid, ng = nodes_of(rec)
    n = len(nodes)
    rel = [slt.R["TEXT"] if f == 0 else -100 for f in fid]
    parent = [-1] * n
    sym = [""] * n
    var = [0] * n
    display = rec["mode"] == "display"
    x0 = [nd[4] for nd in nodes]
    for k, tex in zip(rec["fids"], rec["tex"]):
        gids = [i for i in range(ng) if fid[i] == k]
        rids = [i for i in range(ng, n) if fid[i] == k]
        if not gids and not rids:
            stats["missing"] += 1
            continue
        stats["formulas"] += 1
        try:
            items = slt.items_of(kx, tex, display)
        except slt.Unsupported as e:
            stats["unsupported"] += 1
            stats["u:" + str(e)[:30]] += 1
            continue
        gkeys = [slt.key(real_char(nodes[i][0], nodes[i][1])) for i in gids]
        if not slt.align(items, gkeys, gids, rids):
            stats["unaligned"] += 1
            if stats["unaligned"] <= 12:
                exp = []
                slt._units(items, exp, [])
                print("UNALIGNED", rec["font"], rec["mode"], repr(tex)[:80], "| pdf", "".join(gkeys)[:50],
                      "| exp", "".join(f[0][0] if len(f[0]) == 1 else "+".join(f[0]) for f, _ in exp)[:50],
                      "| rules", len(rids), flush=True)
            continue
        r_, p_, s_, v_ = list(rel), list(parent), list(sym), list(var)
        try:
            slt.label(items, r_, p_, s_, v_)
        except slt.Unsupported:
            stats["unaligned"] += 1
            continue
        mine = set(gids) | set(rids)
        if any(r_[i] == -100 for i in mine):
            stats["unlabelled_node"] += 1
            continue
        if not slt.check(sorted(mine), r_, p_, [nd[4:8] for nd in nodes], [nd[9] for nd in nodes],
                         [nd[3] for nd in nodes]):
            stats["geometry_fail"] += 1
            if stats["geometry_fail"] <= 6:
                print("GEOMETRY", rec["font"], rec["mode"], repr(tex)[:90], flush=True)
            continue
        # line breaks inside inline math: a NEXT whose child starts a new line starts the formula again
        for i in gids:
            p = p_[i]
            if r_[i] == slt.R["NEXT"] and p >= 0 and nodes[i][9] is not None and nodes[p][9] is not None:
                if nodes[i][9] - nodes[p][9] > 0.6 * max(nodes[i][3], 1.0) and nodes[i][4] < nodes[p][4]:
                    r_[i], p_[i] = slt.R["START"], -1
                    stats["line_breaks"] += 1
        # round trip: the formula's pieces decode to the same structure
        sub = sorted(mine)
        loc = {g: j for j, g in enumerate(sub)}
        rr = [r_[g] for g in sub]
        pp = [loc.get(p_[g], -1) if p_[g] >= 0 else -1 for g in sub]
        dec = decode(len(sub), rr, pp, [s_[g] for g in sub], [v_[g] for g in sub], [x0[g] for g in sub])
        got = []
        ok = True
        for _, t in dec:
            tk = slt.tex_tokens(kx, t, display)
            if tk is None:
                ok = False
                break
            got += tk
        want = slt.tex_tokens(kx, tex, display)
        if not ok or not slt.same(got, want):
            stats["roundtrip_fail"] += 1
            if stats["roundtrip_fail"] <= 12:
                print("ROUNDTRIP", repr(tex)[:90], "->", repr(" | ".join(t for _, t in dec))[:120], flush=True)
            continue
        for i in mine:
            rel[i], parent[i], sym[i], var[i] = r_[i], p_[i], s_[i], v_[i]
        stats["kept"] += 1
    return {"mode": rec["mode"], "font": rec["font"], "tu": rec.get("tu", 1), "pt": rec["pt"], "job": rec.get("job"), "page": rec.get("page"),
            "n_glyph": ng, "nodes": nodes, "rel": rel, "parent": parent, "sym": sym, "var": var, "fid": fid}


def work(args):
    src, out_dir = args
    global _KX
    if _KX is None:
        _KX = KaTeX()
    stats = collections.Counter()
    by = collections.Counter()
    out = Path(out_dir, Path(src).name)
    with gzip.open(out, "wt", encoding="utf-8") as g:
        for line in gzip.open(src, "rt", encoding="utf-8"):
            rec = json.loads(line)
            before = stats["kept"], stats["formulas"]
            lab = label_record(rec, _KX, stats)
            by[(rec["mode"], rec["font"] + "/tu" + str(rec.get("tu", 1)), "kept")] += stats["kept"] - before[0]
            by[(rec["mode"], rec["font"] + "/tu" + str(rec.get("tu", 1)), "all")] += stats["formulas"] - before[1]
            g.write(json.dumps(lab, ensure_ascii=False) + "\n")
    return stats, by


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("out")
    ap.add_argument("--procs", type=int, default=12); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    files = sorted(str(p) for p in Path(a.src).glob("part-*.jsonl.gz"))
    files = [f for f in files if not Path(a.out, Path(f).name).exists()]
    if a.limit:
        files = files[: a.limit]
    tot, by = collections.Counter(), collections.Counter()
    with mp.get_context("spawn").Pool(a.procs) as pool:
        for k, (s, b) in enumerate(pool.imap_unordered(work, [(f, a.out) for f in files]), 1):
            tot.update(s); by.update(b)
            if k % 50 == 0:
                print(f"{k}/{len(files)} files, kept {tot['kept']}/{tot['formulas']}", flush=True)
    print({k: v for k, v in sorted(tot.items())})
    f = max(tot["formulas"], 1)
    print(f"kept {tot['kept']}/{tot['formulas']} = {100 * tot['kept'] / f:.1f}%")
    for (mode, font) in sorted({(m, fo) for m, fo, _ in by}):
        al = by[(mode, font, "all")]
        print(f"  {mode:8s} {font:16s} {by[(mode, font, 'kept')]:6d}/{al:6d} = {100 * by[(mode, font, 'kept')] / max(al, 1):5.1f}%")


if __name__ == "__main__":
    main()
