"""Decode table for text layers that do not say which character a glyph is.

Some PDFs carry no ToUnicode map for TeX's math fonts (pdfTeX with \\pdfgentounicode=0, dvips), so the
text layer gives the font's raw codes (CMEX's display sum is "X", CMSY's angle brackets "h" / "i"), and
some fonts map wrongly even with one (mathabx: "(" -> "p", "=" -> "“").  GlyphTree reads these as they are,
but label alignment (label_records.py) needs each glyph's real character.  This table supplies it:
every symbol is typeset alone, in several sizes and contexts, under every font setup of typeset.py and
both ToUnicode settings; each formula's glyphs are paired in drawing order with the same formula's
glyphs under plain Computer Modern with ToUnicode on (clean), when both have the same number of glyphs.
(font family, raw character) -> the clean character a clear majority of its pairings gives, kept only
where the two compare differently (slt.key).

    python -m mathdata.calibrate OUT.json [--procs 12]
"""
import argparse
import collections
import json
import multiprocessing as mp
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from mathdata import slt
from mathdata import typeset as T


def formulas() -> list[tuple[str, bool]]:
    """(LaTeX, display) for every symbol in a few sizes and contexts."""
    cmds = json.loads((Path(__file__).resolve().parents[1] / "myna_ocr" / "math_cmds.json").read_text(encoding="utf-8"))
    syms = sorted(set(cmds.values()))
    syms += list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
    syms += ["(", ")", "[", "]", "|", "+", "-", "=", "<", ">", ",", ".", ";", ":", "!", "?", "/", "*", "'",
             r"\{", r"\}", r"\|", r"\langle", r"\rangle", r"\lfloor", r"\rfloor", r"\lceil", r"\rceil"]
    out = []
    for s in syms:
        out += [(s, False), ("a_{%s}" % s, False), ("a_{b_{%s}}" % s, False), (s, True)]
    for L in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        out += [(r"\mathcal{%s}" % L, False), (r"\mathbb{%s}" % L, False), (r"\mathfrak{%s}" % L, False),
                (r"\mathscr{%s}" % L, False), (r"\mathbf{%s}" % L, False), (r"\boldsymbol{%s}" % L, False)]
    for L in "abcdefghijklmnopqrstuvwxyz":
        out += [(r"\mathfrak{%s}" % L, False), (r"\mathbf{%s}" % L, False), (r"\boldsymbol{%s}" % L, False)]
    delims = ["(", ")", "[", "]", r"\{", r"\}", "|", r"\|", r"\langle", r"\rangle", r"\lfloor", r"\rfloor",
              r"\lceil", r"\rceil", "/", r"\backslash", r"\uparrow", r"\downarrow"]
    for d in delims:
        for b in (r"\big", r"\Big", r"\bigg", r"\Bigg"):
            out.append(("%s%s" % (b, d), False))
        for h in (3, 5, 8):
            out.append((r"\left%s\rule{0pt}{%dem}\right." % (d, h), True))
    for a in ("hat", "tilde", "bar", "vec", "dot", "ddot", "check", "breve", "acute", "grave", "mathring",
              "widehat", "widetilde", "overline"):
        for body in ("a", "ab", "xyz", "abcd", "abcdef", "abcdefgh"):
            out += [(r"\%s{%s}" % (a, body), False), (r"\%s{%s}" % (a, body), True)]
    for op in (r"\sum", r"\prod", r"\int", r"\oint", r"\bigcup", r"\bigcap", r"\bigoplus", r"\bigotimes", r"\coprod",
               r"\bigvee", r"\bigwedge", r"\iint", r"\iiint"):
        out += [(op + "_{i}^{n}", True), (op + "_{i}^{n}", False)]
    out += [(r"\sqrt{x}", False), (r"\sqrt{\frac{a}{b}}", True), (r"\sqrt[3]{x}", False), (r"\sqrt{x^{2}}", False),
            (r"\sqrt{\frac{\frac{a}{b}}{c}}", True), (r"\sqrt{\frac{a}{b}}", False)]
    for h in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10):
        out.append((r"\sqrt{\rule{0pt}{%sem}x}" % h, True))
    for d in ("(", ")", "[", "]", r"\{", r"\}", "|", r"\langle", r"\rangle"):
        for h in (1.2, 1.8, 2.4, 3, 4, 6, 10):
            out.append((r"\left%s\rule{0pt}{%sem}\right." % (d, h), True))
    for r_ in ("=", r"\in", r"\subset", r"\equiv", r"\leq", r"\sim", "<", ">", r"\ni", r"\approx"):
        out += [(r"a\not%sb" % r_, False), (r"a\not%sb" % r_, True)]
    out += [(r"a\neq b", False), (r"a\notin b", False), (r"a\star b", False), (r"a\triangleleft b", False),
            (r"a\triangleright b", False), (r"a\cdots b", False), (r"a\ldots b", False), (r"a\cong b", False),
            (r"a\mapsto b", False), (r"a\longmapsto b", False), (r"a\models b", False), (r"a\hookrightarrow b", False),
            (r"a\Longrightarrow b", False), (r"a\longrightarrow b", False), (r"a\bowtie b", False), (r"a\doteq b", False),
            (r"a\circ b", False), (r"a\bullet b", False), (r"a\cdot b", False), (r"a\setminus b", False)]
    return out


def setups() -> list[tuple[str, int]]:
    return [(f, tu) for f in T.FONTS for tu in (0, 1)]


def run_one(args):
    font, tu, forms = args
    pre = T.FONTS[font][0]
    pkgs = T.pkgs_for(font)
    body = []
    for k, (f, disp) in enumerate(forms, 1):
        m = r"\[ %s \]" % f if disp else r"$%s$" % f
        body.append(r"\typeout{@@F %d}{%s%s}\par" % (k, T.colour(k), m))
    doc = (r"\pdfgentounicode=%d" "\n" r"\documentclass{article}" "\n" r"\usepackage[margin=2cm]{geometry}" "\n"
           "%s\n%s\n" r"\pagestyle{empty}\begin{document}" "\n%s\n" r"\end{document}" "\n") % (tu, pkgs, pre, "\n".join(body))
    import pypdfium2 as pdfium
    from myna_ocr.glyphtree import font_family
    from myna_ocr.pdfpage import load_page
    tmp = Path(tempfile.mkdtemp(prefix="cal_"))
    try:
        (tmp / "c.tex").write_text(doc, encoding="utf-8")
        env = T.tex_env()
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "c.tex"], cwd=tmp, env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=600)
        if not (tmp / "c.pdf").exists():
            return font, tu, None
        bad, cur = set(), None
        for line in (tmp / "c.log").read_text(errors="replace").splitlines():
            m = re.match(r"@@F (\d+)", line)
            if m:
                cur = int(m[1])
            elif line.startswith("!") and cur is not None:
                bad.update({cur, cur + 1})
        per = collections.defaultdict(list)
        pdf = pdfium.PdfDocument(str(tmp / "c.pdf"))
        for pi in range(len(pdf)):
            ch = load_page(pdf, pi, 200.0, render=False).chars
            for i, c in enumerate(ch.text):
                if c.isspace() or ch.generated[i] or slt.skip_glyph(c):
                    continue
                fill = int(ch.fill[i])
                fid = fill & 0xFFFF if fill >= 0 and (fill >> 16) == 0 else 0
                if fid and fid not in bad:
                    per[fid].append((font_family(ch.font[i]), c))
        pdf.close()
        return font, tu, dict(per)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--procs", type=int, default=12)
    a = ap.parse_args()
    forms = formulas()
    jobs = [(f, tu, forms) for f, tu in setups()]
    with mp.Pool(a.procs) as p:
        res = {(f, tu): per for f, tu, per in p.imap_unordered(run_one, jobs)}
    ref = res[("cm", 1)]
    votes = collections.defaultdict(collections.Counter)
    paired = collections.Counter()
    for (f, tu), per in res.items():
        if per is None:
            print("FAILED", f, tu)
            continue
        for k, gl in per.items():
            r = ref.get(k)
            if r is None or len(r) != len(gl):
                continue
            paired[(f, tu)] += 1
            for (fam, raw), (_, clean) in zip(gl, r):
                votes[(fam, raw)][clean] += 1
    table = collections.defaultdict(dict)
    for (fam, raw), c in votes.items():
        clean, n = c.most_common(1)[0]
        if (n >= 2 or n == sum(c.values())) and n >= 0.8 * sum(c.values()) and slt.key(raw) != slt.key(clean):
            table[fam][raw] = clean
    Path(a.out).write_text(json.dumps(table, ensure_ascii=False, indent=0, sort_keys=True), encoding="utf-8")
    for (f, tu), n in sorted(paired.items()):
        print(f"{f:12s} tu={tu} paired {n}/{len(forms)}")
    print(sum(len(v) for v in table.values()), "entries in", len(table), "families")


if __name__ == "__main__":
    main()
