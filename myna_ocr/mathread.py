"""Math in text-layer blocks: GlyphTree over a block's glyphs and rules -> formulas as LaTeX.

A block is read when one of its characters looks like math (a math font, a math symbol or a
math-alphanumeric letter; a Greek letter counts only in a math font) and its glyphs step left to right
(horizontal()).  Its nodes are built as in training (mathdata/typeset.py + label_records.py): the
block's characters in drawing order, without spaces, characters pdfium generated, variation selectors
and invisible operators, then the page's thin rules lying inside the block.

Decoding: relation = argmax; parent = the best candidate (none for TEXT / START); symbol = argmax
(the glyph's own character where the model gives padding / unknown); variant = argmax.  A math node
whose parent chain does not reach a START (a cycle, or a parent that is text) starts a formula of its
own.  -> [(char ids of the formula, latex)] in reading order, and the char ids read as text.

Corrections after decoding: pdfium's mapping of CMMI's epsilon (U+01EB) reads as \\epsilon; TRUST glyphs keep
their own character; a negation slash over a relation negates it (\\not); a glyph chained into a script that
sits on the base's baseline in the base's size returns to the base's row; an unmatched delimiter takes in its
partner standing next to the formula as text; two or three integral signs become \\iint / \\iiint.  A formula
is kept only when it is plausible().
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import numpy as np
from .fastnp import median as _fmedian   # 11-30 night: exact, faster np.median for small 1-D inputs

from . import glyphtree as G
from . import mathtree as MT
from .ortsess import session as _ortsess
from .pdfpage import _MATH_FONT

# glyph characters whose own symbol is kept whatever the model reads (a correctly mapped composition ring,
# norm bars, angle brackets: the model reads them as restriction and the like)
TRUST = frozenset("\u25e6\u2218|\u2016\u27e8\u27e9" + ("\u2022\u22b3\u22b2\u2220" if __import__("os").environ.get("MYNA_MATH_WORDS", "1") == "1" else ""))
_ALIAS = str.maketrans({"−": "-", "∗": "*", "′": "'", "⋅": "·", "∣": "|"})   # the glyph itself, where the model gives no symbol


MATH_SYM = __import__("os").environ.get("MYNA_MATH_SYM", "1") == "1"   # letter variants (\\phi / \\varphi ...) as the PDF has them; '\\' in a math font is a set minus
MATH_FN = __import__("os").environ.get("MYNA_MATH_FN", "1") == "1"     # upright words in formulas: \\log, \\lim ..., \\mathrm{...}
_VARIANT = {c: k for k, g in enumerate(("\u03c6\u03d5", "\u03b5\u03f5", "\u03b8\u03d1", "\u03c1\u03f1", "\u03c3\u03c2", "\u03c0\u03d6", "\u03ba\u03f0",
                                        "*\u2217\u22c6\u2605")) for c in g}   # one letter, two shapes: the head often gives the commoner one


MATH_WORDS = __import__("os").environ.get("MYNA_MATH_WORDS", "1") == "1"   # a word is all text or all formula
MATH_ENDS = __import__("os").environ.get("MYNA_MATH_ENDS", "1") == "1"   # where scripts, accents, radicals and fractions end, by their geometry
MATH_EX = __import__("os").environ.get("MYNA_MATH_EX", "1") == "1"     # TeX's extension font by its codes; matrices and cases; bare accents
# cmex10 codes (the font carries no Unicode map: pdfium gives the code itself).  Delimiters by size: \\big, \\Big, \\bigg, \\Bigg
_BIG = ("", "\\big", "\\Big", "\\bigg", "\\Bigg")
_FENCE: dict[int, tuple[str, int]] = {}
for _s, _codes, _g in ((1, range(0x00, 0x10), "()[]\u230a\u230b\u2308\u2309{}\u27e8\u27e9|\u2016/\u2216"), (2, (0x10, 0x11), "()"), (2, (0x44, 0x45), "\u27e8\u27e9"),
                       (2, range(0x68, 0x70), "[]\u230a\u230b\u2308\u2309{}"), (2, (0x2e, 0x2f), "/\u2216"), (3, range(0x12, 0x20), "()[]\u230a\u230b\u2308\u2309{}\u27e8\u27e9/\u2216"),
                       (4, range(0x20, 0x2e), "()[]\u230a\u230b\u2308\u2309{}\u27e8\u27e9/\u2216")):
    _FENCE.update({k: (g, _s) for k, g in zip(_codes, _g)})
_EXSYM = {k: g for ks, gs in ((range(0x46, 0x50), "\u2a06\u2a06\u222e\u222e\u2a00\u2a00\u2a01\u2a01\u2a02\u2a02"), (range(0x50, 0x60), "\u2211\u220f\u222b\u22c3\u22c2\u2a04\u22c0\u22c1" * 2),
                              (range(0x60, 0x62), "\u2210\u2210")) for k, g in zip(ks, gs)}
_EXSYM.update({k: "<widehat>" for k in (0x62, 0x63, 0x64)}); _EXSYM.update({k: "<widetilde>" for k in (0x65, 0x66, 0x67)})
# pieces of assembled delimiters: codes 0x30-0x43 / Adobe's private characters
_PIECE = {0x30: "(", 0x31: ")", 0x32: "[", 0x33: "]", 0x34: "[", 0x35: "]", 0x36: "[", 0x37: "]", 0x38: "{", 0x39: "}", 0x3a: "{", 0x3b: "}", 0x3c: "{", 0x3d: "}",
          0x3e: "", 0x40: "(", 0x41: ")", 0x42: "(", 0x43: ")"}
_PUA = {**{k: "(" for k in (0xf8eb, 0xf8ec, 0xf8ed)}, **{k: "[" for k in (0xf8ee, 0xf8ef, 0xf8f0)}, **{k: "{" for k in (0xf8f1, 0xf8f2, 0xf8f3)}, 0xf8f4: "",
        **{k: ")" for k in (0xf8f6, 0xf8f7, 0xf8f8)}, **{k: "]" for k in (0xf8f9, 0xf8fa, 0xf8fb)}, **{k: "}" for k in (0xf8fc, 0xf8fd, 0xf8fe)}}
_OPEN, _CLOSE = "([{", ")]}"
_EX_TEX = {"{": "\\{", "}": "\\}", "\u230a": "\\lfloor", "\u230b": "\\rfloor", "\u2308": "\\lceil", "\u2309": "\\rceil", "\u27e8": "\\langle", "\u27e9": "\\rangle",
           "\u2016": "\\Vert", "\u2216": "\\backslash"}


def _raw_cmex(chars, ids) -> set:
    """The block's cmex fonts whose characters are bare font codes (a mapped font gives real characters: '\u2211', '(')."""
    fonts = {chars.font[i] for i in ids if chars.font and chars.font[i] and "cmex" in chars.font[i].lower()}
    out = set()
    for f in fonts:
        t = {c[0] for c, g in zip(chars.text, chars.font) if g == f and c and not c.isspace() and not 0xf8e0 <= ord(c[0]) <= 0xf8ff}
        if t and (any(ord(c) < 0x20 or c in "!\"#\\\xad" or c.isascii() and c.isalpha() for c in t) or (t <= set("(") )):
            out.add(f)
    return out


PHI_TALL = 0.78   # glyph height / font size: Computer Modern 0.90 (\\phi), 0.66 (\\varphi)


def _plain(c: str) -> str:
    """The letter behind a mathematical-alphabet character (one step: U+1D719 -> U+03D5, not on to U+03C6)."""
    d = unicodedata.decomposition(c) if len(c) == 1 and 0x1D400 <= ord(c) <= 0x1D7FF else ""
    return chr(int(d.split()[-1], 16)) if d.startswith("<font>") else c


def _skip(c: str) -> bool:
    return c.isspace() or 0xFE00 <= ord(c) <= 0xFE0F or c in "⁡⁢⁣⁤​"


# 12-14 (text-layer hygiene A2): ASCII relations / operators and the hyphenation mark (= + < > | ~ ¬) outside a math font
# are not math cues: URLs (?q=), code (x = sorted(...)), phone numbers (+229 21 ...) and a line-final ¬ were read as
# $...$ formulas with their spaces lost.  A math font, a non-ASCII math symbol or a math-alphabet letter still is.
import os as _os
WEAK_CUES = _os.environ.get("MYNA_MATH_WEAKCUE", "0") == "1"   # "1": the old rule (every Sm character is a cue)
_WEAK_SM = frozenset("=+<>|~\u00ac")
# 12-14: a page with any math-font glyph is a math page: there ASCII = + < > still cue formulas (arXiv papers whose
# operator font is not a recognised TeX font lost $d=0$-style math: OPB arXiv math -4 tests).  Set per page by pipeline.
PAGE_MATHY = False
# TeX sets = + < > in its roman text font (cmr10 / lmroman / sfrm / ec*): there they are still formula cues
_TEX_TEXT_FONT = re.compile(r"(?i)^(cm(r|bx|ti|sl|ss|tt|csc|u)\d|lmroman|lmsans|lmmono|sfrm|sfbx|sfti|ecrm|ecbx|ecti|ecsl|ectt)")


import functools as _ft


@_ft.lru_cache(maxsize=8192)
def _math_font(font) -> bool:
    return bool(font) and _MATH_FONT.search(font) is not None


@_ft.lru_cache(maxsize=8192)
def is_tex_text_font(font) -> bool:
    """12-14 perf: cached per font name."""
    return bool(font) and _TEX_TEXT_FONT.search(font) is not None


def looks_math(c: str, font: str) -> bool:
    """A math cue: a math font, a math symbol or a math-alphabet letter.  (Greek letters only count in a
    math font: Greek-language text is not math.)"""
    if _math_font(font):
        return True
    if not c:
        return False
    o = ord(c[0])
    if not WEAK_CUES and not PAGE_MATHY and c[0] in _WEAK_SM and not is_tex_text_font(font):
        return False
    return unicodedata.category(c[0]) == "Sm" or 0x1D400 <= o <= 0x1D7FF


_EMPTY_FRAC = re.compile(r"\\frac\{\}|\\frac\{[^{}]*\}\{\}")


def plausible(latex: str, members: list[int], chars) -> bool:
    """A decoded formula that is really math: it has a math cue among its glyphs, no fraction with an empty
    side (a table rule or underline taken for a bar), and something visible.  (Formulas that swallowed
    neighbouring words are kept: the equation is still in them.)"""
    if not any(looks_math(chars.text[i], chars.font[i] if chars.font else "") for i in members):
        return False
    if _EMPTY_FRAC.search(latex):
        return False
    return any(not (unicodedata.category(c).startswith(("Z", "C"))) and not c.isspace() for c in latex)


def _upright(nd) -> bool:
    """A letter from a roman text font (cmr, Times-Roman ...), not a math italic or a slanted one."""
    f = nd[1] or ""
    if MATH_EX and _TEXT_IT.search(f):   # text italic (a theorem's 'if'): its letter runs are words too
        return nd[0].isascii() and nd[0].isalpha()
    return nd[0].isascii() and nd[0].isalpha() and bool(f) and not _ITALIC.search(f) and (is_tex_text_font(f) or not _math_font(f))


_TEXT_IT = re.compile(r"(?i)cmti\d|sfti\d|ecti\d|lmroman\d+-italic")
_ITALIC = re.compile(r"(?i)cmmi|cmb?sy|cmti|cmsl|italic|oblique|slant|mi\d|mathi|txmi|pxmi|rtxmi|[-,]it\b|ital|msbm|euf|eus|rsfs|scr|cal")


def horizontal(chars, ids: list[int]) -> bool:
    """Glyphs in drawing order mostly step left to right on a line (not a rotated or mirrored block)."""
    xs = [float(chars.tight[i][0]) for i in sorted(ids) if not chars.text[i].isspace()]
    ys = [float(chars.tight[i][1]) for i in sorted(ids) if not chars.text[i].isspace()]
    if len(xs) < 4:
        return True
    dx = np.diff(xs); dy = np.diff(ys)
    step = np.abs(dx) + np.abs(dy) > 0
    if step.sum() < 3:
        return True
    right = (dx > 0) & (np.abs(dx) >= np.abs(dy))
    return right[step].mean() >= 0.5


class MathReader:
    def __init__(self, onnx_path: str, meta_path: str, threads: int = 1):
        self.sess = _ortsess(onnx_path, threads)
        meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
        self.vocab = meta["vocab"]
        self.inv = {i: w for w, i in self.vocab.items()}
        # font families seen in training; any other font is read as "unknown" (bucket 1, as in font dropout)
        fams = meta.get("font_families")
        self.known = {G.font_bucket(f + "0") if f else 1 for f in fams} if fams else None
        cmds = Path(meta_path).with_name("math_cmds.json")
        if cmds.exists():
            MT.load_cmds(cmds)

    def nodes(self, chars, ids: list[int], rules: np.ndarray, box) -> tuple[list, list[int]]:
        """Training-format nodes for a block's characters `ids` (+ rules inside `box`)."""
        nodes, src = [], []
        for i in sorted(ids):
            c = chars.text[i]
            if _skip(c) or chars.generated[i] or chars.invisible[i]:
                continue
            if MATH_SYM and c == "\\" and chars.font and _math_font(chars.font[i]):
                c = "\u2216"   # TeX's symbol fonts name the set-minus glyph 'backslash'
            t = chars.tight[i]
            o = chars.origin[i]
            nodes.append([c, chars.font[i] if chars.font else "", int(chars.flags[i]) if len(chars.flags) else 0,
                          float(chars.size[i]), float(t[0]), float(t[1]), float(t[2]), float(t[3]),
                          None if np.isnan(o[0]) else float(o[0]), None if np.isnan(o[1]) else float(o[1]), 0])
            src.append(i)
        if len(rules) and nodes:
            pad = 0.5 * float(_fmedian([n[3] for n in nodes]) or 10.0)
            for r in rules:
                if r[0] >= box[0] - pad and r[2] <= box[2] + pad and r[1] >= box[1] - pad and r[3] <= box[3] + pad:
                    nodes.append(["", "", 0, 0.0, float(r[0]), float(r[1]), float(r[2]), float(r[3]), None, None, 1])
                    src.append(-1)
        return nodes, src

    def read(self, chars, ids: list[int], rules: np.ndarray, box, force: bool = False, display: bool = False):
        """-> formulas [(char ids, latex)], text char ids."""
        if not force and not any(looks_math(chars.text[i], chars.font[i] if chars.font else "") for i in ids):
            return [], list(ids)
        if not horizontal(chars, ids):
            return [], list(ids)
        nodes, src = self.nodes(chars, ids, rules, box)
        n = len(nodes)
        if n == 0:
            return [], list(ids)
        fixed, more = {}, {}
        if MATH_EX:
            nodes, src, fixed, more = self._tall(chars, ids, nodes, src)
            n = len(nodes)
        rel, parent, sym, var = self._labels(nodes)
        for i, w in fixed.items():
            sym[i], var[i] = w, 0
            if more.get(i) and rel[i] in (MT.R["TEXT"], MT.R["PIECE"]):
                rel[i], parent[i] = MT.R["START"], -1
        if MATH_WORDS and fixed:
            _big_text(nodes, rel, parent, fixed)
        forms = self._decode(nodes, rel, parent, sym, var, display and MATH_ENDS)
        # members of each formula: nodes whose parent chain reaches its START
        root = _roots(rel, parent)
        out = []
        for s, latex in forms:
            members = [c for i in range(n) if root[i] == s for c in (more.get(i) or [src[i]]) if c >= 0]
            if latex.strip() and members and (plausible(latex, members, chars) or any(more.get(i) for i in range(n) if root[i] == s)):
                out.append((members, latex))
        if out:
            out = _absorb_delims(out, chars, ids)
            # two or three integral signs side by side are amsmath's \\iint / \\iiint
            out = [(m, l.replace("\\int\\int\\int", "\\iiint").replace("\\int\\int", "\\iint")) for m, l in out]
        math_chars = {c for m, _ in out for c in m}
        text = [i for i in ids if i not in math_chars]
        return out, text

    def _decode(self, nodes, rel, parent, sym, var, small_frac=False):
        return MT.decode(len(nodes), rel.tolist(), parent.tolist(), sym, var.tolist(), [nd[4] for nd in nodes],
                         [_upright(nd) for nd in nodes] if MATH_FN else None, [nd[6] for nd in nodes], [nd[3] for nd in nodes], fix=MATH_EX, small_frac=small_frac)

    def _tall(self, chars, ids, nodes, src):
        """Delimiters of TeX's extension font by their codes and sizes; an array between tall ones is read cell by cell and
        stands in the formula as one symbol.  -> nodes, src, {node: LaTeX}, {node: its character ids}."""
        raw = _raw_cmex(chars, ids)
        fixed, fences, pieces, bar_stacks = {}, [], [], []
        for i, nd in enumerate(nodes):
            c = nd[0]
            if nd[10] or not c:
                continue
            o = ord(c[0])
            if c == "(" and nd[1] in raw:   # pdfium shows both the largest '(' (0x20) and the largest '{' (0x28) as '(': its partner tells
                o = 0x20 if any(q[1] == nd[1] and q[0] == "!" and q[4] > nd[4] and abs(q[5] - nd[5]) < 1 and abs(q[7] - nd[7]) < 1 for q in nodes) else 0x28
            if nd[1] in raw:
                o = {0xad: 2, 0x2216: 0x5c}.get(o, o)   # pdfium gives code 2 as a soft hyphen; nodes() turned '\\' into a set minus
                if o in _FENCE:
                    g, s = _FENCE[o]
                    fixed[i] = _BIG[s] + _EX_TEX.get(g, g)
                    if s >= 3 and g in "()[]{}":
                        fences.append([g, nd[4], nd[5], nd[6], nd[7], [i]])
                elif o in _EXSYM:
                    fixed[i] = _EXSYM[o]
                elif o in _PIECE:
                    pieces.append((_PIECE[o], i))
            if o in _PUA:
                pieces.append((_PUA[o], i))
        if MATH_ENDS:   # tall bars: by their height, several above one another are one
            bars = sorted((i for i, nd in enumerate(nodes) if nd[0] in ("|", "\u2016") and "cmex" in (nd[1] or "").lower()), key=lambda i: (round(nodes[i][4]), nodes[i][5]))
            tall: list = []
            for i in bars:
                nd = nodes[i]
                if tall and nodes[tall[-1][0]][0] == nd[0] and abs(nodes[tall[-1][0]][4] - nd[4]) < 1 and nd[5] - nodes[tall[-1][-1]][7] < 0.1 * max(nd[3], 1.0):
                    tall[-1].append(i)
                else:
                    tall.append([i])
            for t in tall:
                h = (nodes[t[-1]][7] - nodes[t[0]][5]) / max(nodes[t[0]][3], 1e-3)
                if h > 1.1 and len(t) == 1:
                    fixed[t[0]] = _BIG[min(max(round(h / 0.6) - 1, 1), 4)] + ("|" if nodes[t[0]][0] == "|" else "\\Vert")
                elif h > 1.1:
                    bar_stacks.append((t, h))
        # assembled delimiters: pieces above one another
        pieces.sort(key=lambda p: nodes[p[1]][5])
        stacks: list = []
        for g, i in pieces:
            nd = nodes[i]
            for s in stacks:
                if min(s[3], nd[6]) - max(s[1], nd[4]) > 0 and nd[5] - s[4] < 0.35 * max(nd[3], 1.0) and (not g or not s[0] or g == s[0]):
                    s[0] = s[0] or g; s[1] = min(s[1], nd[4]); s[3] = max(s[3], nd[6]); s[4] = max(s[4], nd[7]); s[5].append(i)
                    break
            else:
                stacks.append([g, nd[4], nd[5], nd[6], nd[7], [i]])
        fences += [s for s in stacks if s[0]]
        if bar_stacks and not fences:
            drop = set(); more = {}
            nodes, src = [list(nd) for nd in nodes], list(src)
            for t, h in bar_stacks:
                k = t[0]; fixed[k] = _BIG[min(max(round(h / 0.6) - 1, 1), 4)] + ("|" if nodes[k][0] == "|" else "\\Vert")
                more[k] = [src[i] for i in t]; nodes[k][7] = nodes[t[-1]][7]; drop.update(t[1:])
            keep = [i for i in range(len(nodes)) if i not in drop]; at = {i: k for k, i in enumerate(keep)}
            return [nodes[i] for i in keep], [src[i] for i in keep], {at[i]: v for i, v in fixed.items() if i in at}, {at[i]: v for i, v in more.items()}
        if not fences:
            return nodes, src, fixed, {}
        fences.sort(key=lambda f: f[1])
        used = {i for f in fences for i in f[5]}
        pairs, stack = [], []
        for f in fences:
            if f[0] in _OPEN:
                stack.append(f)
                continue
            for k in range(len(stack) - 1, -1, -1):
                g = stack[k]
                if _OPEN.index(g[0]) == _CLOSE.index(f[0]) and min(g[4], f[4]) - max(g[2], f[2]) > 0.8 * max(g[4] - g[2], f[4] - f[2]):
                    pairs.append((g, f)); del stack[k:]
                    break
        pairs += [(g, None) for g in stack if g[0] == "{"]
        pairs.sort(key=lambda p: (p[1][3] if p[1] else 1e9) - p[0][1])   # inner ones first
        size = float(_fmedian([nd[3] for nd in nodes if nd[3] > 0]) or 10.0)
        nodes, src = [list(nd) for nd in nodes], list(src)
        gone, more, moves = set(), {}, []   # moves: (node of an array, its right edge, top, bottom, x shift of what follows it)

        def at_head(i, own):
            """Node i as the head sees it: arrays are one letter wide, and what follows them on the row has moved up."""
            nd = list(nodes[i])
            dx = sum(m[4] for m in moves if m[0] in own and m[0] != i and nd[4] >= m[1] - 1 and m[2] <= (nd[5] + nd[7]) / 2 <= m[3])
            for m in moves:
                if m[0] == i:
                    nd[6] = nd[4] + 0.8 * nd[3]
            for q in (4, 6, 8):
                if nd[q] is not None:
                    nd[q] -= dx
            return nd
        for a, b in pairs:
            xr = b[1] if b else 1e9
            inside = [i for i, nd in enumerate(nodes) if i not in gone and i not in a[5] and not (b and i in b[5]) and a[3] - 1 <= (nd[4] + nd[6]) / 2 <= xr + 1
                      and a[2] - 0.1 * size <= (nd[5] + nd[7]) / 2 <= a[4] + 0.1 * size]
            if not b:   # an open brace: its rows end where a wide gap (the equation number) begins
                inside = _until_gap(nodes, inside, a[3], 4.5 * size)
            dots = _dots(nodes, inside)
            for t, w in dots:   # three dots in an array are one symbol (and a row of \\vdots a row)
                k = t[0]; s = nodes[k][3]
                b_ = nodes[k][9] if w == "\\ldots" and nodes[k][9] is not None else sum((nodes[i][5] + nodes[i][7]) / 2 for i in t) / 3 + 0.25 * s
                more[k] = [src[i] for i in t]; gone.update(t[1:]); fixed[k] = w
                nodes[k] = ["A", "CMMI10", 0, s, min(nodes[i][4] for i in t), b_ - 0.7 * s, max(nodes[i][6] for i in t), b_, min(nodes[i][4] for i in t), b_, 0]
            inside = [i for i in inside if i not in gone]
            grid = _grid(nodes, inside, fixed, {t[0] for t, _ in dots})
            if grid is None:
                if len(a[5]) > 1 or (b and len(b[5]) > 1):   # an assembled delimiter round something else: one symbol each
                    for f in (a, b):
                        if f is not None:
                            k = f[5][0]
                            fixed[k] = "\\Bigg" + _EX_TEX.get(f[0], f[0]); more[k] = [src[i] for i in f[5]]
                            gone.update(f[5][1:]); nodes[k][5], nodes[k][7] = f[2], f[4]
                continue
            body, disp = [], False
            for row in grid:
                out = []
                for cell in row:
                    sub = [at_head(i, cell) for i in cell]
                    out.append(self._cell(sub, {k: fixed[i] for k, i in enumerate(cell) if i in fixed}, {k for k, i in enumerate(cell) if i in more}) if cell else "")
                    disp = disp or any(nodes[i][10] and _full_frac(nodes, cell if not MATH_ENDS else inside, i) or (fixed.get(i) in ("\u222b", "\u2211", "\u220f") and nodes[i][7] - nodes[i][5] > 1.35 * size) for i in cell)
                body.append("&".join(out).rstrip("&") if not b else "&".join(out))
            t = "\\\\ ".join(body)
            if b is None:
                tex = "\\left\\{\\begin{aligned}%s\\end{aligned}\\right." % t if disp else "\\begin{cases}%s\\end{cases}" % t
            elif a[0] == "{":
                tex = "\\left\\{\\begin{%s}%s\\end{%s}\\right\\}" % (("aligned", t, "aligned") if disp else ("matrix", t, "matrix"))
            else:
                e = "pmatrix" if a[0] == "(" else "bmatrix"
                tex = "\\begin{%s}%s\\end{%s}" % (e, t, e)
            size = nodes[a[5][0]][3] or size   # the delimiter's own type size is the formula's
            k = min(a[5])
            mine = list(a[5]) + (list(b[5]) if b else []) + inside
            more[k] = [c for i in mine for c in (more.get(i) or [src[i]])]
            gone.update(i for i in mine if i != k)
            fixed[k] = tex
            # one letter-sized symbol on the formula's axis
            yc = (a[2] + a[4]) / 2
            right = b[3] if b else max(nodes[i][6] for i in inside)
            moves = [m for m in moves if m[0] == k or m[0] not in gone] + [(k, right, a[2], a[4], right - a[1] - 0.8 * size)]
            nodes[k] = ["A", "CMMI10", 0, size, a[1], yc - 0.45 * size, right, yc + 0.25 * size, a[1], yc + 0.25 * size, 0]
        keep = [i for i in range(len(nodes)) if i not in gone]
        at = {i: k for k, i in enumerate(keep)}
        return ([at_head(i, at) for i in keep], [src[i] for i in keep], {at[i]: v for i, v in fixed.items() if i in at}, {at[i]: v for i, v in more.items() if i in at})

    def _cell(self, nodes, fixed, whole, depth: int = 0) -> str:
        """One array cell as LaTeX: its formulas, and its words as \\text."""
        if len(nodes) == 3 and all(nd[0] == "." for nd in nodes):   # three dots: along the row, down the column or across both
            s = max(nodes[0][3], 1.0)
            w, h = (max(nd[q] for nd in nodes) - min(nd[q] for nd in nodes) for q in (4, 5))
            return "\\vdots" if w < 0.1 * s else "\\ldots" if h < 0.1 * s else "\\ddots"
        rel, parent, sym, var = self._labels(nodes)
        for i, w in fixed.items():
            sym[i], var[i] = w, 0
            if i in whole and rel[i] in (MT.R["TEXT"], MT.R["PIECE"]):
                rel[i], parent[i] = MT.R["START"], -1
        root = _roots(rel, parent)
        parts = [(min(nodes[i][4] for i in range(len(nodes)) if root[i] == s), l) for s, l in self._decode(nodes, rel, parent, sym, var) if l.strip()]
        txt = sorted((i for i in range(len(nodes)) if rel[i] == MT.R["TEXT"] and nodes[i][0]), key=lambda i: nodes[i][4])
        starts = sorted(p[0] for p in parts)
        run, last = [], None
        for i in txt + [None]:
            if run and (i is None or any(nodes[run[-1]][4] < s < nodes[i][4] for s in starts)):
                w = nodes[run[0]][0]
                for p, q in zip(run, run[1:]):
                    w += (" " if nodes[q][4] - nodes[p][6] > 0.18 * max(nodes[q][3], 1.0) else "") + nodes[q][0]
                if any(c.isalpha() for c in w) and len(w) > 1:
                    x = nodes[run[0]][4]
                    w = "\\text{%s%s%s}" % (" " if any(s < x for s in starts) else "", w, " " if any(s > x for s in starts) else "")
                else:
                    w = "".join(MT.latex_sym(c, 0) for c in w if c != " ")
                parts.append((nodes[run[0]][4], w)); run = []
            if i is not None:
                run.append(i)
        parts.sort(key=lambda p: p[0])
        tex = MT._join([p[1] for p in parts])
        if (_EMPTY_FRAC.search(tex) or not tex.strip()) and depth < 4:   # a bar without its parts (a cell that is only '1/2'): over and under the bar are read apart
            bars = sorted((i for i, nd in enumerate(nodes) if nd[10]), key=lambda i: nodes[i][4] - nodes[i][6])
            for r in bars:
                bar = nodes[r]; y = (bar[5] + bar[7]) / 2
                on = [i for i, nd in enumerate(nodes) if i != r and bar[4] - 1 <= (nd[4] + nd[6]) / 2 <= bar[6] + 1]
                up_ = [i for i in on if (nodes[i][5] + nodes[i][7]) / 2 < y]; dn = [i for i in on if i not in up_]
                if not up_ or not dn:
                    continue
                part = lambda ks: self._cell([nodes[i] for i in ks], {k: fixed[i] for k, i in enumerate(ks) if i in fixed}, {k for k, i in enumerate(ks) if i in whole}, depth + 1)
                frac = "\\frac{%s}{%s}" % (part(up_), part(dn))
                s = max(nodes[i][3] for i in on)
                left = [i for i in range(len(nodes)) if i == r or i not in on]
                k = left.index(r)
                new = [list(nodes[i]) for i in left]
                new[k] = ["A", "CMMI10", 0, s, bar[4], y - 0.45 * s, bar[6], y + 0.25 * s, bar[4], y + 0.25 * s, 0]
                f2 = {q: fixed[i] for q, i in enumerate(left) if i in fixed}; f2[k] = frac
                return self._cell(new, f2, {q for q, i in enumerate(left) if i in whole} | {k}, depth + 1)
        return tex

    def _labels(self, nodes):
        """The head's reading of a node list: relation, parent, symbol and variant per node."""
        n = len(nodes)
        f, cid, fonts, nb, nbm, ef = G.prepare(nodes, self.vocab)
        if self.known is not None:
            fonts = np.where((fonts > 1) & ~np.isin(fonts, list(self.known)), 1, fonts)
        rl, pl, vl, sl = self.sess.run(None, {"feats": f[None], "ids": cid[None], "fonts": fonts[None], "nb": nb[None],
                                              "nbm": nbm[None], "ef": ef[None], "mask": np.ones((1, n), bool)})
        rel = rl[0].argmax(-1)
        pslot = pl[0][:, : G.K].argmax(-1)
        parent = np.where(np.isin(rel, (MT.R["TEXT"], MT.R["START"])), -1, nb[np.arange(n), pslot])
        sym = []
        for i, k in enumerate(sl[0].argmax(-1)):
            w = self.inv.get(int(k), "")
            if w in ("", "<pad>", "<unk>", "<rule>"):
                w = nodes[i][0].translate(_ALIAS) if not nodes[i][10] else MT.FRAC_SYM
            elif nodes[i][0] == "\u01eb" and not nodes[i][10]:
                w = "\u03f5"   # pdfium maps CMMI's \epsilon glyph to U+01EB (o ogonek); the head reads it as x / d / w / v
            elif nodes[i][0] in TRUST and not nodes[i][10]:
                w = nodes[i][0]
            elif MATH_SYM and not nodes[i][10] and w in _VARIANT:
                v = _plain(nodes[i][0])
                if w in "\u03c6\u03d5" and v in "\u03c6\u03d5":
                    # fonts disagree on which code is which, the glyph does not: \\phi has a full-height stem, \\varphi none
                    w = "\u03d5" if nodes[i][7] - nodes[i][5] > PHI_TALL * max(nodes[i][3], 1e-3) else "\u03c6"
                elif v != w and _VARIANT.get(v) == _VARIANT[w] and v not in "\u2217\u03ba\u03c0\u03c3\u03c1":
                    w = v   # (a plain letter code may stand for the variant glyph; \u2217: KaTeX draws * as the centred asterisk)
            sym.append(w)
        var = vl[0].argmax(-1)
        rel, parent = _repair(rel, parent)
        # the negation slash reads as the head's ≠; over another relation (a PIECE that is not =) it negates that one
        for j in range(n):
            p_ = int(parent[j])
            if rel[j] == MT.R["PIECE"] and p_ >= 0 and sym[p_] == "\u2260" and nodes[j][0] not in ("=", "") and not nodes[j][10]:
                x = MT.CMD.get(nodes[j][0], nodes[j][0])
                sym[p_] = "\\not" + (x if x.startswith("\\") else " " + x)   # \not\in renders as ∉ (KaTeX)
        if MATH_WORDS:
            rel, parent = _whole_words(nodes, rel, parent)
        parent = _script_end(nodes, rel, parent)
        if MATH_ENDS:
            rel, parent = _ends(nodes, rel, parent, sym)
        return rel, parent, sym, var


def _big_text(nodes, rel, parent, fixed) -> None:
    """A tall delimiter the head called text is part of the formula it touches (as text it would be lost: it has no
    character of its own)."""
    R = MT.R
    for i, w in fixed.items():
        if rel[i] != R["TEXT"] or not w.startswith("\\big") and not w.startswith("\\Big"):
            continue
        nd = nodes[i]; s = max(nd[3], 1.0); yc = (nd[5] + nd[7]) / 2
        level = lambda k: abs((nodes[k][9] - 0.25 * nodes[k][3] if nodes[k][9] is not None and k not in fixed else (nodes[k][5] + nodes[k][7]) / 2) - yc) < 0.25 * s
        root = _roots(rel, parent)
        left = [k for k in range(len(nodes)) if k != i and root[k] >= 0 and rel[k] in (R["START"], R["NEXT"]) and level(k) and -0.1 * s < nd[4] - nodes[k][6] < 0.5 * s]
        right = [k for k in range(len(nodes)) if k != i and rel[k] == R["START"] and level(k) and -0.1 * s < nodes[k][4] - nd[6] < 0.5 * s]
        if not left and not right:
            continue
        q = max(left, key=lambda k: nodes[k][6]) if left else None
        if q is not None:
            rel[i], parent[i] = R["NEXT"], q
        else:
            rel[i], parent[i] = R["START"], -1
        if right:
            k = min(right, key=lambda k: nodes[k][4])
            if q is None or root[k] != root[q]:
                rel[k], parent[k] = R["NEXT"], i


def _whole_words(nodes, rel, parent):
    """Touching upright letters are one word: formula when it has a script or an opening bracket right behind it ('std(w)',
    'ord_p'), else text; a limit under a word ('max') belongs to its last letter."""
    R = MT.R
    rel, parent = rel.copy(), parent.copy()
    n = len(nodes)
    up = [_upright(nd) and nd[9] is not None and len(nd[0]) == 1 for nd in nodes]
    i = 0
    while i < n:
        j = i + 1
        while up[i] and j < n and up[j] and abs(nodes[j][9] - nodes[j - 1][9]) < 0.05 * nodes[j][3] and nodes[j][3] == nodes[j - 1][3] and -0.25 < (nodes[j][4] - nodes[j - 1][6]) / max(nodes[j][3], 1e-3) < 0.13:
            j += 1
        if j - i >= 2:
            run = list(range(i, j)); last = run[-1]
            math = [rel[k] != R["TEXT"] for k in run]
            if any(math) and not all(math):
                script = any(parent[k] in run and rel[k] in (R["SUP"], R["SUB"]) for k in range(n))
                nd = nodes[j] if j < n else None
                call = nd is not None and nd[0] in "([" and nd[0] != "" and rel[j] != R["TEXT"] and nd[4] - nodes[last][6] < 0.2 * nd[3] and abs(nd[7] - nodes[last][7]) < 0.6 * nd[3]
                if script or call:
                    if rel[i] == R["TEXT"]:
                        rel[i], parent[i] = R["START"], -1
                    for a, b in zip(run, run[1:]):
                        rel[b], parent[b] = R["NEXT"], a
                    if call and (parent[j] < 0 or parent[j] in run):
                        rel[j], parent[j] = R["NEXT"], last
                else:
                    for k in range(n):
                        if parent[k] in run and k not in run:
                            rel[k], parent[k] = (R["START"], -1) if rel[k] != R["PIECE"] else (R["TEXT"], -1)
                    for k in run:
                        rel[k], parent[k] = R["TEXT"], -1
            if all(rel[k] != R["TEXT"] for k in run) and all(rel[b] == R["NEXT"] and parent[b] == a for a, b in zip(run, run[1:])):
                for k in range(n):
                    if parent[k] in run[:-1] and rel[k] in (R["SUP"], R["SUB"]):
                        parent[k] = last
        i = j
    return rel, parent


_LIMITS = frozenset("\u2211\u220f\u2210\u222b\u222c\u222d\u222e\u22c3\u22c2\u22c0\u22c1\u2a00\u2a01\u2a02\u2a04\u2a06")


def _ends(nodes, rel, parent, sym):
    """The head's rows checked against the drawing: a script below its base's baseline is a subscript, above it a
    superscript; a tall delimiter on the base's axis is not in the script; what stands under an accent, a radical's bar or
    a fraction bar is what the drawing shows there; '\u223c' over '=' is '\u2245'."""
    R = MT.R
    rel, parent = rel.copy(), parent.copy()
    n = len(nodes)
    ex = [("cmex" in (nd[1] or "").lower()) or not nd[1] for nd in nodes]
    cx = [(nd[4] + nd[6]) / 2 for nd in nodes]; cy = [(nd[5] + nd[7]) / 2 for nd in nodes]
    axis = lambda i: cy[i] if ex[i] or nodes[i][9] is None else nodes[i][9] - 0.25 * nodes[i][3]
    nxt: dict[int, list[int]] = {}
    for j in range(n):
        if rel[j] == R["NEXT"] and parent[j] >= 0:
            nxt.setdefault(int(parent[j]), []).append(j)

    def chain(j):
        out, q = [], [j]
        while q and len(out) <= n:
            k = q.pop(0); out.append(k); q = sorted(nxt.get(k, []), key=lambda i: nodes[i][4]) + q
        return out

    for j in range(n):   # approximately equal: two glyphs
        p = int(parent[j])
        if p >= 0 and rel[j] in (R["NEXT"], R["PIECE"]) and {sym[p], sym[j] if rel[j] == R["NEXT"] else nodes[j][0]} == {"\u223c", "="} and abs(cx[p] - cx[j]) < 0.12 * max(nodes[p][3], 1.0):
            sym[p] = "\u2245"; rel[j] = R["PIECE"]
            for k in range(n):
                if parent[k] == j and k != j:
                    parent[k] = p
        elif p >= 0 and rel[j] == R["NEXT"] and sym[p] == sym[j] and sym[j] in "\u2209\u2260" and abs(cx[p] - cx[j]) < 0.3 * max(nodes[p][3], 1.0):   # the slash and the relation: one symbol
            rel[j] = R["PIECE"]
            for k in range(n):
                if parent[k] == j and k != j:
                    parent[k] = p
    for r in range(n):   # a bar with nothing under it is no fraction: an underline
        if not nodes[r][10] or sym[r] != MT.FRAC_SYM or rel[r] == R["TEXT"]:
            continue
        a, b = nodes[r][4] - 1, nodes[r][6] + 1
        if any(a <= cx[i] <= b and 0 < cy[i] - cy[r] < 1.3 * nodes[i][3] for i in range(n) if nodes[i][3]) or not any(parent[j] == r and rel[j] == R["NUM"] for j in range(n)):
            continue
        sym[r] = "<underline>"
        for j in range(n):
            if parent[j] == r and rel[j] == R["NUM"]:
                rel[j] = R["ACC"]
            elif parent[j] == r and rel[j] == R["DEN"]:
                rel[j] = R["NEXT"]
    for j in range(n):
        p = int(parent[j])
        if p < 0 or rel[j] not in (R["SUP"], R["SUB"]) or ex[j] or ex[p] or sym[p] in MT.ACC_CMD or nodes[j][9] is None or nodes[p][9] is None or not nodes[p][3]:
            continue
        if sym[p] in _LIMITS or nodes[p][7] - nodes[p][5] > 1.1 * nodes[p][3] or any(parent[k] == p and k != j and rel[k] in (R["SUP"], R["SUB"]) for k in range(n)):
            continue
        d = (nodes[j][9] - nodes[p][9]) / nodes[p][3]
        if rel[j] == R["SUP"] and 0.05 < d < 0.6 and nodes[j][3] < 0.9 * nodes[p][3]:
            rel[j] = R["SUB"]
        elif rel[j] == R["SUB"] and -0.8 < d < -0.2 and nodes[j][3] < 0.9 * nodes[p][3]:
            rel[j] = R["SUP"]
    nxt.clear()
    for j in range(n):
        if rel[j] == R["NEXT"] and parent[j] >= 0:
            nxt.setdefault(int(parent[j]), []).append(j)
    for j in range(n):
        p = int(parent[j])
        if p < 0 or p >= n:
            continue
        row = chain(j) if rel[j] in (R["SUP"], R["SUB"], R["ACC"], R["IN"]) else []
        if len(row) < 2:
            continue
        cut = None
        if rel[j] in (R["SUP"], R["SUB"]):
            on = lambda k: next((i for i in range(n) if parent[i] == k and rel[i] == R["ACC"]), k) if sym[k] in MT.ACC_CMD else k   # an accent stands where its letter stands
            b = on(p); s = nodes[b][3]
            full = [bool(s) and bool(nodes[k][1]) and nodes[on(k)][3] >= 0.95 * s and abs(axis(on(k)) - axis(b)) < 0.2 * s for k in row]
            if full[0] and not ex[j] and not ex[p]:
                rel[j] = R["NEXT"]
                continue
            cut = next((q for q, v in enumerate(full) if q and v), None)
        elif rel[j] == R["ACC"] and sym[p] in MT.ACC_CMD:
            a = nodes[row[0]][4]
            off = [abs((a + max(nodes[k][6] for k in row[:q])) / 2 - cx[p]) for q in range(1, len(row) + 1)]
            q = int(np.argmin(off)) + 1
            if q < len(row) and off[q - 1] < 0.5 * off[-1]:
                cut = q
        elif rel[j] == R["IN"]:
            bar = [r for r in range(n) if nodes[r][10] and abs(nodes[r][4] - nodes[p][6]) < 0.15 * max(nodes[p][3], 1.0) and abs(nodes[r][5] - nodes[p][5]) < 0.15 * max(nodes[p][3], 1.0)]
            if len(bar) == 1:
                cut = next((q for q, k in enumerate(row) if q and cx[k] > nodes[bar[0]][6] + 1), None)
        if cut:
            k = row[cut]
            nxt.setdefault(p, []).append(k)
            for v in nxt.values():
                if k in v and v is not nxt[p]:
                    v.remove(k)
            parent[k] = p
    for r in range(n):   # a fraction bar whose numerator or denominator was taken for text
        if not nodes[r][10] or sym[r] != MT.FRAC_SYM or rel[r] == R["TEXT"]:
            continue
        have = {int(rel[j]) for j in range(n) if parent[j] == r}
        for side, sgn in (("NUM", -1), ("DEN", 1)):
            if R[side] in have:
                continue
            got = sorted((i for i in range(n) if rel[i] in (R["TEXT"], R["START"]) and i != r and nodes[i][3] and nodes[r][4] - 1 <= cx[i] <= nodes[r][6] + 1
                          and 0 < sgn * (cy[i] - cy[r]) < 1.2 * nodes[i][3]), key=lambda i: nodes[i][4])
            for q, i in enumerate(got):
                rel[i], parent[i] = (R[side], r) if q == 0 else (R["NEXT"], got[q - 1] if rel[got[q - 1]] in (R[side], R["NEXT"]) else r)
    return rel, parent


def _until_gap(nodes, inside, x, gap) -> list:
    """Of the nodes right of x, those before the first empty strip wider than gap."""
    out, right = [], x
    for i in sorted(inside, key=lambda i: nodes[i][4]):
        if nodes[i][4] - right > gap:
            break
        out.append(i); right = max(right, nodes[i][6])
    return sorted(out)


def _full_frac(nodes, cell, r) -> bool:
    """A rule with type of the cell's full size right above and below it (a display fraction)."""
    s = max((nodes[i][3] for i in cell if not nodes[i][10]), default=0.0)
    a, b = nodes[r][4], nodes[r][6]
    y = (nodes[r][5] + nodes[r][7]) / 2
    on = [nodes[i] for i in cell if not nodes[i][10] and nodes[i][3] >= 0.9 * s and a - 1 <= (nodes[i][4] + nodes[i][6]) / 2 <= b + 1]
    return any(0 < y - nd[7] < 0.6 * s for nd in on) and any(0 < nd[5] - y < 0.6 * s for nd in on)


def _dots(nodes, ids) -> list:
    """Three equal full stops drawn one after another in even steps: [(nodes, \\ldots / \\vdots / \\ddots)]."""
    out, q = [], 0
    ids = sorted(ids)
    while q + 2 < len(ids):
        t = ids[q:q + 3]; a, b, c = (nodes[i] for i in t)
        s = max(a[3], 1.0)
        dx, dy = (b[4] - a[4], c[4] - b[4]), (b[5] - a[5], c[5] - b[5])
        if a[0] == b[0] == c[0] == "." and abs(dx[0] - dx[1]) < 0.08 * s and abs(dy[0] - dy[1]) < 0.08 * s and 0.15 * s < max(abs(dx[0]), abs(dy[0])) < 0.7 * s:
            out.append((t, "\\vdots" if abs(dx[0]) < 0.05 * s else "\\ldots" if abs(dy[0]) < 0.05 * s else "\\ddots")); q += 3
        else:
            q += 1
    return out


def _grid(nodes, ids, fixed, dots=()):
    """The array inside a pair of tall delimiters: rows of cells (node lists), or None when it is one row.  Rows are the
    baselines of the full-size characters outside fractions; a column boundary is an empty strip through all rows."""
    if len(ids) < 2:
        return None
    sz = max((nodes[i][3] for i in ids if not nodes[i][10] and i not in fixed), default=0.0)
    if sz <= 0:
        return None
    rules = [i for i in ids if nodes[i][10] and nodes[i][6] - nodes[i][4] > 0.3 * sz]
    def in_frac(i):
        nd = nodes[i]; xc = (nd[4] + nd[6]) / 2; yc = (nd[5] + nd[7]) / 2
        return any(nodes[r][4] - 1 <= xc <= nodes[r][6] + 1 and abs(yc - nodes[r][5]) < 1.3 * sz for r in rules)
    full = [i for i in ids if not nodes[i][10] and nodes[i][3] >= 0.9 * sz and nodes[i][9] is not None and (i not in fixed or i in dots) and "cmex" not in nodes[i][1].lower() and nodes[i][0] not in ".," and not in_frac(i)]
    if not full:
        return None
    ys = sorted(nodes[i][9] for i in full)
    base = [[ys[0]]]
    for y in ys[1:]:
        if y - base[-1][-1] > 0.35 * sz:
            base.append([y])
        else:
            base[-1].append(y)
    base = [float(_fmedian(b)) for b in base]
    if len(base) < 2 or min(b - a for a, b in zip(base, base[1:])) < 0.85 * sz:
        return None
    row = {i: min(range(len(base)), key=lambda k: abs(base[k] - nodes[i][9])) for i in full}
    near = lambda i: min(range(len(base)), key=lambda k: abs(base[k] - 0.25 * sz - (nodes[i][5] + nodes[i][7]) / 2))
    fr = {r: near(r) for r in rules}
    order = sorted(ids)
    for p, i in enumerate(order):
        if i in row:
            continue
        nd = nodes[i]
        if nd[10]:
            row[i] = near(i)
            continue
        xc, yc = (nd[4] + nd[6]) / 2, (nd[5] + nd[7]) / 2
        r = [r for r in rules if nodes[r][4] - 1 <= xc <= nodes[r][6] + 1 and abs(yc - nodes[r][5]) < 1.3 * sz]
        if r:
            row[i] = fr[min(r, key=lambda r: abs(yc - nodes[r][5]))]
            continue
        cand = [next((row[j] for j in reversed(order[:p]) if j in full), None), next((row[j] for j in order[p + 1:] if j in full), None)]
        cand = [c for c in cand if c is not None]
        row[i] = min(cand, key=lambda k: abs(base[k] - 0.25 * sz - yc)) if cand else near(i)
    iv = sorted((nodes[i][4], nodes[i][6]) for i in ids)
    cuts, right = [], iv[0][1]
    for a, b in iv[1:]:
        if a - right > (0.5 if MATH_ENDS else 0.65) * sz:
            cuts.append((a + right) / 2)
        right = max(right, b)
    out = [[[] for _ in range(len(cuts) + 1)] for _ in base]
    for i in order:
        xc = (nodes[i][4] + nodes[i][6]) / 2
        out[row[i]][sum(xc > c for c in cuts)].append(i)
    return out


_PAIRS = {"(": (")", "(", ")"), "[": ("]", "[", "]"), "{": ("}", "\\{", "\\}"), "\u27e8": ("\u27e9", "\\langle", "\\rangle")}


def _absorb_delims(out, chars, ids):
    """A formula with an unmatched closing delimiter whose opening one stands just before
    it as text (the head gave that glyph TEXT: '{(0_X, 0_Y, -1)}' read as '{' + '$(0_X,0_Y,-1)\\}$'), takes it in;
    likewise an unmatched opening one and the closing glyph just after it."""
    seq = [i for i in sorted(ids) if chars.text[i] and not chars.text[i].isspace() and not chars.generated[i]]
    pos = {c: k for k, c in enumerate(seq)}
    taken = {c for m, _ in out for c in m}
    res = []
    for members, latex in out:
        ks = [pos[m] for m in members if m in pos]
        if ks:
            k0, k1 = min(ks), max(ks)
            for o, (c, ot, ct) in _PAIRS.items():
                no, nc = latex.count(ot), latex.count(ct)
                if nc > no and k0 > 0 and chars.text[seq[k0 - 1]] == o and seq[k0 - 1] not in taken:
                    latex = ot + latex; members = [seq[k0 - 1]] + list(members); taken.add(seq[k0 - 1]); k0 -= 1
                elif no > nc and k1 + 1 < len(seq) and chars.text[seq[k1 + 1]] == c and seq[k1 + 1] not in taken:
                    latex = latex + ct; members = list(members) + [seq[k1 + 1]]; taken.add(seq[k1 + 1]); k1 += 1
        res.append((members, latex))
    return res


def _script_end(nodes, rel, parent):
    """A glyph the head chains on inside a superscript / subscript row although it is
    set in the base's type on the base's baseline (e^{i/h (..)} a(x) read as e^{i/h (..) a(x)}) continues the base's row."""
    R = MT.R
    parent = parent.copy()
    n = len(nodes)

    def head(j):   # the first node of j's row and that row's relation
        steps = 0
        while j >= 0 and rel[j] == R["NEXT"] and steps <= n:
            j = int(parent[j]); steps += 1
        return j

    for j in range(n):
        if rel[j] != R["NEXT"] or nodes[j][10] or not nodes[j][3]:
            continue
        h = head(int(parent[j]))
        if h < 0 or rel[h] not in (R["SUP"], R["SUB"]):
            continue
        b = int(parent[h])
        p_ = int(parent[j])   # the glyph it follows: script-size type
        if b < 0 or nodes[b][10] or not nodes[b][3] or nodes[p_][10] or not nodes[p_][3]:
            continue
        sj, sb, sp = nodes[j][3], nodes[b][3], nodes[p_][3]
        if sp > 0.85 * sb or sj < 0.95 * sb:
            continue
        oj, ob = nodes[j][9], nodes[b][9]
        if oj is None or ob is None or abs(oj - ob) > 0.15 * sb:
            continue
        parent[j] = b
    return parent


def _roots(rel: np.ndarray, parent: np.ndarray) -> np.ndarray:
    n = len(rel)
    root = np.full(n, -1, np.int64)
    for i in range(n):
        if rel[i] == MT.R["TEXT"]:
            continue
        j, steps = i, 0
        while j >= 0 and rel[j] != MT.R["START"] and steps <= n:
            j = int(parent[j]); steps += 1
        root[i] = j if j >= 0 and rel[j] == MT.R["START"] else -1
    return root


def _repair(rel: np.ndarray, parent: np.ndarray):
    """Math nodes whose chain does not reach a START (cycles, text parents): the first such node of
    each broken chain (in drawing order) becomes a START."""
    rel, parent = rel.copy(), parent.copy()
    for _ in range(len(rel)):
        root = _roots(rel, parent)
        bad = [i for i in range(len(rel)) if rel[i] != MT.R["TEXT"] and root[i] < 0]
        if not bad:
            break
        # the first broken node whose own parent is not itself broken-and-math (the chain's top)
        top = next((i for i in bad if parent[i] < 0 or rel[parent[i]] == MT.R["TEXT"]), bad[0])
        rel[top], parent[top] = (MT.R["START"] if rel[top] != MT.R["PIECE"] else MT.R["TEXT"]), -1
    return rel, parent
