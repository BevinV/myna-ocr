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
TRUST = frozenset("\u25e6\u2218|\u2016\u27e8\u27e9")
_ALIAS = str.maketrans({"−": "-", "∗": "*", "′": "'", "⋅": "·", "∣": "|"})   # the glyph itself, where the model gives no symbol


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

    def read(self, chars, ids: list[int], rules: np.ndarray, box, force: bool = False):
        """-> formulas [(char ids, latex)], text char ids."""
        if not force and not any(looks_math(chars.text[i], chars.font[i] if chars.font else "") for i in ids):
            return [], list(ids)
        if not horizontal(chars, ids):
            return [], list(ids)
        nodes, src = self.nodes(chars, ids, rules, box)
        n = len(nodes)
        if n == 0:
            return [], list(ids)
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
            sym.append(w)
        var = vl[0].argmax(-1)
        rel, parent = _repair(rel, parent)
        # the negation slash reads as the head's ≠; over another relation (a PIECE that is not =) it negates that one
        for j in range(n):
            p_ = int(parent[j])
            if rel[j] == MT.R["PIECE"] and p_ >= 0 and sym[p_] == "\u2260" and nodes[j][0] not in ("=", "") and not nodes[j][10]:
                x = MT.CMD.get(nodes[j][0], nodes[j][0])
                sym[p_] = "\\not" + (x if x.startswith("\\") else " " + x)   # \not\in renders as ∉ (KaTeX)
        parent = _script_end(nodes, rel, parent)
        x0 = [nd[4] for nd in nodes]
        forms = MT.decode(n, rel.tolist(), parent.tolist(), sym, var.tolist(), x0)
        # members of each formula: nodes whose parent chain reaches its START
        root = _roots(rel, parent)
        out = []
        for s, latex in forms:
            members = [src[i] for i in range(n) if root[i] == s and src[i] >= 0]
            if latex.strip() and members and plausible(latex, members, chars):
                out.append((members, latex))
        if out:
            out = _absorb_delims(out, chars, ids)
            # two or three integral signs side by side are amsmath's \\iint / \\iiint
            out = [(m, l.replace("\\int\\int\\int", "\\iiint").replace("\\int\\int", "\\iint")) for m, l in out]
        math_chars = {c for m, _ in out for c in m}
        text = [i for i in ids if i not in math_chars]
        return out, text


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
