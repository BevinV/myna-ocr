"""Symbol layout trees: per-glyph labels for typeset formulas, and LaTeX back from labels.

A formula is KaTeX's MathML (the same structure the benchmark compares) read as rows of items:
  Leaf(ch, var)      one symbol; var: 0 normal, 1 double-struck, 2 script (\\mathcal, \\mathscr), 3 fraktur
  Frac(num, den)     with a bar (pdflatex draws it as a rule)
  Sqrt(body, index)  the radical glyph, its bar (a rule) and the body
  Acc(ch, base)      an accent over the base: a glyph (\\hat, \\tilde, \\bar ...) or a rule (\\overline)
Any item may carry sub and sup rows (scripts, and limits above / below, which render alike).

Labels: every glyph and rule of a block is a node; each node gets a relation to a parent node:
  TEXT (not math), START (first item of a formula), NEXT (next item in the row of its parent),
  SUP, SUB (first item of a script row), NUM, DEN (first item of a fraction's numerator / denominator,
  parent = the bar), IN, IDX (body / index of a radical, parent = the radical glyph), ACC (first item
  of an accent's base, parent = the accent), PIECE (an extra glyph or rule of one symbol: the radical's
  bar, the slash of a negated relation, the dots of \\cdots, ...)
plus the variant and the symbol (`sym`: what the node stands for, e.g. KaTeX's character, "<frac>").

Alignment: pdflatex draws a formula's glyphs in TeX's order (a base, then its superscript, then its
subscript; a numerator before its denominator; a radical before its body; an accent after its base),
so the expected glyph sequence is built from the items in that order and matched to the glyphs read
back from the PDF one by one; the rules likewise.  A formula that does not match exactly is not
labelled (its nodes are left out of the loss), and a labelled one is kept only when its labels decode
to LaTeX that KaTeX renders to the same structure as the original (`tokens`).
"""
from __future__ import annotations

import unicodedata
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

from mathdata.katexpy import KaTeX, tag

REL = ("TEXT", "START", "NEXT", "SUP", "SUB", "NUM", "DEN", "IN", "IDX", "ACC", "PIECE")
R = {r: i for i, r in enumerate(REL)}
VAR = ("normal", "bb", "cal", "frak")
VARIANTS = {"double-struck": 1, "script": 2, "bold-script": 2, "fraktur": 3, "bold-fraktur": 3}
FRAC_SYM, OVER_SYM, RADICAL = "<frac>", "‾", "√"


class Unsupported(Exception):
    pass


@dataclass(eq=False)
class Item:
    kind: str                      # leaf | frac | sqrt | acc
    ch: str = ""                   # leaf: symbol; acc: accent (canonical)
    var: int = 0
    a: list = field(default_factory=list)   # frac: num; sqrt: body; acc: base
    b: list = field(default_factory=list)   # frac: den; sqrt: index
    sub: list | None = None
    sup: list | None = None
    nodes: list = field(default_factory=list)  # aligned node ids: head first, then pieces
    rule: int = -1                 # frac bar / radical bar / overline rule node


# ------------------------------------------------------------------ characters
_INVISIBLE = {"⁡", "⁢", "⁣", "⁤", "​"}
ALIAS = str.maketrans({"−": "-", "∗": "*", "′": "'", "⋅": "·", "∣": "|", "ϵ": "ε", "ϕ": "φ", "ϑ": "θ",
                       "⩽": "≤", "⩾": "≥", "∥": "‖", "∶": ":", "♯": "#", "⋆": "*"})
# glyph-side look-alikes some fonts' Unicode maps give (compared in alignment only)
KEY_ALIAS = {"∆": "Δ", "\u20d3": "|", "∕": "/", "⁄": "/", "Ω": "Ω"}
ACCENTS = {"^": "^", "ˆ": "^", "̂": "^", "~": "~", "˜": "~", "̃": "~", "¯": "¯", "ˉ": "¯",
           "̄": "¯", "‾": "‾", "̅": "‾", "˙": "˙", "̇": "˙", "¨": "¨", "̈": "¨",
           "ˇ": "ˇ", "̌": "ˇ", "˘": "˘", "̆": "˘", "´": "´", "ˊ": "´", "́": "´", "`": "`",
           "ˋ": "`", "̀": "`", "⃗": "→", "⃗": "→", "˚": "˚", "̊": "˚"}
# a symbol drawn as several glyphs: alternatives as glyph-key tuples
COMPOSITE = {"≠": [("≠",), ("̸", "="), ("=", "̸"), ("/", "=")], "∉": [("∉",), ("̸", "∈"), ("∈", "̸"), ("∈", "/"), ("/", "∈")],
             "⋯": [("⋯",), ("·", "·", "·"), (".", ".", ".")], "…": [("…",), (".", ".", "."), ("·", "·", "·")],
             "⟶": [("⟶",), ("-", "→")], "⟵": [("⟵",), ("←", "-")], "⟹": [("⟹",), ("=", "⇒")],
             "⟸": [("⟸",), ("⇐", "=")], "⟷": [("⟷",), ("←", "→")], "⟺": [("⟺",), ("⇐", "⇒")],
             "↦": [("↦",), ("↦", "→"), ("|", "→")], "⟼": [("⟼",), ("↦", "-", "→"), ("|", "-", "→")],
             ":=": [(":", "=")], "≔": [("≔",), (":", "=")], "≢": [("≢",), ("̸", "≡")]}


# big delimiters drawn from pieces: top, extension*, (middle, extension*), bottom
DELIM_PIECES = {"(": ("⎛", "⎜", None, "⎝"), ")": ("⎞", "⎟", None, "⎠"), "[": ("⎡", "⎢", None, "⎣"),
                "]": ("⎤", "⎥", None, "⎦"), "{": ("⎧", "⎪", "⎨", "⎩"), "}": ("⎫", "⎪", "⎬", "⎭"),
                "⌈": ("⎡", "⎢", None, None), "⌉": ("⎤", "⎥", None, None),
                "⌊": (None, "⎢", None, "⎣"), "⌋": (None, "⎥", None, "⎦")}


def delim_run(ch: str, keys: list[str], p: int, free) -> int:
    """Length of a big delimiter `ch` drawn from pieces starting at keys[p], or 0."""
    pat = DELIM_PIECES.get(ch)
    if pat is None:
        return 0
    top, ext, mid, bot = pat
    q, n = p, len(keys)
    if top is not None:
        if q >= n or not free(q) or keys[q] != top:
            return 0
        q += 1
    seen_mid = False
    while q < n and free(q) and (keys[q] == ext or (mid is not None and keys[q] == mid and not seen_mid)):
        seen_mid |= keys[q] == mid
        q += 1
    if bot is not None:
        if q >= n or not free(q) or keys[q] != bot:
            return 0
        q += 1
    if mid is not None and not seen_mid:
        return 0
    return q - p if q - p >= 2 else 0


def key(ch: str) -> str:
    """A character as compared in alignment."""
    if ch in ACCENTS:
        return ACCENTS[ch]
    ch = KEY_ALIAS.get(ch, ch).translate(ALIAS)
    k = unicodedata.normalize("NFKC", ch)
    return k if len(k) == 1 else ch


def sym_of(ch: str) -> str:
    return ch.translate(ALIAS)


def skip_glyph(ch: str) -> bool:
    """Characters of no glyph of their own: variation selectors pdfium splits off a glyph's mapping,
    spaces."""
    return ch.isspace() or 0xFE00 <= ord(ch) <= 0xFE0F or ch in _INVISIBLE


# ------------------------------------------------------------------ MathML -> items
def _chars(e: ET.Element) -> list[tuple[str, int]]:
    var = VARIANTS.get(e.get("mathvariant") or "", 0)
    out = []
    for ch in e.text or "":
        if ch.isspace() or ch in _INVISIBLE:
            continue
        out.append((ch, var))
    return out


def _kids(e):
    return [k for k in e if not (tag(k) == "mo" and not len(k) and all(c in _INVISIBLE or c.isspace() for c in (k.text or "x")))]


def row(e: ET.Element) -> list[Item]:
    t = tag(e)
    if t in ("annotation", "annotation-xml", "mspace", "mphantom", "none"):
        return []
    if t in ("math", "semantics", "mrow", "mstyle", "mpadded"):
        if t == "semantics":
            return row(e[0]) if len(e) else []
        return [it for k in e for it in row(k)]
    if t in ("mi", "mn", "mo", "mtext", "ms"):
        if len(e):
            return [it for k in e for it in row(k)]
        return [Item("leaf", ch=c, var=v) for c, v in _chars(e)]
    kids = _kids(e)
    if t in ("msub", "msup", "msubsup", "munder", "mover", "munderover"):
        if t == "mover" and e.get("accent") == "true":
            acc = "".join(c for c, _ in _chars(kids[1])) if tag(kids[1]) in ("mo", "mi", "mtext") else ""
            if len(acc) != 1 or acc not in ACCENTS:
                raise Unsupported(f"accent {acc!r}")
            return [Item("acc", ch=ACCENTS[acc], a=row(kids[0]))]
        if t == "munder" and e.get("accentunder") == "true":
            raise Unsupported("accentunder")
        if t == "mover" and len(kids) > 1 and tag(kids[1]) == "mo" and (kids[1].get("stretchy") == "true"):
            raise Unsupported("stretchy over")
        base = row(kids[0])
        if not base:
            raise Unsupported("empty base")
        last = base[-1]
        if last.sub is not None or last.sup is not None:
            raise Unsupported("double script")
        if t in ("msub", "munder"):
            last.sub = row(kids[1])
        elif t in ("msup", "mover"):
            last.sup = row(kids[1])
        else:
            last.sub, last.sup = row(kids[1]), row(kids[2])
        if (last.sub is not None and not last.sub) or (last.sup is not None and not last.sup):
            raise Unsupported("empty script")
        return base
    if t == "mfrac":
        if e.get("linethickness") in ("0", "0px", "0em", "0.0em"):
            raise Unsupported("binom")
        num, den = row(kids[0]), row(kids[1])
        if not num or not den:
            raise Unsupported("empty frac part")
        return [Item("frac", a=num, b=den)]
    if t == "msqrt":
        body = [it for k in kids for it in row(k)]
        return [Item("sqrt", a=body)]
    if t == "mroot":
        return [Item("sqrt", a=row(kids[0]), b=row(kids[1]))]
    raise Unsupported(t)


def items_of(kx: KaTeX, tex: str, display: bool) -> list[Item]:
    tree = kx.tree(tex, display)
    if tree is None:
        raise Unsupported("katex")
    return row(tree)


# ------------------------------------------------------------------ expected glyph / rule order
def _units(items: list[Item], g: list, r: list):
    """Expected glyph units [(forms, item)] and rule units [(role, item)] in pdflatex's drawing order."""
    for it in items:
        if it.kind == "leaf":
            k = key(it.ch)
            forms = COMPOSITE.get(it.ch) or COMPOSITE.get(k) or [(k,)]
            g.append((forms, it))
        elif it.kind == "frac":
            _units(it.a, g, r)
            r.append(("frac", it))
            _units(it.b, g, r)
        elif it.kind == "sqrt":
            if it.b:
                _units(it.b, g, r)
            g.append(([(RADICAL,)], it))
            r.append(("radbar", it))
            _units(it.a, g, r)
        elif it.kind == "acc":
            if it.ch == "‾":
                r.append(("over", it))
                _units(it.a, g, r)
            else:
                _units(it.a, g, r)
                g.append(([(it.ch,)], it))
        if it.sup is not None:
            _units(it.sup, g, r)
        if it.sub is not None:
            _units(it.sub, g, r)


def align(items: list[Item], gkeys: list[str], gids: list[int], rids: list[int]) -> bool:
    """Match expected units to the formula's glyphs (keys gkeys, node ids gids, drawing order) and
    rules (node ids rids); fills Item.nodes / Item.rule.  True when everything matches.

    Symbols drawn as several glyphs are matched first, each to the first free run of consecutive
    glyphs that spells it; then single glyphs by key, the k-th expected unit of a key to the k-th free
    glyph of that key in drawing order (TeX's order of equal symbols; `check` verifies the geometry).
    Rules: in order, the radical bars optional (some fonts draw them inside the radical glyph)."""
    gu, ru = [], []
    _units(items, gu, ru)
    n = len(gkeys)
    claimed = [False] * n
    free = lambda q: not claimed[q]  # noqa: E731
    singles: dict[str, list[Item]] = {}
    for forms, it in gu:
        multi = [f for f in forms if len(f) > 1]
        delim = it.kind == "leaf" and it.ch in DELIM_PIECES
        done = False
        if multi or delim:
            for p in range(n):
                if claimed[p]:
                    continue
                L = 0
                for f in multi:
                    if p + len(f) <= n and all(free(p + j) and gkeys[p + j] == f[j] for j in range(len(f))):
                        L = len(f)
                        break
                if not L and delim:
                    L = delim_run(it.ch, gkeys, p, free)
                if L:
                    for j in range(L):
                        claimed[p + j] = True
                    it.nodes.extend(gids[p:p + L])
                    done = True
                    break
        if done:
            continue
        one = [f for f in forms if len(f) == 1]
        if not one:
            return False
        singles.setdefault(one[0][0], []).append(it)
    for k, its in singles.items():
        pos = [p for p in range(n) if not claimed[p] and gkeys[p] == k]
        if len(pos) != len(its):
            return False
        for p, it in zip(pos, its):
            claimed[p] = True
            it.nodes.append(gids[p])
    if not all(claimed):
        return False
    if len(rids) == len(ru):
        for (_, it), r_ in zip(ru, rids):
            it.rule = r_
        return True
    need = [u for u in ru if u[0] != "radbar"]
    if len(rids) == len(need):
        for (_, it), r_ in zip(need, rids):
            it.rule = r_
        return True
    return False


def check(ids, rel: list, parent: list, box: list, oy: list, size: list) -> bool:
    """Relations agree with the geometry: scripts above / below their base's centre, a numerator above
    and a denominator below the bar, an accent above its base, the next item not left of the last."""
    def cy(n):
        return (box[n][1] + box[n][3]) / 2

    def base_y(n):
        return oy[n] if oy[n] is not None else cy(n)

    # scripts and the next item of an accented item are placed by its base, not by the accent
    acc_base = {parent[n]: n for n in ids if rel[n] == R["ACC"] and parent[n] >= 0}
    for n in ids:
        p, r_ = parent[n], rel[n]
        if p < 0 or r_ in (R["START"], R["PIECE"], R["TEXT"]):
            continue
        if r_ in (R["SUP"], R["SUB"], R["NEXT"]):
            p = acc_base.get(p, p)
            n = acc_base.get(n, n)  # a row starting with an accented item: judge its base
        s = max(size[p] or 0.0, size[n] or 0.0, 1.0)
        # box centres or baselines (a big operator's origin sits at its top; a base with a
        # descender has its centre low)
        if r_ == R["SUP"] and not (cy(n) < cy(p) or base_y(n) < base_y(p) - 0.05 * s):
            return False
        if r_ == R["SUB"] and not (cy(n) > cy(p) or base_y(n) > base_y(p) + 0.05 * s):
            return False
        if r_ == R["NUM"] and not cy(n) < cy(p):
            return False
        if r_ == R["DEN"] and not cy(n) > cy(p):
            return False
        if r_ == R["ACC"] and not cy(p) < cy(n):
            return False
        if r_ == R["NEXT"] and box[n][0] < box[p][0] - 0.3 * s and abs(base_y(n) - base_y(p)) < 0.6 * s:
            return False
    return True


# ------------------------------------------------------------------ labels
def label(items: list[Item], rel: list, parent: list, sym: list, var: list):
    """Fill per-node rel / parent / sym / var from aligned items (lists indexed by node id)."""

    def head(it: Item) -> int:
        if it.kind == "frac":
            return it.rule
        if it.kind == "acc" and it.ch == "‾":
            return it.rule
        return it.nodes[0]

    def put(n, p, r_):
        rel[n], parent[n] = R[r_], p

    def go(rw: list[Item], p: int, r_: str):
        prev = None
        for it in rw:
            h = head(it)
            if h < 0:
                raise Unsupported("unaligned head")
            put(h, p, r_) if prev is None else put(h, prev, "NEXT")
            if it.kind == "leaf":
                sym[h], var[h] = sym_of(it.ch), it.var
                for n in it.nodes[1:]:
                    put(n, h, "PIECE")
            elif it.kind == "frac":
                sym[h] = FRAC_SYM
                go(it.a, h, "NUM"); go(it.b, h, "DEN")
            elif it.kind == "sqrt":
                sym[h] = RADICAL
                if it.rule >= 0:
                    put(it.rule, h, "PIECE")
                go(it.a, h, "IN")
                if it.b:
                    go(it.b, h, "IDX")
            elif it.kind == "acc":
                sym[h] = it.ch
                go(it.a, h, "ACC")
            if it.sup is not None:
                go(it.sup, h, "SUP")
            if it.sub is not None:
                go(it.sub, h, "SUB")
            prev = h

    go(items, -1, "START")


# LaTeX from labels: one decoder for label checks and inference, myna_ocr.mathtree.decode
# (symbol commands: myna_ocr/math_cmds.json, written by make_cmds.py).


# ------------------------------------------------------------------ structure tokens (round trip)
_TOK_ALIAS = str.maketrans({"⩽": "≤", "⩾": "≥", "∥": "‖", "−": "-", "′": "'", "∣": "|", "⋅": ".", "·": ".",
                            "∗": "*", "⋆": "*", "ϵ": "ε", "ϕ": "φ", "ϑ": "θ", "∶": ":", "…": "⋯", "\\": "∖",
                            "♯": "#", "≔": ":=", "≕": "=:"})


def tokens(e: ET.Element) -> list[str]:
    t = tag(e)
    if t in ("annotation", "annotation-xml", "mspace", "mphantom", "none"):
        return []
    kids = _kids(e)
    if t in ("mi", "mn", "mo", "mtext", "ms"):
        if len(e):
            return [s for k in e for s in tokens(k)]
        var = VARIANTS.get(e.get("mathvariant") or "", 0)
        txt = "".join(c for c in (e.text or "") if c not in _INVISIBLE and not c.isspace()).translate(_TOK_ALIAS)
        return [f"{var}:{c}" if var else c for c in txt]
    if t == "mfrac":
        name = "binom(" if e.get("linethickness") in ("0", "0px", "0em") else "frac("
        return [name, *tokens(kids[0]), ",", *tokens(kids[1]), ")"]
    if t in ("msub", "munder"):
        return [*tokens(kids[0]), "_(", *tokens(kids[1]), ")"]
    if t in ("msup", "mover"):
        if t == "mover" and e.get("accent") == "true":
            return ["acc(", *tokens(kids[1]), ")(", *tokens(kids[0]), ")"]
        return [*tokens(kids[0]), "^(", *tokens(kids[1]), ")"]
    if t in ("msubsup", "munderover"):
        return [*tokens(kids[0]), "_(", *tokens(kids[1]), ")", "^(", *tokens(kids[2]), ")"]
    if t == "msqrt":
        return ["sqrt(", *[s for k in kids for s in tokens(k)], ")"]
    if t == "mroot":
        return ["root(", *tokens(kids[1]), ")(", *tokens(kids[0]), ")"]
    return [s for k in kids for s in tokens(k)]


def _negations(toks: list[str]) -> list[str]:
    """A relation with a slash through it (U+0338 before or after) as its negated character."""
    out: list[str] = []
    for x in toks:
        if out and "\u0338" in (out[-1], x):
            neg = unicodedata.normalize("NFC", (x if out[-1] == "\u0338" else out[-1]) + "\u0338")
            if len(neg) == 1:
                out[-1] = neg
                continue
        out.append(x)
    return out


def tex_tokens(kx: KaTeX, tex: str, display: bool) -> list[str] | None:
    t = kx.tree(tex, display)
    return None if t is None else _negations(tokens(t))


def _acc_canon(toks: list[str]) -> list[str]:
    """Accent characters compared by kind (\\hat and \\widehat, ˆ and ^, are one accent)."""
    out, prev = [], ""
    for s in toks:
        out.append(ACCENTS.get(s, s) if prev == "acc(" else s)
        prev = s
    return out


def same(a: list[str] | None, b: list[str] | None) -> bool:
    return a is not None and b is not None and _acc_canon(a) == _acc_canon(b)
