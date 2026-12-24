"""Symbol layout trees -> LaTeX (shared by training-data checks and inference).

Per node: rel (REL), parent node (-1 none), sym (what the node stands for: a character, FRAC_SYM for a
fraction bar, an accent character for an accent), var (0 normal, 1 \\mathbb, 2 \\mathcal, 3 \\mathfrak).
A formula is the tree under a START node: its row follows NEXT links; SUP / SUB rows become scripts,
NUM / DEN rows a fraction, IN / IDX rows a radical, ACC rows an accent's base; PIECE nodes are extra
glyphs of their parent's symbol and emit nothing.

Symbol commands: CMD (character -> the shortest KaTeX command rendering exactly that character),
made once from KaTeX's own symbol table (mathdata/make_cmds.py) and shipped as math_cmds.json.
"""
from __future__ import annotations

import json
from pathlib import Path

REL = ("TEXT", "START", "NEXT", "SUP", "SUB", "NUM", "DEN", "IN", "IDX", "ACC", "PIECE")
R = {r: i for i, r in enumerate(REL)}
FRAC_SYM, RADICAL = "<frac>", "√"
SPECIAL = {"{": r"\{", "}": r"\}", "#": r"\#", "%": r"\%", "&": r"\&", "_": r"\_", "$": r"\$",
           "∖": r"\setminus", "\\": r"\backslash", "'": r"\prime", "⋯": r"\cdots", "…": r"\ldots"}
if __import__("os").environ.get("MYNA_MATH_ENDS", "1") == "1":
    SPECIAL.update({"≠": r"\ne", "∉": r"\notin", "⋆": r"\star", "•": r"\bullet", "⊳": r"\triangleright", "⊲": r"\triangleleft", "⟦": r"\llbracket", "⟧": r"\rrbracket"})
ACC_CMD = {"^": r"\hat", "~": r"\tilde", "¯": r"\bar", "‾": r"\overline", "˙": r"\dot", "¨": r"\ddot",
           "ˇ": r"\check", "˘": r"\breve", "´": r"\acute", "`": r"\grave", "→": r"\vec", "˚": r"\mathring"}
ACC_CMD["<widehat>"], ACC_CMD["<widetilde>"] = r"\widehat", r"\widetilde"   # TeX's extension font: the wide accents
SPECIAL["<widehat>"], SPECIAL["<widetilde>"] = r"\widehat{}", r"\widetilde{}"
ACC_CMD["<underline>"] = r"\underline"
VAR_CMD = {1: r"\mathbb", 2: r"\mathcal", 3: r"\mathfrak"}
CMD: dict[str, str] = {}
_CMD_FILE = Path(__file__).parent / "math_cmds.json"


def load_cmds(path: str | Path | None = None) -> dict:
    p = Path(path) if path else _CMD_FILE
    if p.exists():
        CMD.clear()
        CMD.update(json.loads(p.read_text(encoding="utf-8")))
    return CMD


load_cmds()


def latex_sym(ch: str, var: int) -> str:
    if ch in SPECIAL:
        s = SPECIAL[ch]
    elif ch.isascii():
        s = ch
    else:
        s = CMD.get(ch, ch)
    if var and s.isascii() and s.isalpha() and len(s) == 1:
        return f"{VAR_CMD[var]}{{{s}}}"
    return s


def _join(parts: list[str]) -> str:
    """Concatenate LaTeX pieces, with a space where a command name would run into a letter."""
    out = ""
    for s in parts:
        if out and s[:1].isalpha():
            tail = out.rsplit("\\", 1)
            if len(tail) == 2 and tail[1].isalpha():
                out += " "
        out += s
    return out


FUNCS = frozenset("log ln lg exp sin cos tan cot sec csc arcsin arccos arctan sinh cosh tanh coth lim limsup liminf max min sup inf det dim ker "
                  "deg gcd hom arg Pr".split())
WORD_GAP = 0.19   # a word space beside a word in a formula (x font size)
GAP = 0.12   # letters of one word are closer than this (x font size)


def _words(order, sym, var, up, x0, x1, size, plain, fix=False, main=0.0) -> list:
    """Runs of >= 2 touching upright letters in a row (all but the last without scripts): [(first, end, command)]."""
    out, i = [], 0
    ok = lambda n: up[n] and not var[n] and len(sym[n]) == 1 and sym[n].isascii() and sym[n].isalpha()
    while i < len(order):
        j = i
        while j < len(order) and ok(order[j]) and (j == i or (plain(order[j - 1]) and x0[order[j]] - x1[order[j - 1]] < GAP * size[order[j]] * ((1.8 if size[order[j]] < 0.85 * main else 1.25) if fix else 1))):
            j += 1
        if j - i >= 2:
            w = "".join(sym[n] for n in order[i:j])
            cmd = "\\" + w if w in FUNCS else r"\mathrm{%s}" % w
            if fix and w not in FUNCS and plain(order[j - 1]):   # a word set off by word spaces is text: 'x \text{ if }y'
                sp = [k is not None and (WORD_GAP if sym[k] not in "([" else 0.26) < g / max(size[order[i]], 1e-3) and (sym[k].isalnum() or sym[k] in "([|\\" or len(sym[k]) > 1)
                      for k, g in ((order[i - 1], x0[order[i]] - x1[order[i - 1]]) if i else (None, 0), (order[j], x0[order[j]] - x1[order[j - 1]]) if j < len(order) else (None, 0))]
                if any(sp):
                    cmd = r"\text{%s%s%s}" % (" " if sp[0] else "", w, " " if sp[1] else "")
            out.append((i, j, cmd))
        i = max(j, i + 1)
    k = 0
    while k + 1 < len(out):   # 'lim inf' / 'lim sup' are one operator
        (a, b, u), (c, d, v) = out[k], out[k + 1]
        if u == "\\lim" and v in ("\\inf", "\\sup") and b == c and plain(order[b - 1]):
            out[k:k + 2] = [(a, d, u + v[1:])]
        k += 1
    return out


def _wrap_orphans(units: list, x0, x1) -> list:
    """An accent or overline left without its base ('V_{\\rho}‾') takes the row's symbols lying under it.  units: [(nodes, latex, accent)]."""
    out = [u for u in units]
    k = 0
    while k < len(out):
        ns, _, acc = out[k]
        if not acc:
            k += 1
            continue
        a, b = x0[ns[0]], x1[ns[0]]
        hit = [j for j, u in enumerate(out) if j != k and not u[2] and a - 0.5 <= (min(x0[n] for n in u[0]) + max(x1[n] for n in u[0])) / 2 <= b + 0.5]
        if hit and hit[-1] - hit[0] - (hit[0] < k < hit[-1]) == len(hit) - 1:
            ks = sorted(hit + [k])
            body = _join([out[j][1] for j in hit])
            new = ([n for j in ks for n in out[j][0]], "%s{%s}" % (acc, body), "")
            out = [new if j == hit[0] else u for j, u in enumerate(out) if j == hit[0] or j not in ks]
            k = 0
        elif acc.startswith((r"\hat", r"\wide", r"\overline", r"\underline")):
            del out[k]   # nothing under it: '^' alone is not LaTeX
        else:
            out[k] = (ns, out[k][1], ""); k += 1
    return out


def decode(n_nodes: int, rel, parent, sym, var, x0, up=None, x1=None, size=None, fix: bool = False, small_frac: bool = False) -> list[tuple[int, str]]:
    """Formulas as LaTeX from per-node labels: [(START node, latex)] in node order."""
    kids: dict[tuple[int, int], list[int]] = {}
    for n in range(n_nodes):
        if rel[n] not in (R["TEXT"], R["START"]) and rel[n] >= 0 and parent[n] >= 0:
            kids.setdefault((parent[n], rel[n]), []).append(n)
    for v in kids.values():
        v.sort(key=lambda n: x0[n])
    seen: set[int] = set()
    main = max(size, default=0.0) if size else 0.0

    def row_from(first: int | None, depth: int) -> str:
        parts, order = [], []
        queue = [first] if first is not None else []
        while queue:
            n = queue.pop(0)
            if n in seen or depth > 60:
                continue
            seen.add(n)
            order.append(n)
            if up is None:
                parts.append(item(n, depth))
            queue = kids.get((n, R["NEXT"]), []) + queue
        if up is not None:
            plain = lambda n: not any(kids.get((n, r)) for r in (R["SUP"], R["SUB"], R["ACC"], R["IN"], R["IDX"]))
            at = 0
            words = _words(order, sym, var, up, x0, x1, size, plain, fix, main)
            if fix:
                words = _argmin(words, order)
            orphan = lambda n: ACC_CMD[sym[n]] if fix and sym[n] in ACC_CMD and sym[n] != "→" and first_of(n, "ACC") is None and first_of(n, "SUB") is None and first_of(n, "SUP") is None else ""
            units = []
            for i, j, cmd in words + [(len(order), len(order), "")]:
                units += [([n], item(n, depth), orphan(n)) for n in order[at:i]]
                if j > i:
                    units.append((order[i:j], item(order[j - 1], depth, cmd), ""))
                at = j
            if any(u[2] for u in units):
                units = _wrap_orphans(units, x0, x1)
            parts = [u[1] for u in units]
        return _join(parts)

    def _argmin(words, order):
        """'arg min' with its limit centred under both words is one operator."""
        out = list(words)
        k = 0
        while k + 1 < len(out):
            (a, b, u), (c, d, v) = out[k], out[k + 1]
            s = first_of(order[d - 1], "SUB")
            if u == "\\arg" and v in ("\\min", "\\max") and b == c and s is not None:
                row = [s]
                while (m := first_of(row[-1], "NEXT")) is not None and len(row) < 60:
                    row.append(m)
                mid = (min(x0[n] for n in row) + max(x1[n] for n in row)) / 2
                l_, m_, r_ = x0[order[a]], x0[order[c]], x1[order[d - 1]]
                if mid > r_ or abs(mid - (l_ + r_) / 2) < abs(mid - (m_ + r_) / 2):
                    out[k:k + 2] = [(a, d, "\\operatorname*{arg\\,%s}" % v[1:])]
            k += 1
        return out

    def first_of(n, r_):
        v = kids.get((n, R[r_]), [])
        return v[0] if v else None

    def item(n: int, depth: int, word: str = "") -> str:
        s = sym[n]
        if word:
            core = word
        elif s == FRAC_SYM:
            t = first_of(n, "NUM")
            core = r"\%s{%s}{%s}" % ("tfrac" if small_frac and depth == 0 and t is not None and 0 < size[t] < 0.8 * main else "frac",
                                     row_from(t, depth + 1), row_from(first_of(n, "DEN"), depth + 1))
        elif s == RADICAL and (first_of(n, "IN") is not None or first_of(n, "IDX") is not None):
            idx = first_of(n, "IDX")
            body = row_from(first_of(n, "IN"), depth + 1)
            core = r"\sqrt[%s]{%s}" % (row_from(idx, depth + 1), body) if idx is not None else r"\sqrt{%s}" % body
        elif first_of(n, "ACC") is not None and s in ACC_CMD:
            core = r"%s{%s}" % (ACC_CMD[s], row_from(first_of(n, "ACC"), depth + 1))
        else:
            core = latex_sym(s, var[n])
        sub, sup = first_of(n, "SUB"), first_of(n, "SUP")
        if sub is None and sup is None:
            return core
        out = "{%s}" % core if core.startswith("\\") and "{" in core and not word and not fix and not core.startswith(tuple(VAR_CMD.values())) else core
        if sub is not None:
            out += "_{%s}" % row_from(sub, depth + 1)
        if sup is not None:
            out += "^{%s}" % row_from(sup, depth + 1)
        return out

    starts = [n for n in range(n_nodes) if rel[n] == R["START"]]
    return [(n, row_from(n, 0)) for n in starts]
