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
ACC_CMD = {"^": r"\hat", "~": r"\tilde", "¯": r"\bar", "‾": r"\overline", "˙": r"\dot", "¨": r"\ddot",
           "ˇ": r"\check", "˘": r"\breve", "´": r"\acute", "`": r"\grave", "→": r"\vec", "˚": r"\mathring"}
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


def decode(n_nodes: int, rel, parent, sym, var, x0) -> list[tuple[int, str]]:
    """Formulas as LaTeX from per-node labels: [(START node, latex)] in node order."""
    kids: dict[tuple[int, int], list[int]] = {}
    for n in range(n_nodes):
        if rel[n] not in (R["TEXT"], R["START"]) and rel[n] >= 0 and parent[n] >= 0:
            kids.setdefault((parent[n], rel[n]), []).append(n)
    for v in kids.values():
        v.sort(key=lambda n: x0[n])
    seen: set[int] = set()

    def row_from(first: int | None, depth: int) -> str:
        parts = []
        queue = [first] if first is not None else []
        while queue:
            n = queue.pop(0)
            if n in seen or depth > 60:
                continue
            seen.add(n)
            parts.append(item(n, depth))
            queue = kids.get((n, R["NEXT"]), []) + queue
        return _join(parts)

    def first_of(n, r_):
        v = kids.get((n, R[r_]), [])
        return v[0] if v else None

    def item(n: int, depth: int) -> str:
        s = sym[n]
        if s == FRAC_SYM:
            core = r"\frac{%s}{%s}" % (row_from(first_of(n, "NUM"), depth + 1), row_from(first_of(n, "DEN"), depth + 1))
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
        out = "{%s}" % core if core.startswith("\\") and "{" in core and not core.startswith(tuple(VAR_CMD.values())) else core
        if sub is not None:
            out += "_{%s}" % row_from(sub, depth + 1)
        if sup is not None:
            out += "^{%s}" % row_from(sup, depth + 1)
        return out

    starts = [n for n in range(n_nodes) if rel[n] == R["START"]]
    return [(n, row_from(n, 0)) for n in starts]
