"""Build the character -> KaTeX command table shipped as myna_ocr/math_cmds.json: for each character, the
shortest KaTeX math command that renders as exactly that one character (from katex.js's own symbol table,
each command rendered and read back), then the hand-made entries in OVERRIDES on top.

    python -m mathdata.make_cmds OUT.json

OUT is required, with no default: write to a scratch path and diff it with myna_ocr/math_cmds.json before
replacing the shipped table.  With the bundled katex.js the output is byte-identical to the shipped file."""
import argparse
import json
from pathlib import Path

# Hand-made entries, applied in this order on top of the generated table (sorted by character); an entry
# for a character already in the table replaces its command in place, a new character is appended.
OVERRIDES = {
    # in LaTeX ε (U+03B5) is \varepsilon and ϵ (U+03F5) is \epsilon (likewise φ / ϕ); the KaTeX read-back
    # gives ε -> \epsilon and φ -> \phi, so the pairs are set by hand
    "ε": "\\varepsilon",
    "φ": "\\varphi",
    "ϵ": "\\epsilon",
    "ϕ": "\\phi",
    # characters the read-back gives no command for (e.g. \circ reads back as U+2218)
    "ϑ": "\\vartheta",
    "⩽": "\\leqslant",
    "⩾": "\\geqslant",
    "◦": "\\circ",       # U+25E6 white bullet: how PDFs often encode \circ
}


def generate() -> dict[str, str]:
    """The table as KaTeX gives it: character -> shortest command, sorted by character."""
    from mathdata import slt
    from mathdata.katexpy import KaTeX, symbol_commands
    kx = KaTeX()
    out: dict[str, str] = {}
    for cmd in symbol_commands():
        t = kx.tree(cmd)
        if t is None:
            continue
        try:
            its = slt.row(t)
        except slt.Unsupported:
            continue
        if len(its) == 1 and its[0].kind == "leaf" and its[0].var == 0:
            c = slt.sym_of(its[0].ch)
            if c not in out and not c.isascii():
                out[c] = cmd
    return {c: out[c] for c in sorted(out)}


def main():
    ap = argparse.ArgumentParser(description="Build the character -> KaTeX command table (myna_ocr/math_cmds.json).")
    ap.add_argument("out", help="output JSON path (e.g. a scratch file to diff with myna_ocr/math_cmds.json)")
    a = ap.parse_args()
    out = generate()
    n = len(out)
    out.update(OVERRIDES)
    dst = Path(a.out)
    dst.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"{len(out)} commands ({n} from KaTeX, {len(OVERRIDES)} hand-made entries) -> {dst}")


if __name__ == "__main__":
    main()
