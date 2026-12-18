"""Symbol layout trees -> LaTeX (myna_ocr.mathtree.decode), and a round trip through KaTeX when it is available."""
import pytest

from myna_ocr.mathtree import FRAC_SYM, R, decode


def _frac_plus_square():
    """Hand-labelled nodes of \\frac{a}{b}+x^{2}: (sym, rel, parent, x0)."""
    nodes = [(FRAC_SYM, "START", -1, 0.0),
             ("a", "NUM", 0, 1.0),
             ("b", "DEN", 0, 1.0),
             ("+", "NEXT", 0, 5.0),
             ("x", "NEXT", 3, 7.0),
             ("2", "SUP", 4, 8.0)]
    sym = [n[0] for n in nodes]
    rel = [R[n[1]] for n in nodes]
    parent = [n[2] for n in nodes]
    x0 = [n[3] for n in nodes]
    return len(nodes), rel, parent, sym, [0] * len(nodes), x0


def test_decode_fraction_and_script():
    assert decode(*_frac_plus_square()) == [(0, r"\frac{a}{b}+x^{2}")]


def test_decode_variants_and_text_nodes():
    # a TEXT node is not math; \mathbb{R} from variant 1; two formulas give two STARTs
    rel = [R["TEXT"], R["START"], R["START"], R["SUB"]]
    out = decode(4, rel, [-1, -1, -1, 2], ["w", "R", "y", "i"], [0, 1, 0, 0], [0.0, 1.0, 2.0, 3.0])
    assert out == [(1, r"\mathbb{R}"), (2, "y_{i}")]


def test_katex_round_trip():
    pytest.importorskip("py_mini_racer")
    from mathdata import slt
    from mathdata.katexpy import KaTeX
    kx = KaTeX()
    src = r"\frac{a}{b}+x^2"
    (_, got), = decode(*_frac_plus_square())
    assert slt.same(slt.tex_tokens(kx, got, False), slt.tex_tokens(kx, src, False))
