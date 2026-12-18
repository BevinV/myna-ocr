"""Command line smoke tests (no models needed)."""
import ast
from pathlib import Path

import pytest

from myna_ocr import cli

ROOT = Path(__file__).resolve().parents[1]
TRAINERS = ["train/train_rec.py", "train/train_wordgraph.py", "train/train_glyphtree.py",
            "train/train_mathdet.py", "train/train_glyphcls.py", "detector/train_det.py",
            "train/orient_train.py", "train/router_train.py", "train/refine_train.py"]


def test_help(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["--help"])
    assert e.value.code == 0
    out = capsys.readouterr().out
    for flag in ("--models", "--json", "--html", "--overlay", "--pdf", "--pages", "--threads"):
        assert flag in out


def test_models_are_required(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["page.pdf"])
    assert e.value.code == 2
    assert "--models" in capsys.readouterr().err


@pytest.mark.parametrize("path", TRAINERS)
def test_trainers_take_a_seed(path):
    """Every trainer declares --seed (checked on the source: importing torch would make this slow)."""
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    flags = {a.value for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument"
             for a in n.args[:1] if isinstance(a, ast.Constant)}
    assert "--seed" in flags
