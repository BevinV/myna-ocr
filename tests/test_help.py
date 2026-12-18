"""`python -m <module> --help` exits 0 for every command-line module of the training, data and tooling
packages: arguments are parsed with argparse before any work is done (nothing runs at import time)."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("train", "recdata", "mathdata", "detector", "tools")
MAIN = re.compile(r"""^if __name__ == ["']__main__["']:""", re.M)


def cli_modules():
    mods = []
    for pkg in PACKAGES:
        for f in sorted((ROOT / pkg).glob("*.py")):
            src = f.read_text(encoding="utf-8")
            if MAIN.search(src) or "ArgumentParser(" in src:
                mods.append(f"{pkg}.{f.stem}")
    return mods


MODULES = cli_modules()


def test_modules_found():
    assert len(MODULES) > 40 and "train.train_rec" in MODULES and "mathdata.make_cmds" in MODULES


@pytest.mark.parametrize("mod", MODULES)
def test_help(mod, tmp_path):
    env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""), MYNA_DATA=str(tmp_path))
    r = subprocess.run([sys.executable, "-m", mod, "--help"], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=180)
    if r.returncode != 0:
        m = re.search(r"ModuleNotFoundError: No module named '([\w.]+)'", r.stderr)
        if m and m.group(1).split(".")[0] not in PACKAGES + ("myna_ocr",):
            pytest.skip(f"optional dependency {m.group(1)} not installed")
    assert r.returncode == 0, r.stderr[-2000:]
    assert "usage:" in r.stdout
    assert list(tmp_path.iterdir()) == [], "--help wrote files"
