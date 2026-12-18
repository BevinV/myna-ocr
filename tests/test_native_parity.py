"""The native helpers give the same results as their Python fallbacks (skipped when native/build.sh has not run)."""
import numpy as np
import pytest

import myna_ocr.pdfpage as PP
from myna_ocr.pdfpage import Chars


def _chars(boxes):
    t = np.asarray(boxes, np.float32)
    n = len(t)
    return Chars(text=["a"] * n, loose=t.copy(), tight=t, size=np.ones(n, np.float32), quarter=np.zeros(n, np.int8),
                 generated=np.zeros(n, bool), weight=np.zeros(n, np.int16), invisible=np.zeros(n, bool))


def test_drawn_matches_python(monkeypatch):
    if PP._drawn_lib() is None:
        pytest.skip("libdrawn.so not built")
    gray = np.full((200, 300), 255, np.uint8)
    gray[50:60, 100:200] = 0
    rng = np.random.default_rng(0)
    vals = np.array([-3e9, -5, -2.5, -1.5, -1, -0.5, 0, 0.3, 1, 55, 99.5, 150, 199, 200, 201,
                     298.7, 299, 300, 301, 302, 303.5, 1e6, 3e9], np.float32)
    boxes = []
    for _ in range(5000):
        x0, x1 = sorted(rng.choice(vals, 2))
        y0, y1 = sorted(rng.choice(vals, 2))
        boxes.append([x0, y0, x1, y1])
    boxes += [[-3e9, 10, 3e9, 20], [-3e9, 50, 3e9, 60], [np.nan, 1, 2, 3]]
    ch = _chars(boxes)
    native = PP._drawn(gray, ch)
    monkeypatch.setattr(PP, "_drawn_lib", lambda: None)
    python = PP._drawn(gray, ch)
    assert (native == python).all()
