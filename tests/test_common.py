"""Shared training helpers (train.common)."""
import random

import numpy as np
import pytest

from train.common import cer, data_dir, edit_distance, seed_everything


@pytest.mark.parametrize("a, b, d", [
    ("", "", 0), ("abc", "", 3), ("", "abc", 3), ("kitten", "sitting", 3),
    ("flaw", "lawn", 2), ("same", "same", 0), ([1, 2, 3], [1, 3], 1),
])
def test_edit_distance(a, b, d):
    assert edit_distance(a, b) == d
    assert edit_distance(b, a) == d


def test_cer():
    assert cer("hello", "hello") == 0.0
    assert cer("helo", "hello") == pytest.approx(0.2)
    assert cer("", "") == 0.0
    assert cer("ab", "") == 2.0
    assert cer("abcdef", "x") == 6.0                                 # can exceed 1


def test_seed_everything_is_reproducible():
    seed_everything(123)
    a = (random.random(), float(np.random.rand()))
    seed_everything(123)
    assert (random.random(), float(np.random.rand())) == a


def test_data_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("MYNA_DATA", str(tmp_path))
    assert data_dir("recdata", "text") == tmp_path / "recdata" / "text"
    monkeypatch.delenv("MYNA_DATA")
    assert str(data_dir()) == "data"
