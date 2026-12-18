"""Helpers shared by the trainers, the data builders and the diagnostics.

  edit_distance(a, b)   Levenshtein distance between two sequences (strings or lists of class ids)
  cer(pred, gold)       character error rate: edit_distance / len(gold)
  seed_everything(s)    seed Python's random, NumPy and (when installed) PyTorch
  data_dir(*parts)      where generated training data lives: $MYNA_DATA (default ./data)
"""
from __future__ import annotations

import os
import random
from collections.abc import Sequence
from pathlib import Path

import numpy as np


def edit_distance(a: Sequence, b: Sequence) -> int:
    """Levenshtein distance (unit cost insert / delete / substitute), O(len(a) * len(b)) time, O(len(b)) memory."""
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
    return d[len(b)]


def cer(pred: Sequence, gold: Sequence) -> float:
    """Character error rate of pred against gold, as a fraction (0.0 = exact; can exceed 1.0).
    An empty gold scores 0.0 for an empty pred and len(pred) otherwise."""
    return edit_distance(pred, gold) / max(len(gold), 1)


def seed_everything(seed: int) -> None:
    """Seed every random number generator the training code draws from.  DataLoader workers derive their
    own seeds from torch's, so seeding here makes worker streams reproducible too."""
    random.seed(seed)
    np.random.seed(seed % 2**32)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def data_dir(*parts: str) -> Path:
    """A path under the training-data root: $MYNA_DATA, or ./data relative to the working directory."""
    return Path(os.environ.get("MYNA_DATA", "data")).joinpath(*parts)
