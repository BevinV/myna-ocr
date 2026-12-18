"""Exact fast versions of NumPy reductions for the small arrays the pipeline makes many of (11-30 night).

median(a): np.median(a) (axis None) for 1-D float / int input, the same value AND type: the middle value (odd count) or the
two middle values, averaged the way np.mean does it (sum from 0 in the input's float type -- float64 for integers -- then / n);
anything else (NaN present, empty, other dtypes, more dimensions) goes to np.median itself."""
from __future__ import annotations

import numpy as np

_F64 = np.dtype(np.float64)


def median(a):
    x = np.asarray(a)
    if x.ndim != 1 or x.size == 0 or x.dtype.kind not in "fiu" or x.dtype.itemsize > 8:
        return np.median(x)
    s = np.sort(x)
    k = x.dtype.kind
    if k == "f" and s[-1] != s[-1]:   # a NaN (sorts last): np.median's own NaN path
        return np.median(x)
    t = x.dtype.type if k == "f" else np.float64
    n = len(s)
    if n % 2:
        return t(t(0) + t(s[n // 2])) / t(1) if k == "f" else (np.float64(0) + np.float64(s[n // 2])) / np.float64(1)
    lo, hi = s[n // 2 - 1], s[n // 2]
    if k == "f":
        return t(t(t(0) + lo) + hi) / t(2)
    return np.float64(np.float64(np.float64(0) + np.float64(lo)) + np.float64(hi)) / np.float64(2)
