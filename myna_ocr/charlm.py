"""CJK look-alike correction with a character bigram LM.  The C recognizer's near misses are look-alike ideographs
(盘->些, 储->徳, 金->全, 滑->酒): for each emitted ideograph read below CONF, the ideographs among its frame's top K
(rec_topk_C.onnx) compete on  CTC log P(c) + LAM * (log P(c | prev) + log P(next | c))  (interpolated bigram over our own
FinePDFs Chinese / Japanese text, tools/build_charlm.py -> charlm_C.npz); the best replaces the reading when it beats the
original by GAIN.  Substitutions only.  MYNA_CHARLM=0 (route.py) turns it off."""
from __future__ import annotations

import math

import numpy as np

LAM = 0.5      # weight of the bigram log-probabilities against the recognizer's
CONF = 0.95    # only ideographs read below this confidence are reconsidered
GAIN = 1.0     # a look-alike must beat the reading's score by this much
ALPHA = 5.0   # interpolation weight of the unigram in P(b | a)


def ideo(c: str) -> bool:
    return len(c) == 1 and 0x3400 <= ord(c) <= 0x9FFF


class CharLM:
    def __init__(self, path: str, chars: list[str]):
        z = np.load(path)
        self.uk, self.uc, self.bk, self.bc = z["uni_k"], z["uni_c"], z["bi_k"], z["bi_c"]
        self.N = float(self.uc.sum())
        self.V = len(self.uk) + 1
        self.uni = dict(zip(self.uk.tolist(), self.uc.tolist()))
        self.chars = chars
        self.stats = {"chars": 0, "fixed": 0}

    def _bi(self, a: str, b: str) -> int:
        k = ord(a) << 21 | ord(b)
        i = np.searchsorted(self.bk, k)
        return int(self.bc[i]) if i < len(self.bk) and self.bk[i] == k else 0

    def lp(self, a: str | None, b: str) -> float:
        """log P(b | a), interpolated with the add-one unigram; a = None or not an ideograph: unigram."""
        pu = (self.uni.get(ord(b), 0) + 1.0) / (self.N + self.V)
        if a is None or not ideo(a):
            return math.log(pu)
        ca = self.uni.get(ord(a), 0)
        return math.log((self._bi(a, b) + ALPHA * pu) / (ca + ALPHA))

    def fix(self, seq: list[str], cs: list[float], frames: list[int], topv, topi) -> tuple[list[str], bool]:
        """seq: emitted characters, cs their confidences, frames their frame indices; topv / topi [T, K] of the line."""
        out = list(seq); changed = False
        for j, (c, conf, t) in enumerate(zip(seq, cs, frames)):
            if not ideo(c) or conf >= CONF:
                continue
            self.stats["chars"] += 1
            prev = out[j - 1] if j > 0 else None
            nxt = seq[j + 1] if j + 1 < len(seq) else None
            best, bs, base = c, None, None
            for cls, v in zip(topi[t].tolist(), topv[t].tolist()):
                if cls <= 0 or cls > len(self.chars):
                    continue
                a = self.chars[cls - 1]
                if not ideo(a):
                    continue
                s = v + LAM * (self.lp(prev, a) + (self.lp(a, nxt) if nxt and ideo(nxt) else 0.0))
                if a == c:
                    base = s
                if bs is None or s > bs:
                    best, bs = a, s
            if base is not None and best != c and bs >= base + GAIN:
                out[j] = best; changed = True; self.stats["fixed"] += 1
        return out, changed
