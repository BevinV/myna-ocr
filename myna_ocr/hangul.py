"""Hangul jamo repair.  The C recognizer reads Hangul as conjoining jamo (labels.to_classes) and
labels.from_classes_aligned recombines well-formed L V (T) runs; a malformed run stays as raw jamo in the output, which
never matches anything ("모니터ᄅᆾᆼ", "ᄉᆼ황", " ᅵ").  Such runs are mostly a vowel with no lead, the lead dropped (ᄋ, a bare circle, read as blank) or read as a Latin look-alike (ᄆ -> M).

Rules, over the greedy emissions (chars, confidences, x, frames) with the line's top K per frame:
  V without a lead:   the Latin / digit character just before it, if a lead jamo is in its frame's top K with
                      P >= LEAD_P, becomes that lead; else the best lead in the top K of the frames between the previous
                      emission and the vowel is inserted; else ᄋ is inserted.
  V V:                two vowels that write one compound vowel (ᅩ+ᅡ = ᅪ ...) are merged; an exact repeat is dropped.
  L T (no vowel):     the best vowel in the top K of the frames from L to T is inserted (ᅵ if none);
                      a T right after a T (or after a complete syllable) that repeats it is dropped; a T followed by a
                      vowel with no lead becomes that lead.
  L alone:            the best vowel in the top K of the frames after it (up to the next emission) is inserted.
Any change only touches characters that were going to be raw jamo, so a line can only gain.  MYNA_HANGUL=0 off."""
from __future__ import annotations

import os

import numpy as np

ON = os.environ.get("MYNA_HANGUL", "1") != "0"
LEAD_P = 0.02   # a lead jamo in a frame's top K counts from this probability
IEUNG, I_V = "ᄋ", "ᅵ"
COMPOUND = {("ᅩ", "ᅡ"): "ᅪ", ("ᅩ", "ᅢ"): "ᅫ", ("ᅩ", "ᅵ"): "ᅬ",
            ("ᅮ", "ᅥ"): "ᅯ", ("ᅮ", "ᅦ"): "ᅰ", ("ᅮ", "ᅵ"): "ᅱ",
            ("ᅳ", "ᅵ"): "ᅴ"}
# trailing consonant -> the same consonant as a lead (ᆨ -> ᄀ ...), for a T that starts the next syllable
T2L = {chr(0x11A8 + i): chr(0x1100 + j) for i, j in enumerate(
    [0, 1, -1, 2, -1, -1, 3, 5, -1, -1, -1, -1, -1, -1, -1, 6, 7, -1, 9, 10, 11, 12, 14, 15, 16, 17, 18])}
T2L = {k: v for k, v in T2L.items() if ord(v) >= 0x1100}


def kind(c: str) -> str:
    if len(c) != 1:
        return ""
    o = ord(c)
    return "L" if 0x1100 <= o <= 0x1112 else "V" if 0x1161 <= o <= 0x1175 else "T" if 0x11A8 <= o <= 0x11C2 else ""


class Repair:
    def __init__(self, chars: list[str]):
        self.chars = chars
        k = np.array([kind(c) for c in chars])
        self.isL = np.concatenate([[False], k == "L"]); self.isV = np.concatenate([[False], k == "V"])
        self.stats = {"lines": 0, "fixed": 0}

    def _best(self, topv, topi, a: int, b: int, mask) -> tuple[str | None, float]:
        """Best class of `mask` in the top K of frames a..b-1 -> (char, log P)."""
        best, bv = None, -1e9
        for t in range(max(a, 0), min(b, len(topi))):
            for c, v in zip(topi[t].tolist(), topv[t].tolist()):
                if 0 < c < len(mask) and mask[c] and v > bv:
                    best, bv = self.chars[c - 1], v
        return best, bv

    def fix(self, seq, cs, xs, fr, topv, topi):
        if not any(kind(c) for c in seq):
            return seq, cs, xs, fr
        self.stats["lines"] += 1
        seq, cs, xs, fr = list(seq), list(cs), list(xs), list(fr)
        n0 = list(seq)

        def ins(i, c, t):   # insert c before position i at frame t
            seq.insert(i, c); cs.insert(i, cs[min(i, len(cs) - 1)] if cs else 0.0)
            j = min(i, len(xs) - 1)
            xs.insert(i, xs[j] if xs else 0.0); fr.insert(i, t)

        i = 0
        while i < len(seq):
            k = kind(seq[i])
            prev = kind(seq[i - 1]) if i > 0 else ""
            if k == "V":
                if prev == "V":
                    m = COMPOUND.get((seq[i - 1], seq[i]))
                    if m or seq[i - 1] == seq[i]:
                        if m:
                            seq[i - 1] = m
                        del seq[i], cs[i], xs[i], fr[i]
                        continue
                if prev != "L":
                    p = seq[i - 1] if i > 0 else ""
                    t0 = fr[i - 1] + 1 if i > 0 else 0
                    if prev == "T" and seq[i - 1] in T2L and i > 1 and kind(seq[i - 2]) in ("V", "T"):
                        seq[i - 1] = T2L[seq[i - 1]]          # LVT V: the T leads the next syllable
                    elif p and p.isascii() and p.isalnum() and (c := self._best(topv, topi, fr[i - 1], fr[i - 1] + 1, self.isL))[0] \
                            and c[1] >= np.log(LEAD_P):
                        seq[i - 1] = c[0]                     # a Latin look-alike of the lead
                    else:
                        c, _ = self._best(topv, topi, t0, fr[i], self.isL)
                        ins(i, c or IEUNG, max(t0, fr[i] - 1)); i += 1
            elif k == "T":
                nxt = kind(seq[i + 1]) if i + 1 < len(seq) else ""
                if prev == "L":                               # L T: the vowel is missing or was read as this T
                    own, ov = self._best(topv, topi, fr[i], fr[i] + 1, self.isV)
                    if nxt == "T" and own and ov >= np.log(LEAD_P):
                        seq[i] = own                          # L T T: the first T is a misread vowel
                    else:
                        c, _ = self._best(topv, topi, fr[i - 1], fr[i] + 1, self.isV)
                        ins(i, c or I_V, fr[i - 1]); i += 1
                elif nxt == "V" and seq[i] in T2L and prev != "V":
                    seq[i] = T2L[seq[i]]                      # a lone T before a vowel: that vowel's lead
                elif prev == "T":
                    if seq[i - 1] == seq[i] or nxt != "V":
                        del seq[i], cs[i], xs[i], fr[i]       # a repeated / stray second trail
                        continue
            elif k == "L":
                nxt = kind(seq[i + 1]) if i + 1 < len(seq) else ""
                if nxt != "V":
                    b = fr[i + 1] if i + 1 < len(seq) else len(topi)
                    c, _ = self._best(topv, topi, fr[i], b, self.isV)
                    if c:
                        ins(i + 1, c, fr[i]); i += 1
            i += 1
        if seq != n0:
            self.stats["fixed"] += 1
        return seq, cs, xs, fr
