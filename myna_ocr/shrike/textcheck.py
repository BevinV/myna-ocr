"""Is a page's text layer usable? Some PDFs carry a broken font encoding: the text layer reads "&>66*;B 8?.;7" or
"8VceZWZTReVCW" while the page shows normal text. Such pages are read by OCR instead.

Signals, all on visible text only:
  symbols   share of unusual punctuation among printable characters (dot leaders, underscores, dashes excluded)
  control   share of control / private-use characters standing in for letters (counts only when letters are scarce)
  words     for Latin-script pages, share of alphabetic tokens (3+ letters) found in the public-domain Moby word list,
            together with the share of tokens whose case is mixed inside the word
"""
from __future__ import annotations

import gzip
import os
import re
from functools import lru_cache

_SYM = set('!"#$%&\'()*+/:;<=>?@[\\]^`{|}~')


@lru_cache(maxsize=1)
def _words():
    with gzip.open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "words.txt.gz"), "rt") as f:
        return frozenset(f.read().split())


def text_stats(words):
    """(symbols, control, letters, dict_hit, mixed) for the visible text, or None when there is too little of it."""
    vis = [w["text"] for w in words if not w.get("invisible")]
    chars = "".join(vis)
    if len(chars) < 80:
        return None
    ctrl_n = sum(ord(ch) < 32 or 0xE000 <= ord(ch) <= 0xF8FF or ch == "\ufffd" for ch in chars)
    printable = len(chars) - ctrl_n
    sym = sum(ch in _SYM for ch in chars) / max(printable, 1)
    letters = sum(ch.isalpha() for ch in chars) / max(printable, 1)
    ctrl = ctrl_n / len(chars)
    alpha = [t.lower() for t in vis for t in re.findall(r"[A-Za-z]{3,}", t)]
    dict_hit = (sum(t in _words() for t in alpha) / len(alpha)) if len(alpha) >= 30 else None
    raw = [t for w in vis for t in re.findall(r"[A-Za-z]{3,}", w)]
    mixed = (sum(1 for t in raw if not (t.islower() or t.isupper() or (t[0].isupper() and t[1:].islower())))
             / len(raw)) if raw else 0.0
    return sym, ctrl, letters, dict_hit, mixed


def text_layer_broken(words):
    st = text_stats(words)
    if st is None:
        return False
    sym, ctrl, letters, hit, mixed = st
    if hit is not None and hit >= 0.4:            # mostly real words: usable, whatever else is on the page
        return False
    if sym > 0.3 or (ctrl > 0.3 and letters < 0.5):
        return True
    # few real words alone is not enough (Finnish, Hungarian, ... are not in an English list): broken encodings also
    # mix case inside words ("KZWabWdSf", "jiUed")
    return hit is not None and ((hit < 0.1 and mixed > 0.15) or (hit < 0.25 and mixed > 0.5))
