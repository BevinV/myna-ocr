"""Per-word script consistency for Latin / Cyrillic / Greek lines (2026-11-23).

The L recognizer reads three scripts whose capitals (and a few small letters) look alike, and it sometimes mixes them inside
one word: 'UпіLаb' for UniLab, 'XPHMATΙΣΤ' for ΧΡΗΜΑΤΙΣΤ, 'P/p' for Р/р on a Ukrainian line, 'А2А' for the code A2A.
Each word (a run of letters / digits) is put in one script: the script of its unambiguous letters (letters with no
look-alike in another script); a word with digits and no unambiguous non-Latin letter is Latin (codes, models, units);
a word of look-alikes only follows the line's script.  Greek lines with no grave / circumflex / iota subscript (modern,
monotonic Greek) lose the breathings the recognizer added (Ἡ -> Η, ἡ -> η, ἤ -> ή).  Every change is one character for one character (positions stay valid)."""
from __future__ import annotations

import re
import unicodedata

_CL = dict(zip("АВСЕНКМОРТХУаеосрхуіІјѕп", "ABCEHKMOPTXYaeocpxyiIjsn"))          # Cyrillic -> Latin
_GL = dict(zip("ΑΒΕΖΗΙΚΜΝΟΡΤΥΧον", "ABEZHIKMNOPTYXov"))                          # Greek -> Latin
_GC = dict(zip("ΑΒΕΗΚΜΟΡΤΧο", "АВЕНКМОРТХо"))                                    # Greek -> Cyrillic
_LC = {v: k for k, v in _CL.items()}
_LG = {v: k for k, v in _GL.items()}
_CG = {v: k for k, v in _GC.items()}
TO = {("Cyrl", "Latn"): _CL, ("Grek", "Latn"): _GL, ("Grek", "Cyrl"): _GC,
      ("Latn", "Cyrl"): _LC, ("Latn", "Grek"): _LG, ("Cyrl", "Grek"): _CG}
_AMBIG = set(_CL) | set(_GL) | set(_GC) | set(_LC) | set(_LG) | set(_CG)
_WORD = re.compile(r"[^\W_]+", re.UNICODE)


def script(c: str) -> str | None:
    o = ord(c)
    if not c.isalpha():
        return None
    if 0x0400 <= o <= 0x052F:
        return "Cyrl"
    if 0x0370 <= o <= 0x03FF or 0x1F00 <= o <= 0x1FFF:
        return "Grek"
    if o < 0x0250 or 0x1E00 <= o <= 0x1EFF:
        return "Latn"
    return None


def _major(chars, strong: bool = False) -> str | None:
    """The script with most unambiguous letters; strong: only when it has >= STRONG_MIN of them and >= STRONG_SHARE."""
    n = {}
    for c in chars:
        s = script(c)
        if s and c not in _AMBIG:
            n[s] = n.get(s, 0) + 1
    if not n:
        return None
    best = max(n, key=n.get)
    if strong and (n[best] < STRONG_MIN or n[best] < STRONG_SHARE * sum(n.values())):
        return None
    return best


STRONG_MIN, STRONG_SHARE = 5, 0.7   # v2: a look-alike-only word follows its line only when the line's script is clear


def _mono(c: str) -> str:
    """A Greek letter with a breathing -> without it (any accent kept as tonos): Ἡ -> Η, ἡ -> η, ἤ -> ή."""
    d = unicodedata.normalize("NFD", c)
    if len(d) == 1 or not any(m in "\u0313\u0314" for m in d[1:]):
        return c
    base, marks = d[0], d[1:]
    keep = "".join(m for m in marks if m in "\u0301\u0308")
    out = unicodedata.normalize("NFC", base + keep)
    return out if len(out) == 1 else c


_POLY_ONLY = "\u0300\u0342\u0345"   # grave, circumflex, iota subscript: never in monotonic Greek


def fix_line(text: str) -> str:
    if not text:
        return text
    line_s = _major(text, strong=True)
    out = list(text)
    for m in _WORD.finditer(text):
        w = m.group()
        letters = [c for c in w if c.isalpha()]
        if not letters:
            continue
        own = _major(letters)
        if own is None:
            tgt = "Latn" if any(c.isdigit() for c in w) else line_s
        elif any(c.isdigit() for c in w) and own == "Latn":
            tgt = "Latn"
        else:
            tgt = own
        if tgt is None:
            continue
        for k, c in enumerate(w):
            s = script(c)
            if s and s != tgt:
                r = TO.get((s, tgt), {}).get(c)
                if r:
                    out[m.start() + k] = r
    res = "".join(out)
    greek = [c for c in res if script(c) == "Grek"]
    poly = any(m in _POLY_ONLY for c in greek for m in unicodedata.normalize("NFD", c)[1:])
    if len(greek) >= 4 and not poly:     # a modern-Greek line: breathings are misreads
        res = "".join(_mono(c) if 0x1F00 <= ord(c) <= 0x1FFF else c for c in res)
    return res


_CED2COM = dict(zip("şţŞŢ", "șțȘȚ")); _COM2CED = {v: k for k, v in _CED2COM.items()}


import os as _os
CEDILLA_AGREE = float(_os.environ.get("MYNA_CEDILLA_AGREE", "0.8"))   # 12-14: share needed to impose the page majority


def fix_page_cedilla(texts: list[str]) -> list[str]:
    """v2: s / t with cedilla vs comma below (Romanian) look alike; a page uses one convention, so every such letter on
    the page takes the form the recognizer wrote most often there (>= 3 letters).  A Turkish page (cedilla only) keeps it."""
    ced = sum(t.count(c) for t in texts for c in _CED2COM); com = sum(t.count(c) for t in texts for c in _COM2CED)
    if ced + com < 3 or ced == com or not (ced and com):
        return texts
    if max(ced, com) < CEDILLA_AGREE * (ced + com):
        return texts   # 12-14: no clear page convention: each letter keeps the form the reader wrote (OPB: 2 Romanian tests)
    m = _COM2CED if ced > com else _CED2COM
    return ["".join(m.get(c, c) for c in t) for t in texts]
