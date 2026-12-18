"""Label conventions shared by training-data builders and the reading step.

  label_norm      NFC; compatibility forms that print the same folded (full-width ASCII, Kangxi
                  radicals, ligatures); variation selectors dropped
  to_classes      what the recognizer is trained to emit, left to right as drawn: RTL text in visual
                  order, Hangul syllables as conjoining jamo
  from_classes    back: jamo recombined (NFC); RTL lines reordered to logical order
"""
import unicodedata

# Lao / Thai sara AM read as niggahita + AA (its compatibility decomposition) or niggahita + AM (the training text has
# both spellings): written as the one AM character text uses
_NIGGAHITA = {"ໍ": "ຳ", "ํ": "ำ"}
_AA = {"ໍ": ("າ", "ຳ"), "ํ": ("า", "ำ")}


def _am(seq, pos):
    """niggahita followed (tone marks between allowed) by AA or AM -> AM, at the mean x of the two."""
    out_c, out_x, i = [], [], 0
    while i < len(seq):
        c = seq[i]
        if c in _NIGGAHITA:
            j = i + 1
            while j < len(seq) and seq[j] in ("່", "້", "໊", "໋", "่", "้", "๊", "๋"):
                j += 1
            if j < len(seq) and seq[j] in _AA[c]:
                out_c.extend(seq[i + 1:j]); out_x.extend(pos[i + 1:j])
                out_c.append(_NIGGAHITA[c]); out_x.append((pos[i] + pos[j]) / 2)
                i = j + 1
                continue
        out_c.append(c); out_x.append(pos[i])
        i += 1
    return out_c, out_x


def label_norm(text: str) -> str:
    """Training labels and reading output: NFC, with compatibility forms that print the same folded
    (full-width ASCII, Kangxi radicals, ligatures like 'ﬁ', Arabic presentation forms) and variation selectors
    dropped."""
    out = []
    for c in unicodedata.normalize("NFC", text):
        o = ord(c)
        if 0xFE00 <= o <= 0xFE0F or 0xE0100 <= o <= 0xE01EF:
            continue
        if c == "­":          # soft hyphen: printed as a hyphen where a word breaks at a line end
            out.append("-")
            continue
        if c == "µ":          # micro sign: prints as Greek mu
            out.append("μ")
            continue
        if 0xFF01 <= o <= 0xFF5E or 0x2F00 <= o <= 0x2FDF or 0xFB00 <= o <= 0xFB06 or 0x2E80 <= o <= 0x2EFF \
                or 0xFB50 <= o <= 0xFDFF or 0xFE70 <= o <= 0xFEFF:   # Arabic presentation forms: the letters they draw
            out.append(unicodedata.normalize("NFKC", c))
        else:
            out.append(c)
    return "".join(out)


def _has_rtl(s: str) -> bool:
    return any(unicodedata.bidirectional(c) in ("R", "AL") for c in s)


def to_classes(text: str) -> str:
    t = label_norm(text)
    if _has_rtl(t):
        from bidi.algorithm import get_display   # python-bidi: needed only by training-label code, imported on use
        t = get_display(t)
    return "".join(unicodedata.normalize("NFD", c) if 0xAC00 <= ord(c) <= 0xD7A3 else c for c in t)


def from_classes_aligned(chars: list, xs: list):
    """Like from_classes, keeping each output character's position: Hangul jamo recombined (a
    syllable at the mean x of its jamo); a line with RTL letters reordered from visual to logical
    order by runs (RTL runs reversed, LTR / digit runs kept as they are, the run order reversed;
    a neutral (space, punctuation) joins the RTL side unless LTR text is on both sides).
    -> (text, xs) in logical order."""
    seq = list(chars)
    pos = list(xs)
    if any(c in _NIGGAHITA for c in seq):
        seq, pos = _am(seq, pos)
    if any(0x1100 <= ord(c) <= 0x11FF for c in seq):
        out_c, out_x, i = [], [], 0
        while i < len(seq):
            j = i + 1
            while j < len(seq) and 0x1100 <= ord(seq[j]) <= 0x11FF and 0x1100 <= ord(seq[i]) <= 0x11FF:
                if len(unicodedata.normalize("NFC", "".join(seq[i:j + 1]))) != 1:
                    break
                j += 1
            out_c.append(unicodedata.normalize("NFC", "".join(seq[i:j])))
            out_x.append(sum(pos[i:j]) / (j - i))
            i = j
        seq, pos = out_c, out_x
    if not any(unicodedata.bidirectional(c[:1] or " ") in ("R", "AL") for c in seq):
        return "".join(seq), pos
    kind = []
    for c in seq:
        b = unicodedata.bidirectional(c[:1] or " ")
        kind.append("R" if b in ("R", "AL") else "L" if b in ("L", "EN", "AN") else "N")
    n = len(kind)
    for i in range(n):                    # neutrals take a side
        if kind[i] == "N":
            l = next((kind[j] for j in range(i - 1, -1, -1) if kind[j] != "N"), "R")
            r = next((kind[j] for j in range(i + 1, n) if kind[j] != "N"), "R")
            kind[i] = "L" if (l == "L" and r == "L") else "R"
    runs, i = [], 0
    while i < n:
        j = i
        while j < n and kind[j] == kind[i]:
            j += 1
        runs.append((kind[i], list(range(i, j))))
        i = j
    order = []
    for k, ids in reversed(runs):
        order.extend(reversed(ids) if k == "R" else ids)
    return "".join(seq[i] for i in order), [pos[i] for i in order]


def from_classes(seq: str) -> str:
    t = unicodedata.normalize("NFC", seq)
    if _has_rtl(t):
        from bidi.algorithm import get_display   # python-bidi, imported on use (see to_classes)
        t = get_display(t)   # the reordering is its own inverse for the usual RTL lines (letters, digits, spaces)
    return t


# ---------------------------------------------------------------- Indic visual order
# Brahmic (and Myanmar / Khmer) vowel signs drawn LEFT of the consonant cluster they follow in logical order.
# A recognizer trained with labels in visual order (to_visual) emits them where they are drawn; the reading
# is put back in logical order by to_logical.  Two-part vowels whose parts are both classes and carry no
# virama are split (Bengali o = e-sign + aa-sign: e left of the cluster, aa right of it).
PRE_BASE = set("िॎিেৈਿિେெேைെേൈෙෛ"
               "ေេែៃ")
SPLIT = {c: unicodedata.normalize("NFD", c) for c in "োୈୋொோൊോො"}
VIRAMA = set("्্੍્୍்్್്්္်្")
NUKTA = set("़়਼઼଼಼")
JOINER = set("‌‍")


def _base(c: str) -> bool:
    """A letter a vowel sign can sit on: a consonant (or independent letter) of a Brahmic-like script."""
    return unicodedata.category(c) == "Lo" and 0x0900 <= ord(c) <= 0x17FF


def to_visual(s: str) -> str:
    """Logical -> visual: each pre-base vowel sign moved before its consonant cluster (C (+nukta)
    ((virama) (+joiner) C (+nukta))*); split vowels split first."""
    if not any(c in PRE_BASE or c in SPLIT for c in s):
        return s
    t = list("".join(SPLIT.get(c, c) for c in s))
    i = 0
    while i < len(t):
        if t[i] in PRE_BASE and i > 0:
            j = i - 1
            while j > 0 and t[j] in NUKTA:
                j -= 1
            if _base(t[j]):
                while True:   # extend back over virama (+joiner) + consonant (+nukta)
                    k = j - 1
                    while k > 0 and t[k] in JOINER:
                        k -= 1
                    if k > 0 and t[k] in VIRAMA:
                        m = k - 1
                        while m > 0 and t[m] in NUKTA:
                            m -= 1
                        if _base(t[m]):
                            j = m
                            continue
                    break
                t.insert(j, t.pop(i))
        i += 1
    return "".join(t)


def _cluster_end(t: list, j: int) -> int:
    """t[j] a base: the index just past its cluster (C (+nukta) ((virama)(+joiner) C (+nukta))*)."""
    k = j + 1
    while k < len(t) and t[k] in NUKTA:
        k += 1
    while True:
        m = k
        if m < len(t) and t[m] in VIRAMA:
            m += 1
            while m < len(t) and t[m] in JOINER:
                m += 1
            if m < len(t) and _base(t[m]):
                k = m + 1
                while k < len(t) and t[k] in NUKTA:
                    k += 1
                continue
        return k


def to_logical(chars: list, xs: list | None = None):
    """Visual -> logical (inverse of to_visual): a pre-base vowel sign followed by a cluster goes after it;
    split vowels recombined (NFC).  chars: one string per output character; xs (optional) moves with them."""
    if not any(c in PRE_BASE for c in chars):
        return (chars, xs) if xs is not None else chars
    t, p = list(chars), list(xs) if xs is not None else [0.0] * len(chars)
    i = 0
    while i < len(t):
        if t[i] in PRE_BASE and i + 1 < len(t) and _base(t[i + 1]):
            e = _cluster_end(t, i + 1)
            c, x = t.pop(i), p.pop(i)
            t.insert(e - 1, c); p.insert(e - 1, x)
            i = e
            continue
        i += 1
    # split vowels back together: NFC composes each (e-sign, aa-sign) pair now adjacent
    out_c, out_x, i = [], [], 0
    while i < len(t):
        if i + 1 < len(t) and len(unicodedata.normalize("NFC", t[i] + t[i + 1])) == 1 and t[i] in PRE_BASE:
            out_c.append(unicodedata.normalize("NFC", t[i] + t[i + 1])); out_x.append((p[i] + p[i + 1]) / 2); i += 2
        else:
            out_c.append(t[i]); out_x.append(p[i]); i += 1
    return (out_c, out_x) if xs is not None else out_c
