"""The recognizer's character set, from the project's own text (recdata/text, FinePDFs), not from another model's list.

  native letters  per script (recdata.scripts), the most frequent covering COVER of that script's
                  letter occurrences, at least MIN_COUNT times seen
  Han             Chinese + Japanese text pooled, covering HAN_COVER
  kana            the whole Hiragana / Katakana blocks
  Hangul          as conjoining jamo (labels are NFD for Hangul, recombined after reading): 68 classes
                  for all 11,172 syllables
  shared          digits, punctuation, symbols seen at least SHARED_MIN times, plus all printable ASCII

Classes are ordered by frequency (weighted so every script counts, not just the big ones); the
first FREE get their own prototype in the head, the rest a composed one (see the model).

    python -m recdata.build_vocab CHARFREQ.json OUT.json
CHARFREQ.json: {lang: {char: count}} over recdata/text (written by the inventory step).
"""
import argparse
import json
import unicodedata
from collections import Counter

from myna_ocr.labels import label_norm
from recdata.scripts import SCRIPTS, script_of

COVER = 0.9995
MIN_COUNT = 3
HAN_COVER = 0.9995
SHARED_MIN = 200
FREE = 1000


_SHARED_CATS = ("Nd", "No", "Pc", "Pd", "Ps", "Pe", "Pi", "Pf", "Po", "Sm", "Sc", "Sk", "So", "Mn", "Lm")
# always in: maths operators and symbol letters, arrows, check boxes, super/subscripts, accents
# (reports, papers and forms use them; the FinePDFs text has too few to pass SHARED_MIN)
EXTRA = ("∂∑∏∫∮√∛∞∝∼≈≃≅≠≡≢≤≥≪≫±∓×÷·∘∗∩∪∈∉∋⊂⊃⊆⊇⊄∀∃∄∇∆∧∨¬⊕⊗⊥∥∠∡′″‰‱℃℉Ω℧ℓ№™"
         "ϑϕϖϵϱςΆΈΉΊΌΎΏ←↑→↓↔↕⇐⇒⇔⇑⇓↗↘↙↖☐☑☒✓✔✗✘●○◦■□▪▫◆◇▲△▼▽►◄★☆♦♣♠♥"
         "⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉ˆ˜ˇ˘˙˚˛˝ʼʻʹ")
_OK_BLOCKS = ((0x0020, 0x02FF), (0x0300, 0x036F), (0x0660, 0x066D), (0x06F0, 0x06F9), (0x2000, 0x2BFF),
              (0x3000, 0x303F), (0xFF00, 0xFFEF), (0x0964, 0x0965), (0x20A0, 0x20CF), (0x2460, 0x24FF))
SHARED_TOP_FREE = 150


def shared_ok(c):
    o = ord(c)
    return unicodedata.category(c) in _SHARED_CATS and any(a <= o <= b for a, b in _OK_BLOCKS)


def is_hangul_syllable(c):
    return 0xAC00 <= ord(c) <= 0xD7A3


def main():
    ap = argparse.ArgumentParser(description="The recognizer's character set (vocab_v1.json) from character counts")
    ap.add_argument("charfreq", help="CHARFREQ.json: {lang: {char: count}} over recdata/text")
    ap.add_argument("out", help="output vocab JSON")
    args = ap.parse_args()
    freq = json.load(open(args.charfreq))
    per_script = {sc: Counter() for sc in SCRIPTS}
    shared = Counter()
    for lang, cf in freq.items():
        for c0, n in cf.items():
            c = label_norm(c0)
            if len(c) != 1:
                continue
            sc = script_of(c)
            if is_hangul_syllable(c):
                for j in unicodedata.normalize("NFD", c):
                    per_script["Hang"][j] += n
                continue
            if sc == "":
                if shared_ok(c):
                    shared[c] += n
                continue
            if sc in ("Jpan",) and unicodedata.name(c, "").startswith(("HIRAGANA", "KATAKANA")):
                per_script["Jpan"][c] += n
            elif sc == "Hani":
                per_script["Hani"][c] += n
            else:
                per_script[sc][c] += n
    classes = {}

    def add(c, sc, n):
        if c not in classes and c.isprintable() and not c.isspace():
            classes[c] = {"script": sc, "count": int(n)}

    for sc, cnt in per_script.items():
        if not cnt:
            continue
        tot = sum(cnt.values())
        cover = HAN_COVER if sc == "Hani" else COVER
        s = 0
        for c, n in cnt.most_common():
            if s >= cover * tot or n < MIN_COUNT:
                break
            add(c, sc, n)
            s += n
    for cp in list(range(0x3041, 0x3097)) + list(range(0x30A1, 0x30FB)) + [0x30FC]:   # kana
        add(chr(cp), "Jpan", per_script["Jpan"].get(chr(cp), 0))
    for cp in list(range(0x1100, 0x1113)) + list(range(0x1161, 0x1176)) + list(range(0x11A8, 0x11C3)):  # jamo
        add(chr(cp), "Hang", per_script["Hang"].get(chr(cp), 0))
    for c, n in shared.most_common():
        if n >= SHARED_MIN:
            add(c, "", n)
    for cp in range(0x21, 0x7F):
        add(chr(cp), "", shared.get(chr(cp), 0))
    for c in EXTRA:
        add(c, script_of(c), shared.get(c, 0))
    for a, b in ((0xC0, 0x17F), (0x1EA0, 0x1EF9)):      # every precomposed Latin-1 / Ext-A / Vietnamese letter
        for cp in range(a, b + 1):
            c = chr(cp)
            if unicodedata.category(c).startswith("L"):
                add(c, "Latn", per_script["Latn"].get(c, 0))
    # frequency order with each script's letters weighted by the script's share of languages, so
    # the free prototypes are not all Han
    totals = Counter()
    for c, v in classes.items():
        totals[v["script"]] += v["count"]
    for c, v in classes.items():
        v["share"] = v["count"] / max(totals[v["script"]], 1)
    # free prototypes: printable ASCII, the commonest other shared symbols, every Latin / Cyrillic /
    # Greek letter seen, then each other script's letters by their share in that script (round robin)
    classes[" "] = {"script": "", "count": 0}       # the word space is a class too
    free = [" "] + [chr(cp) for cp in range(0x21, 0x7F)]
    free += [c for c, _ in sorted(((c, v["count"]) for c, v in classes.items() if v["script"] == "" and c not in free),
                                  key=lambda x: -x[1])[:SHARED_TOP_FREE]]
    free += [c for c, v in sorted(classes.items(), key=lambda kv: -kv[1]["count"])
             if v["script"] in ("Latn", "Cyrl", "Grek") and v["count"] > 0]
    rest = {}
    for c, v in classes.items():
        if v["script"] not in ("", "Latn", "Cyrl", "Grek"):
            rest.setdefault(v["script"], []).append(c)
    for sc in rest:
        rest[sc].sort(key=lambda c: -classes[c]["count"])
    k = 0
    order = list(free)          # the whole list is a priority order: a model with F free prototypes
    while any(k < len(v) for v in rest.values()):   # gives them to the first F classes
        for sc, v in rest.items():
            if k < len(v):
                order.append(v[k])
        k += 1
    order += [c for c in classes if c not in set(order)]
    order = list(dict.fromkeys(order))   # first place wins (ASCII letters are also Latin letters)
    fs = set(order[:FREE])
    out = {"classes": [{"char": c, **classes[c], "free": c in fs} for c in order],
           "free": FREE, "note": "class ids are 1 + index (0 = CTC blank); Hangul labels are NFD jamo"}
    json.dump(out, open(args.out, "w"), ensure_ascii=False, indent=0)
    by = Counter(v["script"] or "shared" for v in classes.values())
    print(len(classes), "classes:", dict(by.most_common()))


if __name__ == "__main__":
    main()
