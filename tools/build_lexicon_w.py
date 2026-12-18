"""W-script word list for lexicon rescoring (myna_ocr/lexicon.py, visual mode): words of the Brahmic scripts + Armenian,
Georgian, Ethiopic from the project's FinePDFs text (fetch_text.py output, benchmark-overlap documents already dropped), label_norm'ed and
put in the W recognizer's visual order (labels.to_visual).  A word = run of letters / combining marks / ZWJ / ZWNJ of one
script block.  Per language the TOP most frequent seen >= MIN times.  -> OUT (one visual-order word per line)
--prebuilt: also write the prebuilt files a slim model folder ships in place of the text list
(myna_ocr.lexicon.write_prebuilt; OUT should then be MODELS/lexicon_W.txt).
    python -m tools.build_lexicon_w OUT [TOP] [MIN] [--prebuilt]      (text: $MYNA_TEXT_DIR, default $MYNA_DATA/recdata/text)"""
import argparse, os, gzip, json, collections, unicodedata
from myna_ocr.labels import label_norm, to_visual
from train.common import data_dir
ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("top", nargs="?", type=int, default=60000); ap.add_argument("min", nargs="?", type=int, default=3)
ap.add_argument("--prebuilt", action="store_true", help="also write the marisa trie / front-coded list (myna_ocr.lexicon.write_prebuilt)")
args = ap.parse_args()
OUT, TOP, MIN = args.out, args.top, args.min
D = os.path.join(os.environ.get("MYNA_TEXT_DIR") or str(data_dir("recdata", "text")), "")
BLOCK = {"Beng": (0x0980, 0x09FF), "Deva": (0x0900, 0x097F), "Telu": (0x0C00, 0x0C7F), "Knda": (0x0C80, 0x0CFF),
         "Mlym": (0x0D00, 0x0D7F), "Gujr": (0x0A80, 0x0AFF), "Guru": (0x0A00, 0x0A7F), "Orya": (0x0B00, 0x0B7F),
         "Taml": (0x0B80, 0x0BFF), "Sinh": (0x0D80, 0x0DFF), "Armn": (0x0530, 0x058F), "Geor": (0x10A0, 0x10FF), "Ethi": (0x1200, 0x137F)}
LANGS = {"ben_Beng": "Beng", "asm_Beng": "Beng", "hin_Deva": "Deva", "mar_Deva": "Deva", "nep_Deva": "Deva", "tel_Telu": "Telu",
         "kan_Knda": "Knda", "mal_Mlym": "Mlym", "guj_Gujr": "Gujr", "pan_Guru": "Guru", "ory_Orya": "Orya", "tam_Taml": "Taml",
         "sin_Sinh": "Sinh", "hye_Armn": "Armn", "kat_Geor": "Geor", "amh_Ethi": "Ethi"}
words = []
for lang, sc in LANGS.items():
    f = D + lang + ".jsonl.gz"
    if not os.path.exists(f):
        continue
    lo, hi = BLOCK[sc]
    ok = lambda c: (lo <= ord(c) <= hi and (unicodedata.category(c)[0] in "LM")) or c in "‌‍"
    cnt = collections.Counter()
    for line in gzip.open(f, "rt"):
        t = label_norm(json.loads(line)["text"]); w = ""
        for c in t + " ":
            if ok(c):
                w += c
            else:
                if len(w) >= 2:
                    cnt[w.strip("‌‍")] += 1
                w = ""
    top = [w for w, c in cnt.most_common(TOP) if c >= MIN and w]
    words += [to_visual(w) for w in top]
    print(f"{lang}: {len(top)} words (of {len(cnt)})", flush=True)
words = list(dict.fromkeys(words))
open(OUT, "w").write("\n".join(words) + "\n")
print(f"{len(words)} visual-order words -> {OUT}")
if args.prebuilt:
    from myna_ocr.lexicon import write_prebuilt
    write_prebuilt(OUT, "w")
    print(f"prebuilt lexicon files written beside {OUT}")
