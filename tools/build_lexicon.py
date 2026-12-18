"""Latin word list for lexicon rescoring (myna_ocr/lexicon.py), from the project's FinePDFs text (fetch_text.py output, *_Latn.jsonl.gz:
commercial-safe, benchmark-overlap documents already dropped by fetch_text.py).  Words = runs of letters (an inner
apostrophe kept), lowercased, >= 2 letters, seen >= MIN times; the TOP most frequent.  -> OUT (one word per line,
most frequent first).  --prebuilt: also write the prebuilt files a slim model folder ships in place of the text list
(myna_ocr.lexicon.write_prebuilt; OUT should then be MODELS/lexicon_L.txt, with lexicon_LX.txt beside it if used).
    python -m tools.build_lexicon OUT [TOP] [MIN] [--prebuilt]      (text: $MYNA_TEXT_DIR, default $MYNA_DATA/recdata/text)"""
import argparse, glob, gzip, json, os, re, collections
from train.common import data_dir

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("top", nargs="?", type=int, default=400000); ap.add_argument("min", nargs="?", type=int, default=3)
ap.add_argument("--prebuilt", action="store_true", help="also write the marisa tries / front-coded list (myna_ocr.lexicon.write_prebuilt)")
args = ap.parse_args()
OUT, TOP, MIN = args.out, args.top, args.min
WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?")
cnt = collections.Counter()
TEXT = os.environ.get("MYNA_TEXT_DIR") or str(data_dir("recdata", "text"))
for f in sorted(glob.glob(os.path.join(TEXT, "*_Latn.jsonl.gz"))):
    for line in gzip.open(f, "rt"):
        cnt.update(w.lower().replace("’", "'") for w in WORD.findall(json.loads(line)["text"]))
words = [w for w, c in cnt.most_common() if c >= MIN and len(w) >= 2 and all(ord(ch) < 0x250 or ch == "'" for ch in w)][:TOP]
open(OUT, "w").write("\n".join(words) + "\n")
print(f"{len(words)} words (of {len(cnt)} distinct, {sum(cnt.values())} tokens) -> {OUT}")
if args.prebuilt:
    from myna_ocr.lexicon import write_prebuilt
    write_prebuilt(OUT, "latin")
    print(f"prebuilt lexicon files written beside {OUT}")
