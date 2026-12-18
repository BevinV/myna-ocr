"""Script-group recognizers: vocab_v1 -> vocab_<G>.json, codes_<G>.npy, map_<G>.npy for G in L, C, W.

  L  Latin, Cyrillic, Greek + shared symbols ('' script)
  C  Han, Japanese kana, Hangul jamo + shared symbols + Latin + Greek (mixed CJK lines)
  W  the other scripts (Indic, SE Asian, Ethiopic, Armenian, Georgian, Arabic, Hebrew) + shared symbols + Latin
A group's classes keep vocab_v1's order, so its free classes (vocab_v1 rows < 1000) come first and its
composed classes keep their (script, family, member) codes.  map_<G>.npy: [V1 + 1] int64, vocab_v1 class id
(1-based, 0 = blank) -> the group's class id (1-based), 0 = not in the group.
    python -m recdata.subvocab VOCAB_V1.json CODES_V1.npy OUT_DIR"""
import argparse, json
import numpy as np

GROUPS = {
    "L": {"", "Latn", "Cyrl", "Grek"},
    "C": {"", "Latn", "Grek", "Hani", "Jpan", "Hang"},
    "W": {"", "Latn", "Ethi", "Arab", "Mymr", "Khmr", "Armn", "Deva", "Orya", "Thai", "Beng", "Mlym", "Telu", "Guru",
          "Gujr", "Knda", "Sinh", "Laoo", "Taml", "Hebr", "Geor"},
}
# the script that sends a line to a group (router labels); '' / Latin decide nothing
OWN = {"C": {"Hani", "Jpan", "Hang"}, "W": GROUPS["W"] - {"", "Latn"}}


def main():
    ap = argparse.ArgumentParser(description="Script-group vocabularies: vocab_v1 -> vocab_<G>.json, codes_<G>.npy, map_<G>.npy")
    ap.add_argument("vocab", help="VOCAB_V1.json"); ap.add_argument("codes", help="CODES_V1.npy"); ap.add_argument("out", help="output folder")
    a = ap.parse_args()
    vocab, codes, out = a.vocab, a.codes, a.out
    v = json.load(open(vocab)); cl = v["classes"]; n_free = int(v["free"])
    codes = np.load(codes)
    all_scripts = {c["script"] for c in cl}
    covered = set().union(*GROUPS.values())
    assert all_scripts <= covered, all_scripts - covered
    for g, scripts in GROUPS.items():
        keep = [i for i, c in enumerate(cl) if c["script"] in scripts]
        assert keep == sorted(keep)
        nf = sum(1 for i in keep if i < n_free)
        assert all(i < n_free for i in keep[:nf]) and all(i >= n_free for i in keep[nf:])
        m = np.zeros(len(cl) + 1, np.int64)
        m[np.array(keep) + 1] = np.arange(1, len(keep) + 1)
        json.dump({"classes": [cl[i] for i in keep], "free": nf, "group": g, "scripts": sorted(scripts),
                   "note": f"subset of vocab_v1 ({len(keep)} of {len(cl)} classes); class ids are 1 + index (0 = CTC blank)"},
                  open(f"{out}/vocab_{g}.json", "w"), ensure_ascii=False)
        np.save(f"{out}/codes_{g}.npy", codes[keep])
        np.save(f"{out}/map_{g}.npy", m)
        print(f"{g}: {len(keep)} classes, {nf} free, codes max {codes[keep].max(0).tolist()}")


if __name__ == "__main__":
    main()
