"""Fonts for synthetic training lines: Google Fonts families (github.com/google/fonts; licences OFL,
Apache 2.0 or Ubuntu Font Licence, all allowing commercial use) that cover a target script.

    python -m recdata.fetch_fonts META.json OUT_DIR [--per_script 40]
META.json: https://fonts.google.com/metadata/fonts (family -> subsets, category, popularity).
-> OUT_DIR/<script>/<file>.ttf and OUT_DIR/manifest.jsonl (script, family, category, licence, file, path)
Up to two files per family: the regular one (or the variable font) and a bold one.
"""
import argparse
import json
import os
import socket
import subprocess
import urllib.request
from concurrent.futures import ThreadPoolExecutor

socket.setdefaulttimeout(60)

SUBSET = {"chinese-simplified": "Hani", "chinese-traditional": "Hani", "japanese": "Jpan", "korean": "Hang",
          "thai": "Thai", "hebrew": "Hebr", "armenian": "Armn", "kannada": "Knda", "lao": "Laoo", "tamil": "Taml",
          "ethiopic": "Ethi", "malayalam": "Mlym", "telugu": "Telu", "devanagari": "Deva", "georgian": "Geor",
          "gujarati": "Gujr", "khmer": "Khmr", "gurmukhi": "Guru", "arabic": "Arab", "oriya": "Orya",
          "bengali": "Beng", "sinhala": "Sinh", "myanmar": "Mymr", "latin": "Latn", "cyrillic": "Cyrl", "greek": "Grek"}
PER_SCRIPT = {"Latn": 160, "Cyrl": 70, "Grek": 50}   # else --per_script
RAW = "https://raw.githubusercontent.com/google/fonts/main/"


def tree():
    out = subprocess.run(["gh", "api", "repos/google/fonts/git/trees/main?recursive=1"], capture_output=True, text=True, check=True).stdout
    t = json.loads(out)
    if t.get("truncated"):
        print("warning: tree truncated", flush=True)
    dirs = {}
    for e in t["tree"]:
        p = e["path"]
        if e["type"] == "blob" and p.lower().endswith((".ttf", ".otf")) and p.split("/")[0] in ("ofl", "apache", "ufl"):
            d = "/".join(p.split("/")[:2])
            dirs.setdefault(d, []).append(p)
    return dirs


def pick(files):
    names = sorted(files, key=lambda p: len(os.path.basename(p)))
    var = [p for p in names if "[" in p and "Italic" not in p]
    if var:
        return var[:1]
    reg = [p for p in names if p.endswith(("-Regular.ttf", "-Regular.otf"))]
    bold = [p for p in names if p.endswith(("-Bold.ttf", "-Bold.otf"))]
    return (reg[:1] or [p for p in names if "Italic" not in p][:1]) + bold[:1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("meta"); ap.add_argument("out")
    ap.add_argument("--per_script", type=int, default=40)
    a = ap.parse_args()
    t = open(a.meta).read()
    fams = json.loads(t[t.index("{"):])["familyMetadataList"]
    dirs = tree()
    by_key = {d.split("/")[1]: d for d in dirs}
    want = {}
    for f in sorted(fams, key=lambda f: f.get("popularity", 1e9)):
        for s in f.get("subsets", []):
            sc = SUBSET.get(s)
            if sc and f["family"] not in [x["family"] for x in want.get(sc, [])] and len(want.get(sc, [])) < PER_SCRIPT.get(sc, a.per_script):
                want.setdefault(sc, []).append(f)
    os.makedirs(a.out, exist_ok=True)
    jobs = []
    for sc, fl in want.items():
        os.makedirs(os.path.join(a.out, sc), exist_ok=True)
        for f in fl:
            key = "".join(ch for ch in f["family"].lower() if ch.isalnum())
            d = by_key.get(key)
            if not d:
                continue
            for p in pick(dirs[d]):
                dst = os.path.join(a.out, sc, os.path.basename(p).replace("[", "_").replace("]", "_"))
                jobs.append((sc, f, d, p, dst))

    def get(job):
        sc, f, d, p, dst = job
        if os.path.exists(dst):
            return job, True
        try:
            urllib.request.urlretrieve(RAW + urllib.request.quote(p), dst + ".part")
            os.replace(dst + ".part", dst)
            return job, True
        except Exception as e:  # noqa: BLE001
            print("failed", p, e, flush=True)
            return job, False

    n = {}
    with open(os.path.join(a.out, "manifest.jsonl"), "w") as man, ThreadPoolExecutor(8) as ex:
        for (sc, f, d, p, dst), ok in ex.map(get, jobs):
            if ok:
                man.write(json.dumps({"script": sc, "family": f["family"], "category": f.get("category"),
                                      "licence": d.split("/")[0], "file": p, "path": dst}) + "\n")
                n[sc] = n.get(sc, 0) + 1
    for sc in want:
        print(f"{sc}: {len(want[sc])} families, {n.get(sc, 0)} files", flush=True)
    print("FONTSDONE", flush=True)


if __name__ == "__main__":
    main()
