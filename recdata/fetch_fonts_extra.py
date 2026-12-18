"""Extra Latin fonts for the look of typed letters and old printed books (Google Fonts; OFL / Apache 2.0, both
allow commercial use).  -> recdata/fonts/<dir>/ + manifest lines (script = dir name).

    python -m recdata.fetch_fonts_extra OUT_DIR
"""
import argparse, json, os, socket, subprocess, urllib.request
from concurrent.futures import ThreadPoolExecutor
RAW = "https://raw.githubusercontent.com/google/fonts/main/"
SETS = {
    "LatT": ["specialelite", "courierprime", "cutivemono", "anonymouspro", "cousine", "novamono", "oxygenmono",
             "sharetechmono", "ptmono", "firamono", "overpassmono", "sourcecodepro", "xanhmono", "synemono", "ubuntumono"],
    "LatH": ["imfellenglish", "imfelldwpica", "imfellfrenchcanon", "imfelldoublepica", "imfellgreatprimer",
             "imfellenglishsc", "oldstandardtt", "librecaslontext", "sortsmillgoudy", "goudybookletter1911",
             "fanwoodtext", "linden hill".replace(" ", ""), "rosarivo", "cardo", "vollkorn", "neuton", "tinos",
             "gentiumbookplus", "alegreya", "crimsonpro", "prociono"],
}


def get(j):
    url, dst = j
    for k in range(3):
        try:
            if not os.path.exists(dst):
                urllib.request.urlretrieve(url, dst + ".part"); os.replace(dst + ".part", dst)
            return
        except Exception as e:  # noqa: BLE001
            print("retry", url[-50:], e, flush=True)


def main():
    ap = argparse.ArgumentParser(description="Fetch extra Latin fonts (typed / old-print looks) from Google Fonts")
    ap.add_argument("out", help="fonts folder (gets <dir>/ subfolders and manifest.jsonl lines)")
    out = ap.parse_args().out
    socket.setdefaulttimeout(60)
    t = json.loads(subprocess.run(["gh", "api", "repos/google/fonts/git/trees/main?recursive=1"], capture_output=True, text=True, check=True).stdout)
    files = {}
    for e in t["tree"]:
        p = e["path"]
        if e["type"] == "blob" and p.lower().endswith((".ttf", ".otf")) and p.split("/")[0] in ("ofl", "apache", "ufl"):
            files.setdefault(p.split("/")[1], []).append(p)
    man = open(os.path.join(out, "manifest.jsonl"), "a")
    jobs = []
    for d, fams in SETS.items():
        os.makedirs(os.path.join(out, d), exist_ok=True)
        for f in fams:
            fs = files.get(f, [])
            if not fs:
                print("missing", f); continue
            pick = [p for p in fs if "[" in p and "Italic" not in p][:1] or [p for p in fs if p.endswith(("-Regular.ttf", "Regular.ttf"))][:1]
            pick += [p for p in fs if p.endswith(("-Bold.ttf",)) and "[" not in pick[0] if pick][:1]
            pick += [p for p in fs if "Italic" in p and "Bold" not in p][:1]
            for p in pick:
                name = os.path.basename(p).replace("[", "_").replace("]", "_")
                dst = os.path.join(out, d, name)
                jobs.append((RAW + p, dst))
                man.write(json.dumps({"script": d, "family": f, "category": "extra", "licence": p.split("/")[0], "file": p, "path": dst}) + "\n")
                print(d, p, flush=True)
    man.close()
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(get, jobs))
    print("FONTSDONE", flush=True)


if __name__ == "__main__":
    main()
