"""Math corpus from Common Pile v0.1 arXiv papers (only papers released under CC BY, CC BY-SA, CC0 or
public domain, enforced per paper by licence_ok; LaTeXML -> text, math kept as LaTeX between $...$).

Per paper (skipping the arXiv ids OmniParseBench pages come from, opb_arxiv_ids.txt):
  formulas   every $...$ span that KaTeX renders, 1..MAX_LEN characters, de-duplicated across the corpus;
             dropped when it renders to the same symbols as any OmniParseBench test equation (leak guard)
  paragraphs text paragraphs (blank-line separated) of PARA_MIN..PARA_MAX characters holding 1..12 math
             spans that all render, for typesetting running text with inline math

    python -m mathdata.corpus SHARD.jsonl.gz [...] --out DIR [--opb_gold GOLD_DIR]
-> DIR/formulas.jsonl {"tex", "paper", "license"}, DIR/paragraphs.jsonl {"parts": [[is_math, str]...], ...}
"""
import argparse
import gzip
import json
import re
from pathlib import Path

from mathdata.katexpy import KaTeX

MAX_LEN = 400
PARA_MIN, PARA_MAX = 150, 1500
SPAN = re.compile(r"(?<![\\$])\$([^$\n]+?)\$(?!\$)")
JUNK = ("\\ignorespaces", "\\\\{", "\\\\}")
# licences a paper may carry to be used (Common Pile's arXiv metadata gives the licence URL)
OPEN_LICENCES = ("creativecommons.org/licenses/by/", "creativecommons.org/licenses/by-sa/",
                 "creativecommons.org/publicdomain/zero/", "creativecommons.org/publicdomain/mark/")


def licence_ok(lic: str) -> bool:
    """CC BY, CC BY-SA, CC0 or public-domain mark; anything else (NC, ND, arXiv's own licence, none) is refused."""
    return any(u in (lic or "") for u in OPEN_LICENCES)


def clean(tex: str) -> str | None:
    t = tex.strip()
    for j in JUNK[:1]:
        t = t.replace(j, "")
    t = t.strip()
    if not t or len(t) > MAX_LEN or any(j in t for j in JUNK[1:]):
        return None
    return t


def leak_symbols(gold_dir: str | None) -> set:
    if not gold_dir:
        return set()
    from omni_parse_bench.equations import symbols  # the benchmark's own renderer, used only to exclude
    out = set()
    for f in Path(gold_dir).glob("*.json"):
        for t in json.load(open(f))["tests"]:
            c = t["args"].get("content", {})
            if "latex" in c:
                s = symbols(c["latex"], True)
                if s:
                    out.add(s)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shards", nargs="+"); ap.add_argument("--out", required=True)
    ap.add_argument("--opb_gold", default=""); ap.add_argument("--max_papers", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    skip = {l.strip() for l in open(Path(__file__).parent / "opb_arxiv_ids.txt") if l.strip()}
    leaks = leak_symbols(a.opb_gold)
    if leaks:
        from omni_parse_bench.equations import symbols
    print(f"{len(skip)} OPB arXiv ids excluded, {len(leaks)} OPB test equations guarded", flush=True)
    kx = KaTeX()
    ok_cache: dict[str, bool] = {}

    def renders(t: str) -> bool:
        if t not in ok_cache:
            good = kx.mathml(t) is not None
            if good and leaks and symbols(t, True) in leaks:
                good = False
                n["leak"] += 1
            ok_cache[t] = good
        return ok_cache[t]

    n = {"papers": 0, "skipped": 0, "licence": 0, "formulas": 0, "paragraphs": 0, "bad": 0, "leak": 0}
    seen: set[str] = set()
    with open(out / "formulas.jsonl", "w") as ff, open(out / "paragraphs.jsonl", "w") as fp:
        for sh in a.shards:
            for line in gzip.open(sh, "rt", encoding="utf-8"):
                d = json.loads(line)
                url = d.get("metadata", {}).get("url", "")
                pid = re.sub(r"v\d+$", "", url.rsplit("/abs/", 1)[-1])
                if pid in skip:
                    n["skipped"] += 1
                    continue
                lic = d.get("metadata", {}).get("license", "")
                if not licence_ok(lic):
                    n["licence"] += 1
                    continue
                n["papers"] += 1
                text = d["text"]
                for m in SPAN.finditer(text):
                    t = clean(m[1])
                    if t is None or t in seen:
                        continue
                    seen.add(t)
                    if renders(t):
                        assert licence_ok(lic), lic
                        ff.write(json.dumps({"tex": t, "paper": pid, "license": lic}, ensure_ascii=False) + "\n")
                        n["formulas"] += 1
                    else:
                        n["bad"] += 1
                for para in re.split(r"\n\s*\n", text):
                    para = " ".join(para.split())
                    if not (PARA_MIN <= len(para) <= PARA_MAX):
                        continue
                    parts, pos, good, k = [], 0, True, 0
                    for m in SPAN.finditer(para):
                        t = clean(m[1])
                        if t is None or not renders(t):
                            good = False
                            break
                        if m.start() > pos:
                            parts.append([0, para[pos:m.start()]])
                        parts.append([1, t]); pos = m.end(); k += 1
                    if not good or not (1 <= k <= 12):
                        continue
                    if pos < len(para):
                        parts.append([0, para[pos:]])
                    assert licence_ok(lic), lic
                    fp.write(json.dumps({"parts": parts, "paper": pid, "license": lic}, ensure_ascii=False) + "\n")
                    n["paragraphs"] += 1
                if n["papers"] % 1000 == 0:
                    print(n, flush=True)
                if a.max_papers and n["papers"] >= a.max_papers:
                    break
    print("done", n, flush=True)


if __name__ == "__main__":
    main()
