"""LaTeX-test pass rate on the OmniParseBench math suites for a graded run, optionally next to a graded
reference run (any other system's run graded the same way).

    python -m tools.bench_math RUN_DIR [--reference REF_RUN_DIR] [--gold GOLD_DIR]
RUN_DIR / REF_RUN_DIR: graded runs (scores.jsonl from `opb grade`).  GOLD_DIR: the benchmark's gold folder
(default: $MYNA_BENCH_GOLD's folder, else the Hugging Face cache of the benchmark dataset).
"""
import argparse
import collections
import glob
import json
import os

SUITES = ("olmo_arxiv_math", "olmo_old_scans_math")


def default_gold() -> str:
    if os.environ.get("MYNA_BENCH_GOLD"):
        return os.path.dirname(os.environ["MYNA_BENCH_GOLD"])
    hub = os.environ.get("HF_HUB_CACHE") or os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
    found = glob.glob(os.path.join(hub, "datasets--datalab-to--omni_parse_bench/snapshots/*/gold"))
    if not found:
        raise SystemExit("benchmark gold not found: pass --gold or set MYNA_BENCH_GOLD")
    return found[0]


def scores(run: str) -> dict:
    return {d["test_id"]: d for d in map(json.loads, open(os.path.join(run, "scores.jsonl")))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--reference", default=""); ap.add_argument("--gold", default="")
    a = ap.parse_args()
    latex = set()
    for f in glob.glob(os.path.join(a.gold or default_gold(), "*.json")):
        for t in json.load(open(f))["tests"]:
            if "latex" in t["args"].get("content", {}):
                latex.add(t["id"])
    run = scores(a.run)
    ref = scores(a.reference) if a.reference else {}
    stat = collections.defaultdict(lambda: [0, 0, 0])
    why = collections.Counter()
    for k, d in run.items():
        if d["suite"] not in SUITES:
            continue
        e = stat[("latex" if k in latex else d["test_type"], d["suite"])]
        e[0] += 1
        e[1] += d["result"] == "pass"
        e[2] += k in ref and ref[k]["result"] == "pass"
        if k in latex and d["result"] != "pass":
            why[d.get("why", "")[:45]] += 1
    for (kind, suite), (n, ok, ok_ref) in sorted(stat.items()):
        line = f"{kind:12s} {suite:22s} n={n:5d} pass {100 * ok / n:5.1f}"
        if ref:
            line += f"  reference {100 * ok_ref / n:5.1f}"
        print(line)
    print("most common LaTeX failure reasons:", why.most_common(6))


if __name__ == "__main__":
    main()
