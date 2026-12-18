"""Text for recognizer training lines: FinePDFs (HuggingFaceFW/finepdfs, ODC-By 1.0) documents per
language, read a row group at a time over HTTP (no whole-shard downloads).

OmniParseBench is kept out: every string in its gold tests (all suites) is cut into 24-character
shingles (NFC, whitespace removed, lower case); a document sharing any shingle sampled every 4
characters (so any common run of >= 27 characters is found) is dropped.  (16-character shingles
dropped ~40% of documents on common phrases such as a country's official name.)

    python -m recdata.fetch_text OUT_DIR [--langs cmn_Hani,tha_Thai,...] [--docs 1000] [--max_chars 12000000]
-> OUT_DIR/<lang>.jsonl.gz (id, url, extractor, text), OUT_DIR/<lang>.log
"""
import argparse
import glob
import gzip
import json
import os
import sys
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor

LANGS = ("cmn_Hani,jpn_Jpan,kor_Hang,tha_Thai,heb_Hebr,hye_Armn,kan_Knda,lao_Laoo,tam_Taml,amh_Ethi,tir_Ethi,"
         "mal_Mlym,tel_Telu,hin_Deva,mar_Deva,npi_Deva,kat_Geor,guj_Gujr,khm_Khmr,pan_Guru,arb_Arab,fas_Arab,"
         "urd_Arab,ory_Orya,ben_Beng,asm_Beng,sin_Sinh,mya_Mymr")
SH = 24
STRIDE = 4
_HF_HUB = os.environ.get("HF_HUB_CACHE") or os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
# the benchmark's gold files: $MYNA_BENCH_GOLD (a glob), else the Hugging Face cache of the benchmark dataset
GOLD = os.environ.get("MYNA_BENCH_GOLD") or os.path.join(_HF_HUB, "datasets--datalab-to--omni_parse_bench/snapshots/*/gold/*.json")


def norm(s: str) -> str:
    return "".join(unicodedata.normalize("NFC", s).split()).lower()


def gold_shingles() -> set:
    out = set()

    def walk(x):
        if isinstance(x, str):
            t = norm(x)
            for i in range(len(t) - SH + 1):
                out.add(hash(t[i:i + SH]))
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    files = glob.glob(GOLD)
    if not files:
        raise FileNotFoundError(f"no benchmark gold files at {GOLD} (set MYNA_BENCH_GOLD): decontamination needs them")
    for f in files:
        for t in json.load(open(f)).get("tests", []):
            walk(t.get("args", {}))
    print(f"gold: {len(files)} pages, {len(out)} shingles", flush=True)
    return out


def hits(text: str, sh: set) -> bool:
    t = norm(text)
    return any(hash(t[i:i + SH]) in sh for i in range(0, len(t) - SH + 1, STRIDE))


def fetch(lang, out_dir, sh, n_docs, max_chars):
    from huggingface_hub import HfFileSystem
    import pyarrow.parquet as pq
    fs = HfFileSystem()
    files = sorted(fs.glob(f"datasets/HuggingFaceFW/finepdfs/data/{lang}/train/*.parquet"))
    log = open(os.path.join(out_dir, f"{lang}.log"), "w")
    kept = dropped = chars = 0
    t0 = time.time()
    with gzip.open(os.path.join(out_dir, f"{lang}.jsonl.gz.part"), "wt") as g:
        for path in files:
            pf = pq.ParquetFile(fs.open(path, "rb"))
            for rg in range(pf.num_row_groups):
                tb = pf.read_row_group(rg, columns=["id", "url", "extractor", "text"])
                for r in tb.to_pylist():
                    if hits(r["text"], sh):
                        dropped += 1
                        continue
                    g.write(json.dumps(r, ensure_ascii=False) + "\n")
                    kept += 1
                    chars += len(r["text"])
                    if kept >= n_docs or chars >= max_chars:
                        break
                if kept >= n_docs or chars >= max_chars:
                    break
            if kept >= n_docs or chars >= max_chars:
                break
    os.replace(os.path.join(out_dir, f"{lang}.jsonl.gz.part"), os.path.join(out_dir, f"{lang}.jsonl.gz"))
    msg = f"{lang}: kept {kept} docs, {chars} chars, dropped {dropped} (benchmark overlap), {time.time() - t0:.0f}s"
    log.write(msg + "\n")
    print(msg, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--langs", default=LANGS)
    ap.add_argument("--docs", type=int, default=1000)
    ap.add_argument("--max_chars", type=int, default=12_000_000)
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sh = gold_shingles()
    langs = [l for l in a.langs.split(",") if not os.path.exists(os.path.join(a.out, f"{l}.jsonl.gz"))]
    with ThreadPoolExecutor(a.threads) as ex:
        futs = [ex.submit(fetch, l, a.out, sh, a.docs, a.max_chars) for l in langs]
        for f in futs:
            try:
                f.result()
            except Exception as e:  # noqa: BLE001
                print("FAILED", type(e).__name__, e, file=sys.stderr, flush=True)
    print("FETCHDONE", flush=True)


if __name__ == "__main__":
    main()
