#!/usr/bin/env bash
# Full OmniParseBench run for myna_ocr: predict every page, strip two private-use characters (U+E000, U+E001)
# from table HTML that the grader mishandles, then grade.
# usage: tools/run_full.sh MODELS OUT_DIR
#   env: PYTHON (default python), OPB (the benchmark's grader CLI, default opb), PROCS (default 8)
#   -> OUT_DIR/predictions/, OUT_DIR.log, OUT_DIR.grade.json
set -euo pipefail
[ $# -eq 2 ] || { sed -n '2,7p' "$0"; exit 2; }
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${PYTHON:-python}"; OPB="${OPB:-opb}"; PROCS="${PROCS:-8}"
models="$(realpath "$1")"; out="$(realpath -m "$2")"
rm -rf "$out"
(cd "$ROOT" && "$PYTHON" -m tools.run_opb "$models" "$out" --procs "$PROCS") > "$out.log" 2>&1 \
  || { echo FAILED >> "$out.log"; exit 1; }
"$PYTHON" - "$out" <<'PY'
import glob, json, sys
for f in glob.glob(f"{sys.argv[1]}/predictions/*.json"):
    p = json.load(open(f)); h = p.get("html") or ""
    if "" in h or "" in h:
        p["html"] = h.replace("", "").replace("", "")
        json.dump(p, open(f, "w"), ensure_ascii=False)
PY
"$OPB" grade "$out" --unsupported > "$out.grade.json" 2>&1
echo GRADED >> "$out.log"
