#!/usr/bin/env bash
# OmniParseBench math suites only (olmo_arxiv_math, olmo_old_scans_math): predict, grade, and report the
# LaTeX-test pass rate per suite (tools/bench_math.py), optionally next to a graded reference run.
# usage: tools/run_math.sh MODELS OUT_DIR [REFERENCE_RUN_DIR]
#   env: PYTHON (default python), OPB (default opb), PROCS (default 8)
set -euo pipefail
[ $# -ge 2 ] || { sed -n '2,6p' "$0"; exit 2; }
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${PYTHON:-python}"; OPB="${OPB:-opb}"; PROCS="${PROCS:-8}"
models="$(realpath "$1")"; out="$(realpath -m "$2")"
rm -rf "$out"
(cd "$ROOT" && "$PYTHON" -m tools.run_opb "$models" "$out" --procs "$PROCS" --suites olmo_arxiv_math,olmo_old_scans_math) \
  > "$out.log" 2>&1 || { echo FAILED >> "$out.log"; exit 1; }
"$OPB" grade "$out" --unsupported > "$out.grade.json" 2>&1
(cd "$ROOT" && "$PYTHON" -m tools.bench_math "$out" ${3:+--reference "$(realpath "$3")"}) | tee -a "$out.log"
echo GRADED >> "$out.log"
