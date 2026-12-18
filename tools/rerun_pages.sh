#!/usr/bin/env bash
# Re-run a list of OmniParseBench pages with the current code into a copy of a finished run, then grade it.
# usage: tools/rerun_pages.sh MODELS BASE_RUN_DIR NEW_RUN_DIR PAGE_LIST [ENV=VALUE ...]
#   BASE_RUN_DIR: a finished run (its predictions are copied, the listed pages replaced)
#   ENV=VALUE: environment settings for the re-run (e.g. MYNA_TAB_BR=0)
#   env: PYTHON (default python), OPB (default opb), PROCS (default 8)
set -euo pipefail
[ $# -ge 4 ] || { sed -n '2,7p' "$0"; exit 2; }
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${PYTHON:-python}"; OPB="${OPB:-opb}"; PROCS="${PROCS:-8}"
models="$(realpath "$1")"; base="$(realpath "$2")"; new="$(realpath -m "$3")"; list="$(realpath "$4")"; shift 4
for kv in "$@"; do export "$kv"; done
rm -rf "$new" "$new.part" && mkdir -p "$new"
cp -r "$base/predictions" "$new/" && { cp "$base/pages.jsonl" "$new/" 2>/dev/null || true; }
(cd "$ROOT" && "$PYTHON" -m tools.run_opb "$models" "$new.part" --procs "$PROCS" --pages "$list") > "$new.log" 2>&1
cp "$new.part"/predictions/*.json "$new/predictions/" && rm -rf "$new.part"
"$OPB" grade "$new" --unsupported > "$new.grade.json" 2>&1
echo GRADED >> "$new.log"
