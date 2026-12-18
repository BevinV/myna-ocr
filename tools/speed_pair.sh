#!/usr/bin/env bash
# Throughput measurement on an otherwise idle machine: a full benchmark run of myna_ocr (tools/run_full.sh),
# then, optionally, a reference command under the same conditions, with the load average logged around each.
# usage: tools/speed_pair.sh MODELS OUT_DIR [-- REFERENCE_COMMAND ...]
#   -> OUT_DIR.speed.log (uptime before / between / after; per-page times are in OUT_DIR/pages.jsonl)
set -euo pipefail
[ $# -ge 2 ] || { sed -n '2,5p' "$0"; exit 2; }
HERE="$(cd "$(dirname "$0")" && pwd)"
models="$1"; out="$(realpath -m "$2")"; shift 2
[ "${1:-}" = "--" ] && shift
log="$out.speed.log"
uptime > "$log"
bash "$HERE/run_full.sh" "$models" "$out"
uptime >> "$log"
if [ $# -gt 0 ]; then
  "$@" >> "$log" 2>&1 || echo "reference command FAILED" >> "$log"
  uptime >> "$log"
fi
echo SPEEDDONE >> "$log"
