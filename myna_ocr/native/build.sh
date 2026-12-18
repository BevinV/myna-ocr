#!/bin/bash
# Build the optional native helpers next to this script:
#   libpdfchars.so  pdfium text-page reader (pdfpage.py), linked against the libpdfium.so that pypdfium2 ships
#   libdrawn.so     drawn-glyph test (pdfpage.py)
#   liblexbeam.so   lexicon CTC scoring (lexicon.py)
#   libwgnb.so      WordGraph neighbours (wordgraph.py)
#   libinkmap.so    line-crop ink map and page histogram (crop.py, detect.py)
#   libwgclust.so   WordGraph agglomerative clustering (wordgraph.py)
# Every library has a pure-Python fallback with identical results; MYNA_NO_NATIVE=1 forces it.
# -ffp-contract=off keeps the floating point bit-identical to the Python code (no fused multiply-add).
# PYTHON selects the interpreter whose pypdfium2 to link against (default: python3).
set -euo pipefail
# resolved before changing directory, so a relative PYTHON (e.g. .venv/bin/python) works
PDFIUM_DIR=$("${PYTHON:-python3}" -c "import os, pypdfium2_raw; print(os.path.dirname(pypdfium2_raw.__file__))")
cd "$(dirname "$0")"

CC=${CC:-gcc}
CFLAGS="-O2 -fPIC -shared -ffp-contract=off -Wall"

$CC $CFLAGS pdfchars.c -o libpdfchars.so -L"$PDFIUM_DIR" -l:libpdfium.so -Wl,-rpath,"$PDFIUM_DIR"
$CC $CFLAGS drawn.c -o libdrawn.so -lm
$CC $CFLAGS lexbeam.c -o liblexbeam.so -lm
$CC $CFLAGS inkmap.c -o libinkmap.so -lm
$CC $CFLAGS wgclust.c -o libwgclust.so -lm
$CC $CFLAGS wgnb.c -o libwgnb.so -lm
$CC $CFLAGS -fno-math-errno straighten.c -o libstraighten.so -lm   # crop.strip_ink (fused line crop, 11-30)
$CC $CFLAGS tlclust.c -o libtlclust.so -lm      # textlines.segments clustering (19y)
$CC $CFLAGS tlwords.c -o libtlwords.so -lm      # textlines.words boundaries (20a)
$CC $CFLAGS gtnb.c -o libgtnb.so -lm            # glyphtree neighbours (20d)
$CC $CFLAGS -fno-math-errno detdec.c -o libdetdec.so -lm   # detect.decode body (20g)
$CC $CFLAGS wggap.c -o libwggap.so              # wordgraph._widest_gap (20h)
$CC $CFLAGS wgrule.c -o libwgrule.so            # wordgraph.rule_edges counts (20j)
echo "built every native helper: libpdfchars.so libdrawn.so liblexbeam.so libwgnb.so libinkmap libwgclust libstraighten libtlclust libtlwords libgtnb libdetdec libwggap libwgrule (pdfium from $PDFIUM_DIR)"
