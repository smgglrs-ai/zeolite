#!/bin/bash
# ds-ie-census.sh — derive + commit a boundary census of the DeepSeek
# genai graph from a reference dump (the mem-gate wrapper — a
# multi-hundred-MB parse is a gated process).
#
# usage: ds-ie-census.sh [dump] [out]
#   defaults: the mile-3 IE-exit capture (the 692 MB
#   ConvertIEToVPUNCE.BEFORE dump -> docs/data/census/ds-ie-exit.txt);
#   the mile-20 NCE-exit capture:
#     ds-ie-census.sh \
#       ~/.cache/zeolite/refdump/ds-ie/ds20-nce-after.ir \
#       docs/data/census/ds-nce-exit.txt
set -euo pipefail
HERE=$(dirname "$0")
DUMP=${1:-~/.cache/zeolite/refdump/ds-ie/deepseek-genai.ConvertIEToVPUNCE.BEFORE.ir}
OUT=${2:-$HERE/../docs/data/census/ds-ie-exit.txt}

[ -f "$DUMP" ] || { echo "missing $DUMP (the capture)"; exit 1; }
bash "$HERE/mem-gate.sh" python3 "$HERE/ds-ie-census.py" "$DUMP" > "$OUT"
echo "wrote $OUT:"
cat "$OUT"
