#!/bin/bash
# ds-ie-census.sh — derive + commit the IE-exit census of the DeepSeek
# genai graph from the 692 MB reference dump (the mile-3 gate target),
# under the mem-gate (the parse is a gated process — 692 MB file).
set -euo pipefail
HERE=$(dirname "$0")
DUMP=~/.cache/zeolite/refdump/ds-ie/deepseek-genai.ConvertIEToVPUNCE.BEFORE.ir
OUT=$HERE/../docs/data/census/ds-ie-exit.txt

[ -f "$DUMP" ] || { echo "missing $DUMP (the mile-2 capture)"; exit 1; }
bash "$HERE/mem-gate.sh" python3 "$HERE/ds-ie-census.py" "$DUMP" > "$OUT"
echo "wrote $OUT:"
cat "$OUT"
