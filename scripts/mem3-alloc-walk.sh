#!/bin/bash
# scripts/mem3-alloc-walk.sh — STAGE51-MEM3 (phase 1): THE PROFILED LLM
# WALK — the allocation-profile measurement over the DeepSeek genai entry
# (the same walk shape as ds45-ours-fa-entry.sh / the evening runbook, so
# the peak is comparable with the mile-46 numbers: pre 3.2 / DHW 11.7 /
# BE 17.3 GB). Adds the phase-1 instruments:
#   ZEOLITE_ALLOC_PROFILE=1   (per-member summaries + the walk-end FULL
#                              site table — the peak's callsite table)
#   ZEOLITE_DSIE_IR_CENSUS=1  (the arena's structural mass table)
#   ZEOLITE_DSIE_CONST_BYTES=1 (the existing lever-5 fork instrument)
# Heavy: 19G under the mem-gate, sequential, nothing else on the box.
# The blob must land 1530471000 B (the mile-48 pin) — byte-neutrality of
# the instruments.
set -euo pipefail
STEM=${1:-mem3-alloc1}
HERE=$(cd "$(dirname "$0")" && pwd)
ZEO=${ZEO:-$HERE/../target/release/zeolite}
[ -x "$ZEO" ] || { echo "build zeolite first (cargo build --release)"; exit 1; }
ZEO=$(cd "$(dirname "$ZEO")" && pwd)/$(basename "$ZEO")

MODEL=$HOME/.cache/zeolite/deepseek-r1-1.5b-genai
OUT=$HOME/.cache/zeolite/refdump/mem3
IE_REF=$HERE/../docs/data/census/ds-ie-exit.txt
mkdir -p "$OUT"

export ZEOLITE_DSIE_NCE_CENSUS="$HERE/../docs/data/census/ds-nce-exit.txt"
export ZEOLITE_DSIE_SHAVE_CENSUS="$HERE/../docs/data/census/ds-shave-exit.txt"
export ZEOLITE_DSIE_DHW_CENSUS="$HERE/../docs/data/census/ds-dhw-entry.txt"
export ZEOLITE_DSIE_DHW_WALK=1
export ZEOLITE_DSIE_DHW_EXIT_CENSUS="$HERE/../docs/data/census/ds26-dhw-exit.txt"
export ZEOLITE_DSIE_BUFFERIZE=1
export ZEOLITE_DSIE_BUFFERIZE_EXIT_CENSUS="$HERE/../docs/data/census/ds27-bufferize-exit.txt"
export ZEOLITE_DSIE_BACKEND=1
export ZEOLITE_DSIE_BLOB="$OUT/$STEM.blob"
export ZEOLITE_DSIE_BACKEND_DUMP_BT=41
export ZEOLITE_DSIE_BACKEND_DUMP="$OUT/$STEM-fa-entry.tsv"
export ZEOLITE_ALLOC_PROFILE=${ZEOLITE_ALLOC_PROFILE:-1}
export ZEOLITE_DSIE_IR_CENSUS=1
export ZEOLITE_DSIE_CONST_BYTES=1
rm -f "$OUT/$STEM.blob" "$OUT/$STEM-fa-entry.tsv"

bash "$HERE/heavy-run.sh" ${MEM3_HEAVY:-19G} bash -c "
    ulimit -v 24000000
    cd '$OUT'
    exec '$ZEO' vpux-dsie '$MODEL/openvino_model.xml' '$MODEL/openvino_model.bin' '$IE_REF'
" >"$OUT/$STEM.log" 2>&1 || { echo "walk FAILED (see $OUT/$STEM.log)"; tail -5 "$OUT/$STEM.log"; exit 1; }
tail -2 "$OUT/$STEM.log"
stat -c '%s bytes (expect 1530471000)' "$OUT/$STEM.blob"
echo "log: $OUT/$STEM.log"
echo "attribution: python3 $HERE/mem3-alloc-attr.py $OUT/$STEM.log"
