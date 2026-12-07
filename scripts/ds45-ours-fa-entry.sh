#!/bin/bash
# scripts/ds45-ours-fa-entry.sh — the MILE-36 OUR-side FA-entry dump:
# the DeepSeek genai walk with ZEOLITE_DSIE_BACKEND_DUMP_BT=41 (the
# exec table after CalculateAsyncRegionCycleCost — index, executor
# kind, cycleCost, loc), the guard surface for the pinned LLM VPUNN
# cost vector vs the reference's own ds36-fa-before.ir.
#
# Protocol: heavy-run 16G, ulimit -v 24000000, dump under
# ~/.cache/zeolite/refdump/ds-ie/ (never /tmp).
set -euo pipefail

STEM=${1:-ds45-ours-fa}
HERE=$(cd "$(dirname "$0")" && pwd)
ZEO=${ZEO:-$HERE/../target/release/zeolite}
[ -x "$ZEO" ] || { echo "build zeolite first (cargo build --release)"; exit 1; }
ZEO=$(cd "$(dirname "$ZEO")" && pwd)/$(basename "$ZEO")

MODEL=$HOME/.cache/zeolite/deepseek-r1-1.5b-genai
OUT=$HOME/.cache/zeolite/refdump/ds-ie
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
rm -f "$OUT/$STEM.blob" "$OUT/$STEM-fa-entry.tsv"

bash "$HERE/heavy-run.sh" ${DS45_HEAVY:-16G} bash -c "
    ulimit -v 24000000
    cd '$OUT'
    exec '$ZEO' vpux-dsie '$MODEL/openvino_model.xml' '$MODEL/openvino_model.bin' '$IE_REF'
" >"$OUT/$STEM.log" 2>&1 || { echo "walk FAILED (see $OUT/$STEM.log)"; tail -5 "$OUT/$STEM.log"; exit 1; }
tail -2 "$OUT/$STEM.log"
wc -l "$OUT/$STEM-fa-entry.tsv"
