#!/bin/bash
# scripts/ds51-run.sh <stem> — the MILE-51 our-side LLM walk with the
# scheduler instruments: ZEOLITE_DS50_CE_TRACE (control-edge table),
# ZDEC13_SCHED_TRACE (the reference-shaped scheduler trace), and the
# full census/bufferize/backend env chain (the ds45-ours-fa-entry.sh
# pattern). Outputs under ~/.cache/zeolite/refdump/ds-ie/<stem>.*.
set -euo pipefail

STEM=${1:?stem}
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
export ZEOLITE_DS50_CE_TRACE=1
export ZDEC13_SCHED_TRACE="$OUT/$STEM-sched.trace"
[ -n "${DS51_KEEP:-}" ] || rm -f "$OUT/$STEM.blob" "$OUT/$STEM-sched.trace"

bash "$HERE/heavy-run.sh" ${DS51_HEAVY:-19G} bash -c "
    ulimit -v 24000000
    cd '$OUT'
    exec '$ZEO' vpux-dsie '$MODEL/openvino_model.xml' '$MODEL/openvino_model.bin' '$IE_REF'
" >"$OUT/$STEM.log" 2>"$OUT/$STEM.err" || { echo "walk FAILED (see $OUT/$STEM.log)"; tail -5 "$OUT/$STEM.log"; exit 1; }
tail -3 "$OUT/$STEM.log"
