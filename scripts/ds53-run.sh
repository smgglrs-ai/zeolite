#!/bin/bash
# scripts/ds53-run.sh <stem> — the MILE-53 our-side LLM walk: the
# ds51-run instrument set (ce/sched traces, the full census/bufferize/
# backend env chain, the blob) PLUS the const-order instruments:
#   ZEOLITE_DSIE_TRACE_LOC=<a,b>  — the per-member walk-order trace of
#                                   the comma-listed loc substrings (the
#                                   const-order bisect: when do the two
#                                   swapped consts flip their walk order)
#   ZEOLITE_DEBUG_CONSTORDER=2    — the RAW final-block op sequence at
#                                   emit time (the folder-sim input)
#   ZEOLITE_DEBUG_CMX=1           — the per-const slot manifest (the
#                                   q11-const-placement-map input)
#   the BT41 FA-entry table + the BT49 IR dump (the dmaCount==1 chain
#   verification against the reference's own CAT-entry dump)
# Outputs under ~/.cache/zeolite/refdump/ds-ie/<stem>.*.
set -euo pipefail

STEM=${1:?stem}
TRACE=${2:-scales_f16,fq_weights_0}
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
export ZEOLITE_DSIE_BACKEND_DUMP_BT=41
export ZEOLITE_DSIE_BACKEND_DUMP="$OUT/$STEM-fa-entry.tsv"
export ZEOLITE_DSIE_BACKEND_IR_BT=49
export ZEOLITE_DSIE_BACKEND_IR="$OUT/$STEM-bt49.ir"
export ZEOLITE_DSIE_TRACE_LOC="$TRACE"
export ZEOLITE_DEBUG_CONSTORDER=2
export ZEOLITE_DEBUG_CMX=1
[ -n "${DS53_KEEP:-}" ] || rm -f "$OUT/$STEM.blob" "$OUT/$STEM-sched.trace" \
    "$OUT/$STEM-fa-entry.tsv" "$OUT/$STEM-bt49.ir"

bash "$HERE/heavy-run.sh" ${DS53_HEAVY:-19G} bash -c "
    ulimit -v 24000000
    cd '$OUT'
    exec '$ZEO' vpux-dsie '$MODEL/openvino_model.xml' '$MODEL/openvino_model.bin' '$IE_REF'
" >"$OUT/$STEM.log" 2>"$OUT/$STEM.err" || { echo "walk FAILED (see $OUT/$STEM.log)"; tail -5 "$OUT/$STEM.log"; exit 1; }
tail -3 "$OUT/$STEM.log"
wc -l "$OUT/$STEM-fa-entry.tsv"
