#!/bin/bash
# scripts/ds48-ours-sched-trace.sh — MILE-48: OUR scheduler trace on the
# DeepSeek LLM walk (ZDEC13_SCHED_TRACE mirrors the reference's
# feasible-memory-scheduler-allocator LOG_TRACE), for the member-for-
# member diff against the reference's own ds36-ref-sched2.log.
# Protocol: heavy-run 19G (the walk peaks ~17.3 GB), trace under
# ~/.cache/zeolite/refdump/ds-ie/ (never /tmp).
set -euo pipefail

STEM=${1:-ds48-ours-sched}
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
export ZEOLITE_DS46_SC_DEBUG=1
export ZDEC13_SCHED_TRACE="$OUT/$STEM-sched.trace"
rm -f "$OUT/$STEM.blob" "$OUT/$STEM-fa-entry.tsv" "$OUT/$STEM-sched.trace"

bash "$HERE/heavy-run.sh" ${DS45_HEAVY:-19G} bash -c "
    ulimit -v 24000000
    cd '$OUT'
    exec '$ZEO' vpux-dsie '$MODEL/openvino_model.xml' '$MODEL/openvino_model.bin' '$IE_REF'
" >"$OUT/$STEM.log" 2>&1 || { echo "walk FAILED (see $OUT/$STEM.log)"; tail -5 "$OUT/$STEM.log"; exit 1; }
tail -2 "$OUT/$STEM.log"
wc -l "$OUT/$STEM-fa-entry.tsv" "$OUT/$STEM-sched.trace"
