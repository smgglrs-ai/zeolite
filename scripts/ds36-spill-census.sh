#!/bin/bash
# scripts/ds36-spill-census.sh — the MILE-36 diagnosis run: the full
# DeepSeek genai walk with the copyuse census + the FULL scheduler
# trace (ZDEC13_SCHED_TRACE) on, to pin the BT41->42 dw48x16 ndma
# 1->28 duplication (the FeasibleAllocation spill-eviction owner).
#
# Protocol: heavy-run 16G, ulimit -v 18000000, outputs under
# ~/.cache/zeolite/refdump/ds-ie/ (never /tmp).
#
# usage: scripts/ds36-spill-census.sh <stem>
set -euo pipefail

STEM=${1:-ds36-spill}
HERE=$(cd "$(dirname "$0")" && pwd)
ZEO=${ZEO:-$HERE/../target/release/zeolite}
[ -x "$ZEO" ] || { echo "build zeolite first (cargo build --release)"; exit 1; }
ZEO=$(cd "$(dirname "$ZEO")" && pwd)/$(basename "$ZEO")

MODEL=$HOME/.cache/zeolite/deepseek-r1-1.5b-genai
OUT=$HOME/.cache/zeolite/refdump/ds-ie
IE_REF=$HERE/../docs/data/census/ds-ie-exit.txt

mkdir -p "$OUT"

# the gate's own walk knobs (tests/ds_shave_exit_gate.rs, the second
# invocation)
export ZEOLITE_DSIE_NCE_CENSUS="$HERE/../docs/data/census/ds-nce-exit.txt"
export ZEOLITE_DSIE_SHAVE_CENSUS="$HERE/../docs/data/census/ds-shave-exit.txt"
export ZEOLITE_DSIE_DHW_CENSUS="$HERE/../docs/data/census/ds-dhw-entry.txt"
export ZEOLITE_DSIE_DHW_WALK=1
export ZEOLITE_DSIE_DHW_EXIT_CENSUS="$HERE/../docs/data/census/ds26-dhw-exit.txt"
export ZEOLITE_DSIE_BUFFERIZE=1
export ZEOLITE_DSIE_BUFFERIZE_EXIT_CENSUS="$HERE/../docs/data/census/ds27-bufferize-exit.txt"
export ZEOLITE_DSIE_BACKEND=1
export ZEOLITE_DSIE_BACKEND_CENSUS=42
export ZEOLITE_DSIE_BLOB="$OUT/$STEM.blob"
# the mile-36 instruments: the copyuse census + the full scheduler trace
export ZEOLITE_DEBUG_COPYUSE=1
export ZDEC13_SCHED_TRACE="$OUT/$STEM-sched.trace"
rm -f "$OUT/$STEM.blob" "$OUT/$STEM-sched.trace"

bash "$HERE/heavy-run.sh" 16G bash -c "
    ulimit -v 18000000
    cd '$OUT'
    exec '$ZEO' vpux-dsie '$MODEL/openvino_model.xml' '$MODEL/openvino_model.bin' '$IE_REF'
" >"$OUT/$STEM.log" 2>&1 || { echo "walk FAILED (see $OUT/$STEM.log)"; tail -5 "$OUT/$STEM.log"; exit 1; }
tail -3 "$OUT/$STEM.log"
echo "log at $OUT/$STEM.log, trace $OUT/$STEM-sched.trace"
