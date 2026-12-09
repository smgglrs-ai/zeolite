#!/usr/bin/env bash
# qg-walk.sh — the QWEN campaign's OUR-side full-chain walk + blob (round 1,
# docs/vpux-qwen-golden.md). The same walk knob set the DS runbook used
# (scripts/ds35-ours-census.sh — the gate's own invocation shape), pointed
# at the qwen genai export:
#
#   the IE walk (vpux-dsie) → the NCE stage (ConvertIEToVPUNCE) → the
#   SHAVE exit → the DHW leg → bufferize → the backend tail → THE BLOB
#   (ZEOLITE_DSIE_BLOB, under ~/.cache/zeolite/refdump/qwen/ — never
#   /tmp, the blob is 1.5 GB).
#
# The reference census files at the intermediate boundaries are EMPTY
# round-2 stubs (the dev-build boundary dumps for qwen are the round-2
# fill-ins — the walk's ref-diff prints all-ours until then; the diffs
# are informational, they do not gate the walk).
#
# Protocol: heavy-run 16G, one model at a time, mem-gated.
#
# usage: scripts/qg-walk.sh [stem]
set -euo pipefail

STEM=${1:-qwen-ours-r1}
HERE=$(cd "$(dirname "$0")" && pwd)
ZEO=${ZEO:-$HERE/../target/release/zeolite}
[ -x "$ZEO" ] || { echo "build zeolite first (cargo build --release)"; exit 1; }
ZEO=$(cd "$(dirname "$ZEO")" && pwd)/$(basename "$ZEO")

MODEL=$HOME/.cache/zeolite/qwen25-1.5b/genai
OUT=$HOME/.cache/zeolite/refdump/qwen
CEN=$OUT/census

export ZEOLITE_DSIE_NCE_CENSUS="$CEN/qwen-nce-exit.txt"
export ZEOLITE_DSIE_SHAVE_CENSUS="$CEN/qwen-shave-exit.txt"
export ZEOLITE_DSIE_DHW_CENSUS="$CEN/qwen-dhw-entry.txt"
export ZEOLITE_DSIE_DHW_WALK=1
export ZEOLITE_DSIE_DHW_EXIT_CENSUS="$CEN/qwen-dhw-exit.txt"
export ZEOLITE_DSIE_BUFFERIZE=1
export ZEOLITE_DSIE_BUFFERIZE_EXIT_CENSUS="$CEN/qwen-bufferize-exit.txt"
export ZEOLITE_DSIE_BACKEND=1
export ZEOLITE_DSIE_BACKEND_CENSUS=14
export ZEOLITE_DSIE_BLOB="$OUT/$STEM.blob"

bash "$HERE/heavy-run.sh" 19G "$ZEO" vpux-dsie \
    "$MODEL/openvino_model.xml" "$MODEL/openvino_model.bin" \
    >"$OUT/$STEM.log" 2>&1 || {
    echo "walk FAILED (see $OUT/$STEM.log)"; tail -5 "$OUT/$STEM.log"; exit 1
}
grep -E "STOP|FAILED|BACKEND tail COMPLETE|blob" "$OUT/$STEM.log" | tail -8 || true
echo "log at $OUT/$STEM.log, blob $OUT/$STEM.blob"
