#!/bin/bash
# scripts/ds35-ours-census.sh — the MILE-35 diagnosis run on OUR side: the
# full DeepSeek genai walk (the gate's own invocation shape) with the
# fuse/patch decline censuses + the per-const manifest ON, capturing
# the NCE.MatMul runtime-weights marshalling chains at PatchWeightsTable
# time (the patch-root0 census — the weights operands whose aliases-root
# is not a DeclareBuffer resolve base 0; the reference's own
# PatchWeightsTable-entry dump is ds35-pwt-before.ir).
#
# Protocol: heavy-run 16G (the 14.6-GB-RSS emission), ulimit -v 18000000,
# blob + manifest + log under ~/.cache/zeolite/refdump/ds-ie/ (never /tmp).
#
# usage: scripts/ds35-ours-census.sh ds35-ours
set -euo pipefail

STEM=$1
HERE=$(cd "$(dirname "$0")" && pwd)
ZEO=${ZEO:-$HERE/../target/release/zeolite}
[ -x "$ZEO" ] || { echo "build zeolite first (cargo build --release)"; exit 1; }
ZEO=$(cd "$(dirname "$ZEO")" && pwd)/$(basename "$ZEO")

MODEL=$HOME/.cache/zeolite/deepseek-r1-1.5b-genai
OUT=$HOME/.cache/zeolite/refdump/ds-ie
IE_REF=$HERE/../docs/data/census/ds-ie-exit.txt

mkdir -p "$OUT"

# the gate's own walk knobs (tests/ds_shave_exit_gate.rs, the second
# invocation) + the mile-35 censuses
export ZEOLITE_DSIE_NCE_CENSUS="$HERE/../docs/data/census/ds-nce-exit.txt"
export ZEOLITE_DSIE_SHAVE_CENSUS="$HERE/../docs/data/census/ds-shave-exit.txt"
export ZEOLITE_DSIE_DHW_CENSUS="$HERE/../docs/data/census/ds-dhw-entry.txt"
export ZEOLITE_DSIE_DHW_WALK=1
export ZEOLITE_DSIE_DHW_EXIT_CENSUS="$HERE/../docs/data/census/ds26-dhw-exit.txt"
export ZEOLITE_DSIE_BUFFERIZE=1
export ZEOLITE_DSIE_BUFFERIZE_EXIT_CENSUS="$HERE/../docs/data/census/ds27-bufferize-exit.txt"
export ZEOLITE_DSIE_BACKEND=1
export ZEOLITE_DSIE_BACKEND_CENSUS=14
export ZEOLITE_DSIE_BLOB="$OUT/$STEM.blob"
export ZEOLITE_CONST_MANIFEST="$OUT/$STEM-manifest.txt"
# the mile-35 censuses: the fuse/patch declines + the base-0 root class
export ZEOLITE_DEBUG_FUSE=1
export ZEOLITE_DEBUG_PATCH=1
rm -f "$OUT/$STEM.blob" "$OUT/$STEM-manifest.txt"

bash "$HERE/heavy-run.sh" 16G bash -c "
    ulimit -v 18000000
    cd '$OUT'
    exec '$ZEO' vpux-dsie '$MODEL/openvino_model.xml' '$MODEL/openvino_model.bin' '$IE_REF'
" >"$OUT/$STEM.log" 2>&1 || { echo "walk FAILED (see $OUT/$STEM.log)"; tail -5 "$OUT/$STEM.log"; exit 1; }
tail -3 "$OUT/$STEM.log"
echo "log at $OUT/$STEM.log, blob $OUT/$STEM.blob, manifest $OUT/$STEM-manifest.txt"
