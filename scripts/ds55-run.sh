#!/bin/bash
# scripts/ds55-run.sh <stem> — the MILE-55 diagnostic walk: the [106]
# fix LIVE + the IE-member boundary dumps at the weights-chain members
# (176 propagate-and-fuse, 182 fuse-activation-ops, 184 palletization,
# 185 mixed-precision, 193 dequantize-const) — the Layer-B bisect (the
# member where our chain leaves the reference's
# const[OC,IC,1,1]!quant(dim 0) -> Dequantize -> Convolution form).
set -euo pipefail
STEM=${1:?stem}
HERE=$(cd "$(dirname "$0")" && pwd)
ZEO=${ZEO:-$HERE/../target/release/zeolite}
ZEO=$(cd "$(dirname "$ZEO")" && pwd)/$(basename "$ZEO")

MODEL=$HOME/.cache/zeolite/deepseek-r1-1.5b-genai
OUT=$HOME/.cache/zeolite/refdump/ds-ie
IE_REF=$HERE/../docs/data/census/ds-ie-exit.txt
mkdir -p "$OUT"

export ZEOLITE_DSIE_NCE_CENSUS="$HERE/../docs/data/census/ds-nce-exit.txt"
export ZEOLITE_DSIE_SHAVE_CENSUS="$HERE/../docs/data/census/ds-shave-exit.txt"
export ZEOLITE_DSIE_DHW_CENSUS="$HERE/../docs/data/census/ds-dhw-entry.txt"
export ZEOLITE_DSIE_DHW_WALK=1
export ZEOLITE_DSIE_IE_IR_BT=176,182,184,185,193
export ZEOLITE_DSIE_IE_IR="$OUT/$STEM-ie"
rm -f "$OUT/$STEM-ie"*.ir

bash "$HERE/heavy-run.sh" 19G bash -c "
    ulimit -v 24000000
    cd '$OUT'
    exec '$ZEO' vpux-dsie '$MODEL/openvino_model.xml' '$MODEL/openvino_model.bin' '$IE_REF'
" >"$OUT/$STEM.log" 2>"$OUT/$STEM.err" || { echo "walk FAILED (see $OUT/$STEM.log)"; tail -5 "$OUT/$STEM.log"; exit 1; }
tail -3 "$OUT/$STEM.log"
