#!/bin/bash
# scripts/lfm-bracket.sh — THE LFM CAMPAIGN'S REFERENCE BOUNDARY BRACKET
# (round 12, the r10-ref-bracket.sh form pointed at the LFM2.5-1.2B
# genai export): the reference's own IR at the conv-family boundaries
# in ONE compile (IE_NPU_IR_PRINTING_FILTER = the alternation,
# ORDER=BEFORE_AFTER). The temporal-conv round's decisive sections:
#   ConvertNCEOpsTo4D        — BEFORE: the [8]-canonicalized conv form
#                              (GroupsToAttr's filter [2048,1,3] +
#                              groups=2048); AFTER: the
#                              ConvGeneralExpansion product
#                              ([1,2048,4,1] x [2048,1,3,1]).
#   ConvertPaddingsToFloorMode — BEFORE: the [130]-entry kernel form
#                              (k=[3,1], ksdp=2 — the guard that our
#                              rank-5 form broke); AFTER: the floor
#                              pads.
# Optional extra passes ride the FILTER env var; ORDER rides
# LFM_BRACKET_ORDER (default BEFORE_AFTER; the r17 convergence rounds
# use AFTER for the single-section final-state captures).
#
# usage: scripts/lfm-bracket.sh [stem]
set -euo pipefail

STEM=${1:-r12-bracket}
FILTER=${LFM_BRACKET_FILTER:-ConvertNCEOpsTo4D|ConvertPaddingsToFloorMode}
ORDER=${LFM_BRACKET_ORDER:-BEFORE_AFTER}

NPU_BIN=$HOME/.cache/zeolite/ov-src/bin/intel64/Release
OV_LIB=$NPU_BIN/lib
STAGE=$HOME/.cache/zeolite/refdump/stage
OUT=$HOME/.cache/zeolite/refdump/lfm
MODEL=$HOME/.cache/zeolite/lfm25-1.2b/genai
HERE=$(cd "$(dirname "$0")" && pwd)
ZEO=${ZEO:-$HERE/../target/release/zeolite}
[ -x "$ZEO" ] || { echo "build zeolite first"; exit 1; }
ZEO=$(cd "$(dirname "$ZEO")" && pwd)/$(basename "$ZEO")

mkdir -p "$STAGE" "$OUT"
for f in libopenvino_intel_npu_compiler_loader.so libopenvino_intel_npu_compiler.so; do
    [ -f "$NPU_BIN/$f" ] || { echo "missing $NPU_BIN/$f"; exit 1; }
    cp -u "$NPU_BIN/$f" "$STAGE/$f"
done

export LD_LIBRARY_PATH="$OV_LIB:$STAGE${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ZEOLITE_VCL_LIB="$STAGE/libopenvino_intel_npu_compiler_loader.so"
export IE_NPU_IR_PRINTING_FILTER="$FILTER"
export IE_NPU_IR_PRINTING_ORDER="$ORDER"
export IE_NPU_IR_PRINTING_LOCATION="$OUT/$STEM.ir"
rm -f "$OUT/$STEM.ir"

echo "=== lfm-genai: reference IR at [$FILTER] -> $STEM.ir"
bash "$HERE/mem-gate.sh" bash -c "
    ulimit -v 24000000
    cd '$OUT'
    timeout 5400 '$ZEO' vpux-golden '$MODEL/openvino_model.xml' '$MODEL/openvino_model.bin' \
        -o '$OUT/$STEM.probe.blob' --options ''
" >"$OUT/$STEM.log" 2>&1 || { echo "compile FAILED (see $OUT/$STEM.log)"; tail -5 "$OUT/$STEM.log"; exit 1; }
tail -1 "$OUT/$STEM.log"
if [ -s "$OUT/$STEM.ir" ]; then
    echo "  IR dump: $OUT/$STEM.ir ($(du -h "$OUT/$STEM.ir" | cut -f1), $(grep -ac 'IR Dump' "$OUT/$STEM.ir") sections)"
else
    echo "  NO IR DUMP PRODUCED"; exit 1
fi
