#!/bin/bash
# scripts/lfm-oc-probe.sh — THE LFM CAMPAIGN'S ROUND-15 REFERENCE PROBE for
# VPUIP.OptimizeCopies (the BT-14 stop's own boundary): ONE reference
# compile carrying BOTH instruments:
#
#   (a) the IR bracket — IE_NPU_IR_PRINTING_FILTER=OptimizeCopies,
#       ORDER=BEFORE_AFTER: the pass's entry/exit state (the CMX2CMX
#       copies that survive vs the ones the pass removes).
#   (b) the LOG_TRACE oracle — IE_NPU_LOG_FILTER=optimize-copies (the
#       pass logger name = Base::getArgumentName(), optimize_copies.cpp:
#       3952): the CMXToCMXCopy arm's own trace lines — "CMX Demand:
#       {getRequiredCMXSize} -> {required}" per copy-user
#       (optimize_copies.cpp:1037-1039) and "isInputCompatible={0}"
#       (:1066) — THE PIN SOURCE for the SubView-input CMX-OOM check's
#       arithmetic (getRequiredCMXSize + returnNonViewLikeType +
#       getTotalCMXSize, the round-15 translation's ground truth).
#
# mem-gated, ulimit -v 24000000, timeout 5400, everything under
# ~/.cache/zeolite/refdump/lfm/ (never /tmp).
#
# usage: scripts/lfm-oc-probe.sh [stem]
set -euo pipefail

STEM=${1:-r15-oc-probe}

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
# one pattern per probe (the multi-alternation regex produced an empty
# file on this developer build — llvm::Regex::match is a SEARCH over the
# pass name; the r13 protocol)
export IE_NPU_IR_PRINTING_FILTER="${IR_FILTER:-OptimizeCopies}"
export IE_NPU_IR_PRINTING_ORDER=BEFORE_AFTER
export IE_NPU_IR_PRINTING_LOCATION="$OUT/$STEM.ir"
rm -f "$OUT/$STEM.ir"
# the LOG_TRACE oracle (the zdec13 method): the pass logger only
export IE_NPU_LOG_FILTER="${LOG_FILTER:-optimize-copies}"
OPTS='LOG_LEVEL="LOG_TRACE" --config LOG_LEVEL="LOG_TRACE"'

echo "=== lfm-genai: LOG_TRACE(optimize-copies) + IR BEFORE/AFTER OptimizeCopies -> $STEM"
bash "$HERE/mem-gate.sh" bash -c '
    ulimit -v 24000000
    cd '"$OUT"'
    timeout 5400 "$0" vpux-golden "$1" "$2" -o '"$STEM"'.probe.blob --options "$3"
' "$ZEO" "$MODEL/openvino_model.xml" "$MODEL/openvino_model.bin" "$OPTS" >"$OUT/$STEM.log" 2>&1 || { echo "compile FAILED (see $OUT/$STEM.log)"; tail -5 "$OUT/$STEM.log"; exit 1; }
tail -1 "$OUT/$STEM.log"
if [ -s "$OUT/$STEM.ir" ]; then
    echo "  IR dump: $OUT/$STEM.ir ($(du -h "$OUT/$STEM.ir" | cut -f1), $(grep -ac 'IR Dump' "$OUT/$STEM.ir") sections)"
else
    echo "  NO IR DUMP PRODUCED"
fi
echo "the trace is in $OUT/$STEM.log; grep 'CMX Demand\|isInputCompatible\|CMX2CMXCopy' for the pins"
