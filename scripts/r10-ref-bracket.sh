#!/bin/bash
# scripts/r10-ref-bracket.sh — MILE-56/round-10: the REFERENCE's own IR
# at every barrier-machinery boundary in ONE compile
# (IE_NPU_IR_PRINTING_FILTER = the alternation over the barrier-family
# pass names, ORDER=BEFORE_AFTER — the ds46-ref-ir.sh protocol, the
# ds51-probe1 112-section appended-stream form). The reference's
# post-CAT task->barrier binding at each boundary is the ground truth
# the our-side BT dumps are diffed against (root 2's first-divergence
# localization).
set -euo pipefail

STEM=${1:?stem}
FILTER='ConvertAsyncOpsToTasks|SplitControlGraph|BarrierOptimization|SimplifySchedule|AddSwKernelInstructionPrefetch|InsertBarrierToMarkTheEndOfDescriptorGroup|AddPlaceholderFetchDMAsPWLM|AddFinalBarrier|AddStartBarrier|WlmSplitGraphToPages|WlmLegalizeSplitGraphToPages|DMAOutOfOrderOptimization|AssignPhysicalBarriers|OptimizeBarriersSlotsUsage|FindWlmEnqueueBarrierWithPages'

NPU_BIN=$HOME/.cache/zeolite/ov-src/bin/intel64/Release
OV_LIB=$NPU_BIN/lib
STAGE=$HOME/.cache/zeolite/refdump/stage
OUT=$HOME/.cache/zeolite/refdump/ds-ie
MODEL=$HOME/.cache/zeolite/deepseek-r1-1.5b-genai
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
export IE_NPU_IR_PRINTING_ORDER=BEFORE_AFTER
export IE_NPU_IR_PRINTING_LOCATION="$OUT/$STEM-barriers.ir"
rm -f "$OUT/$STEM-barriers.ir"

echo "=== genai: reference IR at the barrier boundaries -> $STEM-barriers.ir"
bash "$HERE/mem-gate.sh" bash -c "
    ulimit -v 24000000
    cd '$OUT'
    timeout 5400 '$ZEO' vpux-golden '$MODEL/openvino_model.xml' '$MODEL/openvino_model.bin' \
        -o '$OUT/$STEM.probe.blob' --options ''
" >"$OUT/$STEM.log" 2>&1 || { echo "compile FAILED (see $OUT/$STEM.log)"; tail -5 "$OUT/$STEM.log"; exit 1; }
tail -1 "$OUT/$STEM.log"
if [ -s "$OUT/$STEM-barriers.ir" ]; then
    echo "  IR dump: $OUT/$STEM-barriers.ir ($(du -h "$OUT/$STEM-barriers.ir" | cut -f1), $(grep -ac 'IR Dump' "$OUT/$STEM-barriers.ir") sections)"
else
    echo "  NO IR DUMP PRODUCED"; exit 1
fi
