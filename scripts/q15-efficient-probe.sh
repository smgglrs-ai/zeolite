#!/bin/bash
# q15-efficient-probe.sh <stem> — the round-15 VPU.EfficientIROrder oracle
# probe on the qwen genai export: the reference compiler driven with
# LOG_LEVEL="LOG_TRACE" restricted to the efficient-ir-order logger —
# the decisive question the captured dumps cannot answer: does the
# reference's EfficientIROrder on THIS graph print "Function contains
# VerticalFusion block(s); reordering intra-block ops" (the hasVFBlock
# early return, safeRunOnFunc's first arm, efficient_ir_order.cpp:480-504)
# or "Reordering NCEOp(s) in the main block" (the reorderOperations arm,
# :505-507) — ours reaches the second and flips the 70-member down-part
# band DESC (the staging MIRROR root; f.17 (A)).
#
# Same protocol as ds-tiling-probe.sh (mem-gated, ulimit -v 16000000,
# timeout 2400, everything under ~/.cache/zeolite/refdump/qwen/).
#
# usage: scripts/q15-efficient-probe.sh q15-efficient
set -euo pipefail

STEM=${1:-q15-efficient}

NPU_BIN=$HOME/.cache/zeolite/ov-src/bin/intel64/Release
OV_LIB=$NPU_BIN/lib
STAGE=$HOME/.cache/zeolite/refdump/stage
OUT=$HOME/.cache/zeolite/refdump/qwen
MODEL=$HOME/.cache/zeolite/qwen25-1.5b/genai
HERE=$(cd "$(dirname "$0")" && pwd)
ZEO=${ZEO:-$HERE/../target/release/zeolite}
[ -x "$ZEO" ] || ZEO=$HERE/../target/debug/zeolite
[ -x "$ZEO" ] || { echo "build zeolite first (cargo build)"; exit 1; }
ZEO=$(cd "$(dirname "$ZEO")" && pwd)/$(basename "$ZEO")

mkdir -p "$STAGE" "$OUT"
for f in libopenvino_intel_npu_compiler_loader.so libopenvino_intel_npu_compiler.so; do
    [ -f "$NPU_BIN/$f" ] || { echo "missing $NPU_BIN/$f — run scripts/vpux-build-reference.sh"; exit 1; }
    cp -u "$NPU_BIN/$f" "$STAGE/$f"
done

export LD_LIBRARY_PATH="$OV_LIB:$STAGE${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ZEOLITE_VCL_LIB="$STAGE/libopenvino_intel_npu_compiler_loader.so"
export IE_NPU_LOG_FILTER="${LOG_FILTER:-efficient-ir-order}"
OPTS='LOG_LEVEL="LOG_TRACE" --config LOG_LEVEL="LOG_TRACE"'

echo "=== qwen genai: LOG_TRACE (efficient-ir-order logger) -> $OUT/$STEM.log ==="
bash "$HERE/mem-gate.sh" bash -c '
    ulimit -v 16000000
    cd '"$OUT"'
    timeout 2400 "$0" vpux-golden "$1" "$2" -o '"$STEM"'.probe.blob --options "$3"
' "$ZEO" "$MODEL/openvino_model.xml" "$MODEL/openvino_model.bin" "$OPTS" >"$OUT/$STEM.log" 2>&1 || { echo "compile FAILED (see $OUT/$STEM.log)"; tail -5 "$OUT/$STEM.log"; exit 1; }
tail -1 "$OUT/$STEM.log"
echo "the trace is in $OUT/$STEM.log; grep 'VerticalFusion block\|Reordering NCEOp\|Reordering .* operation' for the pin"
