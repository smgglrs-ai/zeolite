#!/bin/bash
# q15-efficient-order.sh <stem> — the round-15 reference-order oracle:
# the qwen genai reference compile with LOG_TRACE (efficient-ir-order
# logger) + the boundary IR dump as it ENTERS the pass (ORDER=BEFORE,
# single-pattern filter) — the pre-state ground truth for the band the
# concat-branches arm + reorderOperations consume (the slice/conv order
# entering the reference's strategy-position invocation; ours enters ASC
# — the divergence measured at the DHW exit).
#
# usage: scripts/q15-efficient-order.sh q15-efforder
set -euo pipefail

STEM=${1:-q15-efforder}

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
export IE_NPU_LOG_FILTER="efficient-ir-order"
export IE_NPU_IR_PRINTING_FILTER="EfficientIROrder"
export IE_NPU_IR_PRINTING_ORDER="BEFORE"
export IE_NPU_IR_PRINTING_LOCATION="$OUT/$STEM.ir"
OPTS='LOG_LEVEL="LOG_TRACE" --config LOG_LEVEL="LOG_TRACE"'

echo "=== qwen genai: LOG_TRACE + IR BEFORE EfficientIROrder -> $OUT/$STEM.{log,ir} ==="
bash "$HERE/mem-gate.sh" bash -c '
    ulimit -v 16000000
    cd '"$OUT"'
    timeout 2400 "$0" vpux-golden "$1" "$2" -o '"$STEM"'.probe.blob --options "$3"
' "$ZEO" "$MODEL/openvino_model.xml" "$MODEL/openvino_model.bin" "$OPTS" >"$OUT/$STEM.log" 2>&1 || { echo "compile FAILED (see $OUT/$STEM.log)"; tail -5 "$OUT/$STEM.log"; exit 1; }
tail -1 "$OUT/$STEM.log"
ls -la "$OUT/$STEM.ir" "$OUT/$STEM.log"
