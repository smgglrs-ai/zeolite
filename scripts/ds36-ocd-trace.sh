#!/bin/bash
# scripts/ds36-ocd-trace.sh — the reference's OptimizeConvertDMAOp pattern
# trace on the LLM (which of the three registered patterns fires —
# ConvertDMAViewLikeCopy / CopyConvertDMA / ConvertDMASubViewCopy —
# the -224 Copy delta attribution for the +112 exec divergence).
#
# usage: scripts/ds36-ocd-trace.sh <stem>
set -euo pipefail
STEM=${1:-ds36-ocd-trace}
NPU_BIN=$HOME/.cache/zeolite/ov-src/bin/intel64/Release
OV_LIB=$NPU_BIN/lib
STAGE=$HOME/.cache/zeolite/refdump/stage
OUT=$HOME/.cache/zeolite/refdump/ds-ie
MODEL=$HOME/.cache/zeolite/deepseek-r1-1.5b-genai
HERE=$(cd "$(dirname "$0")" && pwd)
ZEO=${ZEO:-$HERE/../target/release/zeolite}
mkdir -p "$STAGE" "$OUT"
for f in libopenvino_intel_npu_compiler_loader.so libopenvino_intel_npu_compiler.so; do
    cp -u "$NPU_BIN/$f" "$STAGE/$f"
done
export LD_LIBRARY_PATH="$OV_LIB:$STAGE${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ZEOLITE_VCL_LIB="$STAGE/libopenvino_intel_npu_compiler_loader.so"
export IE_NPU_LOG_FILTER="optimize-convert-dma"
OPTS='LOG_LEVEL="LOG_TRACE" --config LOG_LEVEL="LOG_TRACE"'
bash "$(dirname "$0")/mem-gate.sh" bash -c '
    ulimit -v 16000000
    cd '"$OUT"'
    timeout 2400 "$0" vpux-golden "$1" "$2" -o '"$STEM"'.probe.blob --options "$3"
' "$ZEO" "$MODEL/openvino_model.xml" "$MODEL/openvino_model.bin" "$OPTS" >"$OUT/$STEM.log" 2>&1 || { echo "FAILED"; tail -5 "$OUT/$STEM.log"; exit 1; }
grep -c "CopyConvertDMARewriter\] Copy at" "$OUT/$STEM.log" || true
grep -c "Successfully optimized Copy->ClusterConvertDMA" "$OUT/$STEM.log" || true
grep -c "Successfully optimized ConvertDMA->ViewLike=>Subview->Copy" "$OUT/$STEM.log" || true
