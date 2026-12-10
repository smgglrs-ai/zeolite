#!/bin/bash
# q16-ref-bandtree2.sh <stem> — the ROUND-16 NARROW band bisect: the
# flip window is pinned between IE.uniquify-branches (member 210, band
# ASC entering it) and IE.optimize-slice-expand (member 234, band DESC
# entering it) by scripts/q16-ref-bandtree.sh. This probe dumps BEFORE
# every member-boundary pass in 210..233 (the reorder/mem-permute/
# uniquify/cse family).
set -euo pipefail

STEM=${1:-q16-tree2}
FILTER='uniquify-branches|propagate-reorder-to-nce|fuse-reorders|fuse-permute-quantize|convert-reorder-to-permute-quantize|convert-to-mem-permute|propagate-mem-permute-through-softmax|optimize-reduce-ops-with-mem-permute|move-permute-post-eltwise|legalize-nd-mem-permute|propagate-mem-permute-before-op|propagate-mem-permute-through-eltwise|uniquify-similar-ops|adjust-mem-permute-around-op|adjust-convolution-shape|adjust-group-conv-shape|expand-activation-channels|^cse$'

NPU_BIN=$HOME/.cache/zeolite/ov-src/bin/intel64/Release
OV_LIB=$NPU_BIN/lib
STAGE=$HOME/.cache/zeolite/refdump/stage
OUT=$HOME/.cache/zeolite/refdump/qwen
MODEL=$HOME/.cache/zeolite/qwen25-1.5b/genai
HERE=$(cd "$(dirname "$0")" && pwd)
ZEO=${ZEO:-$HERE/../target/release/zeolite}
[ -x "$ZEO" ] || { echo "build zeolite first (cargo build)"; exit 1; }
ZEO=$(cd "$(dirname "$ZEO")" && pwd)/$(basename "$ZEO")

mkdir -p "$STAGE" "$OUT/$STEM"
for f in libopenvino_intel_npu_compiler_loader.so libopenvino_intel_npu_compiler.so; do
    [ -f "$NPU_BIN/$f" ] || { echo "missing $NPU_BIN/$f"; exit 1; }
    cp -u "$NPU_BIN/$f" "$STAGE/$f"
done

export LD_LIBRARY_PATH="$OV_LIB:$STAGE${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ZEOLITE_VCL_LIB="$STAGE/libopenvino_intel_npu_compiler_loader.so"
export IE_NPU_IR_PRINTING_FILTER="$FILTER"
export IE_NPU_IR_PRINT_TO_FILE_TREE="1"
export IE_NPU_IR_PRINTING_ORDER="BEFORE"
export IE_NPU_IR_PRINTING_LOCATION="$OUT/$STEM"
OPTS='LOG_LEVEL="LOG_NONE"'

echo "=== qwen genai: narrow band bisect -> $OUT/$STEM ==="
bash "$HERE/mem-gate.sh" bash -c '
    ulimit -v 16000000
    cd '"$OUT"'
    timeout 2400 "$0" vpux-golden "$1" "$2" -o '"$STEM"'.probe.blob --options "$3"
' "$ZEO" "$MODEL/openvino_model.xml" "$MODEL/openvino_model.bin" "$OPTS" >"$OUT/$STEM.log" 2>&1 || { echo "compile FAILED (see $OUT/$STEM.log)"; tail -5 "$OUT/$STEM.log"; exit 1; }
find "$OUT/$STEM" -name "*.mlir" | sort
echo "extract with scripts/q16-band-order.py per file"
