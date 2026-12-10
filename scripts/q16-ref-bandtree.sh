#!/bin/bash
# q16-ref-bandtree.sh <stem> — the ROUND-16 reference band-order bisect:
# one mem-gated reference compile with IE_NPU_IR_PRINT_TO_FILE_TREE=1 +
# PRINTING_ORDER=BEFORE + a FILTER regex matching every slice-order
# candidate boundary between IE.unroll-fully-connected (band created ASC)
# and the IE exit (band proven DESC there — the round-16 root). The tree
# files land numbered in execution order; scripts/q16-band-order.py
# extracts the layer-0 down_proj slice-band order per boundary.
#
# The candidates (the pinned IE member list, members 81..255):
#   move-multiply-divide-post-op 82, swap-operations-with-gather-and-slice 83,
#   merge-fully-connected 84, convert-matmul-to-conv 85, convert-fc-to-conv 86,
#   convert-nce-ops-to-4d 95, handle-large-kernels 103, convert-shape-to-4d 107,
#   convert-branches-concat-to-conv 114, upstream-slice 193,
#   convert-branches-concat-to-conv 194, insert-reorder-between-layer-and-concat 197,
#   uniquify-branches 200, transpose-to-permute-cast 203, uniquify-branches 210,
#   uniquify-branches 244, optimize-slice-expand 234/239, adjust-input-shape 237,
#   optimize-slice-op 255.
#
# usage: scripts/q16-ref-bandtree.sh q16-tree
set -euo pipefail

STEM=${1:-q16-tree}
FILTER='move-multiply-divide-post-op|swap-operations-with-gather-and-slice|merge-fully-connected|convert-matmul-to-conv|convert-fc-to-conv|convert-nce-ops-to-4d|handle-large-kernels|convert-shape-to-4d|convert-branches-concat-to-conv|upstream-slice|insert-reorder-between-layer-and-concat|uniquify-branches|transpose-to-permute-cast|optimize-slice-expand|adjust-input-shape|optimize-slice-op'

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

echo "=== qwen genai: band-order tree probe -> $OUT/$STEM ==="
bash "$HERE/mem-gate.sh" bash -c '
    ulimit -v 16000000
    cd '"$OUT"'
    timeout 2400 "$0" vpux-golden "$1" "$2" -o '"$STEM"'.probe.blob --options "$3"
' "$ZEO" "$MODEL/openvino_model.xml" "$MODEL/openvino_model.bin" "$OPTS" >"$OUT/$STEM.log" 2>&1 || { echo "compile FAILED (see $OUT/$STEM.log)"; tail -5 "$OUT/$STEM.log"; exit 1; }
find "$OUT/$STEM" -name "*.mlir" | sort | head -40
echo "tree at $OUT/$STEM; extract orders with scripts/q16-band-order.py per file"
