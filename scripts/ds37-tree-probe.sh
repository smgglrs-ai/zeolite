#!/bin/bash
# scripts/ds37-tree-probe.sh — the MILE-37 file-tree IR probe: ONE
# reference compile of the DeepSeek genai entry with MLIR's
# enableIRPrintingToFileTree (developer_config.cpp:271-273), ORDER=BEFORE
# on a multi-pass filter — every matching pass boundary gets its own IR
# file under the tree root. The Concat-branch exec-order-rotation bisect
# instrument: grep the per-boundary files for the rotary Sin/Cos order
# (ours [.. Cos, Multiply, cat, Sin] vs the reference's [.. Sin, Cos,
# Multiply, cat] — see (j.41) apply-blocker).
#
# Protocol: mem-gated, ulimit -v 18000000 (peak ~7.1 GB RSS), the tree
# root under ~/.cache/zeolite/refdump/ (never /tmp; the tree is ~15 GB).
set -euo pipefail

FILTER=${FILTER:-"canonicalizer|cse|adjust-layouts|convert-branches-concat-to-conv|propagate-affine-reshape|transpose-to-permute-cast|ConvertIEToVPUNCE|swap-operations|fuse-rope|decompose-attention|convert-precision-to-fp|convert-to-mem-permute|propagate-permute-cast|move-permute-post-eltwise|uniquify-branches|propagate-transpose"}
TREE=${1:-ds37-tree}

NPU_BIN=$HOME/.cache/zeolite/ov-src/bin/intel64/Release
OV_LIB=$NPU_BIN/lib
STAGE=$HOME/.cache/zeolite/refdump/stage
OUT=$HOME/.cache/zeolite/refdump/ds-ie
MODEL=$HOME/.cache/zeolite/deepseek-r1-1.5b-genai
HERE=$(cd "$(dirname "$0")" && pwd)
ZEO=${ZEO:-$HERE/../target/release/zeolite}
[ -x "$ZEO" ] || { echo "build zeolite first (cargo build --release)"; exit 1; }
ZEO=$(cd "$(dirname "$ZEO")" && pwd)/$(basename "$ZEO")

mkdir -p "$STAGE" "$OUT"
for f in libopenvino_intel_npu_compiler_loader.so libopenvino_intel_npu_compiler.so; do
    [ -f "$NPU_BIN/$f" ] || { echo "missing $NPU_BIN/$f — run scripts/vpux-build-reference.sh"; exit 1; }
    cp -u "$NPU_BIN/$f" "$STAGE/$f"
done

export LD_LIBRARY_PATH="$OV_LIB:$STAGE${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ZEOLITE_VCL_LIB="$STAGE/libopenvino_intel_npu_compiler_loader.so"
export IE_NPU_IR_PRINTING_FILTER="$FILTER"
export IE_NPU_IR_PRINTING_ORDER="before"
export IE_NPU_IR_PRINT_TO_FILE_TREE=1
export IE_NPU_IR_PRINTING_LOCATION="$OUT/$TREE"

echo "=== genai: file-tree IR dump (BEFORE passes matching '$FILTER') -> $OUT/$TREE ==="
bash "$(dirname "$0")/mem-gate.sh" bash -c "
    ulimit -v 18000000
    cd '$OUT'
    timeout 5400 '$ZEO' vpux-golden '$MODEL/openvino_model.xml' '$MODEL/openvino_model.bin' \
        -o '$OUT/ds37-tree.probe.blob' --options ''
" >"$OUT/$TREE.log" 2>&1 || { echo "compile FAILED (see $OUT/$TREE.log)"; tail -5 "$OUT/$TREE.log"; exit 1; }
tail -1 "$OUT/$TREE.log"
du -sh "$OUT/$TREE"
ls "$OUT/$TREE" | head -50
