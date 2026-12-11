#!/bin/bash
# q18-ref-usr-tree.sh <stem> — the ROUND-18 batched reference capture:
# ONE mem-gated reference compile carrying BOTH probes:
#
#  (1) the IN-WINDOW IR tree (IE_NPU_IR_PRINT_TO_FILE_TREE + BEFORE):
#      the file-tree printer files the vpux FUNC passes under
#      func_func_main/ (prior rounds' set had NOTHING between the
#      26_12 (adjust-layouts entry) and 28_13 (uniquify#2 entry)
#      anchors). With the window's func passes in the filter, the
#      entry state of EVERY member 202..210 lands as a func-level
#      file: each mlir.canonicalizer/cse exit = the NEXT func pass's
#      BEFORE dump (mlir.* passes run at module scope and their
#      module-level N_canonicalize/N_cse files are clobbered by later
#      pipeline stages' fresh counters — the r3 26/27_canonicalize
#      files carry MemPermute content, i.e. post-member-216 states —
#      so the func-level chain is THE reliable in-window movie).
#
#  (2) the UNIQUIFY CREATE-ORDER LOG (IE_NPU_LOG_FILTER=uniquify-branches,
#      LOG_LEVEL=LOG_TRACE): uniquify_branches.cpp logs
#      "Got layer op:", "Create new layer op:", "Create new Slice: {op}"
#      PER RE-CREATED SLICE, and the {op} print carries the slice
#      static_offsets — the LINE ORDER is the getUsers() iteration
#      order = the band-root USE-LIST DIRECTION AT THAT ENTRY,
#      measured DIRECTLY on the reference at BOTH uniquify slots
#      (round-17 could only infer it from the 29_14 product).
#
# Window (the pinned IE member list 196..216): swap-mvn-with-transpose 196,
#   insert-reorder-between-layer-and-concat 197 (gated), propagate-affine-reshape 198,
#   propagate-transpose 199, uniquify-branches 200, [mlir.canonicalizer 201],
#   swap-transpose-concat 202, transpose-to-permute-cast 203, adjust-layouts 204,
#   [mlir.canonicalizer 205], fuse-reshape-mvn 206, optimize-reorders 207,
#   optimize-reorders-across-function-calls 208, [mlir.cse 209],
#   uniquify-branches 210, propagate-reorder-to-nce 211, fuse-reorders 212,
#   [mlir.canonicalizer 213], fuse-permute-quantize 214,
#   convert-reorder-to-permute-quantize 215, convert-to-mem-permute 216.
# (Reference order inside the optimize-reorders arm: fuse-reshape-mvn,
#  optimize-reorders, optimize-reorders-across-function-calls, cse —
#  pipelines.cpp buildAdjustLayoutPipeline; the arm's tail sequence is
#  included so the func prints bracket every member either way.)
#
# usage: scripts/q18-ref-usr-tree.sh q18-tree
set -euo pipefail

STEM=${1:-q18-tree}

# func-level passes: window + context + tail; canonicalizer/cse kept for
# the module-level stream (clobber-risky, bracketing only)
FILTER='swap-mvn-with-transpose|insert-reorder-between-layer-and-concat|propagate-affine-reshape|propagate-transpose|uniquify-branches|swap-transpose-concat|transpose-to-permute-cast|adjust-layouts|fuse-reshape-mvn|optimize-reorders|optimize-reorders-across-function-calls|propagate-reorder-to-nce|fuse-reorders|fuse-permute-quantize|convert-reorder-to-permute-quantize|convert-to-mem-permute|canonicalizer|cse'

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
export IE_NPU_LOG_FILTER="uniquify-branches"
OPTS='LOG_LEVEL="LOG_TRACE" --config LOG_LEVEL="LOG_TRACE"'

echo "=== qwen genai: round-18 in-window tree + uniquify create-order log -> $OUT/$STEM ==="
bash "$HERE/mem-gate.sh" bash -c '
    ulimit -v 16000000
    cd '"$OUT"'
    timeout 6000 "$0" vpux-golden "$1" "$2" -o '"$STEM"'.probe.blob --options "$3"
' "$ZEO" "$MODEL/openvino_model.xml" "$MODEL/openvino_model.bin" "$OPTS" >"$OUT/$STEM.log" 2>&1 || { echo "compile FAILED (see $OUT/$STEM.log)"; tail -5 "$OUT/$STEM.log"; exit 1; }
echo "--- uniquify create-order log: $OUT/$STEM.log"
grep -c "Create new Slice" "$OUT/$STEM.log" || true
echo "--- tree files:"
find "$OUT/$STEM" -name "*.mlir" | sort | sed -n "1,60p"
du -sh "$OUT/$STEM"
