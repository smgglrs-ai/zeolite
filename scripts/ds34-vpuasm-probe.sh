#!/bin/bash
# scripts/ds34-vpuasm-probe.sh — the MILE-34 const-content probe on the
# DeepSeek genai entry: the reference compiler's IR dump AFTER
# convert-VPUMI40XX-to-VPUASM — the VPUASM-stage graph where the
# constant population lives as VPUASM.ConstBufferOp bodies inside the
# buffer.Constant.0.constant DataSection (declare_const_buffer_
# rewriter.cpp:28-38), BEFORE HandleAlignmentRequirements/SetOpOffsets
# (the offsets are recomputed 1:1 by the band tooling from the pinned
# model: ELF/transforms/passes/handle_alignment_requirements.cpp +
# set_op_offsets.cpp).
#
# THE METHOD (the (j.38) entry point 1): the per-const composition
# (sym name, memref type, ContentAttr transform stack, block order)
# is pinned from the reference's OWN dump — the input to the weights
# -table band decomposition (which consts ours carries/misses/shifts).
#
# Protocol: mem-gated, ulimit -v 16000000, timeout 2400, dump under
# ~/.cache/zeolite/refdump/ds-ie/ (never /tmp).
#
# usage: scripts/ds34-vpuasm-probe.sh ds34-vpuasm
set -euo pipefail

STEM=$1

NPU_BIN=$HOME/.cache/zeolite/ov-src/bin/intel64/Release
OV_LIB=$NPU_BIN/lib
STAGE=$HOME/.cache/zeolite/refdump/stage
OUT=$HOME/.cache/zeolite/refdump/ds-ie
MODEL=$HOME/.cache/zeolite/deepseek-r1-1.5b-genai
HERE=$(cd "$(dirname "$0")" && pwd)
ZEO=${ZEO:-$HERE/../target/release/zeolite}
[ -x "$ZEO" ] || ZEO=$HERE/../target/debug/zeolite
[ -x "$ZEO" ] || { echo "build zeolite first (cargo build)"; exit 1; }
ZEO=$(cd "$(dirname "$ZEO")" && pwd)/$(basename "$ZEO")

mkdir -p "$STAGE" "$OUT"
for f in libopenvino_intel_npu_compiler_loader.so libopenvino_intel_npu_compiler.so; do
    [ -f "$NPU_BIN/$f" ] || { echo "missing $NPU_BIN/$f"; exit 1; }
    cp -u "$NPU_BIN/$f" "$STAGE/$f"
done

export LD_LIBRARY_PATH="$OV_LIB:$STAGE${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ZEOLITE_VCL_LIB="$STAGE/libopenvino_intel_npu_compiler_loader.so"
export IE_NPU_IR_PRINTING_FILTER="${IR_FILTER:-convert-VPUMI40XX-to-VPUASM}"
export IE_NPU_IR_PRINTING_ORDER="${ORDER:-AFTER}"
export IE_NPU_IR_PRINTING_LOCATION="$OUT/$STEM.ir"
OPTS="${OPTS:-}"

echo "=== genai: IR ${ORDER:-AFTER} convert-VPUMI40XX-to-VPUASM -> $STEM ==="
bash "$(dirname "$0")/mem-gate.sh" bash -c '
    ulimit -v 16000000
    cd '"$OUT"'
    timeout 2400 "$0" vpux-golden "$1" "$2" -o '"$STEM"'.probe.blob --options "$3"
' "$ZEO" "$MODEL/openvino_model.xml" "$MODEL/openvino_model.bin" "$OPTS" >"$OUT/$STEM.log" 2>&1 || { echo "compile FAILED (see $OUT/$STEM.log)"; tail -5 "$OUT/$STEM.log"; exit 1; }
tail -1 "$OUT/$STEM.log"
ls -la "$OUT/$STEM.ir"
echo "the dump is at $OUT/$STEM.ir"
