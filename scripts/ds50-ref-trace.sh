#!/bin/bash
# scripts/ds50-ref-trace.sh — the reference compiler's FeasibleAllocation
# TRACE on the LLM (the control-edge generation log: per-op io ranges, the
# generated Dep: X -> Y edges) via LOG_LEVEL + IE_NPU_LOG_FILTER.
set -euo pipefail

NPU_BIN=$HOME/.cache/zeolite/ov-src/bin/intel64/Release
OV_LIB=$NPU_BIN/lib
STAGE=$HOME/.cache/zeolite/refdump/stage
OUT=$HOME/.cache/zeolite/refdump/ds-ie
MODEL=$HOME/.cache/zeolite/deepseek-r1-1.5b-genai
HERE=$(cd "$(dirname "$0")" && pwd)
ZEO=${ZEO:-$HERE/../target/release/zeolite}
ZEO=$(cd "$(dirname "$ZEO")" && pwd)/$(basename "$ZEO")

mkdir -p "$STAGE" "$OUT"
export LD_LIBRARY_PATH="$OV_LIB:$STAGE${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ZEOLITE_VCL_LIB="$STAGE/libopenvino_intel_npu_compiler_loader.so"
export IE_NPU_LOG_FILTER="${LOG_FILTER:-FeasibleAllocation}"
export OV_NPU_COMPILE_LOG_LEVEL="${OV_LOG_LEVEL:-4}"

bash "$HERE/mem-gate.sh" bash -c "
    ulimit -v 24000000
    cd '$OUT'
    timeout 3600 '$ZEO' vpux-golden '$MODEL/openvino_model.xml' '$MODEL/openvino_model.bin' \
        -o '$OUT/ds50-trace.probe.blob' --options '${LOG_OPTIONS:-LOG_LEVEL=5}' \
" >"$OUT/ds50-trace.log" 2>"$OUT/ds50-trace.err" || { echo "compile FAILED"; tail -5 "$OUT/ds50-trace.err"; exit 1; }
echo "--- stderr lines: $(wc -l < "$OUT/ds50-trace.err")"
grep -m5 -i "trace\|feasible" "$OUT/ds50-trace.err" || echo "(no matching trace lines)"
