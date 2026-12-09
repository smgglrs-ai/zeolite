#!/bin/bash
# scripts/q5-ref-sched-trace.sh — QWEN round-5: the reference compiler's
# FeasibleAllocation LOG_TRACE on the qwen genai entry (the ds36 method:
# LOG_LEVEL rides --config AND is quoted, model_preprocessor.cpp:283-294).
# The ground truth for the CMX slot-rotation attribution — the reference's
# own per-layer marshalling/DW live ranges + prefetch decisions.
#
# Protocol: mem-gated (ulimit -v 16000000, timeout 2400), log under
# ~/.cache/zeolite/refdump/qwen/ (never /tmp).
set -euo pipefail

STEM=${1:-q5-ref-sched}

NPU_BIN=$HOME/.cache/zeolite/ov-src/bin/intel64/Release
OV_LIB=$NPU_BIN/lib
STAGE=$HOME/.cache/zeolite/refdump/stage
OUT=$HOME/.cache/zeolite/refdump/qwen
MODEL=$HOME/.cache/zeolite/qwen25-1.5b/genai
HERE=$(cd "$(dirname "$0")" && pwd)
ZEO=${ZEO:-$HERE/../target/release/zeolite}
ZEO=$(cd "$(dirname "$ZEO")" && pwd)/$(basename "$ZEO")

mkdir -p "$STAGE" "$OUT"
for f in libopenvino_intel_npu_compiler_loader.so libopenvino_intel_npu_compiler.so; do
    [ -f "$NPU_BIN/$f" ] || { echo "missing $NPU_BIN/$f"; exit 1; }
    cp -u "$NPU_BIN/$f" "$STAGE/$f"
done

export LD_LIBRARY_PATH="$OV_LIB:$STAGE${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ZEOLITE_VCL_LIB="$STAGE/libopenvino_intel_npu_compiler_loader.so"
export IE_NPU_LOG_FILTER="${LOG_FILTER:-feasible-allocation}"
OPTS='LOG_LEVEL="LOG_TRACE" --config LOG_LEVEL="LOG_TRACE"'

echo "=== qwen: reference LOG_TRACE (filter: $IE_NPU_LOG_FILTER) -> $STEM ==="
bash "$HERE/mem-gate.sh" bash -c '
    ulimit -v 16000000
    cd '"$OUT"'
    timeout 2400 "$0" vpux-golden "$1" "$2" -o '"$STEM"'.probe.blob --options "$3"
' "$ZEO" "$MODEL/openvino_model.xml" "$MODEL/openvino_model.bin" "$OPTS" >"$OUT/$STEM.log" 2>&1 || { echo "compile FAILED (see $OUT/$STEM.log)"; tail -5 "$OUT/$STEM.log"; exit 1; }
rm -f "$OUT/$STEM.probe.blob"
tail -1 "$OUT/$STEM.log"
wc -l "$OUT/$STEM.log"
