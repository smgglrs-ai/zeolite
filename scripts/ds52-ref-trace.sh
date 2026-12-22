#!/bin/bash
# scripts/ds52-ref-trace.sh — the REFERENCE scheduler's own LOG_TRACE on the
# DeepSeek LLM, round 6: RETIRES the ds50-ref-trace.sh NEGATIVE note. The
# wheel's libopenvino_intel_npu_compiler.so DOES carry the scheduler trace
# (every format string lives in its .rodata — "Scheduling op: '{0}'",
# "Scheduled op: '{0}' during cycles: {1} -> {2}, of type: {3}"); the mile-50
# attempt failed on TWO invocation errors, not compilation:
#   1. the filter — the scheduler logs under its OWN logger name
#      "feasible-memory-scheduler-allocator" (NOT the pass argument
#      "feasible-allocation"; the pass-logger filter matches only the
#      alloc-rewrite lines at the pass tail);
#   2. the level — OV_NPU_COMPILE_LOG_LEVEL=4 / LOG_LEVEL=5 never reach
#      TRACE; the quoted+config forms both pinned to LOG_TRACE (the ds25
#      tiling-probe method, model_preprocessor.cpp:283-294).
# The logger's per-line localtime+strftime under a global mutex makes the
# trace slow (~2.8k lines/min; run 1 alone is ~340k lines ≈ 2h) — the inner
# timeout must be generous and the invocation DETACHED (setsid) so a wrapper
# kill cannot reach it.
#
# usage: scripts/ds52-ref-trace.sh <stem> [timeout-secs]
set -euo pipefail

STEM=${1:?stem}
TMO=${2:-21600}

NPU_BIN=$HOME/.cache/zeolite/ov-src/bin/intel64/Release
OV_LIB=$NPU_BIN/lib
STAGE=$HOME/.cache/zeolite/refdump/stage
OUT=$HOME/.cache/zeolite/refdump/ds-ie
MODEL=$HOME/.cache/zeolite/deepseek-r1-1.5b-genai
HERE=$(cd "$(dirname "$0")" && pwd)
ZEO=${ZEO:-$HERE/../target/release/zeolite}
[ -x "$ZEO" ] || { echo "build zeolite first"; exit 1; }
ZEO=$(cd "$(dirname "$ZEO")" && pwd)/$(basename "$ZEO")

mkdir -p "$STAGE" "$OUT"
for f in libopenvino_intel_npu_compiler_loader.so libopenvino_intel_npu_compiler.so; do
    [ -f "$NPU_BIN/$f" ] || { echo "missing $NPU_BIN/$f"; exit 1; }
    cp -u "$NPU_BIN/$f" "$STAGE/$f"
done

export LD_LIBRARY_PATH="$OV_LIB:$STAGE${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ZEOLITE_VCL_LIB="$STAGE/libopenvino_intel_npu_compiler_loader.so"
export IE_NPU_LOG_FILTER="feasible-memory-scheduler-allocator"
OPTS='LOG_LEVEL="LOG_TRACE" --config LOG_LEVEL="LOG_TRACE"'

bash "$HERE/mem-gate.sh" bash -c "
    ulimit -v 24000000
    cd '$OUT'
    timeout $TMO '$ZEO' vpux-golden '$MODEL/openvino_model.xml' '$MODEL/openvino_model.bin' \
        -o '$OUT/$STEM.probe.blob' --options '$OPTS'
" >"$OUT/$STEM.log" 2>"$OUT/$STEM.err" || { echo "compile FAILED (see $OUT/$STEM.err)"; tail -5 "$OUT/$STEM.err"; exit 1; }
tail -1 "$OUT/$STEM.log"
wc -l "$OUT/$STEM.log"
