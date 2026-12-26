#!/bin/bash
# scripts/lfm-r34-ref-trace.sh — LFM round 34: the REFERENCE scheduler's
# own LOG_TRACE on the LFM2.5-1.2B genai entry (the ds52-ref-trace.sh
# method pointed at the LFM namespace): the
# 'feasible-memory-scheduler-allocator' logger at LOG_TRACE — the
# +0x5C00 CMX-rotation round's ground truth for the allocation event
# stream (the buffer names per event, the mark-as-alive order, the
# alloc-batch composition; the final DeclareBuffer offsets come from
# the on-disk r17-ref-final.ir).
#
# The DS round's own protocol notes carry over: the wheel's
# libopenvino_intel_npu_compiler.so carries the trace; the logger's
# per-line localtime+strftime under a global mutex makes it SLOW
# (~2.8k lines/min; the LFM graph's run-1+run-2 ≈ 400-500k lines ≈ 3h)
# — the timeout is generous and the invocation DETACHED (setsid) so a
# wrapper kill cannot reach it. mem-gated, log under
# ~/.cache/zeolite/refdump/lfm/ (never /tmp); the probe blob is
# deleted after the capture (the trace is the product).
#
# usage: scripts/lfm-r34-ref-trace.sh [stem] [timeout-secs]
set -euo pipefail

STEM=${1:-r34-ref-sched}
TMO=${2:-21600}

NPU_BIN=$HOME/.cache/zeolite/ov-src/bin/intel64/Release
OV_LIB=$NPU_BIN/lib
STAGE=$HOME/.cache/zeolite/refdump/stage
OUT=$HOME/.cache/zeolite/refdump/lfm
MODEL=$HOME/.cache/zeolite/lfm25-1.2b/genai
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

echo "=== lfm-genai: reference scheduler LOG_TRACE -> $STEM (detached, timeout $TMO) ==="
setsid bash "$HERE/mem-gate.sh" bash -c "
    ulimit -v 24000000
    cd '$OUT'
    timeout $TMO '$ZEO' vpux-golden '$MODEL/openvino_model.xml' '$MODEL/openvino_model.bin' \
        -o '$OUT/$STEM.probe.blob' --options '$OPTS'
" >"$OUT/$STEM.log" 2>&1 &
echo "detached pid $! — log: $OUT/$STEM.log"
