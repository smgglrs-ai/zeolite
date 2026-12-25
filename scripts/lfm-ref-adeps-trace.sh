#!/bin/bash
# scripts/lfm-ref-adeps-trace.sh — LFM round-22: the REFERENCE's
# OptimizeAsyncDeps boundary on the LFM2.5-1.2B genai entry (the r10
# windowed-bracket form): BOTH instruments in ONE compile —
#
#   (a) the IR bracket — IE_NPU_IR_PRINTING_FILTER=OptimizeAsyncDeps,
#       ORDER=BEFORE_AFTER: the pass's entry/exit exec wiring (the
#       async.execute operand sets = the deps-map input, the ~550
#       one-fewer-wait class's ground truth; async_deps_info.cpp:188-207
#       addExecOp reads exactly these operands).
#   (b) the LOG_TRACE attempt — IE_NPU_LOG_FILTER=async-deps-info: the
#       DepsMapClosure branch line ("Using {BitVector|DenseSet} ... for
#       tasks count: {N}", async_deps_info.cpp:39-42). NOTE (the round-22
#       capture): this came back EMPTY on this developer build — the
#       analysis's own `Logger::global().nest("async-deps-info", 0)`
#       logger emits nothing under the filter form (the pass loggers
#       work; the analysis's nested logger does not) — the exec count
#       rides the IR section instead (count async.execute ops).
#
# Protocol: mem-gated, ulimit -v 24000000, timeout 3600, everything under
# ~/.cache/zeolite/refdump/lfm/ (never /tmp); the probe blob deleted.
#
# usage: scripts/lfm-ref-adeps-trace.sh [stem]
set -euo pipefail

STEM=${1:-r22-ref-adeps}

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
export IE_NPU_IR_PRINTING_FILTER="OptimizeAsyncDeps"
export IE_NPU_IR_PRINTING_ORDER=BEFORE_AFTER
export IE_NPU_IR_PRINTING_LOCATION="$OUT/$STEM.ir"
rm -f "$OUT/$STEM.ir"
export IE_NPU_LOG_FILTER="${LOG_FILTER:-async-deps-info}"
OPTS='LOG_LEVEL="LOG_TRACE" --config LOG_LEVEL="LOG_TRACE"'

echo "=== lfm-genai: reference OptimizeAsyncDeps boundary -> $STEM ==="
bash "$HERE/mem-gate.sh" bash -c '
    ulimit -v 24000000
    cd '"$OUT"'
    timeout 3600 "$0" vpux-golden "$1" "$2" -o '"$STEM"'.probe.blob --options "$3"
' "$ZEO" "$MODEL/openvino_model.xml" "$MODEL/openvino_model.bin" "$OPTS" >"$OUT/$STEM.log" 2>&1 || { echo "compile FAILED (see $OUT/$STEM.log)"; tail -5 "$OUT/$STEM.log"; exit 1; }
rm -f "$OUT/$STEM.probe.blob"
tail -1 "$OUT/$STEM.log"
if [ -s "$OUT/$STEM.ir" ]; then
    echo "  IR dump: $OUT/$STEM.ir ($(du -h "$OUT/$STEM.ir" | cut -f1), $(grep -ac 'IR Dump' "$OUT/$STEM.ir") sections)"
    echo "  BEFORE execs: $(sed -n "/IR Dump Before/,/IR Dump After/p" "$OUT/$STEM.ir" | grep -c "async.execute")"
    echo "  AFTER  execs: $(sed -n "/IR Dump After/,\$p" "$OUT/$STEM.ir" | grep -c "async.execute")"
else
    echo "  NO IR DUMP PRODUCED"
fi
echo "closure-branch lines: $(grep -c "closure computation" "$OUT/$STEM.log" || true)"
wc -l "$OUT/$STEM.log"
