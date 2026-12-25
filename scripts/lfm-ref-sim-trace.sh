#!/bin/bash
# scripts/lfm-ref-sim-trace.sh — LFM round-22: the REFERENCE's
# SimplifySchedule LOG_TRACE on the LFM2.5-1.2B genai entry (the
# r10-ref-sim-trace.sh method pointed at the LFM namespace: LOG_FILTER=
# simplify-schedule, LOG_LEVEL rides --config quoted,
# model_preprocessor.cpp:283-294). The ground truth for the barrier
# band's reduce-arm cost pin — the reference's own InferenceExecution
# Simulator rows: every `Run <queue>[…][<idx>]: cost: N cycleBegin: N
# cycleEnd: N` line (inference_execution_simulator.cpp:317) — the
# per-(kind, id, queue-index) cost table TaskConfig carries (the
# q9-sim-costs-extract.py input; VPUNN is the closed-model honest
# boundary).
#
# Protocol: mem-gated (ulimit -v 24000000, timeout 3600), log under
# ~/.cache/zeolite/refdump/lfm/ (never /tmp); the 1-GB probe blob is
# deleted after the capture (the trace is the product).
#
# usage: scripts/lfm-ref-sim-trace.sh [stem]
set -euo pipefail

STEM=${1:-r22-ref-sim}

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
export IE_NPU_LOG_FILTER="${LOG_FILTER:-simplify-schedule}"
OPTS='LOG_LEVEL="LOG_TRACE" --config LOG_LEVEL="LOG_TRACE"'

echo "=== lfm-genai: reference SimplifySchedule LOG_TRACE (filter: $IE_NPU_LOG_FILTER) -> $STEM ==="
bash "$HERE/mem-gate.sh" bash -c '
    ulimit -v 24000000
    cd '"$OUT"'
    timeout 3600 "$0" vpux-golden "$1" "$2" -o '"$STEM"'.probe.blob --options "$3"
' "$ZEO" "$MODEL/openvino_model.xml" "$MODEL/openvino_model.bin" "$OPTS" >"$OUT/$STEM.log" 2>&1 || { echo "compile FAILED (see $OUT/$STEM.log)"; tail -5 "$OUT/$STEM.log"; exit 1; }
rm -f "$OUT/$STEM.probe.blob"
tail -1 "$OUT/$STEM.log"
echo "Run lines: $(grep -c "]: cost: " "$OUT/$STEM.log" || true)"
wc -l "$OUT/$STEM.log"
