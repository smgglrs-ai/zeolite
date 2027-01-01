#!/bin/bash
# scripts/r22-ref-pf-sched-trace.sh — THE LFM PREFILL reference
# FeasibleAllocation LOG_TRACE (the r15 decode method, ds36/q5 form):
# the ground truth for the BT-42 ready/spill deadlock — the reference's
# own scheduling decisions on the SAME prefill graph (genai-pf16),
# filter feasible-allocation, the trace under refdump/lfm.
set -euo pipefail

STEM=${1:-r22-pf-refsched}

NPU_BIN=$HOME/.cache/zeolite/ov-src/bin/intel64/Release
OV_LIB=$NPU_BIN/lib
STAGE=$HOME/.cache/zeolite/refdump/stage
OUT=$HOME/.cache/zeolite/refdump/lfm
MODEL=$HOME/.cache/zeolite/lfm25-1.2b/repro-b/genai-pf16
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

echo "=== lfm-pf16: reference LOG_TRACE (filter: $IE_NPU_LOG_FILTER) -> $STEM ==="
df -h "$HOME/.cache" | tail -1
bash "$HERE/heavy-run.sh" 16G bash -c '
    ulimit -v 16000000
    cd '"$OUT"'
    nice -n 10 timeout 3000 "$0" vpux-golden "$1" "$2" -o '"$STEM"'.probe.blob --options "$3"
' "$ZEO" "$MODEL/openvino_model.xml" "$MODEL/openvino_model.bin" "$OPTS" >"$OUT/$STEM.log" 2>&1 || { echo "compile FAILED (see $OUT/$STEM.log)"; tail -8 "$OUT/$STEM.log"; exit 1; }
rm -f "$OUT/$STEM.probe.blob"
tail -2 "$OUT/$STEM.log"
wc -l "$OUT/$STEM.log"
df -h "$HOME/.cache" | tail -1
