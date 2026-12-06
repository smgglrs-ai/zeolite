#!/bin/bash
# scripts/ds36-ref-sched-trace.sh — the MILE-36 reference oracle: the
# reference compiler on the DeepSeek genai entry at LOG_LEVEL=LOG_TRACE
# with the log filter pinned to the FeasibleAllocation pass (the
# scheduler + spilling trace lines nest under its logger), capturing
# the reference's OWN eviction/spill-read behavior on the LLM graph —
# the ground truth for the BT41->42 dw48x16 ndma 1->28 duplication.
#
# Method (the zdec13 oracle, extended to the LLM): LOG_LEVEL must ride
# --config AND be QUOTED (model_preprocessor.cpp:283-294).
#
# Protocol: mem-gated, ulimit -v 16000000, timeout 2400, log under
# ~/.cache/zeolite/refdump/ds-ie/ (never /tmp).
#
# usage: scripts/ds36-ref-sched-trace.sh <stem>
set -euo pipefail

STEM=${1:-ds36-ref-sched}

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
    [ -f "$NPU_BIN/$f" ] || { echo "missing $NPU_BIN/$f"; exit 1; }
    cp -u "$NPU_BIN/$f" "$STAGE/$f"
done

export LD_LIBRARY_PATH="$OV_LIB:$STAGE${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ZEOLITE_VCL_LIB="$STAGE/libopenvino_intel_npu_compiler_loader.so"
export IE_NPU_LOG_FILTER="${LOG_FILTER:-feasible-allocation}"
OPTS='LOG_LEVEL="LOG_TRACE" --config LOG_LEVEL="LOG_TRACE"'

echo "=== genai: reference LOG_TRACE (filter: $IE_NPU_LOG_FILTER) -> $STEM ==="
bash "$(dirname "$0")/mem-gate.sh" bash -c '
    ulimit -v 16000000
    cd '"$OUT"'
    timeout 2400 "$0" vpux-golden "$1" "$2" -o '"$STEM"'.probe.blob --options "$3"
' "$ZEO" "$MODEL/openvino_model.xml" "$MODEL/openvino_model.bin" "$OPTS" >"$OUT/$STEM.log" 2>&1 || { echo "compile FAILED (see $OUT/$STEM.log)"; tail -5 "$OUT/$STEM.log"; exit 1; }
tail -1 "$OUT/$STEM.log"
ls -la "$OUT/$STEM.log"
echo "grep 'spilled\|evict\|Spill' $OUT/$STEM.log for the spill census"
