#!/bin/bash
# scripts/lfmr16-pf-bufferize-probe.sh <stem> — the bufferization-
# boundary probe on the LFM2.5-1.2B PREFILL genai entry (the
# --input-size 16 export, repro-b/genai-pf16): the ds27-bufferize-
# probe.sh form — the reference compiler's IR dump AFTER
# OneShotBufferizeVPU2VPUIP (the first backend-pipeline member past
# the DefaultHW exit).
#
# THE BOUNDARY (zeolite issue #1, the rung-1.5 ladder): the zeolite-side
# prefill walk stops at OneShotBufferizeVPU2VPUIP on the VPU.NCE.Permute
# pattern (bufferize_vpu_nce_ops_interface.cpp:976-1160 — the
# ELTWISE-task emission with the WCH views). This dump is the TRUE
# post-tiling bufferize product (the prefill form WITH the reference's
# tiling applied): the NCE.Permute census, the VPUIP.NCEClusterTask
# forms they produce (task type, the ViewOp in/out shapes — the WCH
# forms), and the surrounding products (PermuteCast/View/Alloc).
#
# The dump is the deliverable — LOG_LEVEL stays at its default (no
# LOG_TRACE, no --config options).
#
# Protocol: mem-gated, niced, ulimit -v 16000000, timeout 5400,
# everything under ~/.cache/zeolite/refdump/lfm/ (never /tmp — the
# AFTER dump is multi-GB).
#
# usage: scripts/lfmr16-pf-bufferize-probe.sh [stem]
set -euo pipefail

STEM=${1:-r16-pf-bufferize}

NPU_BIN=$HOME/.cache/zeolite/ov-src/bin/intel64/Release
OV_LIB=$NPU_BIN/lib
STAGE=$HOME/.cache/zeolite/refdump/stage
OUT=$HOME/.cache/zeolite/refdump/lfm
MODEL=$HOME/.cache/zeolite/lfm25-1.2b/repro-b/genai-pf16
HERE=$(cd "$(dirname "$0")" && pwd)
ZEO=${ZEO:-$HERE/../target/release/zeolite}
[ -x "$ZEO" ] || ZEO=$HERE/../target/debug/zeolite
[ -x "$ZEO" ] || { echo "build zeolite first (cargo build)"; exit 1; }
ZEO=$(cd "$(dirname "$ZEO")" && pwd)/$(basename "$ZEO")

mkdir -p "$STAGE" "$OUT"
for f in libopenvino_intel_npu_compiler_loader.so libopenvino_intel_npu_compiler.so; do
    [ -f "$NPU_BIN/$f" ] || { echo "missing $NPU_BIN/$f — run scripts/vpux-build-reference.sh"; exit 1; }
    cp -u "$NPU_BIN/$f" "$STAGE/$f"
done

export LD_LIBRARY_PATH="$OV_LIB:$STAGE${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ZEOLITE_VCL_LIB="$STAGE/libopenvino_intel_npu_compiler_loader.so"
# single-pattern IR dump (the multi-alternation regex produced an empty
# file on this developer build — llvm::Regex::match is a SEARCH over the
# pass name; one pattern per probe is the established protocol)
export IE_NPU_IR_PRINTING_FILTER="${IR_FILTER:-OneShotBufferizeVPU2VPUIP}"
export IE_NPU_IR_PRINTING_ORDER="${ORDER:-AFTER}"
export IE_NPU_IR_PRINTING_LOCATION="$OUT/$STEM.ir"
rm -f "$OUT/$STEM.ir"
# LOG_LEVEL stays default (no trace) — the dump alone is the deliverable
export IE_NPU_LOG_FILTER="${LOG_FILTER:-one-shot-bufferize}"
OPTS="${OPTS:-}"

echo "=== lfm-pf16: IR ${ORDER:-AFTER} OneShotBufferizeVPU2VPUIP -> $STEM ==="
bash "$HERE/mem-gate.sh" bash -c '
    ulimit -v 16000000
    cd '"$OUT"'
    nice -n 10 timeout 5400 "$0" vpux-golden "$1" "$2" -o '"$STEM"'.probe.blob --options "$3"
' "$ZEO" "$MODEL/openvino_model.xml" "$MODEL/openvino_model.bin" "$OPTS" >"$OUT/$STEM.log" 2>&1 || { echo "compile FAILED (see $OUT/$STEM.log)"; tail -5 "$OUT/$STEM.log"; exit 1; }
tail -1 "$OUT/$STEM.log"
ls -la "$OUT/$STEM.ir"
echo "the dump is at $OUT/$STEM.ir"
