#!/bin/bash
# ds27-bufferize-probe.sh <stem> — the MILE-27 bufferization-boundary
# probe on the DeepSeek genai entry: the reference compiler's IR dump
# AFTER OneShotBufferizeVPU2VPUIP (the first backend-pipeline member
# past the DefaultHW exit — the tenth boundary's census target) + the
# pass's own LOG_TRACE logger.
#
# THE METHOD: the bufferization products (which VPU ops become
# VPUIP.SW.Kernel / NCEClusterTask / Copy / SubView / ConcatView, the
# RMS kernel entry selection rms_norm vs rms_norm_p00, the run-args
# forms) are pinned from the reference's OWN AFTER dump — the same
# ORDER=AFTER protocol as ds-tiling-probe.sh / the ds26 probes.
#
# Protocol: mem-gated, ulimit -v 16000000, timeout 2400, everything
# under ~/.cache/zeolite/refdump/ds-ie/ (never /tmp — the AFTER dump is
# multi-GB).
#
# usage: scripts/ds27-bufferize-probe.sh ds27-bufferize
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
    [ -f "$NPU_BIN/$f" ] || { echo "missing $NPU_BIN/$f — run scripts/vpux-build-reference.sh"; exit 1; }
    cp -u "$NPU_BIN/$f" "$STAGE/$f"
done

export LD_LIBRARY_PATH="$OV_LIB:$STAGE${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ZEOLITE_VCL_LIB="$STAGE/libopenvino_intel_npu_compiler_loader.so"
export IE_NPU_IR_PRINTING_FILTER="${IR_FILTER:-OneShotBufferizeVPU2VPUIP}"
export IE_NPU_IR_PRINTING_ORDER="${ORDER:-AFTER}"
export IE_NPU_IR_PRINTING_LOCATION="$OUT/$STEM.ir"
export IE_NPU_LOG_FILTER="${LOG_FILTER:-one-shot-bufferize}"
OPTS="${OPTS:-}"

echo "=== genai: IR ${ORDER:-AFTER} OneShotBufferizeVPU2VPUIP -> $STEM ==="
bash "$(dirname "$0")/mem-gate.sh" bash -c '
    ulimit -v 16000000
    cd '"$OUT"'
    timeout 2400 "$0" vpux-golden "$1" "$2" -o '"$STEM"'.probe.blob --options "$3"
' "$ZEO" "$MODEL/openvino_model.xml" "$MODEL/openvino_model.bin" "$OPTS" >"$OUT/$STEM.log" 2>&1 || { echo "compile FAILED (see $OUT/$STEM.log)"; tail -5 "$OUT/$STEM.log"; exit 1; }
tail -1 "$OUT/$STEM.log"
ls -la "$OUT/$STEM.ir"
echo "the dump is at $OUT/$STEM.ir; census it with scripts/ds-ie-census.py"
