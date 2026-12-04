#!/bin/bash
# ds-ie-probe.sh <filter-regex> <out-stem> — a single-pass IE-pipeline IR
# probe on the DeepSeek genai entry (the mile-4 dump-anchored pin tool).
#
# The ov_ext int4 K-split decompression builder is NOT identifiable from
# the ConvertIEToVPUNCE.BEFORE exit dump alone (every op in the chain
# carries the cloned MatMul loc — no pass suffix survives). This script
# dumps the IR entering the FIRST pipeline member whose name matches the
# regex, so the builder can be pinned by bisection: count IE.Convolution
# / IE.AvgPool at successive member boundaries.
#
# Same protocol as ds-canonical-dump.sh: mem-gated, ulimit -v 16000000
# (the 1.5B compile peaks at ~7.1 GB RSS), timeout 600, dumps under
# ~/.cache/zeolite/refdump/ds-ie/ (never /tmp).
#
# usage: scripts/ds-ie-probe.sh HandleLargeKernels probe-hlk
#        ORDER=AFTER scripts/ds-ie-probe.sh ConvertIEToVPUNCE ds20-nce-after
#            (the AFTER form — the section at the pass's EXIT)
set -euo pipefail

FILTER=$1
STEM=$2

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
export IE_NPU_IR_PRINTING_FILTER="$FILTER"
# ORDER=AFTER dumps the section at the pass's EXIT (the mile-17
# probe-ds17-mpe-after precedent); BEFORE (the default, the bisection
# form) dumps the section ENTERING it.
export IE_NPU_IR_PRINTING_ORDER="${ORDER:-BEFORE}"
export IE_NPU_IR_PRINTING_LOCATION="$OUT/$STEM.ir"

echo "=== genai: dumping IR ${IE_NPU_IR_PRINTING_ORDER} passes matching '$FILTER' -> $STEM.ir ==="
bash "$(dirname "$0")/mem-gate.sh" bash -c "
    ulimit -v 16000000
    cd '$OUT'
    timeout 2400 '$ZEO' vpux-golden '$MODEL/openvino_model.xml' '$MODEL/openvino_model.bin' \
        -o '$STEM.probe.blob' --options ''
" >"$OUT/$STEM.log" 2>&1 || { echo "compile FAILED (see $OUT/$STEM.log)"; tail -5 "$OUT/$STEM.log"; exit 1; }
tail -1 "$OUT/$STEM.log"
ls -la "$OUT/$STEM.ir"
