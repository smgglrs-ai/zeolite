#!/bin/bash
# scripts/ds46-ref-ir.sh — MILE-46: the reference compiler's OWN IR dump at a
# given pass boundary on the DeepSeek genai entry (IE_NPU_IR_PRINTING_FILTER
# = a case-insensitive regex over PASS NAMES, ORDER=BEFORE|AFTER) — the
# barrier-graph structural diff surface (the vpux-refdump.sh method, the
# LLM model, the ds36-fa-before.ir protocol).
#
# Protocol: mem-gate + ulimit -v 24000000 + timeout 3600; the dump lives
# under ~/.cache/zeolite/refdump/ds-ie/ (never /tmp; these run to ~1.4 GB).
#
# usage: scripts/ds46-ref-ir.sh <stem> <filter-regex> <order>
set -euo pipefail

STEM=${1:?stem}
FILTER=${2:?filter regex}
ORDER=${3:-BEFORE}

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
export IE_NPU_IR_PRINTING_FILTER="$FILTER"
export IE_NPU_IR_PRINTING_ORDER="$ORDER"
export IE_NPU_IR_PRINTING_LOCATION="$OUT/$STEM-$ORDER.ir"
rm -f "$OUT/$STEM-$ORDER.ir"

echo "=== genai: reference IR $ORDER '$FILTER' -> $STEM ==="
bash "$HERE/mem-gate.sh" bash -c "
    ulimit -v 24000000
    cd '$OUT'
    timeout 3600 '$ZEO' vpux-golden '$MODEL/openvino_model.xml' '$MODEL/openvino_model.bin' \
        -o '$OUT/$STEM.probe.blob' --options ''
" >"$OUT/$STEM.log" 2>&1 || { echo "compile FAILED (see $OUT/$STEM.log)"; tail -5 "$OUT/$STEM.log"; exit 1; }
tail -1 "$OUT/$STEM.log"
if [ -s "$OUT/$STEM-$ORDER.ir" ]; then
    echo "  IR dump: $OUT/$STEM-$ORDER.ir ($(wc -l < "$OUT/$STEM-$ORDER.ir") lines)"
else
    echo "  NO IR DUMP PRODUCED"; exit 1
fi
