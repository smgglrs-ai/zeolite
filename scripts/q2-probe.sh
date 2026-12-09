#!/usr/bin/env bash
# q2-probe.sh <filter-regex> <out-stem> — a single-pass IE-pipeline IR probe
# on the QWEN genai entry (the round-2 dump-anchored pin tool; the
# scripts/ds-ie-probe.sh instrument, pointed at the qwen campaign
# namespace — nothing ever lands in the dormant DS namespaces).
#
# Dumps the IR entering (ORDER=BEFORE, the default) or leaving
# (ORDER=AFTER) the FIRST pipeline member whose name matches the regex,
# under ~/.cache/zeolite/refdump/qwen/ (never /tmp).
#
# Protocol: mem-gated, ulimit -v 16000000 (the 1.5B compile peaks
# ~7.1 GB RSS), timeout 2400.
#
# usage: scripts/q2-probe.sh ConvertScatter q2-scatter-before
#        ORDER=AFTER scripts/q2-probe.sh ConvertScatter q2-scatter-after
set -euo pipefail

FILTER=$1
STEM=$2

NPU_BIN=$HOME/.cache/zeolite/ov-src/bin/intel64/Release
OV_LIB=$NPU_BIN/lib
STAGE=$HOME/.cache/zeolite/refdump/stage
OUT=$HOME/.cache/zeolite/refdump/qwen
MODEL=$HOME/.cache/zeolite/qwen25-1.5b/genai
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
export IE_NPU_IR_PRINTING_ORDER="${ORDER:-BEFORE}"
export IE_NPU_IR_PRINTING_LOCATION="$OUT/$STEM.ir"
rm -f "$OUT/$STEM.ir"

echo "=== qwen: dumping IR ${IE_NPU_IR_PRINTING_ORDER} passes matching '$FILTER' -> $STEM.ir ==="
bash "$HERE/mem-gate.sh" bash -c "
    ulimit -v 16000000
    cd '$OUT'
    timeout 2400 '$ZEO' vpux-golden '$MODEL/openvino_model.xml' '$MODEL/openvino_model.bin' \
        -o '$STEM.probe.blob' --options ''
" >"$OUT/$STEM.log" 2>&1 || { echo "compile FAILED (see $OUT/$STEM.log)"; tail -5 "$OUT/$STEM.log"; exit 1; }
tail -1 "$OUT/$STEM.log"
ls -la "$OUT/$STEM.ir"
