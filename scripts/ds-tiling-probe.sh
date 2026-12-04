#!/bin/bash
# ds-tiling-probe.sh <stem> — the MILE-25 VPUNN/TSA boundary probe on the
# DeepSeek genai entry: the reference compiler driven with
# OV_NPU_LOG_LEVEL=LOG_TRACE (IE_NPU_LOG_FILTER restricted to the tiling
# pass loggers) + the IR dump AFTER the three tiling-family members
# (TSA assigns the tilingStrategy attrs; ApplyTiling applies them).
#
# THE METHOD (the zdec13 VPUNN treatment): libvpu_cost_model is a closed
# prebuilt library — the honest boundary is the reference's OWN values,
# pinned from its trace/dumps. This probe pins (a) which ops the
# reference's TSA walks into the ISOLATED strategy search, (b) the chosen
# strategies (the "Isolated tiling strategy:" trace lines, gather_dma.cpp
# :128; the tilingStrategy attrs in the AFTER dump), (c) ApplyTiling's
# products.
#
# Same protocol as ds-ie-probe.sh: mem-gated, ulimit -v 16000000,
# timeout 2400, everything under ~/.cache/zeolite/refdump/ds-ie/ (never
# /tmp — the AFTER dump is ~1.4 GB per section).
#
# usage: scripts/ds-tiling-probe.sh ds25-tiling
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
# single-pattern IR dump (the multi-alternation regex produced an empty
# file on this developer build — llvm::Regex::match is a SEARCH over the
# pass name; one pattern per probe is the established protocol anyway)
export IE_NPU_IR_PRINTING_FILTER="${IR_FILTER:-TilingStrategyAssignment}"
export IE_NPU_IR_PRINTING_ORDER="${ORDER:-AFTER}"
export IE_NPU_IR_PRINTING_LOCATION="$OUT/$STEM.ir"
# the LOG_TRACE oracle (the zdec13 method): the tiling pass loggers only.
# THE OPTIONS FORM (model_preprocessor.cpp:283-294 prepareConfig):
# LOG_LEVEL="X" sets Logger::global(); the pipeline pass loggers come
# from config.get<OV::LOG_LEVEL>() — the value must ride --config AND
# be QUOTED (parseConfigString strips the quote delimiters; an unquoted
# value loses its first/last char in the ov::log::Level istream parse).
export IE_NPU_LOG_FILTER="${LOG_FILTER:-tiling-strategy-assignment}"
OPTS='LOG_LEVEL="LOG_TRACE" --config LOG_LEVEL="LOG_TRACE"'

echo "=== genai: LOG_TRACE (tiling loggers) + IR AFTER TSA/OPT/ApplyTiling -> $STEM ==="
bash "$(dirname "$0")/mem-gate.sh" bash -c '
    ulimit -v 16000000
    cd '"$OUT"'
    timeout 2400 "$0" vpux-golden "$1" "$2" -o '"$STEM"'.probe.blob --options "$3"
' "$ZEO" "$MODEL/openvino_model.xml" "$MODEL/openvino_model.bin" "$OPTS" >"$OUT/$STEM.log" 2>&1 || { echo "compile FAILED (see $OUT/$STEM.log)"; tail -5 "$OUT/$STEM.log"; exit 1; }
tail -1 "$OUT/$STEM.log"
ls -la "$OUT/$STEM.ir"
echo "the trace is in $OUT/$STEM.log; grep 'Isolated tiling strategy\|Assign:\|Applying tiling' for the pins"
