#!/bin/bash
# scripts/lfm-tiling-probe.sh <stem> — THE LFM CAMPAIGN'S MILE-25-STYLE
# VPUNN/TSA boundary probe (round 13, the ds-tiling-probe.sh form pointed
# at the LFM2.5-1.2B genai export): the reference compiler driven with
# OV_NPU_LOG_LEVEL=LOG_TRACE (IE_NPU_LOG_FILTER restricted to the tiling
# pass loggers) + the IR dump AFTER the tiling-family members.
#
# THE METHOD (the zdec13 VPUNN treatment, the ds25 precedent): the three
# strategy search ALGORITHMS (getSWLayerTilingStrategy / the HW
# pipelining search / getHwLayerTilingStrategiesWithCost over the closed
# prebuilt libvpu_cost_model) are the untranslated surface; the honest
# boundary is the reference's OWN values, pinned from its trace + AFTER
# dump. This probe pins (a) which ops the reference's TSA walks into a
# strategy search (the "Assign:" trace lines, tiling_strategy_
# assignment.cpp:125), (b) the chosen strategies (the tilingStrategy
# attrs in the AFTER dump; the search's own trace lines), (c) the arm
# classification (ISOLATED vs the large-filter PIPELINING vs the VPUNN
# cost search — "Sw ISOLATED tiling strategy" core/tiling.cpp:3627,
# "Found pipelining tiling strategy" generate_tiling.cpp:533, "Get
# tiling strategy based on VPUNN DPU+DMA cost" :137).
#
# mem-gated, ulimit -v 16000000, timeout 5400, everything under
# ~/.cache/zeolite/refdump/lfm/ (never /tmp).
#
# usage: scripts/lfm-tiling-probe.sh [stem]
set -euo pipefail

STEM=${1:-r13-tiling-trace}

NPU_BIN=$HOME/.cache/zeolite/ov-src/bin/intel64/Release
OV_LIB=$NPU_BIN/lib
STAGE=$HOME/.cache/zeolite/refdump/stage
OUT=$HOME/.cache/zeolite/refdump/lfm
MODEL=$HOME/.cache/zeolite/lfm25-1.2b/genai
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
# single-pattern IR dump (the multi-alternation regex produced an empty
# file on this developer build — llvm::Regex::match is a SEARCH over the
# pass name; one pattern per probe is the established protocol)
export IE_NPU_IR_PRINTING_FILTER="${IR_FILTER:-TilingStrategyAssignment}"
export IE_NPU_IR_PRINTING_ORDER="${ORDER:-AFTER}"
export IE_NPU_IR_PRINTING_LOCATION="$OUT/$STEM.ir"
rm -f "$OUT/$STEM.ir"
# the LOG_TRACE oracle (the zdec13 method): the tiling pass loggers only.
# THE OPTIONS FORM (model_preprocessor.cpp:283-294 prepareConfig):
# LOG_LEVEL="X" sets Logger::global(); the pipeline pass loggers come
# from config.get<OV::LOG_LEVEL>() — the value must ride --config AND
# be QUOTED (parseConfigString strips the quote delimiters; an unquoted
# value loses its first/last char in the ov::log::Level istream parse).
export IE_NPU_LOG_FILTER="${LOG_FILTER:-tiling-strategy-assignment}"
OPTS='LOG_LEVEL="LOG_TRACE" --config LOG_LEVEL="LOG_TRACE"'

echo "=== lfm-genai: LOG_TRACE (tiling loggers) + IR AFTER TSA -> $STEM"
bash "$HERE/mem-gate.sh" bash -c '
    ulimit -v 16000000
    cd '"$OUT"'
    timeout 5400 "$0" vpux-golden "$1" "$2" -o '"$STEM"'.probe.blob --options "$3"
' "$ZEO" "$MODEL/openvino_model.xml" "$MODEL/openvino_model.bin" "$OPTS" >"$OUT/$STEM.log" 2>&1 || { echo "compile FAILED (see $OUT/$STEM.log)"; tail -5 "$OUT/$STEM.log"; exit 1; }
tail -1 "$OUT/$STEM.log"
if [ -s "$OUT/$STEM.ir" ]; then
    echo "  IR dump: $OUT/$STEM.ir ($(du -h "$OUT/$STEM.ir" | cut -f1))"
else
    echo "  NO IR DUMP PRODUCED"
fi
echo "the trace is in $OUT/$STEM.log; grep 'Isolated tiling strategy\|Assign:\|Applying tiling' for the pins"
