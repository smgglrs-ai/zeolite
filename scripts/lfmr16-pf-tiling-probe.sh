#!/bin/bash
# scripts/lfmr16-pf-tiling-probe.sh <stem> — THE LFM CAMPAIGN'S
# TILING-BOUNDARY PROBE ON THE PREFILL FORM (the --input-size 16 genai
# export, repro-b/genai-pf16): the lfm-tiling-probe.sh (r13 decode)
# method pointed at the 16-token-chunk graph — the reference compiler
# driven with OV_NPU_LOG_LEVEL=LOG_TRACE + the IR dump AFTER
# TilingStrategyAssignment.
#
# THE BOUNDARY (zeolite issue #1, the rung-1.5 ladder): the zeolite-side
# prefill walk stops at DHW member 38 VPU.TilingStrategyAssignment on
# the [1,16,16,6144]→[1,16,2,6144] F16 VPU.NCE.AveragePool (the
# ISOLATED arm, no pinned signature). This probe pins the reference's
# OWN values for the whole family — (a) which ops the TSA walks into a
# strategy search (the "Assign:" trace lines,
# tiling_strategy_assignment.cpp:125), (b) the chosen strategies (the
# tilingStrategy attrs in the AFTER dump + the searches' own trace
# lines), (c) the arm classification (ISOLATED vs the large-filter
# PIPELINING vs the VPUNN cost search — "Sw ISOLATED tiling strategy"
# core/tiling.cpp:3627, "Found pipelining tiling strategy"
# generate_tiling.cpp:533, "Get tiling strategy based on VPUNN DPU+DMA
# cost" :137), and (d) the OutputPipelineTiling adjustments
# (output_pipeline_tiling.cpp:152-262 — the "Skip as current strategy
# is already pipelining" vs the adjustment split).
#
# IE_NPU_LOG_FILTER is a REGEX over the logger names (logger.cpp:72-86):
# the alternation "tiling-strategy-assignment|output-pipeline-tiling"
# captures BOTH tiling-family loggers in one trace (the decode r13 form
# needed two probes — one per logger).
#
# mem-gated, niced, ulimit -v 16000000, timeout 5400, everything under
# ~/.cache/zeolite/refdump/lfm/ (never /tmp).
#
# usage: scripts/lfmr16-pf-tiling-probe.sh [stem]
set -euo pipefail

STEM=${1:-r16-pf-tiling}

NPU_BIN=$HOME/.cache/zeolite/ov-src/bin/intel64/Release
OV_LIB=$NPU_BIN/lib
STAGE=$HOME/.cache/zeolite/refdump/stage
OUT=$HOME/.cache/zeolite/refdump/lfm
MODEL=$HOME/.cache/zeolite/lfm25-1.2b/repro-b/genai-pf16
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
# the LOG_TRACE oracle (the zdec13 method): BOTH tiling loggers — the
# LOG_FILTER regex alternation (logger.cpp:72-86) matches
# [tiling-strategy-assignment] and [output-pipeline-tiling] in one run.
# THE OPTIONS FORM (model_preprocessor.cpp:283-294 prepareConfig):
# LOG_LEVEL="X" sets Logger::global(); the pipeline pass loggers come
# from config.get<OV::LOG_LEVEL>() — the value must ride --config AND
# be QUOTED (parseConfigString strips the quote delimiters; an unquoted
# value loses its first/last char in the ov::log::Level istream parse).
export IE_NPU_LOG_FILTER="${LOG_FILTER:-tiling-strategy-assignment|output-pipeline-tiling}"
OPTS='LOG_LEVEL="LOG_TRACE" --config LOG_LEVEL="LOG_TRACE"'

echo "=== lfm-pf16: LOG_TRACE (both tiling loggers) + IR AFTER TSA -> $STEM"
bash "$HERE/mem-gate.sh" bash -c '
    ulimit -v 16000000
    cd '"$OUT"'
    nice -n 10 timeout 5400 "$0" vpux-golden "$1" "$2" -o '"$STEM"'.probe.blob --options "$3"
' "$ZEO" "$MODEL/openvino_model.xml" "$MODEL/openvino_model.bin" "$OPTS" >"$OUT/$STEM.log" 2>&1 || { echo "compile FAILED (see $OUT/$STEM.log)"; tail -5 "$OUT/$STEM.log"; exit 1; }
tail -1 "$OUT/$STEM.log"
if [ -s "$OUT/$STEM.ir" ]; then
    echo "  IR dump: $OUT/$STEM.ir ($(du -h "$OUT/$STEM.ir" | cut -f1))"
else
    echo "  NO IR DUMP PRODUCED"
fi
echo "the trace is in $OUT/$STEM.log; grep 'Isolated tiling strategy\|Assign:\|pipelining tiling strategy\|VPUNN DPU+DMA' for the pins"
