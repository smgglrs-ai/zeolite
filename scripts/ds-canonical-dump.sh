#!/bin/bash
# ds-canonical-dump.sh — THE REFERENCE'S POST-nGraph GRAPH for the
# DeepSeek genai entry (stage38-dsngraph, the second mile's gate target).
#
# The developer-build reference compiler (the same npu_compiler
# 0ce4ad625 build scripts/vpux-refdump.sh stages, VPUX_DEVELOPER_BUILD=1)
# serializes the ov::Model AFTER `NGraphPasses::runNGraphPasses`
# (IE.cpp:6336-6357, the `NPU_SERIALIZE_CANONICAL_MODEL` env var) — the
# exact graph state entering the MLIR import. This script captures it:
#
#   Model0_canonical.xml — the post-pipeline graph (3873 layers on the
#                          genai entry: the census our ngraph_passes.rs
#                          translation must reproduce)
#   Model0_canonical.bin — the serialized weights (incl. the FOLDED
#                          constants' bytes — the ground truth for fold
#                          VALUE verification)
#
# PROTOCOL: one model at a time, `ulimit -v 16000000` (the 1.5B compile
# peaks at ~7.1 GB RSS — the 6 GB default cap fails with std::bad_alloc),
# `timeout 600`; nothing over 10 MB in /tmp — the dump lives under
# ~/.cache/zeolite/refdump/ds-canonical/ (the canonical bin is 1.1 GB).
#
# NB: the blob this build produces is 64 B smaller than the golden
# (1530478680 vs 1530478744, sha 1201a4d7… vs 27e67e8c…) — a dev-build
# vs release-wheel difference independent of this env var (verified by
# a control run WITHOUT it producing the identical 1201a4d7… blob). The
# canonical XML is a faithful dump of the graph state the golden compile
# saw.
#
# usage: scripts/ds-canonical-dump.sh

set -euo pipefail

NPU_BIN=$HOME/.cache/zeolite/ov-src/bin/intel64/Release
OV_LIB=$NPU_BIN/lib
STAGE=$HOME/.cache/zeolite/refdump/stage
OUT=$HOME/.cache/zeolite/refdump/ds-canonical
MODEL=$HOME/.cache/zeolite/deepseek-r1-1.5b-genai
ZEO=$(dirname "$0")/../target/release/zeolite
[ -x "$ZEO" ] || ZEO=$(dirname "$0")/../target/debug/zeolite
[ -x "$ZEO" ] || { echo "build zeolite first (cargo build)"; exit 1; }

mkdir -p "$STAGE" "$OUT"
for f in libopenvino_intel_npu_compiler_loader.so libopenvino_intel_npu_compiler.so; do
    [ -f "$NPU_BIN/$f" ] || { echo "missing $NPU_BIN/$f — run scripts/vpux-build-reference.sh"; exit 1; }
    cp -u "$NPU_BIN/$f" "$STAGE/$f"
done

export LD_LIBRARY_PATH="$OV_LIB:$STAGE${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ZEOLITE_VCL_LIB="$STAGE/libopenvino_intel_npu_compiler_loader.so"
export NPU_SERIALIZE_CANONICAL_MODEL=1

cd "$OUT"
echo "=== compiling the genai entry with NPU_SERIALIZE_CANONICAL_MODEL=1 ==="
( ulimit -v 16000000; timeout 600 "$ZEO" vpux-golden \
        "$MODEL/openvino_model.xml" "$MODEL/openvino_model.bin" \
        -o ds-canonical.probe.blob --options "" )
echo "=== canonical dump: $(ls -la Model0_canonical.xml Model0_canonical.bin | awk '{print $NF, $5}')"

# THE GATE: our nGraph pass pipeline vs the canonical dump
echo "=== the census + fold-soundness gate (zeolite vpux-ngraph) ==="
( ulimit -v 16000000; timeout 900 "$ZEO" vpux-ngraph \
        "$MODEL/openvino_model.xml" "$MODEL/openvino_model.bin" \
        "$OUT/Model0_canonical.xml" )
