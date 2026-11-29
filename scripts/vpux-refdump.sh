#!/bin/bash
# vpux-refdump.sh — the REFERENCE-SIDE pre-conversion IR dump (wave-7
# stage 2a, mission item 1: "the recorded follow-up that unblocks
# everything").
#
# Drives the REAL compiler — a DEVELOPER build of npu_compiler 0ce4ad625
# (VPUX_DEVELOPER_BUILD=1, so DeveloperConfig parses the
# IE_NPU_IR_PRINTING_* env vars the release wheel .so compiles out;
# developer_config.cpp:37-50) — over a corpus entry and captures the IR
# at the requested pipeline position via IE_NPU_IR_PRINTING_FILTER
# (a case-insensitive regex over PASS NAMES) + IE_NPU_IR_PRINTING_ORDER
# (BEFORE = the IR entering the pass).
#
# The default filter dumps the IR entering ConvertIEToVPUNCE — the
# ground-truth pre-conversion IR the reference actually had, to diff
# against the substrate's pinned inventories (tests/
# vpux_wave6_oracle.rs, stage 24). The diff IS the stage-2a work list.
#
# PROTOCOL (same as vpux-golden.sh): one model at a time,
# `ulimit -v 6000000` + `timeout 300`; nothing over 10 MB in /tmp —
# dumps live under ~/.cache/zeolite/refdump/.
#
# The developer build (scripts/vpux-build-reference.sh):
#   npu_compiler   /home/fdupont/Code/github.com/openvinotoolkit/npu_compiler
#                  build-x86_64/Release  (preset developer-build-release,
#                  ENABLE_TESTS=OFF; OPENVINO_HOME=~/.cache/zeolite/ov-src
#                  at the pinned commit 88f8c6bf7c46 from openvino_config.json)
# The vcl loader + libopenvino_intel_npu_compiler.so are staged into a
# private dir (the loader dlopens the compiler .so from ITS OWN
# directory — vcl_compiler_loader.cpp:30-33 make_plugin_library_name(
# get_ov_lib_path(), "openvino_intel_npu_compiler")); LD_LIBRARY_PATH
# pulls our OpenVINO build's libopenvino.so. The blob this produces is
# byte-identical to the golden (compiler determinism, pinned revision).
#
# usage:
#   scripts/vpux-refdump.sh mnist-12 [filter-regex] [order]
#   scripts/vpux-refdump.sh zdec2
set -euo pipefail

NPU=/home/fdupont/Code/github.com/openvinotoolkit/npu_compiler
# the npu_compiler build's CMAKE_*_OUTPUT_DIRECTORY points at the OV
# build's bin dir (the developer-package inherit) — the loader + the
# compiler .so both land there
NPU_BIN=$HOME/.cache/zeolite/ov-src/bin/intel64/Release
OV_LIB=$HOME/.cache/zeolite/ov-src/bin/intel64/Release/lib
STAGE=~/.cache/zeolite/refdump/stage
OUT=~/.cache/zeolite/refdump
CORPUS=~/.cache/zeolite/compiler-goldens/corpus
ZEO=$(dirname "$0")/../target/release/zeolite
[ -x "$ZEO" ] || ZEO=$(dirname "$0")/../target/debug/zeolite
[ -x "$ZEO" ] || { echo "build zeolite first (cargo build)"; exit 1; }

entry=$1
FILTER=${2:-ConvertIEToVPUNCE}
ORDER=${3:-BEFORE}

mkdir -p "$STAGE" "$OUT"
# stage the loader + the developer compiler .so side by side
for f in libopenvino_intel_npu_compiler_loader.so libopenvino_intel_npu_compiler.so; do
    [ -f "$NPU_BIN/$f" ] || { echo "missing $NPU_BIN/$f — run scripts/vpux-build-reference.sh"; exit 1; }
    cp -u "$NPU_BIN/$f" "$STAGE/$f"
done

xml="$CORPUS/$entry.xml"
bin="$CORPUS/$entry.bin"
[ -f "$xml" ] || { echo "unknown entry $entry"; exit 1; }

export LD_LIBRARY_PATH="$OV_LIB:$STAGE${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ZEOLITE_VCL_LIB="$STAGE/libopenvino_intel_npu_compiler_loader.so"
export IE_NPU_IR_PRINTING_FILTER="$FILTER"
export IE_NPU_IR_PRINTING_ORDER="$ORDER"
export IE_NPU_IR_PRINTING_LOCATION="$OUT/$entry.$ORDER.ir"
rm -f "$OUT/$entry.$ORDER.ir"

echo "=== $entry: dumping IR $ORDER passes matching '$FILTER' ==="
if ( ulimit -v 6000000; timeout 300 "$ZEO" vpux-golden "$xml" "$bin" \
        -o "$OUT/$entry.probe.blob" --options "" ) >"$OUT/$entry.log" 2>&1; then
    tail -1 "$OUT/$entry.log"
else
    echo "  compile FAILED (see $OUT/$entry.log)"; tail -5 "$OUT/$entry.log"; exit 1
fi
if [ -s "$OUT/$entry.$ORDER.ir" ]; then
    echo "  IR dump: $OUT/$entry.$ORDER.ir ($(wc -l < "$OUT/$entry.$ORDER.ir") lines)"
else
    echo "  NO IR DUMP PRODUCED (filter matched nothing, or developer env vars inactive)"
    exit 1
fi
