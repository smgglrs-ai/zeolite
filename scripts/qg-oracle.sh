#!/usr/bin/env bash
# qg-oracle.sh — the QWEN campaign's reference-side oracle runbook (round 1,
# docs/vpux-qwen-golden.md). The same instrument set the DS runbook used
# (docs/vpux-dsgolden.md (b)/(h.1)/(j.3), scripts/ds-canonical-dump.sh +
# scripts/ds37-tree-probe.sh), pointed at the Qwen2.5-1.5B genai export:
#
#   golden   — the RELEASE-WHEEL oracle blob (the vcl loader dlopened from
#              the ov-libs wheel cache), compiled TWICE, sha256-compared
#              (byte-stability), frozen read-only under
#              ~/.cache/zeolite/qwen25-1.5b/ (the campaign namespace —
#              nothing ever lands in the dormant DS namespaces).
#   canon    — the DEVELOPER-BUILD canonical dump
#              (NPU_SERIALIZE_CANONICAL_MODEL=1, IE.cpp:6336-6357): the
#              post-nGraph graph entering the MLIR import (the mile-2
#              census + fold-VALUE gate target) + the nGraph gate run.
#   ie-exit  — the DEVELOPER-BUILD boundary IR dump entering
#              ConvertIEToVPUNCE (IE_NPU_IR_PRINTING_FILTER, ORDER=BEFORE)
#              — the IE-exit census ground truth.
#   tree     — the file-tree IR probe (enableIRPrintingToFileTree,
#              developer_config.cpp:271-273): ONE dev-build compile, every
#              matching pass boundary gets its own IR file. The round-2+
#              attribution instrument (the per-mile dump-first discipline).
#
# PROTOCOL (the campaign's memory rules): every compiler invocation runs
# under scripts/mem-gate.sh (host-wide exclusive + preflight) with
# `ulimit -v 16000000` (the 1.5B compile peaks ~7.1 GB RSS); nothing over
# 10 MB in /tmp — dumps live under ~/.cache/zeolite/refdump/qwen/.
#
# usage: scripts/qg-oracle.sh golden|canon|ie-exit|tree
set -euo pipefail

NPU_BIN=$HOME/.cache/zeolite/ov-src/bin/intel64/Release
OV_LIB=$NPU_BIN/lib
STAGE=$HOME/.cache/zeolite/refdump/stage
OUT=$HOME/.cache/zeolite/refdump/qwen
MODEL=$HOME/.cache/zeolite/qwen25-1.5b/genai
WHEEL_LIB=$HOME/.cache/zeolite/ov-libs/wheel/openvino/libs
HERE=$(cd "$(dirname "$0")" && pwd)
ZEO=${ZEO:-$HERE/../target/release/zeolite}
[ -x "$ZEO" ] || ZEO=$HERE/../target/debug/zeolite
[ -x "$ZEO" ] || { echo "build zeolite first (cargo build --release)"; exit 1; }
ZEO=$(cd "$(dirname "$ZEO")" && pwd)/$(basename "$ZEO")

mkdir -p "$STAGE" "$OUT"
for f in libopenvino_intel_npu_compiler_loader.so libopenvino_intel_npu_compiler.so; do
    [ -f "$NPU_BIN/$f" ] || { echo "missing $NPU_BIN/$f — run scripts/vpux-build-reference.sh"; exit 1; }
    cp -u "$NPU_BIN/$f" "$STAGE/$f"
done

run_ref() { # <ld_lib_path> <outblob> <log>
    bash "$HERE/mem-gate.sh" bash -c "
        ulimit -v 16000000
        cd '$OUT'
        timeout 1800 '$ZEO' vpux-golden '$MODEL/openvino_model.xml' '$MODEL/openvino_model.bin' \
            -o '$2' --options ''
    " >"$3" 2>&1 || { echo "compile FAILED (see $3)"; tail -5 "$3"; exit 1; }
    tail -1 "$3"
}

case ${1:-} in
golden)
    # the release-wheel oracle (the same .so the DS golden used — the
    # compiler binary is model-agnostic Intel code)
    export LD_LIBRARY_PATH="$WHEEL_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    unset ZEOLITE_VCL_LIB
    echo "=== qwen-genai: release-wheel golden blob, run 1 of 2 ==="
    run_ref "$WHEEL_LIB" "$OUT/qwen-genai.r1.blob" "$OUT/qwen-genai.r1.log"
    echo "=== qwen-genai: release-wheel golden blob, run 2 of 2 (byte-stability) ==="
    run_ref "$WHEEL_LIB" "$OUT/qwen-genai.r2.blob" "$OUT/qwen-genai.r2.log"
    s1=$(sha256sum "$OUT/qwen-genai.r1.blob" | cut -d' ' -f1)
    s2=$(sha256sum "$OUT/qwen-genai.r2.blob" | cut -d' ' -f1)
    if [ "$s1" != "$s2" ]; then
        echo "BYTE-INSTABLE: $s1 vs $s2 — NOT frozen"; exit 1
    fi
    size=$(stat -c%s "$OUT/qwen-genai.r1.blob")
    cp "$OUT/qwen-genai.r1.blob" "$MODEL/qwen-genai.blob"
    chmod a-w "$MODEL/qwen-genai.blob"
    echo "=== FROZEN: ~/.cache/zeolite/qwen25-1.5b/genai/qwen-genai.blob"
    echo "    $size bytes  sha256 $s1"
    ;;
canon)
    export LD_LIBRARY_PATH="$OV_LIB:$STAGE${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export ZEOLITE_VCL_LIB="$STAGE/libopenvino_intel_npu_compiler_loader.so"
    export NPU_SERIALIZE_CANONICAL_MODEL=1
    echo "=== qwen-genai: developer-build canonical dump ==="
    run_ref "$OV_LIB:$STAGE" "$OUT/qwen-canon.probe.blob" "$OUT/qwen-canon.log"
    ls -la "$OUT/Model0_canonical.xml" "$OUT/Model0_canonical.bin" | awk '{print "  canonical:", $NF, $5}'
    echo "=== the nGraph census + fold-soundness gate (zeolite vpux-ngraph) ==="
    bash "$HERE/mem-gate.sh" bash -c "
        ulimit -v 16000000; timeout 1800 '$ZEO' vpux-ngraph \
            '$MODEL/openvino_model.xml' '$MODEL/openvino_model.bin' \
            '$OUT/Model0_canonical.xml'
    " || true
    ;;
ie-exit)
    export LD_LIBRARY_PATH="$OV_LIB:$STAGE${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export ZEOLITE_VCL_LIB="$STAGE/libopenvino_intel_npu_compiler_loader.so"
    export IE_NPU_IR_PRINTING_FILTER="ConvertIEToVPUNCE"
    export IE_NPU_IR_PRINTING_ORDER="BEFORE"
    export IE_NPU_IR_PRINTING_LOCATION="$OUT/qwen-ie-exit.BEFORE.ir"
    rm -f "$OUT/qwen-ie-exit.BEFORE.ir"
    echo "=== qwen-genai: boundary IR dump entering ConvertIEToVPUNCE ==="
    run_ref "$OV_LIB:$STAGE" "$OUT/qwen-ie-exit.probe.blob" "$OUT/qwen-ie-exit.log"
    echo "  IR dump: $OUT/qwen-ie-exit.BEFORE.ir ($(wc -l < "$OUT/qwen-ie-exit.BEFORE.ir") lines)"
    ;;
tree)
    # the mile-50 filter set (the DS campaign's final attribution filter —
    # the same boundaries, the same instrument; the tree root is fresh)
    FILTER=${FILTER:-"canonicalizer|cse|adjust-layouts|convert-branches-concat-to-conv|propagate-affine-reshape|transpose-to-permute-cast|ConvertIEToVPUNCE|swap-operations|fuse-rope|decompose-attention|convert-precision-to-fp|convert-to-mem-permute|propagate-permute-cast|move-permute-post-eltwise|uniquify-branches|propagate-transpose"}
    export LD_LIBRARY_PATH="$OV_LIB:$STAGE${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export ZEOLITE_VCL_LIB="$STAGE/libopenvino_intel_npu_compiler_loader.so"
    export IE_NPU_IR_PRINTING_FILTER="$FILTER"
    export IE_NPU_IR_PRINTING_ORDER="before"
    export IE_NPU_IR_PRINT_TO_FILE_TREE=1
    export IE_NPU_IR_PRINTING_LOCATION="$OUT/qwen-tree"
    echo "=== qwen-genai: file-tree IR dump (BEFORE passes matching the filter) -> $OUT/qwen-tree ==="
    run_ref "$OV_LIB:$STAGE" "$OUT/qwen-tree.probe.blob" "$OUT/qwen-tree.log"
    du -sh "$OUT/qwen-tree"
    ls "$OUT/qwen-tree" | head -50
    ;;
*)
    echo "usage: $0 golden|canon|ie-exit|tree"; exit 2 ;;
esac
