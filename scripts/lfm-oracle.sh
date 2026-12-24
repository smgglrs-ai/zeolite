#!/usr/bin/env bash
# lfm-oracle.sh — the LFM campaign's reference-side oracle runbook (round 1,
# docs/vpux-lfm-golden.md). The same instrument set the QWEN campaign used
# (scripts/qg-oracle.sh, docs/vpux-qwen-golden.md (b)), pointed at the
# LFM2.5-1.2B genai export (scripts/lfm-export.py's product):
#
#   golden   — the RELEASE-WHEEL oracle blob (the vcl loader dlopened from
#              the ov-libs wheel cache), compiled TWICE, sha256-compared
#              (byte-stability), frozen read-only under
#              ~/.cache/zeolite/lfm25-1.2b/ (the campaign namespace — nothing
#              ever lands in the ds/qwen namespaces).
#   canon    — the DEVELOPER-BUILD canonical dump
#              (NPU_SERIALIZE_CANONICAL_MODEL=1, IE.cpp:6336-6357): the
#              post-nGraph graph entering the MLIR import + the nGraph gate.
#   ie-exit  — the DEVELOPER-BUILD boundary IR dump entering
#              ConvertIEToVPUNCE (IE_NPU_IR_PRINTING_FILTER, ORDER=BEFORE)
#              — the IE-exit census ground truth.
#
# PROTOCOL (the campaign's memory rules): every compiler invocation runs
# under scripts/mem-gate.sh (host-wide exclusive + preflight); nothing over
# 10 MB in /tmp — dumps live under ~/.cache/zeolite/refdump/lfm/.
#
# usage: scripts/lfm-oracle.sh golden|canon|ie-exit
set -euo pipefail

NPU_BIN=$HOME/.cache/zeolite/ov-src/bin/intel64/Release
OV_LIB=$NPU_BIN
STAGE=$HOME/.cache/zeolite/refdump/stage
OUT=$HOME/.cache/zeolite/refdump/lfm
MODEL=$HOME/.cache/zeolite/lfm25-1.2b/genai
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
    # the release-wheel oracle (the same .so the qwen/ds goldens used — the
    # compiler binary is model-agnostic Intel code)
    export LD_LIBRARY_PATH="$WHEEL_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    unset ZEOLITE_VCL_LIB
    echo "=== lfm-genai: release-wheel golden blob, run 1 of 2 ==="
    run_ref "$WHEEL_LIB" "$OUT/lfm-genai.r1.blob" "$OUT/lfm-genai.r1.log"
    echo "=== lfm-genai: release-wheel golden blob, run 2 of 2 (byte-stability) ==="
    run_ref "$WHEEL_LIB" "$OUT/lfm-genai.r2.blob" "$OUT/lfm-genai.r2.log"
    s1=$(sha256sum "$OUT/lfm-genai.r1.blob" | cut -d' ' -f1)
    s2=$(sha256sum "$OUT/lfm-genai.r2.blob" | cut -d' ' -f1)
    if [ "$s1" != "$s2" ]; then
        echo "BYTE-INSTABLE: $s1 vs $s2 — NOT frozen"; exit 1
    fi
    size=$(stat -c%s "$OUT/lfm-genai.r1.blob")
    cp "$OUT/lfm-genai.r1.blob" "$MODEL/lfm-genai.blob"
    chmod a-w "$MODEL/lfm-genai.blob"
    echo "=== FROZEN: ~/.cache/zeolite/lfm25-1.2b/genai/lfm-genai.blob"
    echo "    $size bytes  sha256 $s1"
    ;;
canon)
    export LD_LIBRARY_PATH="$OV_LIB:$STAGE${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export ZEOLITE_VCL_LIB="$STAGE/libopenvino_intel_npu_compiler_loader.so"
    export NPU_SERIALIZE_CANONICAL_MODEL=1
    echo "=== lfm-genai: developer-build canonical dump ==="
    run_ref "$OV_LIB:$STAGE" "$OUT/lfm-canon.probe.blob" "$OUT/lfm-canon.log"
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
    export IE_NPU_IR_PRINTING_LOCATION="$OUT/lfm-ie-exit.BEFORE.ir"
    rm -f "$OUT/lfm-ie-exit.BEFORE.ir"
    echo "=== lfm-genai: boundary IR dump entering ConvertIEToVPUNCE ==="
    run_ref "$OV_LIB:$STAGE" "$OUT/lfm-ie-exit.probe.blob" "$OUT/lfm-ie-exit.log"
    echo "  IR dump: $OUT/lfm-ie-exit.BEFORE.ir ($(wc -l < "$OUT/lfm-ie-exit.BEFORE.ir") lines)"
    ;;
*)
    echo "usage: $0 golden|canon|ie-exit"; exit 2 ;;
esac
