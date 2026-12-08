#!/bin/bash
# vpux-golden.sh — the npu_compiler equivalence harness (wave 0, docs/vpux-translation.md).
#
# Drives the REAL compiler (vcl C ABI via `zeolite vpux-golden`, NPU40XX /
# device 0x643E) over the fixed corpus and stores golden blobs + sha256s +
# compile WALL TIMES (the perf baseline) under ~/.cache/zeolite/compiler-goldens/.
#
# PROTOCOL (memory rules + honest baselines):
#   - one model at a time, `ulimit -v 6000000` (6 GB) + `timeout 300`
#   - nothing over 10 MB ever staged in /tmp; blobs live in the cache dir
#   - models stay where they are (manifest records paths + sha256)
#
# usage:
#   scripts/vpux-golden.sh                  # generate goldens + manifest (1 run each)
#   scripts/vpux-golden.sh --runs 5         # perf baseline: N runs, MEDIAN compile time
#   scripts/vpux-golden.sh --only NAME      # a single corpus entry
#
# The corpus (fixed; DO NOT change entries without re-baselining everything):
#   zattn-rope      OV IR   single internal RoPE op                (oracle, mode 0)
#   zattn-gqa-rot   OV IR   internal GroupQueryAttention + RoPE    (oracle, mode 1)
#   zattn-m4        OV IR   [4,128]x[128,8] MatMul                 (oracle, mode 2)
#   mnist-12        ONNX->OV IR  the MNIST-12 classifier           (22 ops)
#   deepseek-r1-1.5b  OV IR  DeepSeek-R1-Distill-Qwen-1.5B int4    (the full LLM)
set -euo pipefail

GOLDENS=~/.cache/zeolite/compiler-goldens
CORPUS=$GOLDENS/corpus
ZEO=$(dirname "$0")/../target/release/zeolite
[ -x "$ZEO" ] || ZEO=$(dirname "$0")/../target/debug/zeolite
[ -x "$ZEO" ] || { echo "build zeolite first (cargo build)"; exit 1; }

# The loader's inner dlopen (libopenvino_intel_npu_compiler.so) needs the
# wheel's TBB; the oracle harness ran with the same LD_LIBRARY_PATH.
export LD_LIBRARY_PATH=~/.cache/zeolite/ov-libs/wheel/openvino/libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}

RUNS=1
ONLY=""
while [ $# -gt 0 ]; do
    case "$1" in
        --runs) RUNS=$2; shift 2 ;;
        --only) ONLY=$2; shift 2 ;;
        *) echo "usage: $0 [--runs N] [--only NAME]"; exit 2 ;;
    esac
done

mkdir -p "$GOLDENS"

entry() { # name xml bin [ulimit_kb] [timeout_s]
    local name=$1 xml=$2 bin=$3
    local ulim=${4:-6000000} tlim=${5:-300}
    # REGULATORY HALT (2026-12-08): the deepseek* entries are DORMANT —
    # never run them (their goldens stay pinned on disk, read-only).
    # Explicit opt-in is refused too; the campaign target is qwen-genai.
    case "$name" in deepseek*)
        echo "=== $name === SKIPPED (dormant — 2026-12-08 regulatory halt)"
        return ;;
    esac
    if [ -n "$ONLY" ] && [ "$ONLY" != "$name" ]; then return; fi
    echo "=== $name ==="
    local t_xml t_bin
    t_xml=$(sha256sum "$xml" | cut -d' ' -f1)
    t_bin=$(sha256sum "$bin" | cut -d' ' -f1)

    local times=() rc=0
    for r in $(seq 1 "$RUNS"); do
        # one model at a time, address-space cap, wall cap (the deepseek-genai
        # entry needs more: the reference compiler peaks at ~7.1 GB RSS on the
        # full 1.5B graph — the 6 GB default cap fails with std::bad_alloc)
        if ( ulimit -v "$ulim"; timeout "$tlim" "$ZEO" vpux-golden "$xml" "$bin" \
                -o "$GOLDENS/$name.blob" --options "" ) >"$GOLDENS/$name.log" 2>&1; then
            times+=($(grep -oP 'compile \K[0-9.]+' "$GOLDENS/$name.log" | tail -1 || true))
        else
            rc=1
        fi
    done

    if [ $rc -ne 0 ] || [ ! -f "$GOLDENS/$name.blob" ]; then
        echo "  FAILED (see $GOLDENS/$name.log)"; tail -3 "$GOLDENS/$name.log" || true
        echo "{\"name\": \"$name\", \"status\": \"FAILED\"}" > "$GOLDENS/$name.result.json"
        return
    fi
    local t_blob size
    t_blob=$(sha256sum "$GOLDENS/$name.blob" | cut -d' ' -f1)
    size=$(stat -c%s "$GOLDENS/$name.blob")
    local median
    median=$(printf '%s\n' "${times[@]}" | sort -g | awk '{a[NR]=$1} END {print (NR%2)?a[(NR+1)/2]:(a[NR/2]+a[NR/2+1])/2}')
    echo "  blob $size bytes sha256 $t_blob  compile(median of $RUNS) ${median}s"
    cat > "$GOLDENS/$name.result.json" <<EOF
{"name": "$name", "status": "OK", "xml": "$xml", "xml_sha256": "$t_xml",
 "bin": "$bin", "bin_sha256": "$t_bin", "blob": "$GOLDENS/$name.blob",
 "blob_sha256": "$t_blob", "blob_size": $size, "compile_seconds_median": $median,
 "compile_seconds_runs": [$(printf '%s,' "${times[@]}" | sed 's/,$//')]}
EOF
}

entry zattn-rope      "$CORPUS/zattn-rope.xml"     "$CORPUS/zattn-rope.bin"
entry zattn-gqa-rot   "$CORPUS/zattn-gqa-rot.xml"  "$CORPUS/zattn-gqa-rot.bin"
entry zattn-m4        "$CORPUS/zattn-m4.xml"       "$CORPUS/zattn-m4.bin"
entry zdec2           "$CORPUS/zdec2.xml"          "$CORPUS/zdec2.bin"
entry mnist-12        "$CORPUS/mnist-12.xml"       "$CORPUS/mnist-12.bin"
entry deepseek-r1-1.5b ~/.cache/zeolite/deepseek-r1-1.5b/openvino_model.xml \
                       ~/.cache/zeolite/deepseek-r1-1.5b/openvino_model.bin
# The COMPILABLE DeepSeek entry (replaces the negative golden as the
# equivalence target; the negative entry above stays as the rejection
# golden): the OpenVINO NPU genai export — the stateful optimum export run
# through the plugin's own model prep (stateful->stateless + static KV
# window reshape, scripts/dsgolden-export.py). The reference compiler
# ACCEPTS this IR (peak RSS ~7.1 GB, compile ~26 s) — hence the raised
# caps; the 6 GB default fails with std::bad_alloc.
entry deepseek-genai  ~/.cache/zeolite/deepseek-r1-1.5b-genai/openvino_model.xml \
                       ~/.cache/zeolite/deepseek-r1-1.5b-genai/openvino_model.bin \
                       16000000 900
# DORMANT (2026-12-08 regulatory halt): the deepseek entries above stay
# pinned but are NOT run — do not invoke them. The campaign's live LLM
# entry is the QWEN replacement target (same class, Apache-2.0):
entry qwen-genai      ~/.cache/zeolite/qwen25-1.5b/genai/openvino_model.xml \
                       ~/.cache/zeolite/qwen25-1.5b/genai/openvino_model.bin \
                       16000000 900

# Roll up the manifest.
python3 - "$GOLDENS" <<'EOF'
import glob, json, sys
g = sys.argv[1]
results = []
for p in sorted(glob.glob(f"{g}/*.result.json")):
    results.append(json.load(open(p)))
json.dump(results, open(f"{g}/manifest.json", "w"), indent=1)
ok = [r for r in results if r.get("status") == "OK"]
print(f"manifest: {len(ok)}/{len(results)} entries OK -> {g}/manifest.json")
EOF
