#!/usr/bin/env bash
# lfmr1-armb-export.sh — the LLM Compressor campaign's rung-1 ARM B:
# reproduce the published `OpenVINO/LFM2.5-1.2B-Instruct-int4-gq-ov`
# quantization recipe through the corpus's own toolchain class
# (optimum-intel export → nncf.compress_weights INT4_SYM g128 r1.0),
# pinned to the artifact's recorded floor (optimum 2.3.0,
# transformers 5.2.0, openvino 2026.5.1).
#
# usage: scripts/lfmr1-armb-export.sh   (paths fixed to the campaign namespace)
set -euo pipefail

VENV=$HOME/.cache/zeolite/venvs/llmcomp
SRC=$HOME/.cache/zeolite/lfm25-1.2b/src          # LiquidAI/LFM2.5-1.2B-Instruct (HF)
DST=$HOME/.cache/zeolite/lfm25-1.2b/repro-b      # the reproduced OpenVINO IR

[ -f "$SRC/model.safetensors" ] || { echo "missing $SRC/model.safetensors"; exit 1; }
mkdir -p "$DST"

echo "[arm-b] optimum-intel export openvino --weight-format int4 --sym --group-size 128 --ratio 1.0"
"$VENV/bin/optimum-cli" export openvino \
    --model "$SRC" \
    --task text-generation-with-past \
    --weight-format int4 --sym --group-size 128 --ratio 1.0 \
    --trust-remote-code \
    "$DST"

echo "[arm-b] artifact:"
ls -la "$DST"
sha256sum "$DST/openvino_model.xml" "$DST/openvino_model.bin"
echo "[arm-b] oracle (the published artifact):"
sha256sum "$HOME/.cache/zeolite/lfm25-1.2b/openvino_model.xml" \
          "$HOME/.cache/zeolite/lfm25-1.2b/openvino_model.bin"
