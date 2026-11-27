#!/usr/bin/env bash
# Downloads the real ONNX models for the model-compiler scouting stage
# into ~/.cache/zeolite/models/ (NOT committed — only analysis artifacts
# and scripts live in the repo).
#
# URL notes (2026-11-27): the onnx/models GitHub repo stores model
# binaries in Git LFS, so the raw.githubusercontent.com URLs return a
# 130-byte LFS pointer, not the model. The media redirect
# (media.githubusercontent.com/media/<owner>/<repo>/<branch>/<path>)
# serves the actual bytes. The GitHub contents API was used to discover
# the layout: validated/<domain>/<task>/<model-family>/model/<file>.
set -euo pipefail

DEST="${HOME}/.cache/zeolite/models"
mkdir -p "$DEST"

BASE="https://media.githubusercontent.com/media/onnx/models/main"

fetch() {
    local path="$1" out="$2"
    if [[ -s "$DEST/$out" ]] && ! head -c 16 "$DEST/$out" | grep -q "version https://"; then
        echo "$DEST/$out: already present ($(stat -c%s "$DEST/$out") bytes)"
        return
    fi
    echo "downloading $out ..."
    curl -sL --fail -o "$DEST/$out" "$BASE/$path"
    echo "  -> $(stat -c%s "$DEST/$out") bytes"
}

# The classic 2-conv MNIST classifier (CNTK producer, f32, Conv+Add+Relu+
# MaxPool x2 + MatMul head) — the primary morning target.
fetch "validated/vision/classification/mnist/model/mnist-12.onnx" "mnist-12.onnx"
# The same model at opset 8 (attribute-style MaxPool pads).
fetch "validated/vision/classification/mnist/model/mnist-8.onnx" "mnist-8.onnx"
# Quantized variant (QOperator/QDQ graph — reference for what a quantized
# front-end would face; not compilable today).
fetch "validated/vision/classification/mnist/model/mnist-12-int8.onnx" "mnist-12-int8.onnx"
# A small real ImageNet classifier (conv1: 3->64, 3x3, stride 2 — fits the
# C_in<=4 rule; fire modules are 1x1 convs = pure C_in mixes).
fetch "validated/vision/classification/squeezenet/model/squeezenet1.1-7.onnx" "squeezenet1.1-7.onnx"

echo
sha256sum "$DEST"/*.onnx
