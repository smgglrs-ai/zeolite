#!/usr/bin/env python3
r"""lfmr1-arma.py — the LLM Compressor campaign's rung-1 ARM A.

The published recipe through llm-compressor (the campaign's named tool):
oneshot PTQ, data-free RTN weight quantization matching the corpus recipe's
own algorithm class (`quant_method: default`), then save in
compressed-tensors format for the OpenVINO IR export.

Scheme mapping (published artifact → llm-compressor):
  - Linear/MatMul weights: i4, symmetric, group_size 128
    (the 92 i4 consts `[out, 16, 128]` + f16 `[out, groups, 1]` scales)
  - embed_tokens (== tied lm_head): u8 asymmetric per-channel
    (`[65536, 2048]` u8 + `[65536, 1]` zero_point/scale)
  - the 10 temporal depthwise convs stay bf16 (llm-compressor targets
    Linear/Embedding; the conv int8-asym class is the recorded delta)

usage: scripts/lfmr1-arma.py   (paths fixed to the campaign namespace)
"""

import sys
from pathlib import Path

from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationScheme,
    QuantizationStrategy,
    QuantizationType,
)
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from transformers import AutoModelForCausalLM, AutoTokenizer

SRC = Path.home() / ".cache/zeolite/lfm25-1.2b/src"
DST = Path.home() / ".cache/zeolite/lfm25-1.2b/repro-a"

LINEAR_SCHEME = QuantizationScheme(
    targets=["Linear"],
    weights=QuantizationArgs(
        num_bits=4,
        type=QuantizationType.INT,
        strategy=QuantizationStrategy.GROUP,
        group_size=128,
        symmetric=True,
        dynamic=False,
    ),
)
EMBED_SCHEME = QuantizationScheme(
    targets=["Embedding"],
    weights=QuantizationArgs(
        num_bits=8,
        type=QuantizationType.INT,
        strategy=QuantizationStrategy.CHANNEL,
        symmetric=False,
        dynamic=False,
    ),
)


def main() -> int:
    model = AutoModelForCausalLM.from_pretrained(SRC, dtype="auto")
    tokenizer = AutoTokenizer.from_pretrained(SRC)

    recipe = QuantizationModifier(
        config_groups={
            "linear_int4_sym_g128": LINEAR_SCHEME,
            "embed_int8_asym": EMBED_SCHEME,
        },
        ignore=["lm_head"],  # tied to embed_tokens; the embed scheme owns it
    )
    oneshot(model=model, recipe=recipe, pipeline="datafree")

    DST.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(DST, save_compressed=True)
    tokenizer.save_pretrained(DST)
    print(f"[arm-a] saved {DST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
