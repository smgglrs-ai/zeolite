#!/usr/bin/env python3
"""dsgolden-export.py — the OpenVINO NPU genai export of DeepSeek-R1-Distill-Qwen-1.5B.

Produces the static-shaped, NPU-compilable OV IR from the stateful optimum
export (the honest-negative corpus entry, docs/vpux-corpus.md) by replicating
the OpenVINO NPU plugin's LLM ("NPUW LLM") model preparation, which is the
graph the reference npu_compiler actually compiles for GenAI on NPU.

Reference (ov-src = the pinned OpenVINO checkout, commit 88f8c6bf):
  - src/plugins/intel_npu/src/plugin/npuw/llm_compiled_model.cpp:947
        ov::pass::StatefulToStateless().run_on_model(kvcache_model);
    (the stateful optimum export — ReadValue/Assign KV cache — becomes a
    stateless model with past-KV Parameters + present-KV Results)
  - llm_compiled_model.cpp:956  ConvertPrecision(bf16 -> f16)
  - llm_compiled_model.cpp:1052-1058 (generate variants) ->
    npuw_transformations/reshape_to_static.cpp:16-160 `reshape_to_static`:
        input_size = NPUW_LLM_MAX_GENERATION_TOKEN_LEN  (default 1)
        kvcache_size = MAX_PROMPT_LEN + MIN_RESPONSE_LEN (default 1024+128)
        input_ids [1, input_size]; attention_mask [1, kvcache_size];
        position_ids [1, input_size]; every other Parameter (the past-KV
        inputs) gets batch_dim (0) -> 1 and seq_len_dim (2) ->
        kvcache_size - input_size.
    (defaults from al/include/intel_npu/config/npuw_option_defs.inc:60-64:
     batch_dim=0, seq_len_dim=2, max_prompt_len=1024,
     max_generation_token_len=1, min_response_len=128)

We produce the GENERATE form (input_size=1): unlike the prefill form (whose
past-KV inputs collapse to seq_len 0 and are then removed by
RemoveEmptyKVInputs, llm_compiled_model.cpp:1168) it needs no parameter
deletion — the whole chain is expressible through the public Python API.

Plugin passes deliberately NOT replicated (all no-ops for this model class
or pure runtime optimizations, honest scope, see docs/vpux-dsgolden.md):
PatchSlidingWindowMask (qwen2 has no SWA layers), RemoveTokenTypeIds (no
token_type_ids input), AddPositionIdsParam (position_ids exists),
check_and_cut_lm_head (shared-lm-head option off by default),
OptimizeValueTensors / RedirectNewKvToOutput / VocabSub128 / LoRA /
prefix-caching / SWA-shrink (all opt-in plugin features, default off).

Usage:
  python3 scripts/dsgolden-export.py \
      [--src ~/.cache/zeolite/deepseek-r1-1.5b] \
      [--dst ~/.cache/zeolite/deepseek-r1-1.5b-genai] \
      [--max-prompt-len 1024] [--min-response-len 128]

Memory protocol: reads the source bin POSITIONALLY (OV mmap weights cache),
writes the destination under ~/.cache/zeolite — never /tmp.
"""
import argparse
import sys

import openvino as ov
from openvino._offline_transformations import stateful_to_stateless_transformation


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="~/.cache/zeolite/deepseek-r1-1.5b")
    ap.add_argument("--dst", default="~/.cache/zeolite/deepseek-r1-1.5b-genai")
    ap.add_argument("--max-prompt-len", type=int, default=1024)
    ap.add_argument("--min-response-len", type=int, default=128)
    ap.add_argument("--input-size", type=int, default=1,
                    help="1 = generate form (default); larger = prefill chunk form")
    args = ap.parse_args()

    import os
    src = os.path.expanduser(args.src)
    dst = os.path.expanduser(args.dst)
    os.makedirs(dst, exist_ok=True)

    core = ov.Core()
    print(f"[dsgolden-export] openvino {ov.__version__}")
    print(f"[dsgolden-export] reading {src}/openvino_model.xml (weights positional, never staged)")
    model = core.read_model(f"{src}/openvino_model.xml", f"{src}/openvino_model.bin")
    n_states = len(model.get_variables())
    print(f"[dsgolden-export] stateful export: {len(model.get_parameters())} params, "
          f"{n_states} variables (ReadValue KV states)")
    assert n_states == 56, f"expected 28 layers x 2 KV states, got {n_states}"

    # --- llm_compiled_model.cpp:947 — stateful -> stateless -------------------
    stateful_to_stateless_transformation(model)
    assert len(model.get_variables()) == 0, "stateful->stateless left variables behind"
    print(f"[dsgolden-export] stateful->stateless: now {len(model.get_parameters())} params "
          f"(past-KV inputs), {len(model.get_results())} results (present-KV outputs)")

    # --- reshape_to_static.cpp:16 (generate form) ------------------------------
    input_size = args.input_size
    kvcache_size = args.max_prompt_len + args.min_response_len
    batch_dim, seq_dim = 0, 2  # npuw_option_defs.inc:60-61 defaults
    new_shapes = {}
    for inp in model.inputs:
        name = inp.get_any_name()
        ps = inp.get_partial_shape()
        if "input_ids" in name:
            ns = ov.PartialShape([1, input_size])
        elif "attention_mask" in name:
            ns = ov.PartialShape([1, kvcache_size])
        elif "position_ids" in name:
            assert len(ps) == 2, f"{name}: unexpected rank {len(ps)}"
            ns = ov.PartialShape([1, input_size])
        elif "beam_idx" in name:
            ns = ov.PartialShape([1])
        else:
            # the past-KV Parameters: batch -> 1, seq_len -> kvcache_size - input_size
            ns = ov.PartialShape(ps)
            ns[batch_dim] = 1
            ns[seq_dim] = kvcache_size - input_size
        new_shapes[name] = ns
        print(f"[dsgolden-export]   {name}: {ps} -> {ns}")
    model.reshape(new_shapes)

    # --- final static check: nothing dynamic may remain ------------------------
    for inp in model.inputs:
        assert inp.get_partial_shape().is_static, \
            f"{inp.get_any_name()} still dynamic: {inp.get_partial_shape()}"
    for out in model.outputs:
        assert out.get_partial_shape().is_static, \
            f"{out.get_any_name()} still dynamic: {out.get_partial_shape()}"

    xml, binf = f"{dst}/openvino_model.xml", f"{dst}/openvino_model.bin"
    print(f"[dsgolden-export] serializing {xml}")
    ov.serialize(model, xml, binf)
    print("[dsgolden-export] DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
