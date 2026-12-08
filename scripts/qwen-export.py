#!/usr/bin/env python3
"""qwen-export.py — the OpenVINO NPU genai export of Qwen2.5-1.5B-Instruct.

The QWEN campaign's golden export (docs/vpux-qwen-golden.md), replicating
the SAME export recipe the DeepSeek campaign bootstrapped with
(scripts/dsgolden-export.py, docs/vpux-dsgolden.md (a)): the stateful
optimum export (OpenVINO/Qwen2.5-1.5B-Instruct-int4-ov, Apache-2.0) run
through the OpenVINO NPU plugin's LLM ("NPUW LLM") model preparation —
the graph the reference npu_compiler actually compiles for GenAI on NPU.

Reference (ov-src = the pinned OpenVINO checkout, commit 88f8c6bf):
  - src/plugins/intel_npu/src/plugin/npuw/llm_compiled_model.cpp:947
        ov::pass::StatefulToStateless().run_on_model(kvcache_model);
  - llm_compiled_model.cpp:1052-1058 (generate variants) ->
    npuw_transformations/reshape_to_static.cpp:16-160 `reshape_to_static`:
        input_size = 1 (MAX_GENERATION_TOKEN_LEN),
        kvcache_size = MAX_PROMPT_LEN + MIN_RESPONSE_LEN (1024+128 = 1152)
    (defaults from al/include/intel_npu/config/npuw_option_defs.inc:60-64)

We produce the GENERATE form (input_size=1): the prefill form's past-KV
inputs collapse to seq_len 0 and are then removed by RemoveEmptyKVInputs
(llm_compiled_model.cpp:1168) — a graph surgery not expressible through
the public Python API.

Plugin passes deliberately NOT replicated (all no-ops for this model
class or pure runtime optimizations — the same honest scope as the DS
export, docs/vpux-dsgolden.md (a)): PatchSlidingWindowMask (qwen2 has no
SWA layers), RemoveTokenTypeIds (no token_type_ids), AddPositionIdsParam
(position_ids exists), ConvertPrecision(bf16->f16) (the int4-ov export is
f16; no bf16 layers), check_and_cut_lm_head (off by default),
OptimizeValueTensors / RedirectNewKvToOutput / VocabSub128 / LoRA /
prefix-caching / SWA-shrink (all opt-in plugin features, default off).

Qwen2.5-1.5B is the SAME architecture class as the halted target
(Qwen2, 28 layers, 2 KV heads, head_dim 128 → 56 ReadValue/Assign KV
states, past-KV [?,2,?,128] f32) — the recipe transfers unchanged.

Usage:
  ~/.cache/zeolite/venvs/dsgolden/bin/python scripts/qwen-export.py \
      [--src ~/.cache/zeolite/qwen25-1.5b] \
      [--dst ~/.cache/zeolite/qwen25-1.5b/genai] \
      [--max-prompt-len 1024] [--min-response-len 128]

Memory protocol: reads the source bin POSITIONALLY (OV mmap weights
cache), writes the destination under ~/.cache/zeolite — never /tmp.
"""
import argparse
import sys

import openvino as ov
from openvino._offline_transformations import stateful_to_stateless_transformation


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="~/.cache/zeolite/qwen25-1.5b")
    ap.add_argument("--dst", default="~/.cache/zeolite/qwen25-1.5b/genai")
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
    print(f"[qwen-export] openvino {ov.__version__}")
    print(f"[qwen-export] reading {src}/openvino_model.xml (weights positional, never staged)")
    model = core.read_model(f"{src}/openvino_model.xml", f"{src}/openvino_model.bin")
    n_states = len(model.get_variables())
    print(f"[qwen-export] stateful export: {len(model.get_parameters())} params, "
          f"{n_states} variables (ReadValue KV states)")
    assert n_states == 56, f"expected 28 layers x 2 KV states, got {n_states}"

    # --- llm_compiled_model.cpp:947 — stateful -> stateless -------------------
    stateful_to_stateless_transformation(model)
    assert len(model.get_variables()) == 0, "stateful->stateless left variables behind"
    print(f"[qwen-export] stateful->stateless: now {len(model.get_parameters())} params "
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
        print(f"[qwen-export]   {name}: {ps} -> {ns}")
    model.reshape(new_shapes)

    # --- final static check: nothing dynamic may remain ------------------------
    for inp in model.inputs:
        assert inp.get_partial_shape().is_static, \
            f"{inp.get_any_name()} still dynamic: {inp.get_partial_shape()}"
    for out in model.outputs:
        assert out.get_partial_shape().is_static, \
            f"{out.get_any_name()} still dynamic: {out.get_partial_shape()}"

    xml, binf = f"{dst}/openvino_model.xml", f"{dst}/openvino_model.bin"
    print(f"[qwen-export] serializing {xml}")
    ov.serialize(model, xml, binf)
    print("[qwen-export] DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
