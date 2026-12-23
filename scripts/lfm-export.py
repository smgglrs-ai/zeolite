#!/usr/bin/env python3
r"""lfm-export.py — the OpenVINO NPU genai export of LFM2.5-1.2B-Instruct.

The LFM campaign's golden export (docs/vpux-lfm-golden.md), replicating the
OpenVINO NPU plugin's LLM ("NPUW LLM") model preparation — the graph the
reference npu_compiler actually compiles for GenAI on NPU. Same recipe as the
QWEN/DS campaigns' exports (scripts/qwen-export.py, scripts/dsgolden-export.py)
— but LFM2.5 is the first HYBRID (conv + attention) architecture, and two of
the plugin passes the prior campaigns documented as no-ops FIRE here, so the
recipe adapts (the adaptation is the campaign's own work):

  1. AddPositionIdsParam (llm_compiled_model.cpp:946) — LFM has no
     `position_ids` input; its RoPE chain hardcodes positions from a Range
     (`__module.model.model/aten::arange/Range -> Unsqueeze -> Unsqueeze ->
     Convert -> MatMul -> Transpose -> Concat -> {Sin,Cos}`), the
     transformers>=5.4 form (no Clamp consumer — verified on the source IR).
     The reference's HardcodedPositionIdsMatcher (add_position_ids_param.cpp
     :45-128) creates a fresh `position_ids` [batch, seq] i64 Parameter, a
     batch-squeezed [seq] Squeeze view of it, rewires the RoPE Convert's input
     to a new Unsqueeze(position_ids, <the matched Unsqueeze's axes const>),
     and rewires any Clamp consumer of the Range to the squeezed view (none
     here). The MultiMatcher collects every {sin, cos} match but the callback
     processes ONLY `m.at(cos).front()` (multi_matcher.cpp:38-47) — ONE
     position_ids parameter is introduced per model. LFM carries exactly one
     shared rotary (1 Sin, 1 Cos) — one match, one rewire. Replicated 1:1
     below (the structural matcher over get_ordered_ops).
  2. RightAlignMaskSliceForConv (llm_compiled_model.cpp:948) — LFM's conv
     blocks consume the attention mask through a left-aligned Slice (start=0
     .. current_len); in NPUW static-shape mode the live tokens sit at the
     RIGHT end of the padded window, so the pass rebuilds the Slice as
     [mask_len - current_len, mask_len) (right_align_mask_slice_for_conv.cpp
     :40-92): ShapeOf(mask) -> Gather(dim 1) -> Unsqueeze -> Subtract stop ->
     new Slice(start=current_offset, stop=mask_len_rank_one, step=1, axis=1).
     The pattern root is the conv `prim::ListUnpack` VariadicSplit
     (Slice <- Unsqueeze <- Convert <- Multiply <- Add <- Multiply <- MatMul
     <- Transpose <- VariadicSplit); LFM fires it 10x (one per conv layer
     0,1,3,4,6,7,9,11,13,15). Replicated 1:1 below.
  3. StatefulToStateless (llm_compiled_model.cpp:950) — the public Python
     transformation (the same ov::pass::StatefulToStateless the plugin runs).
     LFM's state geometry: 12 KV ReadValue/Assign (`[-1, 8, -1, 64]` f32 —
     6 attention layers x {key,value}) + 10 CONV ReadValue/Assign
     (`[-1, 2048, 3]` — the Gated Short Convolution state, conv_L_cache=3).
     The stateless export: 24 params (input_ids, attention_mask, 12
     past_key_values.{0..5}.{key,value}, 10 cache_params.past.conv.{0..9}),
     23 results (logits + 12 present KV + 10 present conv). NOTE: beam_idx is
     DROPPED (the LFM stateful graph never reads it; the qwen graph did).
  4. ReshapeToStatic (llm_compiled_model.cpp:1052-1058 -> reshape_to_static
     .cpp:16-157, GENERATE form): input_size=1, kvcache_size=1152 (MAX_PROMPT_
     LEN 1024 + MIN_RESPONSE_LEN 128, npuw_option_defs.inc:60-64 defaults),
     batch_dim=0, seq_len_dim=2. The dispatch's LinCache arm
     (reshape_to_static.cpp:134-141, matchLinCacheString =
     `^cache_params\.past\.(conv|ssm)\.(\d+)$`, util.cpp:982-987) fires for
     the conv states: ONLY the batch dim -> 1; the `[1, 2048, 3]` state keeps
     its cache-length dim (the qwen recipe's else-arm would have clobbered
     dim 2 to 1151 — the adaptation). The KV states take the else arm
     (:142-152): batch -> 1, seq_len -> kvcache_size - input_size.

Plugin passes deliberately NOT replicated (the prior campaigns' honest scope,
all no-ops for this model class or compiler-subsumed — see docs/
vpux-lfm-golden.md (a)): LoraStatefulToStatelessPass (no LoRA), ConvertPrecision
bf16->f16 (the int4-gq export is f16; zero bf16 layers — verified),
ReplaceDeepstackScatterWithAdd (VLM-only), DetectAttentionMask (rt_info
annotation only), PatchSlidingWindowMask (no SWA layers), RemoveTokenTypeIds
(no token_type_ids), RedirectNewKvToOutput / ConvertKVCacheToPrecision /
OptimizeValueTensors / VocabSub128 / RoPE cache / block-KV (the output/
precision/runtime surgery the QWEN + DS campaigns also skipped — both closed
byte-identical on the same scope), RegularizeSDPA (ShapeOfParameter/
ShapeOfConcat folding — subsumed by the compiler's own nGraph constant
folding, the qwen campaign's proven equivalence), FoldShapeComputeChain
(MoE-only; LFM is dense).

Usage:
  ~/.cache/zeolite/venvs/dsgolden/bin/python scripts/lfm-export.py \
      [--src ~/.cache/zeolite/lfm25-1.2b] \
      [--dst ~/.cache/zeolite/lfm25-1.2b/genai] \
      [--max-prompt-len 1024] [--min-response-len 128] [--input-size 1]

Memory protocol: reads the source bin POSITIONALLY (OV mmap weights cache),
writes the destination under ~/.cache/zeolite — never /tmp.
"""
import argparse
import re
import sys

import numpy as np
import openvino as ov
from openvino._offline_transformations import stateful_to_stateless_transformation

LINCACHE_RE = re.compile(r"^cache_params\.past\.(conv|ssm)\.(\d+)$")


def set_node_name(node, name):
    """add_position_ids_param.cpp:29-32 — friendly name + output tensor names."""
    node.set_friendly_name(name)
    node.output(0).tensor.set_names({name})


def match_hardcoded_position_ids(cos_node):
    """The HardcodedPositionIdsMatcher pattern, structural form
    (add_position_ids_param.cpp:66-82):
      Cos <- Concat({T, T}) <- Transpose <- MatMul(any, Convert)
          <- Convert <- Unsqueeze(1) <- Unsqueeze(0) <- [Add <-] Range
    Returns the {range, unsqueeze1, convert} match map or None."""
    def src(node, idx):
        return node.input(idx).get_source_output().get_node()

    if cos_node.get_type_name() != "Cos":
        return None
    concat = src(cos_node, 0)
    if concat.get_type_name() != "Concat":
        return None
    if concat.input(0).get_source_output() != concat.input(1).get_source_output():
        return None  # both Concat inputs must be the same Transpose value
    transpose = src(concat, 0)
    if transpose.get_type_name() != "Transpose":
        return None
    matmul = src(transpose, 0)
    if matmul.get_type_name() != "MatMul":
        return None
    convert = src(matmul, 1)  # convert is the MatMul's SECOND input
    if convert.get_type_name() != "Convert":
        return None
    unsqueeze1 = src(convert, 0)
    if unsqueeze1.get_type_name() != "Unsqueeze":
        return None
    if src(unsqueeze1, 1).get_type_name() != "Constant":
        return None  # unsqueeze1_axes
    unsqueeze = src(unsqueeze1, 0)
    if unsqueeze.get_type_name() != "Unsqueeze":
        return None
    if src(unsqueeze, 1).get_type_name() != "Constant":
        return None  # unsqueeze_axes
    position = src(unsqueeze, 0)
    if position.get_type_name() == "Add":
        range_node = src(position, 0)
        if range_node.get_type_name() != "Range":
            return None
    elif position.get_type_name() == "Range":
        range_node = position
    else:
        return None
    return {"range": range_node, "unsqueeze1": unsqueeze1, "convert": convert}


def add_position_ids_param(model):
    """llm_compiled_model.cpp:946 + add_position_ids_param.cpp:187-207
    (the Hardcoded matcher only — the Gathered matcher runs only when this
    one produced no parameters; here it fires)."""
    new_params = []
    cos_matches = []  # matches_by_pattern[cos], ordered by get_ordered_ops()
    for node in model.get_ordered_ops():
        m = match_hardcoded_position_ids(node)
        if m is not None:
            cos_matches.append(m)
    if not cos_matches:
        raise RuntimeError("AddPositionIdsParam: the Hardcoded matcher found no "
                           "Cos-rooted RoPE chain — the export recipe does not "
                           "fit this model (the Gathered arm is out of scope)")

    # the callback processes ONLY m.at(cos).front() (add_position_ids_param.cpp:94)
    m = cos_matches[0]
    range_node = m["range"]
    unsqueeze1_node = m["unsqueeze1"]
    convert_node = m["convert"]

    # make_position_ids (:35-42): position_ids [batch, seq] i64 + Squeeze -> [seq]
    position_ids = ov.opset10.parameter(ov.PartialShape([-1, -1]), ov.Type.i64)
    set_node_name(position_ids, "position_ids")
    squeeze_axes = ov.opset10.constant(np.array([0], dtype=np.int64))
    position_ids_squeezed = ov.opset10.squeeze(position_ids, squeeze_axes)

    # unsqueeze1_node->clone_with_new_inputs({position_ids, unsqueeze1->input_value(1)})
    # (:105-107) — the axes const is SHARED, not cloned
    unsqueeze1_copy = ov.opset10.unsqueeze(position_ids, unsqueeze1_node.input_value(1))
    convert_node.input(0).replace_source_output(unsqueeze1_copy.output(0))

    # the Clamp consumers of Range -> position_ids_squeezed (:113-120)
    n_clamp = 0
    for tgt in list(range_node.output(0).get_target_inputs()):
        if tgt.get_node().get_type_name() == "Clamp":
            tgt.get_node().input(0).replace_source_output(position_ids_squeezed.output(0))
            n_clamp += 1
    print(f"[lfm-export] AddPositionIdsParam: 1 position_ids param, "
          f"{n_clamp} Clamp consumer(s) rewired")

    model.add_parameters([position_ids])
    model.validate_nodes_and_infer_types()
    return position_ids


def right_align_mask_slice_for_conv(model):
    """llm_compiled_model.cpp:948 + right_align_mask_slice_for_conv.cpp:25-93:
    the per-VariadicSplit matcher (pattern root prim::ListUnpack)."""
    def src(node, idx):
        return node.input(idx).get_source_output().get_node()

    n_fired = 0
    for node in model.get_ordered_ops():
        if node.get_type_name() != "VariadicSplit":
            continue
        # transpose <- matmul <- multiply_with_embedd <- add <- multiply
        #   <- convert <- unsqueeze <- slice <- attention_mask Parameter
        transpose = src(node, 0)
        if transpose.get_type_name() != "Transpose":
            continue
        matmul = src(transpose, 0)
        if matmul.get_type_name() != "MatMul":
            continue
        mul_embedd = src(matmul, 0)
        if mul_embedd.get_type_name() != "Multiply":
            continue
        add = src(mul_embedd, 1)
        if add.get_type_name() != "Add":
            continue
        multiply = src(add, 0)
        if multiply.get_type_name() != "Multiply":
            continue
        convert = src(multiply, 0)
        if convert.get_type_name() != "Convert":
            continue
        unsqueeze = src(convert, 0)
        if unsqueeze.get_type_name() != "Unsqueeze":
            continue
        slice_op = src(unsqueeze, 0)
        if slice_op.get_type_name() != "Slice":
            continue
        mask_param = src(slice_op, 0)
        if mask_param.get_type_name() != "Parameter":
            continue

        # the callback's own guards (:58-69)
        names = mask_param.output(0).tensor.names
        if "attention_mask" not in names and mask_param.get_friendly_name() != "attention_mask":
            continue
        start_node = src(slice_op, 1)
        if start_node.get_type_name() != "Constant":
            continue
        if start_node.get_vector().tolist() != [0]:
            continue

        # the rebuilt Slice (:72-87)
        const_zero = ov.opset10.constant(np.array(0, dtype=np.int64))
        const_one = ov.opset10.constant(np.array(1, dtype=np.int64))
        mask_shape_of = ov.opset10.shape_of(mask_param.output(0))  # v3, i64 default
        mask_len = ov.opset10.gather(mask_shape_of, const_one, const_zero)
        mask_len_rank_one = ov.opset10.unsqueeze(mask_len, const_zero)
        current_len = slice_op.input(2).get_source_output()
        current_offset = ov.opset10.subtract(mask_len, current_len)
        const_one_rank_one = ov.opset10.constant(np.array([1], dtype=np.int64))
        new_slice = ov.opset10.slice(mask_param.output(0), current_offset,
                                     mask_len_rank_one, const_one_rank_one,
                                     const_one_rank_one)
        unsqueeze.input(0).replace_source_output(new_slice.output(0))
        n_fired += 1
    if n_fired == 0:
        raise RuntimeError("RightAlignMaskSliceForConv: no conv mask Slice matched")
    print(f"[lfm-export] RightAlignMaskSliceForConv: {n_fired} Slice(s) right-aligned")
    model.validate_nodes_and_infer_types()


def reshape_to_static(model, input_size, kvcache_size, batch_dim, seq_dim):
    """reshape_to_static.cpp:16-157 — the full per-name dispatch, arms the LFM
    parameter set can reach (the rest LOUD)."""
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
        elif LINCACHE_RE.match(name):
            # the LinCache arm (:134-141): batch -> 1, NOTHING else — the
            # conv state's [batch, 2048, 3] keeps its cache-length dim
            ns = ov.PartialShape(ps)
            ns[batch_dim] = 1
        else:
            # the KV arm (:142-152): batch -> 1, seq_len -> kvcache_size - input_size
            ns = ov.PartialShape(ps)
            assert len(ps) > seq_dim, f"{name}: rank {len(ps)} has no seq dim {seq_dim}"
            ns[batch_dim] = 1
            ns[seq_dim] = kvcache_size - input_size
        new_shapes[name] = ns
        print(f"[lfm-export]   {name}: {ps} -> {ns}")
    model.reshape(new_shapes)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="~/.cache/zeolite/lfm25-1.2b")
    ap.add_argument("--dst", default="~/.cache/zeolite/lfm25-1.2b/genai")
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
    print(f"[lfm-export] openvino {ov.__version__}")
    print(f"[lfm-export] reading {src}/openvino_model.xml (weights positional, never staged)")
    model = core.read_model(f"{src}/openvino_model.xml", f"{src}/openvino_model.bin")
    n_states = len(model.get_variables())
    print(f"[lfm-export] stateful export: {len(model.get_parameters())} params, "
          f"{n_states} variables (ReadValue KV + conv states)")
    assert n_states == 22, f"expected 12 KV + 10 conv states, got {n_states}"

    # --- llm_compiled_model.cpp:946/:948 — the LFM-2 case passes (STATEFUL) --
    add_position_ids_param(model)
    right_align_mask_slice_for_conv(model)

    # --- llm_compiled_model.cpp:950 — stateful -> stateless -------------------
    stateful_to_stateless_transformation(model)
    assert len(model.get_variables()) == 0, "stateful->stateless left variables behind"
    print(f"[lfm-export] stateful->stateless: now {len(model.get_parameters())} params "
          f"(past-KV + past-conv inputs), {len(model.get_results())} results "
          f"(logits + present-KV + present-conv)")

    # --- reshape_to_static.cpp:16 (generate form) ------------------------------
    input_size = args.input_size
    kvcache_size = args.max_prompt_len + args.min_response_len
    batch_dim, seq_dim = 0, 2  # npuw_option_defs.inc:60-61 defaults
    reshape_to_static(model, input_size, kvcache_size, batch_dim, seq_dim)

    # --- final static check: nothing dynamic may remain ------------------------
    for inp in model.inputs:
        assert inp.get_partial_shape().is_static, \
            f"{inp.get_any_name()} still dynamic: {inp.get_partial_shape()}"
    for out in model.outputs:
        assert out.get_partial_shape().is_static, \
            f"{out.get_any_name()} still dynamic: {out.get_partial_shape()}"

    xml, binf = f"{dst}/openvino_model.xml", f"{dst}/openvino_model.bin"
    print(f"[lfm-export] serializing {xml}")
    ov.serialize(model, xml, binf)
    print("[lfm-export] DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
