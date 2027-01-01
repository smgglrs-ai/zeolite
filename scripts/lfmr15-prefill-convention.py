#!/usr/bin/env python3
"""lfmr15-prefill-convention.py — the rung-1.5 prefill-convention checker.

Drives the STATELESS prefill IR (genai-pf16, the --input-size 16 export)
through OpenVINO CPU with the two-blob probe's staging (right-aligned
chunk rows, absolute positions, the right-anchored window mask), and
compares against the STATEFUL IR's ground truth (the artifact-quality
form: the model's own KV state, no convention). If the CPU run with the
staging reproduces the stateful truth, the convention is right and any
NPU divergence is blob-level; if not, the staging is wrong and this
script iterates the candidate forms.

usage: lfmr15-prefill-convention.py  (env: PF_XML/PF_BIN, ST_XML/ST_BIN)
"""
import os
import sys

import numpy as np
import openvino as ov

PF_XML = os.environ.get(
    "PF_XML",
    "/home/fdupont/.cache/zeolite/lfm25-1.2b/repro-b/genai-pf16/openvino_model.xml",
)
PF_BIN = os.environ.get("PF_BIN", PF_XML.replace(".xml", ".bin"))
# the stateful IR (the original reproduced artifact — its own state)
ST_XML = os.environ.get(
    "ST_XML",
    "/home/fdupont/.cache/zeolite/lfm25-1.2b/repro-b/openvino_model.xml",
)
ST_BIN = os.environ.get("ST_BIN", ST_XML.replace(".xml", ".bin"))

core = ov.Core()
pf = core.compile_model(core.read_model(PF_XML, PF_BIN), "CPU")
st = core.compile_model(core.read_model(ST_XML, ST_BIN), "CPU")

# the prompt (the probe's chat.tokens)
PROMPT = [int(x) for x in open("/tmp/opencode/lfm-arm/chat.tokens").read().split()]
CHUNK = 16
W = 1152
PAST = W - CHUNK  # 1136


def topk(logits, k=5):
    idx = np.argsort(-logits)[:k]
    m = logits.max()
    s = np.exp(logits - m).sum()
    return [(int(i), float(np.exp(logits[int(i)] - m) / s)) for i in idx]


def stage_and_run_pf(tokens, base=0, past_kv=None, conv=None):
    """The probe's staging: real tokens in the chunk's LAST rows,
    absolute positions, the right-anchored mask (n_valid = base+n)."""
    n = len(tokens)
    ids = np.zeros((1, CHUNK), dtype=np.int64)
    pos = np.zeros((1, CHUNK), dtype=np.int64)
    ids[0, CHUNK - n :] = tokens
    pos[0, CHUNK - n :] = np.arange(base, base + n)
    mask = np.zeros((1, W), dtype=np.int64)
    mask[0, W - (base + n) :] = 1
    inputs = {"input_ids": ids, "position_ids": pos, "attention_mask": mask}
    if past_kv is None:
        past_kv = {}
        for i in inputs_of(pf):
            name = i.get_node().get_friendly_name()
            if name.startswith("past_key_values."):
                past_kv[name] = np.zeros(i.get_partial_shape().to_shape(), dtype=np.float32)
    if conv is None:
        conv = {}
        for i in inputs_of(pf):
            name = i.get_node().get_friendly_name()
            if name.startswith("cache_params.past.conv."):
                conv[name] = np.zeros(i.get_partial_shape().to_shape(), dtype=np.float32)
    inputs.update(past_kv)
    inputs.update(conv)
    res = pf(inputs)
    out = {}
    for o in pf.outputs:
        out[o.get_node().get_friendly_name()] = res[o]
    return out


def inputs_of(model):
    return list(model.inputs)


def logits_row(out):
    """The [1,16,65536] logits — the LAST row (the probe's read)."""
    for name, v in out.items():
        a = np.array(v)
        if a.size % 65536 == 0 and a.size // 65536 in (1, 16):
            return a.reshape(-1, 65536)
    raise RuntimeError(f"no logits output among {list(out)}")


# --- the stateful ground truth: feed the same prompt, read the logits
st_in = {}
for i in st.inputs:
    name = i.get_node().get_friendly_name()
    print("stateful in:", name, i.get_partial_shape())
st_sig = {i.get_node().get_friendly_name(): i.get_partial_shape() for i in st.inputs}
# the stateful form: input_ids [1,seq], attention_mask [1,seq+?]...
# drive it with the prompt as-is
st_inputs = {}
for name, shape in st_sig.items():
    if "input_ids" in name:
        st_inputs[name] = np.array([PROMPT], dtype=np.int64)
    elif "position_ids" in name:
        st_inputs[name] = np.arange(len(PROMPT), dtype=np.int64)[None, :]
    elif "attention_mask" in name:
        st_inputs[name] = np.ones((1, len(PROMPT)), dtype=np.int64)
    elif "beam_idx" in name:
        st_inputs[name] = np.zeros((1,), dtype=np.int32)
    else:
        raise RuntimeError(f"unexpected stateful input {name} {shape}")
st_res = st(st_inputs)
st_logits = None
for o in st.outputs:
    name = o.get_node().get_friendly_name()
    v = np.array(st_res[o])
    print("stateful out:", name, v.shape)
    if v.shape[-1] == 65536 or "lm_head" in name:
        st_logits = v.reshape(-1, 65536)[-1]
if st_logits is None:
    print("no stateful logits found", file=sys.stderr)
    sys.exit(1)

print("\n== the stateful truth (last-position logits) ==")
print("top5:", topk(st_logits))

# --- the stateless prefill IR with the probe's staging
out = stage_and_run_pf(PROMPT)
row = logits_row(out)[-1]
print("\n== the stateless prefill IR, probe staging ==")
print("top5:", topk(row))
print("corr vs stateful:", float(np.corrcoef(row, st_logits)[0, 1]))

# --- the candidate stagings (iterate until one matches)
# (a) LEFT-aligned chunk rows (real tokens at rows 0..n-1), mask
#     right-anchored
def stage_left_aligned(tokens, base=0):
    n = len(tokens)
    ids = np.zeros((1, CHUNK), dtype=np.int64)
    pos = np.zeros((1, CHUNK), dtype=np.int64)
    ids[0, :n] = tokens
    pos[0, :n] = np.arange(base, base + n)
    mask = np.zeros((1, W), dtype=np.int64)
    mask[0, W - (base + n) :] = 1
    inputs = {"input_ids": ids, "position_ids": pos, "attention_mask": mask}
    for i in inputs_of(pf):
        name = i.get_node().get_friendly_name()
        if name.startswith("past_key_values."):
            inputs[name] = np.zeros(i.get_partial_shape().to_shape(), dtype=np.float32)
        elif name.startswith("cache_params.past.conv."):
            inputs[name] = np.zeros(i.get_partial_shape().to_shape(), dtype=np.float32)
    return pf(inputs)


out_a = stage_left_aligned(PROMPT)
row_a = logits_row(out_a)[-1]
print("\n== (a) left-aligned rows, right-anchored mask ==")
print("top5:", topk(row_a))
print("corr vs stateful:", float(np.corrcoef(row_a, st_logits)[0, 1]))

# (b) left-aligned rows + LEFT-anchored mask (plugin-style: past
#     left-aligned + chunk part right-aligned in the chunk region)
def stage_left_left(tokens, base=0):
    n = len(tokens)
    ids = np.zeros((1, CHUNK), dtype=np.int64)
    pos = np.zeros((1, CHUNK), dtype=np.int64)
    ids[0, :n] = tokens
    pos[0, :n] = np.arange(base, base + n)
    mask = np.zeros((1, W), dtype=np.int64)
    # the plugin form: past part [0, base) left-aligned, chunk part
    # [W-n, W) — for base=0: just the chunk part at the window's right
    mask[0, PAST + (CHUNK - n) :] = 1
    inputs = {"input_ids": ids, "position_ids": pos, "attention_mask": mask}
    for i in inputs_of(pf):
        name = i.get_node().get_friendly_name()
        if name.startswith("past_key_values."):
            inputs[name] = np.zeros(i.get_partial_shape().to_shape(), dtype=np.float32)
        elif name.startswith("cache_params.past.conv."):
            inputs[name] = np.zeros(i.get_partial_shape().to_shape(), dtype=np.float32)
    return pf(inputs)


out_b = stage_left_left(PROMPT)
row_b = logits_row(out_b)[-1]
print("\n== (b) left-aligned rows, chunk-region mask ==")
print("top5:", topk(row_b))
print("corr vs stateful:", float(np.corrcoef(row_b, st_logits)[0, 1]))

# (c) right-aligned rows (the probe) + the chunk-region mask
def stage_right_chunkmask(tokens, base=0):
    n = len(tokens)
    ids = np.zeros((1, CHUNK), dtype=np.int64)
    pos = np.zeros((1, CHUNK), dtype=np.int64)
    ids[0, CHUNK - n :] = tokens
    pos[0, CHUNK - n :] = np.arange(base, base + n)
    mask = np.zeros((1, W), dtype=np.int64)
    mask[0, W - n :] = 1
    inputs = {"input_ids": ids, "position_ids": pos, "attention_mask": mask}
    for i in inputs_of(pf):
        name = i.get_node().get_friendly_name()
        if name.startswith("past_key_values."):
            inputs[name] = np.zeros(i.get_partial_shape().to_shape(), dtype=np.float32)
        elif name.startswith("cache_params.past.conv."):
            inputs[name] = np.zeros(i.get_partial_shape().to_shape(), dtype=np.float32)
    return pf(inputs)


out_c = stage_right_chunkmask(PROMPT)
row_c = logits_row(out_c)[-1]
print("\n== (c) right-aligned rows, chunk-region mask ==")
print("top5:", topk(row_c))
print("corr vs stateful:", float(np.corrcoef(row_c, st_logits)[0, 1]))
