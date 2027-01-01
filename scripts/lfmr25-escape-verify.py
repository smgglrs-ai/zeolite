#!/usr/bin/env python3
"""lfmr25-escape-verify.py — the org-compiled prefill blob's DEFECT-ESCAPE
verdict (the rung-1.6 arc's product bar). Computes, against the same
convention-round ground truths:

1. THE LOGITS CORR: the blob's step-0 logits row (the last prompt token's
   distribution) vs the STATEFUL IR's last-position logits. The reference
   blob's recorded class: corr 0.3604 (the degenerate stream); the CPU
   staging's own validation: 0.9998.
2. THE L0-K PER-ROW FINGERPRINT: the blob's present_k0 vs the CPU-prefill
   IR's present.0.key under the probe's right-anchored staging, per chunk
   row (the slot 1136+r slice over [8,64], corr'd row-wise). The reference
   blob's conv-defect fingerprint: the first ~2 rows after the real tokens'
   start corrupt (0.20/0.60, the kernel-3 decay — rows 10-11 for a
   right-aligned 6-token chunk); the escape class: ~0.98-1.00 everywhere.

usage: lfmr25-escape-verify.py <probe-state-dump-dir> [row0.f32-dir]
  <probe-state-dump-dir>  the --dump-state dir (present_k0.f32 et al.)
  [row0.f32-dir]          the --dump dir (row0.f32) if separate
env: ST_XML/ST_BIN (the stateful IR), PF_XML/PF_BIN (the stateless prefill IR)
"""
import os
import sys

import numpy as np
import openvino as ov

DUMP = sys.argv[1] if len(sys.argv) > 1 else None
ROWDIR = sys.argv[2] if len(sys.argv) > 2 else DUMP
ST_XML = os.environ.get(
    "ST_XML", "/home/fdupont/.cache/zeolite/lfm25-1.2b/repro-b/openvino_model.xml"
)
ST_BIN = os.environ.get("ST_BIN", ST_XML.replace(".xml", ".bin"))
PF_XML = os.environ.get(
    "PF_XML", "/home/fdupont/.cache/zeolite/lfm25-1.2b/repro-b/genai-pf16/openvino_model.xml"
)
PF_BIN = os.environ.get("PF_BIN", PF_XML.replace(".xml", ".bin"))

PROMPT = [int(x) for x in open("/tmp/opencode/lfm-arm/chat.tokens").read().split()]
CHUNK = 16
W = 1152

core = ov.Core()
st = core.compile_model(core.read_model(ST_XML, ST_BIN), "CPU")
pf = core.compile_model(core.read_model(PF_XML, PF_BIN), "CPU")

# --- the stateful truth (the convention protocol, lines 96-125 of
# lfmr15-prefill-convention.py)
st_inputs = {}
for i in st.inputs:
    name = i.get_node().get_friendly_name()
    if "input_ids" in name:
        st_inputs[name] = np.array([PROMPT], dtype=np.int64)
    elif "position_ids" in name:
        st_inputs[name] = np.arange(len(PROMPT), dtype=np.int64)[None, :]
    elif "attention_mask" in name:
        st_inputs[name] = np.ones((1, len(PROMPT)), dtype=np.int64)
    elif "beam_idx" in name:
        st_inputs[name] = np.zeros((1,), dtype=np.int32)
    else:
        raise RuntimeError(f"unexpected stateful input {name}")
st_res = st(st_inputs)
st_logits = None
for o in st.outputs:
    v = np.array(st_res[o])
    if v.shape[-1] == 65536 or "lm_head" in o.get_node().get_friendly_name():
        st_logits = v.reshape(-1, 65536)[-1]

# --- the stateless prefill IR, the probe's right-anchored staging
n = len(PROMPT)
ids = np.zeros((1, CHUNK), dtype=np.int64)
pos = np.zeros((1, CHUNK), dtype=np.int64)
ids[0, CHUNK - n :] = PROMPT
pos[0, CHUNK - n :] = np.arange(0, n)
mask = np.zeros((1, W), dtype=np.int64)
mask[0, W - n :] = 1
inputs = {"input_ids": ids, "position_ids": pos, "attention_mask": mask}
for i in pf.inputs:
    name = i.get_node().get_friendly_name()
    if name.startswith("past_key_values."):
        inputs[name] = np.zeros(i.get_partial_shape().to_shape(), dtype=np.float32)
    elif name.startswith("cache_params.past.conv."):
        inputs[name] = np.zeros(i.get_partial_shape().to_shape(), dtype=np.float32)
pf_res = pf(inputs)
pf_k0 = None
for o in pf.outputs:
    name = o.get_node().get_friendly_name()
    if "present.0.key" in name or name.endswith(".0.key"):
        pf_k0 = np.array(pf_res[o], dtype=np.float32).reshape(1, 8, W, 64)
if pf_k0 is None:
    raise RuntimeError("no present.0.key among the prefill outputs")

# --- (1) the logits corr: the blob's row0 vs the stateful truth
blob_row0 = np.fromfile(os.path.join(ROWDIR, "row0.f32"), dtype=np.float32)
corr_logits = float(np.corrcoef(blob_row0, st_logits)[0, 1])
blob_top = np.argsort(-blob_row0)[:5]
st_top = np.argsort(-st_logits)[:5]

# --- (2) the L0-K per-row fingerprint: the blob's present_k0 vs the CPU truth
blob_k0 = np.fromfile(os.path.join(DUMP, "present_k0.f32"), dtype=np.float32)
blob_k0 = blob_k0.reshape(1, 8, W, 64)
rows = []
for r in range(CHUNK):
    a = blob_k0[0, :, W - CHUNK + r, :].flatten()
    b = pf_k0[0, :, W - CHUNK + r, :].flatten()
    rows.append(float(np.corrcoef(a, b)[0, 1]))

print("== THE DEFECT-ESCAPE VERDICT (the org blob vs the truths) ==")
print(f"logits corr (blob row0 vs stateful truth): {corr_logits:.4f}")
print(f"  blob top5: {[(int(t), float(blob_row0[t])) for t in blob_top]}")
print(f"  truth top5: {[(int(t), float(st_logits[t])) for t in st_top]}")
print(f"L0-K per-row corr (blob vs CPU-prefill truth, slots {W-CHUNK}..{W-1}):")
print("  " + " ".join(f"{r}:{c:.2f}" for r, c in enumerate(rows)))
bad = [r for r, c in enumerate(rows) if c < 0.9]
print(f"  rows below 0.9: {bad if bad else 'NONE'}")
print(
    "VERDICT: "
    + ("ESCAPED" if corr_logits > 0.95 and not bad else "CARRIES THE DEFECT" if bad else "PARTIAL")
)
