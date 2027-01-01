#!/usr/bin/env python3
"""lfmr15-decode-validation.py — the rung-1 decode-blob test through MY
exec path (exec-graph): the stateful IR's true state + the next token ->
the decode blob -> compare vs the stateful truth at position 7. If this
reproduces the rung-1 corr-0.9992 class, the exec path is validated and
the prefill blob is the anomaly; if not, the exec path is the bug."""
import numpy as np
import os
import openvino as ov

core = ov.Core()
st = core.compile_model(core.read_model(
    "/home/fdupont/.cache/zeolite/lfm25-1.2b/repro-b/openvino_model.xml",
    "/home/fdupont/.cache/zeolite/lfm25-1.2b/repro-b/openvino_model.bin"), "CPU")
PROMPT = [1, 1098, 5706, 803, 4481, 856]
res = st({"input_ids": np.array([PROMPT], dtype=np.int64),
          "attention_mask": np.ones((1, len(PROMPT)), dtype=np.int64),
          "beam_idx": np.zeros((1,), dtype=np.int32)})
logits6 = None
for o in st.outputs:
    a = np.array(res[o])
    if a.size % 65536 == 0:
        logits6 = a.reshape(-1, 65536)[-1]
next_tok = int(np.argmax(logits6))
print("next token after prompt:", next_tok)
states = {}
for s in st.query_state():
    states[s.name] = s.state.data
print("n states:", len(states))
print("ALL:", {k: v.shape for k, v in states.items()})
res7 = st({"input_ids": np.array([PROMPT + [next_tok]], dtype=np.int64),
           "attention_mask": np.ones((1, len(PROMPT) + 1), dtype=np.int64),
           "beam_idx": np.zeros((1,), dtype=np.int32)})
logits7 = None
for o in st.outputs:
    a = np.array(res7[o])
    if a.size % 65536 == 0:
        logits7 = a.reshape(-1, 65536)[-1]


def top5(r):
    idx = np.argsort(-r)[:5]
    m = r.max()
    s = np.exp(r - m).sum()
    return [(int(i), round(float(np.exp(r[int(i)] - m) / s), 3)) for i in idx]


print("truth@pos7 top5:", top5(logits7))

os.makedirs("decstage", exist_ok=True)
W, DPAST = 1152, 1151
ids = np.array([[next_tok]], dtype=np.int64)
pos = np.array([[6]], dtype=np.int64)
mask = np.zeros((1, W), dtype=np.int64)
mask[0, W - 7:] = 1
open("decstage/input0.bin", "wb").write(ids.tobytes())
open("decstage/input1.bin", "wb").write(mask.tobytes())
open("decstage/input2.bin", "wb").write(pos.tobytes())


def right_anchor(state, out_shape):
    out = np.zeros(out_shape, dtype=np.float32)
    n = state.shape[2]
    out[:, :, out_shape[2] - n:, :] = state
    return out


for arg in range(3, 15):
    is_key = (arg - 3) % 2 == 0
    layer = (arg - 3) // 2
    side = "key" if is_key else "value"
    key = "cache_params.past.%s.%dcache_params.present.%s.%d" % (side, layer, side, layer)
    s = states[key]
    open("decstage/input%d.bin" % arg, "wb").write(right_anchor(s, (1, 8, DPAST, 64)).tobytes())
for arg in range(15, 25):
    name = "cache_params.past.conv.%dcache_params.present.conv.%d" % (arg - 15, arg - 15)
    s = states[name]
    open("decstage/input%d.bin" % arg, "wb").write(s.astype(np.float32).tobytes())
print("decode blob staged")
np.save("truth7.npy", logits7)
