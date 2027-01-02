#!/usr/bin/env python3
"""lfmr26-seedgen.py — the seeded-state protocol's CPU control (the
two-carrier diff's seed generator + the seeding-geometry gate).

THE PROTOCOL (zeolite#1, the shared conv-path defect hunt): chunk 1 =
the chat prompt, right-anchored in the prefill IR's 16-row chunk, zero
state — the probe's own baseline staging. Its CPU deposition (present
K/V + conv states) becomes the SEED. Chunk 2 = the stateful model's
greedy continuation (the incremental contract: one token per call, the
attention mask carrying the total context length), run through the
prefill IR SEEDED with chunk-1's deposition — the slide-16 rolled past
(past[h, j] = present[h, j + 16]), the verbatim conv copy, and the
two-band window mask ({1136 - n1..1135} ∪ {1152 - n2..1151}) a
right-anchored mask cannot express when the deposited past and the
chunk's real rows are not window-adjacent.

THE GATE (fail closed): the CPU seeded chunk-2 must match the stateful
model fed [chunk1 + chunk2] — logits corr >= 0.99 and per-row K corr
>= 0.99 on the clean-window rows (the rows whose conv windows contain
no padding row; the padding-contaminated rows are the staging's own
class, present identically in the rung-1.5-validated 6-token form).
The blobs get no seed whose geometry the CPU has not proven.

Writes under <out-dir>: chunk1.txt + chunk2.txt (the recorded token
choices), past_k{n}.f32 / past_v{n}.f32 / conv{n}.f32 (the seed files,
the rolled past layout), mask.txt (the chunk-2 window mask), the CPU
truth dirs truth-zs/ (chunk 1, zero state), truth-zs-c2/ (the chunk-2
zero-state control), truth-seeded/ (chunk 2, seeded), truth-full/ (the
full-context chunk, only when n1 + n2 <= 16), the stateful logits
rows, and manifest.json.

usage: lfmr26-seedgen.py <out-dir> [--chunk1-len N] [--chunk2-len M]
env: ST_XML/ST_BIN (the stateful IR), PF_XML/PF_BIN (the prefill IR)
"""
import json
import os
import sys

import numpy as np
import openvino as ov

OUT = None
N1 = 6
N2 = 6
argv = sys.argv[1:]
i = 0
while i < len(argv):
    a = argv[i]
    if a == "--chunk1-len":
        N1 = int(argv[i + 1])
        i += 2
    elif a == "--chunk2-len":
        N2 = int(argv[i + 1])
        i += 2
    else:
        OUT = a
        i += 1
if OUT is None:
    print(__doc__)
    sys.exit(1)
os.makedirs(OUT, exist_ok=True)

ST_XML = os.environ.get(
    "ST_XML", "/home/fdupont/.cache/zeolite/lfm25-1.2b/repro-b/openvino_model.xml"
)
ST_BIN = os.environ.get("ST_BIN", ST_XML.replace(".xml", ".bin"))
PF_XML = os.environ.get(
    "PF_XML", "/home/fdupont/.cache/zeolite/lfm25-1.2b/repro-b/genai-pf16/openvino_model.xml"
)
PF_BIN = os.environ.get("PF_BIN", PF_XML.replace(".xml", ".bin"))

core = ov.Core()
pf = core.compile_model(core.read_model(PF_XML, PF_BIN), "CPU")
st = core.compile_model(core.read_model(ST_XML, ST_BIN), "CPU")

PROMPT = [int(x) for x in open("/tmp/opencode/lfm-arm/chat.tokens").read().split()]
CHUNK = 16
W = 1152
PAST = W - CHUNK  # 1136
KV = 6
CONV = 10
WINDOW = 3  # the conv state depth (kernel 4)


def stage_and_run(tokens, base=0, past=None, conv=None, mask=None):
    """The probe's staging: real tokens in the chunk's LAST rows,
    absolute positions, and the window mask — right-anchored at
    n_valid = base + n when not overridden."""
    n = len(tokens)
    assert 1 <= n <= CHUNK
    ids = np.zeros((1, CHUNK), dtype=np.int64)
    pos = np.zeros((1, CHUNK), dtype=np.int64)
    ids[0, CHUNK - n :] = tokens
    pos[0, CHUNK - n :] = np.arange(base, base + n)
    if mask is None:
        mask = np.zeros((1, W), dtype=np.int64)
        mask[0, W - (base + n) :] = 1
    inputs = {"input_ids": ids, "position_ids": pos, "attention_mask": mask}
    if past is None:
        past = {}
        for p in pf.inputs:
            name = p.get_node().get_friendly_name()
            if name.startswith("past_key_values."):
                past[name] = np.zeros(p.get_partial_shape().to_shape(), dtype=np.float32)
    if conv is None:
        conv = {}
        for p in pf.inputs:
            name = p.get_node().get_friendly_name()
            if name.startswith("cache_params.past.conv."):
                conv[name] = np.zeros(p.get_partial_shape().to_shape(), dtype=np.float32)
    inputs.update(past)
    inputs.update(conv)
    res = pf(inputs)
    out = {}
    for o in pf.outputs:
        out[o.get_node().get_friendly_name()] = np.array(res[o], dtype=np.float32)
    return out


def present_kv(out):
    ks, vs = {}, {}
    for name, v in out.items():
        if name.startswith("present.") and name.endswith(".key"):
            ks[int(name.split(".")[1])] = v.reshape(8, W, 64)
        elif name.startswith("present.") and name.endswith(".value"):
            vs[int(name.split(".")[1])] = v.reshape(8, W, 64)
    assert len(ks) == KV and len(vs) == KV, f"present KV layers: {len(ks)}/{len(vs)}"
    return ks, vs


def present_conv(out):
    cs = {}
    for name, v in out.items():
        if name.startswith("cache_params.present.conv."):
            cs[int(name.split(".")[-1])] = v
    assert len(cs) == CONV, f"present conv layers: {len(cs)}"
    return cs


def logits_row(out):
    for v in out.values():
        if v.size % 65536 == 0 and v.size // 65536 in (1, CHUNK):
            return v.reshape(-1, 65536)[-1]
    raise RuntimeError(f"no logits output among {list(out)}")


def st_run(ids, mask_len):
    """One stateful call: input_ids [1, seq], the attention mask
    carrying the total context length."""
    res = st(
        {
            "input_ids": np.array([ids], dtype=np.int64),
            "attention_mask": np.ones((1, mask_len), dtype=np.int64),
            "beam_idx": np.zeros((1,), dtype=np.int32),
        }
    )
    return np.array(res[0], dtype=np.float32).reshape(-1, 65536)


def greedy_continue(prompt, n):
    """The stateful greedy walk (the incremental contract, validated
    against full re-feeds at 0.9994+ per position)."""
    toks = list(prompt)
    row = st_run(toks, len(toks))[-1]
    for _ in range(n):
        t = int(np.argmax(row))
        toks.append(t)
        row = st_run([t], len(toks))[-1]
    return toks


def dump_truth(out, sub):
    d = os.path.join(OUT, sub)
    os.makedirs(d, exist_ok=True)
    ks, vs = present_kv(out)
    cs = present_conv(out)
    for n in range(KV):
        ks[n].tofile(f"{d}/present_k{n}.f32")
        vs[n].tofile(f"{d}/present_v{n}.f32")
    for n in range(CONV):
        cs[n].tofile(f"{d}/conv{n}.f32")
    logits_row(out).tofile(f"{d}/logits_last.f32")
    return ks, vs, cs


def corr(a, b):
    return float(np.corrcoef(np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel())[0, 1])


# --- the token choices (chunk 1 = the prompt prefix, chunk 2 = the
# stateful greedy continuation; identical across CPU + both blobs)
tokens = greedy_continue(PROMPT, N1 + N2 - len(PROMPT))
chunk1 = tokens[:N1]
chunk2 = tokens[N1 : N1 + N2]
open(f"{OUT}/chunk1.txt", "w").write(" ".join(map(str, chunk1)))
open(f"{OUT}/chunk2.txt", "w").write(" ".join(map(str, chunk2)))
print(f"chunk1 ({N1}): {chunk1}")
print(f"chunk2 ({N2}): {chunk2}")

# --- chunk 1: zero state (the probe's baseline staging) — the
# deposition + the zero-seed truth
out_c1 = stage_and_run(chunk1, base=0)
ks1, vs1, cs1 = dump_truth(out_c1, "truth-zs")

# --- the seed files: the slide-16 rolled past + the verbatim conv
for n in range(KV):
    np.ascontiguousarray(ks1[n][:, CHUNK:, :]).tofile(f"{OUT}/past_k{n}.f32")
    np.ascontiguousarray(vs1[n][:, CHUNK:, :]).tofile(f"{OUT}/past_v{n}.f32")
for n in range(CONV):
    cs1[n].tofile(f"{OUT}/conv{n}.f32")

# --- the chunk-2 window mask: the deposited past band ∪ the chunk's
# real-row band (the two-band form; collapses to the probe's
# right-anchored mask_for(n1 + n2) when the chunk is full)
mask2 = np.zeros(W, dtype=np.int64)
mask2[PAST - N1 : PAST] = 1
mask2[W - N2 :] = 1
open(f"{OUT}/mask.txt", "w").write(" ".join(map(str, mask2)))
contiguous = bool(np.all(mask2[PAST - N1 :] == 1))
print(f"chunk-2 mask: {int(mask2.sum())} slots, contiguous={contiguous}")

# --- chunk 2, the zero-state control (the same ids/mask, only the
# state differs — the state-content isolation arm)
out_c2zs = stage_and_run(chunk2, base=N1, mask=mask2[None, :])
ks2z, vs2z, cs2z = dump_truth(out_c2zs, "truth-zs-c2")

# --- chunk 2, seeded with chunk-1's deposition
past_in = {}
for n in range(KV):
    past_in[f"past_key_values.{n}.key"] = np.ascontiguousarray(ks1[n][:, CHUNK:, :])[None]
    past_in[f"past_key_values.{n}.value"] = np.ascontiguousarray(vs1[n][:, CHUNK:, :])[None]
conv_in = {f"cache_params.past.conv.{n}": cs1[n] for n in range(CONV)}
out_c2 = stage_and_run(chunk2, base=N1, past=past_in, conv=conv_in, mask=mask2[None, :])
ks2, vs2, cs2 = dump_truth(out_c2, "truth-seeded")

# --- the stateful truths (the re-feed after reset = the convention
# script's form)
st.reset_state()
st_logits_prompt = st_run(chunk1, N1)[-1]
st.reset_state()
st_logits_full = st_run(tokens, N1 + N2)[-1]
st_logits_prompt.tofile(f"{OUT}/st_logits_prompt.f32")
st_logits_full.tofile(f"{OUT}/st_logits_full.f32")

manifest = {
    "chunk1": chunk1,
    "chunk2": chunk2,
    "n1": N1,
    "n2": N2,
    "mask_contiguous": contiguous,
    "mask_bands": [[PAST - N1, PAST], [W - N2, W]],
}

# --- THE GATE: the seeded chunk-2 vs the stateful truth
logits_seeded = logits_row(out_c2)
logits_zs_c2 = logits_row(out_c2zs)
corr_logits = corr(logits_seeded, st_logits_full)
print(f"\n== THE SEEDING-GEOMETRY GATE ({N1}+{N2}) ==")
print(f"chunk-1 (zero state) logits corr vs stateful prompt:      {corr(logits_row(out_c1), st_logits_prompt):.4f}")
print(f"chunk-2 zero-state control logits corr vs stateful full:  {corr(logits_zs_c2, st_logits_full):.4f}")
print(f"seeded chunk-2 logits corr vs stateful [{N1 + N2} tokens]: {corr_logits:.4f}")

# the pass-through check: the seeded past must survive the concat
pt = min(corr(ks2[n][:, PAST - N1 : PAST, :], ks1[n][:, W - N1 :, :]) for n in range(KV))
print(f"pass-through (seeded past slots vs deposition): {pt:.6f}")

per_row = []
clean_row_corrs = []
if N1 + N2 <= CHUNK:
    # the full-context chunk = the stateful K truth (its logits are
    # validated against the stateful row below)
    out_full = stage_and_run(tokens, base=0)
    dump_truth(out_full, "truth-full")
    ksF, _ = present_kv(out_full)
    lf = logits_row(out_full)
    manifest["full_logits_corr_vs_stateful"] = corr(lf, st_logits_full)
    print(f"full-context chunk logits corr vs stateful: {manifest['full_logits_corr_vs_stateful']:.4f}")
    # the staging's own contamination class, measured on the rung-1.5
    # form: chunk-1's rows vs the full-context rows at the same
    # positions (the padding rows sit in chunk-1's conv windows)
    contam = []
    for r in range(min(N1, N2)):
        a = ks1[0][:, W - N1 + r, :].ravel()
        b = ksF[0][:, W - (N1 + N2) + r, :].ravel()
        contam.append(corr(a, b))
    print("chunk-1 per-row L0-K corr vs full-context (the staging "
          "contamination class): " + " ".join(f"{c:.3f}" for c in contam))
    for r in range(N2):
        row = W - N2 + r
        a = ks2[0][:, row, :].ravel()
        b = ksF[0][:, row, :].ravel()
        c = corr(a, b)
        per_row.append(c)
        if r >= WINDOW:  # the clean-window rows (no padding row in the conv window)
            clean_row_corrs.append(c)
    print("per-row L0-K corr (seeded chunk-2 vs full-context truth, last "
          f"{N2} rows): " + " ".join(f"{c:.3f}" for c in per_row))
    print(f"clean-window rows (>= row {WINDOW}) min corr: {min(clean_row_corrs):.4f}")
else:
    print("no full-context chunk (n1 + n2 > 16): the K gate is the "
          "pass-through + the logits bar")

gate_logits = corr_logits >= 0.99
gate_rows = (not clean_row_corrs) or min(clean_row_corrs) >= 0.99
gate_pt = pt >= 0.999999
manifest.update(
    {
        "gate_logits_corr": corr_logits,
        "gate_pass_through": pt,
        "gate_per_row_k": per_row,
        "gate_clean_rows_min": min(clean_row_corrs) if clean_row_corrs else None,
        "gate_pass": bool(gate_logits and gate_rows and gate_pt),
    }
)
json.dump(manifest, open(f"{OUT}/manifest.json", "w"), indent=1)
print(
    "GATE: "
    + (
        "PASS — the seeding geometry is proven, the blobs may run"
        if (gate_logits and gate_rows and gate_pt)
        else "FAIL — fix the geometry before touching the blobs"
    )
)
