#!/usr/bin/env python3
"""lfmr28-dec-cpu.py — the DECODE-exposure patch's CPU VALIDATION (the
r28 wave-4 probe's arm 1 confirmation, zeolite#1 item 1a).

THE FAIL-CLOSED BAR: the patched decode IR's 23 main outputs must be
BIT-IDENTICAL to the unpatched IR's under the single-token fresh-
context staging, and the exposure (the Gather output, [1,1,2048]) must
equal the export's own dequant (u8 − zp_t)·scale_t in the f16
arithmetic — the CPU applies the per-token zp correctly (the r27
finding: the NPU substitutes 128).

usage: lfmr28-dec-cpu.py [<r28-dir>] [--token T]
"""
import os
import sys

import numpy as np

R28 = os.path.expanduser("~/.cache/zeolite/refdump/lfm/r28-dec")
SRC = os.path.expanduser("~/.cache/zeolite/lfm25-1.2b/repro-b/genai")
TOKEN = 1
argv = sys.argv[1:]
if "--token" in argv:
    TOKEN = int(argv[argv.index("--token") + 1])

W = 1152


def out_map(model, res):
    out = {}
    for o in model.outputs:
        out[o.get_node().get_friendly_name()] = np.array(res[o], dtype=np.float32)
    return out


def stage_and_run(compiled, token):
    ids = np.array([[token]], dtype=np.int64)
    pos = np.array([[0]], dtype=np.int64)
    mask = np.zeros((1, W), dtype=np.int64)
    mask[0, W - 1] = 1
    inputs = {"input_ids": ids, "position_ids": pos, "attention_mask": mask}
    for p in compiled.inputs:
        name = p.get_node().get_friendly_name()
        if name.startswith("past_key_values.") or name.startswith("cache_params.past.conv."):
            inputs[name] = np.zeros(p.get_partial_shape().to_shape(), dtype=np.float32)
    return out_map(compiled, compiled(inputs))


def main():
    import openvino as ov

    core = ov.Core()
    unpatched = core.compile_model(
        core.read_model(f"{SRC}/openvino_model.xml", f"{SRC}/openvino_model.bin"), "CPU"
    )
    patched = core.compile_model(
        core.read_model(f"{R28}/openvino_model-dec.xml", f"{R28}/openvino_model.bin"), "CPU"
    )
    print(f"compiled: unpatched {len(unpatched.outputs)}, patched {len(patched.outputs)} outputs")

    out_un = stage_and_run(unpatched, TOKEN)
    out_px = stage_and_run(patched, TOKEN)

    # 1. the pass-through gate
    names_un = set(out_un)
    names_px = set(out_px)
    extras = names_px - names_un
    if extras != {"dec.emb"} or names_un - names_px:
        sys.exit(f"FAIL: output-name delta extras={extras} missing={names_un - names_px}")
    pt = []
    for name in sorted(names_un & names_px):
        same = np.array_equal(out_un[name], out_px[name])
        if not same:
            print(f"FAIL: main output '{name}' MOVED under the patch")
        pt.append(same)
    print(f"pass-through ({len(pt)} main outputs): {'BIT-IDENTICAL' if all(pt) else 'DIFFERS'}")
    if not all(pt):
        sys.exit(1)

    # 2. the exposure == the export's own dequant
    emb = out_px["dec.emb"].reshape(2048)
    with open(f"{R28}/openvino_model.bin", "rb") as f:
        f.seek(132608)
        u8 = np.frombuffer(f.read(2048 * 1), dtype=np.uint8)  # placeholder, fixed below
    # the embedding table is indexed by token — re-read the row properly
    with open(f"{R28}/openvino_model.bin", "rb") as f:
        f.seek(132608)
        tab = np.frombuffer(f.read(134217728), dtype=np.uint8).reshape(65536, 2048)
        f.seek(134350336)
        zp = np.frombuffer(f.read(65536), dtype=np.uint8).reshape(65536, 1)
        f.seek(134415872)
        sc = np.frombuffer(f.read(131072), dtype=np.float16).reshape(65536, 1)
    row = tab[TOKEN].astype(np.float16)
    zp_t = np.float16(zp[TOKEN, 0])
    sc_t = np.float16(sc[TOKEN, 0])
    asym = ((row - zp_t) * sc_t).astype(np.float16).astype(np.float32)
    n_exact = int(np.sum(emb == asym))
    maxd = float(np.abs(emb - asym).max())
    ulp = np.abs(
        np.asarray(asym, np.float16).view(np.uint16).astype(np.int32)
        - np.asarray(emb, np.float16).view(np.uint16).astype(np.int32)
    )
    n_1ulp = int(np.sum(ulp <= 1))
    print(f"the exposure vs the .bin dequant (u8-zp)*scale: exact {n_exact}/2048, "
          f"within-1-ulp {n_1ulp}/2048, max|diff| {maxd:.2e}")
    if n_1ulp < 2048:  # the f16-order class tolerance (r27's bar)
        sys.exit("FAIL: the CPU exposure is not the export's own dequant")
    print("GREEN: the decode patch is semantically inert; the exposure is the dequant row")


if __name__ == "__main__":
    main()
