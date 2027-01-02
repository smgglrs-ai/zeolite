#!/usr/bin/env python3
"""lfmr28-gate-cpu.py — the GATE-exposure patch's CPU VALIDATION (the
r28 wave-4 probe's arm 3, the org ×2 marshalling round).

THE FAIL-CLOSED BAR (the r27 discipline): the patched IR's 23 main
outputs BIT-IDENTICAL to the unpatched IR's under the zs + zs-c2
stagings, the staging replication BIT-EXACT vs the recorded r26
truths, and the gate exposures finite + correctly shaped. The gate
VALUE (id=93's output) must equal the mask window as f32 (1.0 on the
real rows) — the CPU-side gate semantics calibration for the NPU diff.

usage: lfmr28-gate-cpu.py [<rms-dir>]
"""
import hashlib
import json
import os
import sys

import numpy as np

RMS = os.path.expanduser("~/.cache/zeolite/refdump/lfm/r27-rms")
SEED = os.path.expanduser("~/.cache/zeolite/refdump/lfm/r26-seed-f16")
ORIG = os.path.expanduser("~/.cache/zeolite/lfm25-1.2b/repro-b/genai-pf16")

CHUNK = 16
W = 1152
PAST = W - CHUNK
KV = 6
CONV = 10
GATE_OUTS = {
    "gate.mw.0": (16, 1),
    "gate.final.0": (16, 1),
    "gate.normout.0": (16, 2048),
    "gate.normgated.0": (16, 2048),
    "gate.final.1": (16, 1),
    "gate.normout.1": (16, 2048),
    "gate.normgated.1": (16, 2048),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def out_map(model, res):
    out = {}
    for o in model.outputs:
        out[o.get_node().get_friendly_name()] = np.array(res[o], dtype=np.float32)
    return out


def stage_and_run(compiled, tokens, base, mask):
    n = len(tokens)
    ids = np.zeros((1, CHUNK), dtype=np.int64)
    pos = np.zeros((1, CHUNK), dtype=np.int64)
    ids[0, CHUNK - n:] = tokens
    pos[0, CHUNK - n:] = np.arange(base, base + n)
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
        core.read_model(f"{ORIG}/openvino_model.xml", f"{ORIG}/openvino_model.bin"), "CPU"
    )
    patched = core.compile_model(
        core.read_model(f"{RMS}/openvino_model-gate.xml", f"{RMS}/openvino_model.bin"), "CPU"
    )
    print(f"compiled: unpatched {len(unpatched.outputs)}, patched {len(patched.outputs)} outputs")

    chunk1 = [int(x) for x in open(f"{SEED}/chunk1.txt").read().split()]
    chunk2 = [int(x) for x in open(f"{SEED}/chunk2.txt").read().split()]
    mask_zs = np.zeros((1, W), dtype=np.int64)
    mask_zs[0, W - CHUNK:] = 1
    mask_c2 = np.zeros((1, W), dtype=np.int64)
    mask_c2[0, PAST - CHUNK:] = 1
    mask_c2[0, W - CHUNK:] = 1

    failures = []
    for tag, tokens, base, mask in (("zs", chunk1, 0, mask_zs), ("zs-c2", chunk2, CHUNK, mask_c2)):
        print(f"\n=== staging {tag}")
        out_un = stage_and_run(unpatched, tokens, base, mask)
        out_px = stage_and_run(patched, tokens, base, mask)

        tdir = f"{SEED}/truth-{tag}"
        rep = []
        for n in range(KV):
            k = out_un[f"present.{n}.key"].reshape(8, W, 64)
            v = out_un[f"present.{n}.value"].reshape(8, W, 64)
            rep.append(np.array_equal(k, np.fromfile(f"{tdir}/present_k{n}.f32", dtype=np.float32).reshape(8, W, 64)))
            rep.append(np.array_equal(v, np.fromfile(f"{tdir}/present_v{n}.f32", dtype=np.float32).reshape(8, W, 64)))
        for n in range(CONV):
            c = out_un[f"cache_params.present.conv.{n}"]
            rep.append(np.array_equal(c, np.fromfile(f"{tdir}/conv{n}.f32", dtype=np.float32).reshape(c.shape)))
        ok_rep = all(rep)
        print(f"  staging replication vs truth-{tag}: {'BIT-EXACT' if ok_rep else 'DIFFERS'} ({sum(rep)}/{len(rep)})")
        if not ok_rep:
            failures.append(f"{tag}: replication differs")

        names_un = set(out_un)
        extras = set(out_px) - names_un
        if extras != set(GATE_OUTS) or names_un - set(out_px):
            failures.append(f"{tag}: output-name delta extras={extras}")
            continue
        pt = []
        for name in sorted(names_un & set(out_px)):
            if not np.array_equal(out_un[name], out_px[name]):
                failures.append(f"{tag}: main output '{name}' MOVED")
            pt.append(np.array_equal(out_un[name], out_px[name]))
        print(f"  pass-through ({len(pt)}): {'BIT-IDENTICAL' if all(pt) else 'DIFFERS'}")

        for name, shape in GATE_OUTS.items():
            v = out_px[name]
            if v.shape != (1,) + shape:
                failures.append(f"{tag}: '{name}' shape {v.shape} != {(1,) + shape}")
                continue
            if not np.isfinite(v).all():
                failures.append(f"{tag}: '{name}' non-finite")
        # the gate-value calibration: id=93's output == the mask window
        gf = out_px["gate.final.0"].reshape(16)
        mw = out_px["gate.mw.0"].reshape(16)
        expect = mask.ravel()[PAST:] if tag == "zs" else None
        # zs: all 16 rows real (gate 1.0); zs-c2: the two-band form's
        # first 16 slots of the window — the mask's last 32 slots with
        # the first 16 of them = the deposited band (1.0 for the c2
        # form: both bands are 1)
        gate_ok = bool(np.all(gf == mw)) and bool(np.all(gf == 1.0))
        print(f"  gate.final.0 == gate.mw.0 == 1.0 (the all-real rows): {gate_ok}")
        if not gate_ok:
            failures.append(f"{tag}: the CPU gate value is not the mask window")

        ddir = f"{RMS}/cpu-gate-{tag}"
        os.makedirs(ddir, exist_ok=True)
        for name, shape in GATE_OUTS.items():
            out_px[name].reshape(shape).tofile(f"{ddir}/gate_{name.split('.', 1)[1]}.f32")
        with open(f"{ddir}/manifest.json", "w") as f:
            json.dump({"staging": tag, "shas": {p: sha256(os.path.join(ddir, p)) for p in sorted(os.listdir(ddir)) if p.endswith(".f32")}}, f, indent=1)
        print(f"  dumped the gate truths to {ddir}")

    if failures:
        print("\nRED GATE:")
        for f_ in failures:
            print(f"  - {f_}")
        sys.exit(1)
    print("\nGREEN: the gate patch is semantically inert on CPU; the gate truths are dumped")


if __name__ == "__main__":
    main()
