#!/usr/bin/env python3
"""lfmr26-bandx-cpu.py — the band-exposure patch's CPU VALIDATION +
the CPU truths (the r26 wave-2 probe's step 3).

THE FAIL-CLOSED BAR (before any blob is compiled from the patched IR):
the patch must be semantically inert — the PATCHED IR's MAIN outputs
must be BIT-IDENTICAL to the UNPATCHED IR's under the same staging, on
the OpenVINO CPU. A patched IR that does not run on CPU, or whose main
outputs move, is a WRONG PATCH — the probe stops there.

THE STAGINGS (the r26 two-carrier protocol's 16+16 forms, replicated
exactly from lfmr26-seedgen.py's stage_and_run — validated by
reproducing the recorded truths bit-exactly):
  zs    chunk1 (the 16-token prompt), base 0, zero state, the
        right-anchored mask (1s at slots [1136,1152)) — all 16 rows
        real; THE CORRUPTING FORM (the (1,1098) straddle at window 0).
  zs-c2 chunk2 (the 16 greedy continuation tokens), base 16, zero
        state, the two-band mask (1s at [1120,1136) ∪ [1136,1152)) —
        THE CLEAN CONTROL ((779,3374) computes 0.92/1.00 at rows 0-1).

CHECKS (each FAILS CLOSED):
  1. the unpatched CPU run reproduces r26-seed-f16/truth-{zs,zs-c2}
     BIT-EXACTLY (the staging replication gate — present K/V, conv
     states, logits_last);
  2. the patched IR's 23 main outputs are BIT-IDENTICAL to the
     unpatched IR's (the pass-through gate);
  3. the three bandx outputs exist with the expected shapes
     ([1,2048,16] / [1,2048,19] / [1,2048,17]) and finite values.

DUMPS (the CPU truths for the measurement): per staging, under
<r26-bandx>/cpu-<staging>/: present_k{n}.f32 / present_v{n}.f32 /
conv{n}.f32 / logits_last.f32 (the seedgen's conventions) +
bandx_conv_in.f32 / bandx_concat.f32 / bandx_conv_out.f32 (squeezed to
[2048,T]) + manifest.json (the shas + the parity verdicts).

usage: lfmr26-bandx-cpu.py [<bandx-dir>]
env: OV_THREADS (default 8)
"""
import hashlib
import json
import os
import sys

import numpy as np
import openvino as ov

BANDX = (
    sys.argv[1]
    if len(sys.argv) > 1 and not sys.argv[1].startswith("--")
    else os.path.expanduser("~/.cache/zeolite/refdump/lfm/r26-bandx")
)
SEED = os.path.expanduser("~/.cache/zeolite/refdump/lfm/r26-seed-f16")
ORIG = os.path.expanduser("~/.cache/zeolite/lfm25-1.2b/repro-b/genai-pf16")

CHUNK = 16
W = 1152
PAST = W - CHUNK  # 1136
KV = 6
CONV = 10
BANDX_OUTS = {
    "bandx.conv_in.0": (2048, 16),
    "bandx.concat.0": (2048, 19),
    "bandx.conv_out.0": (2048, 17),
}
# the --bx variant adds the gate's INPUTS (the VariadicSplit's B and x
# slices) and the mask-gated norm output (the in_proj input)
BANDX_OUTS_BX = dict(BANDX_OUTS)
BANDX_OUTS_BX.update(
    {
        "bandx.B.0": (2048, 16),
        "bandx.x.0": (2048, 16),
        "bandx.normgated.0": (16, 2048),
    }
)
_variant = sys.argv[1] if sys.argv and sys.argv[1] == "--bx" else None
if _variant:
    sys.argv.pop(1)
    PATCHED_XML_NAME = "openvino_model-bx.xml"
    BANDX_OUTS = BANDX_OUTS_BX
else:
    PATCHED_XML_NAME = "openvino_model.xml"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def out_map(model, res):
    """the model's outputs keyed by friendly name."""
    out = {}
    for o in model.outputs:
        out[o.get_node().get_friendly_name()] = np.array(res[o], dtype=np.float32)
    return out


def stage_and_run(compiled, tokens, base, mask):
    """lfmr26-seedgen.py's staging, verbatim."""
    n = len(tokens)
    ids = np.zeros((1, CHUNK), dtype=np.int64)
    pos = np.zeros((1, CHUNK), dtype=np.int64)
    ids[0, CHUNK - n:] = tokens
    pos[0, CHUNK - n:] = np.arange(base, base + n)
    inputs = {"input_ids": ids, "position_ids": pos, "attention_mask": mask}
    for p in compiled.inputs:
        name = p.get_node().get_friendly_name()
        if name.startswith("past_key_values."):
            inputs[name] = np.zeros(p.get_partial_shape().to_shape(), dtype=np.float32)
        elif name.startswith("cache_params.past.conv."):
            inputs[name] = np.zeros(p.get_partial_shape().to_shape(), dtype=np.float32)
    return out_map(compiled, compiled(inputs))


def main():
    core = ov.Core()
    unpatched = core.compile_model(core.read_model(f"{ORIG}/openvino_model.xml", f"{ORIG}/openvino_model.bin"), "CPU")
    patched = core.compile_model(
        core.read_model(f"{BANDX}/{PATCHED_XML_NAME}", f"{BANDX}/openvino_model.bin"), "CPU"
    )
    print(f"compiled: unpatched {len(unpatched.outputs)} outputs, patched {len(patched.outputs)} outputs")

    chunk1 = [int(x) for x in open(f"{SEED}/chunk1.txt").read().split()]
    chunk2 = [int(x) for x in open(f"{SEED}/chunk2.txt").read().split()]
    assert len(chunk1) == CHUNK and len(chunk2) == CHUNK

    # the two stagings' masks (seedgen's forms)
    mask_zs = np.zeros((1, W), dtype=np.int64)
    mask_zs[0, W - CHUNK:] = 1
    mask_c2 = np.zeros((1, W), dtype=np.int64)
    mask_c2[0, PAST - CHUNK:] = 1  # the 16+16 two-band form is contiguous
    mask_c2[0, W - CHUNK:] = 1
    assert mask_zs.sum() == CHUNK
    assert mask_c2.sum() == 2 * CHUNK

    failures = []
    for tag, tokens, base, mask in (
        ("zs", chunk1, 0, mask_zs),
        ("zs-c2", chunk2, CHUNK, mask_c2),
    ):
        print(f"\n=== staging {tag}: {len(tokens)} tokens @ base {base}, zero state")
        out_un = stage_and_run(unpatched, tokens, base, mask)
        out_px = stage_and_run(patched, tokens, base, mask)

        # 1. the staging replication gate: the unpatched run must be
        # bit-identical to the recorded truth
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
        lg = None
        for name, v in out_un.items():
            if v.size % 65536 == 0 and v.size // 65536 in (1, CHUNK):
                lg = v.reshape(-1, 65536)
        rep.append(np.array_equal(lg[-1], np.fromfile(f"{tdir}/logits_last.f32", dtype=np.float32)))
        ok_rep = all(rep)
        print(f"  staging replication vs truth-{tag}: {'BIT-EXACT' if ok_rep else 'DIFFERS'} ({sum(rep)}/{len(rep)} tensors)")
        if not ok_rep:
            failures.append(f"{tag}: staging replication differs from the recorded truth")

        # 2. the pass-through gate: the patched IR's MAIN outputs must be
        # bit-identical (matched by name; the bandx results are extras)
        names_un = set(out_un)
        names_px = set(out_px)
        extras = names_px - names_un
        missing = names_un - names_px
        if extras != set(BANDX_OUTS) or missing:
            failures.append(f"{tag}: output-name delta extras={extras} missing={missing}")
            print(f"  FAIL: output-name delta extras={extras} missing={missing}")
        pt = []
        for name in sorted(names_un & names_px):
            same = np.array_equal(out_un[name], out_px[name])
            if not same:
                failures.append(f"{tag}: main output '{name}' MOVED under the patch")
            pt.append(same)
        print(f"  pass-through ({len(pt)} main outputs): {'BIT-IDENTICAL' if all(pt) else 'DIFFERS'}")

        # 3. the bandx outputs: shapes + finiteness
        for name, shape in BANDX_OUTS.items():
            v = out_px[name]
            if v.shape != (1,) + shape:
                failures.append(f"{tag}: bandx '{name}' shape {v.shape} != {(1,) + shape}")
                print(f"  FAIL: bandx '{name}' shape {v.shape} != {(1,) + shape}")
                continue
            if not np.isfinite(v).all():
                failures.append(f"{tag}: bandx '{name}' has non-finite values")
            print(f"  bandx {name}: shape {v.shape} ok, rms {float(np.sqrt((v.astype(np.float64)**2).mean())):.4f}, "
                  f"max |v| {float(np.abs(v).max()):.4f}")

        # the dumps (the CPU truth for the measurement step)
        ddir = f"{BANDX}/cpu-{tag}"
        os.makedirs(ddir, exist_ok=True)
        for n in range(KV):
            out_px[f"present.{n}.key"].tofile(f"{ddir}/present_k{n}.f32")
            out_px[f"present.{n}.value"].tofile(f"{ddir}/present_v{n}.f32")
        for n in range(CONV):
            out_px[f"cache_params.present.conv.{n}"].tofile(f"{ddir}/conv{n}.f32")
        lg_px = None
        for name, v in out_px.items():
            if v.size % 65536 == 0 and v.size // 65536 in (1, CHUNK):
                lg_px = v
        lg_px.tofile(f"{ddir}/logits_full.f32")
        lg_px.reshape(-1, 65536)[-1].tofile(f"{ddir}/logits_last.f32")
        for name, shape in BANDX_OUTS.items():
            fname = "bandx_" + name.split(".")[1] + ".f32"
            out_px[name].reshape(shape).tofile(f"{ddir}/{fname}")
        with open(f"{ddir}/manifest.json", "w") as f:
            json.dump(
                {
                    "staging": tag,
                    "tokens": tokens,
                    "base": base,
                    "mask_sum": int(mask.sum()),
                    "pass_through_bit_identical": all(pt),
                    "staging_replication_bit_exact": ok_rep,
                    "shas": {
                        p: sha256(os.path.join(ddir, p))
                        for p in sorted(os.listdir(ddir))
                        if p.endswith(".f32")
                    },
                },
                f,
                indent=1,
            )
        print(f"  dumped the CPU truth to {ddir}")

    print()
    if failures:
        print("RED GATE — the patch is NOT inert / the staging is wrong:")
        for f_ in failures:
            print(f"  - {f_}")
        sys.exit(1)
    print("GREEN: the patch is semantically inert on CPU; the band truths are dumped")


if __name__ == "__main__":
    main()
