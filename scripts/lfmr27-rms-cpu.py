#!/usr/bin/env python3
"""lfmr27-rms-cpu.py — the RMS-exposure patch's CPU VALIDATION + the
CPU truths (the r27 wave-3 probe's step 3, the RMS-statistic bracket).

THE FAIL-CLOSED BAR (before any blob is compiled from the patched IR):
the patch must be semantically inert — the PATCHED IR's MAIN outputs
must be BIT-IDENTICAL to the UNPATCHED IR's under the same staging, on
the OpenVINO CPU. A patched IR that does not run on CPU, or whose main
outputs move, is a WRONG PATCH — the probe stops there.

THE STAGINGS (the r26 two-carrier protocol's forms, replicated exactly
from lfmr26-seedgen.py's stage_and_run — validated by reproducing the
recorded truths bit-exactly; the SEEDED form is the wave-1 16+16
deposition geometry):
  zs     chunk1 (the 16-token prompt), base 0, zero state, the
         right-anchored mask (1s at slots [1136,1152)) — all 16 rows
         real; THE CORRUPTING FORM (the (1,1098) straddle).
  zs-c2  chunk2 (the 16 greedy continuation tokens), base 16, ZERO
         state, the two-band mask (mask.txt: 1s at [1120,1152)) — the
         CLEAN CONTROL ((779,3374) computes 0.92/1.00 at rows 0-1).
  seeded chunk2, base 16, SEEDED with chunk1's deposition (the rolled
         past + the conv states — the seed files at r26-seed-f16/),
         the same two-band mask — the state-dependence arm.

CHECKS (each FAILS CLOSED):
  1. the unpatched CPU run reproduces r26-seed-f16/truth-{zs,zs-c2,
     seeded} BIT-EXACTLY (the staging replication gate — present K/V,
     conv states, logits_last);
  2. EACH patched IR's 23 main outputs are BIT-IDENTICAL to the
     unpatched IR's (the pass-through gate);
  3. the exposures exist with the expected shapes and finite values,
     in BOTH variants;
  4. the CROSS-VARIANT gate: the rmsn variant's exposures are
     BIT-IDENTICAL to the rmsx variant's counterparts (the same IR
     arithmetic — the truths are variant-independent by construction,
     verified empirically).

DUMPS (the CPU truths for the measurement): per staging, under
<r27-rms>/cpu-<staging>/: the 23 main outputs (the seedgen's
conventions) + truth_<tensor>.f32 for every exposed tensor (squeezed:
[16,2048] or [16]) + manifest.json (the shas + the verdicts).

usage: lfmr27-rms-cpu.py [<rms-dir>]
env: OV_THREADS (default 8)
"""
import hashlib
import json
import os
import sys

import numpy as np
import openvino as ov

RMS = (
    sys.argv[1]
    if len(sys.argv) > 1 and not sys.argv[1].startswith("--")
    else os.path.expanduser("~/.cache/zeolite/refdump/lfm/r27-rms")
)
SEED = os.path.expanduser("~/.cache/zeolite/refdump/lfm/r26-seed-f16")
ORIG = os.path.expanduser("~/.cache/zeolite/lfm25-1.2b/repro-b/genai-pf16")

CHUNK = 16
W = 1152
PAST = W - CHUNK  # 1136
KV = 6
CONV = 10

# the exposed tensors and their squeezed shapes, per variant — the
# keys are the Result layer names; the truth files are named
# truth_<tensor>.f32 where <tensor> strips the variant prefix
RMSN_OUTS = {
    "rmsn.emb.0": (16, 2048),
    "rmsn.normout.0": (16, 2048),
    "rmsn.normgated.0": (16, 2048),
    "rmsn.in.1": (16, 2048),
    "rmsn.normout.1": (16, 2048),
    "rmsn.normgated.1": (16, 2048),
}
RMSX_OUTS = {
    "rmsx.emb.0": (16, 2048),
    "rmsx.pow.0": (16, 2048),
    "rmsx.mean.0": (16, 1),
    "rmsx.add.0": (16, 1),
    "rmsx.sqrt.0": (16, 1),
    "rmsx.div.0": (16, 1),
    "rmsx.mulx.0": (16, 2048),
    "rmsx.normout.0": (16, 2048),
    "rmsx.normgated.0": (16, 2048),
    "rmsx.in.1": (16, 2048),
    "rmsx.mean.1": (16, 1),
    "rmsx.sqrt.1": (16, 1),
    "rmsx.div.1": (16, 1),
    "rmsx.normout.1": (16, 2048),
    "rmsx.normgated.1": (16, 2048),
}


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


def stage_and_run(compiled, tokens, base, mask, past=None, conv=None):
    """lfmr26-seedgen.py's staging, verbatim (past/conv default to
    zeros; the seeded form passes the deposition)."""
    n = len(tokens)
    ids = np.zeros((1, CHUNK), dtype=np.int64)
    pos = np.zeros((1, CHUNK), dtype=np.int64)
    ids[0, CHUNK - n:] = tokens
    pos[0, CHUNK - n:] = np.arange(base, base + n)
    inputs = {"input_ids": ids, "position_ids": pos, "attention_mask": mask}
    for p in compiled.inputs:
        name = p.get_node().get_friendly_name()
        if name.startswith("past_key_values."):
            shape = p.get_partial_shape().to_shape()
            inputs[name] = (
                past[name].reshape(shape)
                if past is not None
                else np.zeros(shape, dtype=np.float32)
            )
        elif name.startswith("cache_params.past.conv."):
            shape = p.get_partial_shape().to_shape()
            inputs[name] = (
                conv[name].reshape(shape)
                if conv is not None
                else np.zeros(shape, dtype=np.float32)
            )
    return out_map(compiled, compiled(inputs))


def load_seed():
    """the 16+16 deposition: the rolled past + the verbatim conv."""
    past = {}
    for n in range(KV):
        past[f"past_key_values.{n}.key"] = np.fromfile(
            f"{SEED}/past_k{n}.f32", dtype=np.float32
        )
        past[f"past_key_values.{n}.value"] = np.fromfile(
            f"{SEED}/past_v{n}.f32", dtype=np.float32
        )
    conv = {}
    for n in range(CONV):
        conv[f"cache_params.past.conv.{n}"] = np.fromfile(
            f"{SEED}/conv{n}.f32", dtype=np.float32
        )
    return past, conv


def main():
    core = ov.Core()
    unpatched = core.compile_model(
        core.read_model(f"{ORIG}/openvino_model.xml", f"{ORIG}/openvino_model.bin"), "CPU"
    )
    rmsn = core.compile_model(
        core.read_model(f"{RMS}/openvino_model-rmsn.xml", f"{RMS}/openvino_model.bin"), "CPU"
    )
    rmsx = core.compile_model(
        core.read_model(f"{RMS}/openvino_model-rmsx.xml", f"{RMS}/openvino_model.bin"), "CPU"
    )
    print(
        f"compiled: unpatched {len(unpatched.outputs)}, rmsn {len(rmsn.outputs)}, "
        f"rmsx {len(rmsx.outputs)} outputs"
    )

    chunk1 = [int(x) for x in open(f"{SEED}/chunk1.txt").read().split()]
    chunk2 = [int(x) for x in open(f"{SEED}/chunk2.txt").read().split()]
    assert len(chunk1) == CHUNK and len(chunk2) == CHUNK

    # the stagings: the zs right-anchored mask, the zs-c2 two-band mask
    # (zero state), the seeded form (the deposition + the same mask)
    mask_zs = np.zeros((1, W), dtype=np.int64)
    mask_zs[0, W - CHUNK:] = 1
    mask_c2 = np.zeros((1, W), dtype=np.int64)
    mask_c2[0, PAST - CHUNK:] = 1  # the 16+16 two-band form is contiguous
    mask_c2[0, W - CHUNK:] = 1
    assert mask_zs.sum() == CHUNK
    assert mask_c2.sum() == 2 * CHUNK
    past_seed, conv_seed = load_seed()

    stagings = (
        ("zs", chunk1, 0, mask_zs, None, None),
        ("zs-c2", chunk2, CHUNK, mask_c2, None, None),
        ("seeded", chunk2, CHUNK, mask_c2, past_seed, conv_seed),
    )

    failures = []
    for tag, tokens, base, mask, past, conv in stagings:
        print(f"\n=== staging {tag}: {len(tokens)} tokens @ base {base}, "
              f"state {'seeded' if past is not None else 'zero'}")
        out_un = stage_and_run(unpatched, tokens, base, mask, past, conv)
        out_n = stage_and_run(rmsn, tokens, base, mask, past, conv)
        out_x = stage_and_run(rmsx, tokens, base, mask, past, conv)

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

        # 2. the pass-through gate: each patched IR's MAIN outputs must
        # be bit-identical (matched by name; the exposures are extras)
        names_un = set(out_un)
        for variant, out_px, extras in (("rmsn", out_n, set(RMSN_OUTS)), ("rmsx", out_x, set(RMSX_OUTS))):
            names_px = set(out_px)
            extra = names_px - names_un
            missing = names_un - names_px
            if extra != extras or missing:
                failures.append(f"{tag}/{variant}: output-name delta extras={extra} missing={missing}")
                print(f"  FAIL {variant}: output-name delta extras={extra} missing={missing}")
                continue
            pt = []
            for name in sorted(names_un & names_px):
                same = np.array_equal(out_un[name], out_px[name])
                if not same:
                    failures.append(f"{tag}/{variant}: main output '{name}' MOVED under the patch")
                pt.append(same)
            print(f"  pass-through {variant} ({len(pt)} main outputs): "
                  f"{'BIT-IDENTICAL' if all(pt) else 'DIFFERS'}")

        # 3+4. the exposures: shapes + finiteness + the cross-variant
        # bit-identity (the shared tensors)
        for name, shape in RMSX_OUTS.items():
            v = out_x[name]
            if v.shape != (1,) + shape:
                failures.append(f"{tag}: rmsx '{name}' shape {v.shape} != {(1,) + shape}")
                print(f"  FAIL: rmsx '{name}' shape {v.shape} != {(1,) + shape}")
                continue
            if not np.isfinite(v).all():
                failures.append(f"{tag}: rmsx '{name}' has non-finite values")
            short = name.split(".", 1)[1]
            if short in {k.split(".", 1)[1] for k in RMSN_OUTS}:
                if not np.array_equal(np.asarray(out_n[f"rmsn.{short}"]), v):
                    failures.append(f"{tag}: cross-variant mismatch at '{short}'")
        for name, shape in RMSN_OUTS.items():
            v = out_n[name]
            if v.shape != (1,) + shape:
                failures.append(f"{tag}: rmsn '{name}' shape {v.shape} != {(1,) + shape}")
                print(f"  FAIL: rmsn '{name}' shape {v.shape} != {(1,) + shape}")
        print("  exposures: shapes ok, finite, cross-variant "
              + ("BIT-IDENTICAL" if not any(f.startswith(f"{tag}: cross") for f in failures) else "DIFFER"))

        # the dumps (the CPU truth for the measurement step) — from the
        # rmsx run (the superset; the cross-variant gate above proves
        # the shared tensors equal the rmsn run's)
        ddir = f"{RMS}/cpu-{tag}"
        os.makedirs(ddir, exist_ok=True)
        for n in range(KV):
            out_x[f"present.{n}.key"].tofile(f"{ddir}/present_k{n}.f32")
            out_x[f"present.{n}.value"].tofile(f"{ddir}/present_v{n}.f32")
        for n in range(CONV):
            out_x[f"cache_params.present.conv.{n}"].tofile(f"{ddir}/conv{n}.f32")
        lg_x = None
        for name, v in out_x.items():
            if v.size % 65536 == 0 and v.size // 65536 in (1, CHUNK):
                lg_x = v
        lg_x.tofile(f"{ddir}/logits_full.f32")
        lg_x.reshape(-1, 65536)[-1].tofile(f"{ddir}/logits_last.f32")
        for name, shape in RMSX_OUTS.items():
            short = name.split(".", 1)[1]
            out_x[name].reshape(shape).tofile(f"{ddir}/truth_{short}.f32")
        with open(f"{ddir}/manifest.json", "w") as f:
            json.dump(
                {
                    "staging": tag,
                    "tokens": tokens,
                    "base": base,
                    "mask_sum": int(mask.sum()),
                    "seeded": past is not None,
                    "pass_through_bit_identical_rmsn": all(
                        np.array_equal(out_un[n_], out_n[n_])
                        for n_ in sorted(set(out_un) & set(out_n) - set(RMSN_OUTS))
                    ),
                    "pass_through_bit_identical_rmsx": all(
                        np.array_equal(out_un[n_], out_x[n_])
                        for n_ in sorted(set(out_un) & set(out_x) - set(RMSX_OUTS))
                    ),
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
    print("GREEN: both patches are semantically inert on CPU; the RMS-chain truths are dumped")


if __name__ == "__main__":
    main()
