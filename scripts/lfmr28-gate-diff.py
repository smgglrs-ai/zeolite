#!/usr/bin/env python3
"""lfmr28-gate-diff.py — the GATE-probe MEASUREMENT (the r28 wave-4
probe's arm 3, the org ×2 marshalling round, zeolite#1 item 2).

THE QUESTION: the r27 bracket narrowed the org's bit-exact ×2 to
between id=68's output (normout — bit-identical between carriers) and
id=94's output (normgated — exactly 2.000000×). The gate probe exposes
the gate chain's internals: gate.mw.0 (the mask window as f32, id=85),
gate.final.0 (THE GATE VALUE, id=93), normout (id=68) and normgated
(id=94) at layers 0+1 — so the NPU run splits "the gate VALUE computes
2.0" from "the multiply's own output staging doubles".

THE REGISTER-LEVEL CANDIDATE (the r28 task-record census): the 11
gate-multiply ELTWISE tasks ([128,16,16] NHWC = [1,16,2048]) carry
ppe_fp_scale (VpuDPUInvariantRegisters @176) = **0.5f in the
reference's blob, 1.0f in the org's** — the ONLY value-bearing
divergence in the record; the org's own source hardcodes 1.0f
(task_sections.rs:3497, "table-driven never for eltwise" — the zdec2
ADD-class corpus never covered the multiply-eltwise class).

usage: lfmr28-gate-diff.py [<rms-dir>] [--json PATH]
"""
import json
import os
import sys

import numpy as np

RMS = os.path.expanduser("~/.cache/zeolite/refdump/lfm/r27-rms")
JSON = None
if "--json" in sys.argv:
    JSON = sys.argv[sys.argv.index("--json") + 1]

CHUNK = 16
W = 1152
PAST = W - CHUNK
CARRIERS = ("ref", "org")
STAGINGS = ("zs", "zs-c2")

TENSORS = {
    "mw.0": ("__module.model.model.layers.0.conv/aten::mul/Convert", (16, 1)),
    "final.0": ("__module.model.model.layers.0.conv/aten::add/Add", (16, 1)),
    "normout.0": ("__module.model.model.layers.0.operator_norm/aten::mul/Multiply_1", (16, 2048)),
    "normgated.0": ("__module.model.model.layers.0.conv/aten::mul/Multiply_1", (16, 2048)),
    "final.1": ("__module.model.model.layers.1.conv/aten::add/Add", (16, 1)),
    "normout.1": ("__module.model.model.layers.1.operator_norm/aten::mul/Multiply_1", (16, 2048)),
    "normgated.1": ("__module.model.model.layers.1.conv/aten::mul/Multiply_1", (16, 2048)),
}


def load(path):
    return np.fromfile(path, dtype=np.float32)


def corr(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    sa, sb = a.std(), b.std()
    if sa == 0 and sb == 0:
        return 1.0
    if sa == 0 or sb == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def scale_fit(b, a):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    aa = float(a @ a)
    if aa == 0:
        return (float("nan"), float("nan"), corr(a, b))
    alpha = float(b @ a) / aa
    resid = float(np.abs(b - alpha * a).max())
    return (alpha, resid, corr(a, b))


def band_args(dump_dir):
    out = {}
    with open(f"{dump_dir}/manifest.tsv") as f:
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 6:
                continue
            idx, _type, _prec, dims, _bytes, name = parts[:6]
            out[name] = {
                "idx": int(idx),
                "dims": dims,
                "file": f"{dump_dir}/arg{idx}_" + "".join(
                    c if (c.isalnum() or c in ".-") else "_" for c in name
                )
                + ".f32",
            }
    return out


def find_tensor(args, name, shape):
    dims = "1x" + "x".join(str(d) for d in shape)
    hits = [v for n, v in args.items() if n == name and v["dims"] == dims]
    assert len(hits) == 1, f"{name}: {len(hits)} candidates"
    return hits[0]["file"]


def find_gate_final(dump, layer, shape=(16, 1)):
    """the gate-final output by INDEX (the org's arg table mis-names
    output-49 'layers.1.conv/aten::add/Add' where the ref has layer 0 —
    a recorded name-association divergence; the patch's Result order
    fixes the identity: the first Add-class [1,16,1] output after the
    Convert = layer 0, the second = layer 1)."""
    dims = "1x" + "x".join(str(d) for d in shape)
    adds = []
    with open(f"{dump}/manifest.tsv") as f:
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 6:
                continue
            idx, _t, _p, d, _b, name = parts[:6]
            if name.endswith("conv/aten::add/Add") and d == dims:
                fn = f"{dump}/arg{idx}_" + "".join(
                    c if (c.isalnum() or c in ".-") else "_" for c in name
                ) + ".f32"
                adds.append((int(idx), fn))
    assert len(adds) == 2, f"gate finals: {len(adds)}"
    return adds[0 if layer == 0 else 1][1]


def main():
    report = {"arms": {}, "org_vs_ref": {}}
    print("=" * 100)
    print("THE GATE-PROBE MEASUREMENT (the mask-gate chain, both carriers)")
    print("=" * 100)
    for stage in STAGINGS:
        arms = {}
        for carrier in CARRIERS:
            dump = f"{RMS}/npu-{carrier}-gate-{stage}"
            if not os.path.isdir(dump):
                print(f"(no {dump})")
                continue
            args = band_args(dump)
            print(f"\n--- {carrier.upper()} gate blob, staging {stage} " + "-" * 30)
            arm = {}
            for name, (producer, shape) in TENSORS.items():
                if name.startswith("final."):
                    blob = load(find_gate_final(dump, int(name.split(".")[1]))).reshape(shape)
                else:
                    blob = load(find_tensor(args, producer, shape)).reshape(shape)
                truth = load(f"{RMS}/cpu-gate-{stage}/gate_{name}.f32").reshape(shape)
                if shape[1] == 1:
                    # the gate values: print them directly
                    vals = blob.ravel()
                    tvals = truth.ravel()
                    alpha, resid, c = scale_fit(vals, tvals)
                    arm[name] = {
                        "blob": vals.tolist(),
                        "truth": tvals.tolist(),
                        "alpha": alpha,
                        "max_resid": resid,
                    }
                    print(f"  {name:12s}: blob {np.array2string(vals, precision=4)} "
                          f"| truth {np.array2string(tvals, precision=2)} | alpha {alpha:.4f}")
                else:
                    alpha, resid, c = scale_fit(blob.ravel(), truth.ravel())
                    arm[name] = {"alpha": alpha, "resid": resid, "corr": c}
                    print(f"  {name:12s}: alpha {alpha:.6f} corr {c:.4f} max_resid {resid:.6f}")
            # the multiply's own consistency: normgated vs normout*gate
            gate = np.asarray(arm["final.0"]["blob"] if "final.0" in arm else None)
            arms[carrier] = arm
            report["arms"][f"{carrier}-{stage}"] = arm
        # the org-vs-ref decomposition at every exposed tensor
        if "ref" in arms and "org" in arms:
            print(f"\n--- org-vs-ref ({stage}) " + "-" * 40)
            dec = {}
            for name, (producer, shape) in TENSORS.items():
                if name.startswith("final."):
                    rb = load(find_gate_final(f"{RMS}/npu-ref-gate-{stage}", int(name.split(".")[1])))
                    ob = load(find_gate_final(f"{RMS}/npu-org-gate-{stage}", int(name.split(".")[1])))
                else:
                    rb = load(find_tensor(band_args(f"{RMS}/npu-ref-gate-{stage}"), producer, shape))
                    ob = load(find_tensor(band_args(f"{RMS}/npu-org-gate-{stage}"), producer, shape))
                a = rb.astype(np.float64).ravel()
                b = ob.astype(np.float64).ravel()
                alpha = float((b @ a) / (a @ a)) if a @ a else float("nan")
                resid = float(np.abs(b - alpha * a).max())
                exact = int((ob == 2 * rb).sum())
                dec[name] = {"alpha": alpha, "resid": resid, "exact_x2": exact, "size": int(ob.size)}
                print(f"  {name:12s}: org-vs-ref alpha {alpha:.6f}, resid {resid:.6f}, "
                      f"exactly-2x {exact}/{ob.size}")
            report["org_vs_ref"][stage] = dec

    # the verdict
    print("\n" + "=" * 100)
    print("THE VERDICT")
    print("=" * 100)
    for stage in STAGINGS:
        for carrier in CARRIERS:
            arm = report["arms"].get(f"{carrier}-{stage}")
            if not arm:
                continue
            gate_vals = arm.get("final.0", {}).get("blob", [])
            ng = arm.get("normgated.0", {})
            no = arm.get("normout.0", {})
            if gate_vals:
                gmax = max(abs(v) for v in gate_vals)
                print(f"{carrier}-{stage}: gate.final.0 max|v| {gmax:.4f} "
                      f"({'= 1.0 (the gate is CORRECT)' if abs(gmax - 1.0) < 1e-6 else '!= 1.0 (THE GATE COMPUTES WRONG)'}); "
                    f"normgated alpha {ng.get('alpha', float('nan')):.4f} vs normout alpha {no.get('alpha', float('nan')):.4f}")
    print("\nTHE SPLIT: gate = 1.0 on BOTH carriers + normgated = 2x normout on the org")
    print("  -> the x2 is the MULTIPLY's own config (the ppe_fp_scale")
    print("  0.5-vs-1.0 register divergence), NOT the gate value;")
    print("  gate = 2.0 on the org -> the gate chain computes the x2.")
    if JSON:
        with open(JSON, "w") as f:
            json.dump(report, f, indent=1, default=float)
        print(f"\nthe machine record: {JSON}")


if __name__ == "__main__":
    main()
