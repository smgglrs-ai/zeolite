#!/usr/bin/env python3
"""lfmr26-bandx-diff.py — the band-exposure MEASUREMENT (the r26 wave-2
probe's step 7, the shared conv-path defect hunt).

THE QUESTION: which STAGE of the conv band miscomputes, on which
TENSOR, in what form — with the band's intermediates exposed by the
patch (conv_in [1,2048,16] = the pre-conv gate's output; Concat
[1,2048,19] = the conv's input, state ‖ conv_in; conv_out [1,2048,17]
= the depthwise k=3 output) and the SAME patched IR run on CPU (the
truth) and on the NPU (the blob), per staging.

THE STAGINGS (the two-carrier protocol's 16+16 forms): zs = the
16-token prompt at base 0 (THE CORRUPTING CONTENT: the (1,1098)
straddle; recorded fingerprint ref 0.20/0.60, org 0.20/0.49 at L0-K
rows 0-1) and zs-c2 = the 16 continuation tokens at base 16 (THE CLEAN
CONTROL: (779,3374) at 0.92/1.00).

THE DECISION TREE (per the task-form census's correction: the prefill
conv is FLAT — 20 DWCONV [3,1] tasks [1,2048,19,1]->[1,2048,17,1],
16 workloads x 64ch; the per-task NCE config is exonerated):
  conv_in corrupt at the trigger rows      -> UPSTREAM: the pre-conv
                                              gate (a DPU ELTWISE/
                                              DWCONV-as-multiply)
  conv_in clean, Concat corrupt            -> the INPUT ASSEMBLY (the
                                              DMA/shave staging of the
                                              19-row buffer)
  conv_in + Concat clean, conv_out corrupt -> the DPU COMPUTE on the
                                              flat H=19 task (internal
                                              MPE windowing; the decode
                                              blob computes the same
                                              content class clean at
                                              H=4 — the H extent is
                                              then a necessary
                                              condition)

ALSO MEASURED: the continuity check (the patched blob's main outputs
vs the recorded unpatched dumps + the L0-K per-row fingerprint — the
patch must not have moved the defect); the org-vs-ref decomposition of
the same intermediates (where the org delta enters the band); the x4
state-scale's face at the Concat's tail (the returned state is Slice_7
of the Concat — cols 16-18; if the x4 shows in the returned state but
NOT the Concat tail, it is post-concat write-out marshalling, per the
task census's shave-argument verdict); the per-64-channel-block
structure of the corrupt rows (the workload-split face); the shift-
echo readout (carried vs fresh garbage); the logits corr per arm.

usage: lfmr26-bandx-diff.py [<bandx-dir>] [--json PATH]
"""
import json
import os
import sys

import numpy as np

BANDX = (
    sys.argv[1]
    if len(sys.argv) > 1 and not sys.argv[1].startswith("--")
    else os.path.expanduser("~/.cache/zeolite/refdump/lfm/r26-bandx")
)
SEED = os.path.expanduser("~/.cache/zeolite/refdump/lfm/r26-seed-f16")
ROOT = os.path.expanduser("~/.cache/zeolite/refdump/lfm")
JSON = None
if "--json" in sys.argv:
    JSON = sys.argv[sys.argv.index("--json") + 1]

CHUNK = 16
W = 1152
PAST = W - CHUNK  # 1136
CH = 2048
BLK = 64  # the conv workloads' channel block

CARRIERS = ("ref", "org")
STAGES = {
    "zs": "st_logits_prompt",
    "zs-c2": "st_logits_full",
}
# the --bx arms' upstream bracket: (name, the blob-arg name suffix, shape,
# time axis) — B/x are the VariadicSplit's port-3/port-5 slices (the blob
# names them VariadicSplit.0 / VariadicSplit.2), normgated is Multiply_1's
# output in [T, C] layout
BX_TENSORS = (
    ("normgated", "aten::mul/Multiply_1", (16, 2048), 0),
    ("B", "ListUnpack/VariadicSplit.0", (2048, 16), 1),
    ("x", "ListUnpack/VariadicSplit.2", (2048, 16), 1),
    ("conv_in", "aten::mul/Multiply_2", (2048, 16), 1),
)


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


def rms(a):
    return float(np.sqrt((np.asarray(a, dtype=np.float64) ** 2).mean()))


def scale_fit(b, a):
    """b ≈ alpha*a? returns (alpha, max residual, corr)."""
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    aa = float(a @ a)
    if aa == 0:
        return (float("nan"), float("nan"), corr(a, b))
    alpha = float(b @ a) / aa
    resid = float(np.abs(b - alpha * a).max())
    return (alpha, resid, corr(a, b))


def band_args(dump_dir):
    """the dump dir's outputs, from the runner's manifest.tsv."""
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
                ) + ".f32",
            }
    return out


def find_band(args, name, t_len):
    """the one [1,2048,T] output with this EXACT name (layer 0's band)."""
    assert name in args, f"no output '{name}' in the dump"
    v = args[name]
    assert v["dims"] == f"1x{CH}x{t_len}", f"{name}: dims {v['dims']}"
    return v["file"]


def per_time_row(blob, truth, t_len, prefix=""):
    """per-TIME-row stats: tensor (CH, T) blob vs truth."""
    rows = []
    for t in range(t_len):
        b = blob[:, t]
        a = truth[:, t]
        alpha, resid, c = scale_fit(b, a)
        rows.append(
            {
                "t": t,
                "corr": c,
                "rms_err": rms(b - a),
                "rms_truth": rms(a),
                "max_err": float(np.abs(b - a).max()),
                "scale": alpha,
                "scale_resid": resid,
            }
        )
    return rows


def echo_shifts(blob, truth, t, t_len):
    """corr(blob row t, truth row t+d) — the carry-echo readout."""
    out = {}
    for d in (-2, -1, 0, 1, 2):
        tt = t + d
        if 0 <= tt < t_len:
            out[d] = corr(blob[:, t], truth[:, tt])
    return out


def block_corrs(blob, truth, t):
    """per-64-channel-block corr at time row t (the workload-split face)."""
    return [corr(blob[c : c + BLK, t], truth[c : c + BLK, t]) for c in range(0, CH, BLK)]


def load_conv_weights(bandx_dir):
    """The depthwise k=3 weights, dequantized per the export's own chain
    (ids 122-129: u8 -> f16, -zp (f16), x scale (f16) -> f32)."""
    with open(f"{bandx_dir}/openvino_model.bin", "rb") as f:
        f.seek(141035116)
        u8 = np.frombuffer(f.read(6144), dtype=np.uint8).reshape(CH, 3)
        f.seek(141041260)
        zp = np.frombuffer(f.read(2048), dtype=np.uint8).reshape(CH, 1)
        f.seek(141043308)
        sc = np.frombuffer(f.read(4096), dtype=np.float16).reshape(CH, 1)
    q = (u8.astype(np.float16) - zp.astype(np.float16)).astype(np.float16)
    w = (q * sc).astype(np.float16).astype(np.float32)
    return w


def dwconv3(x, w):
    """The depthwise k=3 along time: x (CH, T) -> (CH, T-2); w (CH, 3)."""
    return (
        w[:, 0:1] * x[:, 0:-2] + w[:, 1:2] * x[:, 1:-1] + w[:, 2:3] * x[:, 2:]
    ).astype(np.float32)


def fmt_rows(rows, th=0.99):
    def one(r):
        c = r["corr"]
        s = "nan" if np.isnan(c) else f"{c:.2f}"
        return s

    return " ".join(one(r) for r in rows)


def bx_analysis(bandx):
    """The --bx arms: the upstream bracket (normgated -> B, x -> conv_in),
    per carrier vs the CPU truth, plus the org-vs-ref scale decomposition
    (the x2's bit-exactness)."""
    report = {}
    print()
    print("=" * 100)
    print("THE UPSTREAM BRACKET (--bx arms: normgated -> B, x -> conv_in)")
    print("=" * 100)
    for stage in STAGES:
        for carrier in CARRIERS:
            dump = f"{BANDX}/npu-{carrier}-bx-{stage}"
            if not os.path.isdir(dump):
                print(f"(no {dump} — skipped)")
                continue
            args = band_args(dump)
            print(f"\n--- {carrier.upper()} bx blob, staging {stage} " + "-" * 48)
            arm = {}
            for name, suffix, shape, tax in BX_TENSORS:
                hits = [v for n, v in args.items() if n.endswith(suffix) and v["dims"] == "1x" + "x".join(map(str, shape))]
                assert len(hits) == 1, f"{suffix}: {len(hits)} candidates"
                blob = load(hits[0]["file"]).reshape(shape)
                truth = load(f"{BANDX}/cpu-{stage}/bandx_{name}.f32").reshape(shape)
                n = shape[0] if tax == 0 else shape[1]
                rows = []
                for t in range(n):
                    b = blob[t, :] if tax == 0 else blob[:, t]
                    a = truth[t, :] if tax == 0 else truth[:, t]
                    alpha, resid, c = scale_fit(b, a)
                    rows.append({"t": t, "corr": c, "scale": alpha, "rms_err": rms(b - a)})
                arm[name] = rows
                print(f"{name:10s} per-row alpha: " + " ".join(f"{r['scale']:.3f}" for r in rows))
                print(f"{name:10s} per-row corr : " + " ".join(
                    "nan" if np.isnan(r["corr"]) else f"{r['corr']:.2f}" for r in rows))
            report[f"{carrier}-{stage}"] = arm
    # the org-vs-ref x2 decomposition (bit-exactness)
    print()
    for stage in STAGES:
        rd = f"{BANDX}/npu-ref-bx-{stage}"
        od = f"{BANDX}/npu-org-bx-{stage}"
        if not (os.path.isdir(rd) and os.path.isdir(od)):
            continue
        print(f"--- org-vs-ref x2 decomposition, staging {stage} " + "-" * 30)
        dec = {}
        for name, suffix, shape, tax in BX_TENSORS:
            rb = load(find_exact(band_args(rd), suffix, shape))
            ob = load(find_exact(band_args(od), suffix, shape))
            a = rb.astype(np.float64).ravel()
            b = ob.astype(np.float64).ravel()
            alpha = float((b @ a) / (a @ a)) if a @ a else float("nan")
            resid = float(np.abs(b - alpha * a).max())
            exact = int((ob == 2 * rb).sum())
            dec[name] = {"alpha": alpha, "resid": resid, "exact_x2": exact, "size": int(ob.size)}
            print(
                f"{name:10s}: alpha {alpha:.6f}, max resid {resid:.6f}, "
                f"elements exactly 2x ref: {exact}/{ob.size}"
            )
        report[f"org-vs-ref-{stage}"] = dec
    return report


def find_exact(args, suffix, shape):
    hits = [
        v
        for n, v in args.items()
        if n.endswith(suffix) and v["dims"] == "1x" + "x".join(map(str, shape))
    ]
    assert len(hits) == 1, f"{suffix}: {len(hits)} candidates"
    return hits[0]["file"]


def main():
    report = {"arms": {}, "org_vs_ref": {}}
    w = load_conv_weights(BANDX)
    all_rows = {}

    print("=" * 100)
    print("THE BAND-EXPOSURE MEASUREMENT (r26 wave-2; the conv band, stage by stage)")
    print("=" * 100)

    for stage in STAGES:
        cpu_dir = f"{BANDX}/cpu-{stage}"
        truth = {
            "conv_in": load(f"{cpu_dir}/bandx_conv_in.f32").reshape(CH, CHUNK),
            "concat": load(f"{cpu_dir}/bandx_concat.f32").reshape(CH, 19),
            "conv_out": load(f"{cpu_dir}/bandx_conv_out.f32").reshape(CH, 17),
            "k0": load(f"{cpu_dir}/present_k0.f32").reshape(8, W, 64),
            "conv0_state": load(f"{cpu_dir}/conv0.f32").reshape(CH, 3),
        }
        for carrier in CARRIERS:
            dump = f"{BANDX}/npu-{carrier}-{stage}"
            args = band_args(dump)
            L0 = "__module.model.model.layers.0.conv"
            blob = {
                "conv_in": load(find_band(args, f"{L0}/aten::mul/Multiply_2", CHUNK)).reshape(CH, CHUNK),
                "concat": load(find_band(args, f"{L0}/aten::cat/Concat", 19)).reshape(CH, 19),
                "conv_out": load(
                    find_band(args, f"{L0}/aten::_convolution/GroupConvolution", 17)
                ).reshape(CH, 17),
                "k0": load(
                    [v["file"] for n, v in args.items() if n.endswith("layers.2.self_attn/aten::to/Convert_1")][0]
                ).reshape(8, W, 64),
                "conv0_state": load(
                    [v["file"] for n, v in args.items() if n.endswith("layers.0.conv/aten::copy_/Broadcast")][0]
                ).reshape(CH, 3),
                "logits": load(
                    [v["file"] for n, v in args.items() if n.endswith("lm_head/ov_ext::linear/MatMul")][0]
                ).reshape(CHUNK, 65536),
            }

            arm = {}
            print(f"\n--- {carrier.upper()} blob, staging {stage} " + "-" * 60)

            # (0) the continuity check: the L0-K per-row fingerprint
            k_rows = [
                corr(blob["k0"][:, PAST + r, :].ravel(), truth["k0"][:, PAST + r, :].ravel())
                for r in range(CHUNK)
            ]
            arm["l0k_per_row"] = k_rows
            print(f"L0-K per-row corr (blob vs CPU, slots {PAST}+r): {fmt_rows([{'corr': c} for c in k_rows])}")

            # the recorded-unpatched continuity (bit-identity where it holds)
            rec = f"{ROOT}/r26-{carrier}-f16-{stage}"
            if os.path.isdir(rec):
                rec_k0 = load(f"{rec}/present_k0.f32").reshape(8, W, 64)
                bit = bool(np.array_equal(blob["k0"], rec_k0))
                rec_rows = [
                    corr(blob["k0"][:, PAST + r, :].ravel(), rec_k0[:, PAST + r, :].ravel())
                    for r in range(CHUNK)
                ]
                arm["recorded_bit_identical_k0"] = bit
                print(
                    f"vs the recorded unpatched dump ({os.path.basename(rec)}): "
                    f"{'BIT-IDENTICAL' if bit else 'differs'} "
                    f"(per-row {fmt_rows([{'corr': c} for c in rec_rows])})"
                )

            # (1) conv_in (the pre-conv gate's output), per time row
            ci = per_time_row(blob["conv_in"], truth["conv_in"], CHUNK)
            arm["conv_in"] = ci
            print(f"conv_in [2048,16] per-row corr: {fmt_rows(ci)}")
            print(f"conv_in per-row alpha (the attenuation form):")
            print("  " + " ".join(f"{r['scale']:.3f}" for r in ci))
            print(
                f"conv_in per-row rms err:          "
                + " ".join(f"{r['rms_err']:.4f}" for r in ci)
            )

            # (2) the Concat (the conv's 19-row input), per time col
            cc = per_time_row(blob["concat"], truth["concat"], 19)
            arm["concat"] = cc
            print(f"concat [2048,19] per-col corr:   {fmt_rows(cc)}")

            # (3) conv_out (the depthwise k=3 output), per time row
            co = per_time_row(blob["conv_out"], truth["conv_out"], 17)
            arm["conv_out"] = co
            print(f"conv_out [2048,17] per-row corr:  {fmt_rows(co)}")
            print(
                f"conv_out per-row rms err:         "
                + " ".join(f"{r['rms_err']:.4f}" for r in co)
            )
            print(
                f"conv_out row 0 (all-state window) max|v|: blob {float(np.abs(blob['conv_out'][:, 0]).max()):.6f}"
                f" / truth {float(np.abs(truth['conv_out'][:, 0]).max()):.6f}"
            )

            # (3b) THE CONV-FAITHFULNESS CHECK: CPU-conv(the blob's own
            # Concat) vs the blob's conv_out — splits "inherited
            # corruption" (the conv faithfully propagating a corrupt
            # input) from "the conv task miscomputing" (and, given a
            # clean Concat, from an assembly corruption between the
            # graph tensor and the CMX staging). Self-validated first
            # against the CPU truth's own conv.
            t_pred = dwconv3(truth["concat"], w)
            self_c = corr(t_pred.ravel(), truth["conv_out"].ravel())
            arm["conv_selfvalidation"] = self_c
            b_pred = dwconv3(blob["concat"], w)
            faith = [
                corr(b_pred[:, t].ravel(), blob["conv_out"][:, t].ravel()) for t in range(17)
            ]
            arm["conv_faithfulness"] = faith
            faith_rms = [rms(b_pred[:, t] - blob["conv_out"][:, t]) for t in range(17)]
            print(
                f"conv faithfulness (self-val {self_c:.5f}; CPU-conv(blob concat) vs blob conv_out):"
            )
            print("  per-row corr: " + " ".join("nan" if np.isnan(c) else f"{c:.3f}" for c in faith))
            print("  per-row rms:  " + " ".join(f"{r:.5f}" for r in faith_rms))

            # the forensics on the worst conv_out row
            worst = min(co, key=lambda r: (0 if np.isnan(r["corr"]) else r["corr"]))
            wt = worst["t"]
            arm["worst_conv_out_row"] = wt
            arm["worst_echo"] = echo_shifts(blob["conv_out"], truth["conv_out"], wt, 17)
            arm["worst_blocks"] = block_corrs(blob["conv_out"], truth["conv_out"], wt)
            print(
                f"worst conv_out row t={wt}: echo shifts "
                + " ".join(f"{d}:{c:.2f}" for d, c in arm["worst_echo"].items())
            )
            bad_blocks = [i for i, c in enumerate(arm["worst_blocks"]) if not (np.isnan(c) or c > 0.99)]
            print(
                f"  per-64ch blocks at t={wt}: min {np.nanmin(arm['worst_blocks']):.3f}, "
                f"blocks<0.99: {len(bad_blocks)}/32"
                + (f" {bad_blocks[:8]}" if bad_blocks else "")
            )

            # the forensics on the worst conv_in row (the upstream site)
            worst_ci = min(ci, key=lambda r: (0 if np.isnan(r["corr"]) else r["corr"]))
            wci = worst_ci["t"]
            arm["worst_conv_in_row"] = wci
            arm["worst_ci_echo"] = echo_shifts(blob["conv_in"], truth["conv_in"], wci, CHUNK)
            arm["worst_ci_blocks"] = block_corrs(blob["conv_in"], truth["conv_in"], wci)
            print(
                f"worst conv_in row t={wci}: echo shifts "
                + " ".join(f"{d}:{c:.2f}" for d, c in arm["worst_ci_echo"].items())
                + f"; scale {worst_ci['scale']:.4f} (resid {worst_ci['scale_resid']:.4f})"
            )
            bad_ci_blocks = [
                i for i, c in enumerate(arm["worst_ci_blocks"]) if not (np.isnan(c) or c > 0.99)
            ]
            print(
                f"  per-64ch blocks at t={wci}: min {np.nanmin(arm['worst_ci_blocks']):.3f}, "
                f"blocks<0.99: {len(bad_ci_blocks)}/32"
                + (f" {bad_ci_blocks[:8]}" if bad_ci_blocks else "")
            )

            # (4) the x4 face: the returned conv-0 state vs its Concat
            # source (cols 16-18) — blob-vs-CPU and (below) org-vs-ref
            tail = per_time_row(blob["concat"], truth["concat"], 19)
            st = per_time_row(blob["conv0_state"], truth["conv0_state"], 3)
            arm["conv0_state_vs_cpu"] = st
            print(f"conv0 returned state [2048,3] per-col corr: " + fmt_rows(st))

            # (5) the logits corr vs the stateful truth
            st_row = load(f"{SEED}/{STAGES[stage]}.f32")
            arm["logits_corr"] = corr(blob["logits"][-1], st_row)
            print(f"logits corr vs the stateful truth: {arm['logits_corr']:.4f}")

            report["arms"][f"{carrier}-{stage}"] = arm
            all_rows[(carrier, stage)] = (blob, truth)

    # --- the org-vs-ref decomposition (the same intermediates)
    print("\n" + "=" * 100)
    print("THE ORG-VS-REF DECOMPOSITION (the same exposed band, carrier vs carrier)")
    print("=" * 100)
    for stage in STAGES:
        ref = all_rows[("ref", stage)][0]
        org = all_rows[("org", stage)][0]
        o = {}
        for tensor, t_len in (("conv_in", CHUNK), ("concat", 19), ("conv_out", 17)):
            rows = per_time_row(org[tensor], ref[tensor], t_len)
            o[tensor] = rows
            print(
                f"{stage:6s} org-vs-ref {tensor:8s} per-row corr: {fmt_rows(rows)}"
            )
            print(
                f"{stage:6s} org-vs-ref {tensor:8s} per-row alpha: "
                + " ".join(f"{r['scale']:.3f}" for r in rows)
            )
        # the x4: the returned state + its Concat source
        a, resid, c = scale_fit(org["conv0_state"], ref["conv0_state"])
        o["state_scale"] = {"alpha": a, "resid": resid, "corr": c}
        tail_a, tail_resid, tail_c = scale_fit(
            org["concat"][:, 16:19], ref["concat"][:, 16:19]
        )
        o["concat_tail_scale"] = {"alpha": tail_a, "resid": tail_resid, "corr": tail_c}
        print(
            f"{stage:6s} x4 CHECK: conv0 returned state org-vs-ref alpha {a:.4f} "
            f"(resid {resid:.4f}, corr {c:.4f}); concat tail cols 16-18 alpha "
            f"{tail_a:.4f} (resid {tail_resid:.4f}, corr {tail_c:.4f})"
        )
        report["org_vs_ref"][stage] = o

    # --- the verdict (the decision tree)
    print("\n" + "=" * 100)
    print("THE VERDICT (per arm; the conv's own error = 1 - faithfulness; the gate's = alpha)")
    print("=" * 100)
    for key, arm in report["arms"].items():
        # the conv's OWN error: the faithfulness check (CPU-conv of the
        # blob's own input vs the blob's conv_out) — 1.000 = the conv
        # adds NOTHING beyond computing its input
        faith_bad = [
            t for t, c in enumerate(arm.get("conv_faithfulness", []))
            if not (np.isnan(c) or c > 0.999)
        ]
        # the gate's deviation: conv_in rows attenuated, amplified, or
        # decorrelated vs the CPU truth (alpha outside [0.95, 1.05] or
        # corr < 0.99 — the org's x4 shows as alpha ~4)
        gate_bad = [
            (r["t"], round(r["scale"], 3))
            for r in arm["conv_in"]
            if not (np.isnan(r["corr"]) or r["corr"] > 0.99)
            or not (0.95 <= r["scale"] <= 1.05)
        ]
        if faith_bad:
            site = (
                f"CONV TASK IMPLICATED: faithfulness < 0.999 at rows {faith_bad} "
                "(the conv diverges from its own input)"
            )
        elif gate_bad:
            site = (
                f"UPSTREAM (the pre-conv gate): conv_in deviates at rows "
                + ", ".join(f"t{t}(alpha {a})" for t, a in gate_bad)
                + "; the CONV EXONERATED (faithful to its own input at 1.000) — "
                "the conv_out corruption is INHERITED"
            )
        else:
            site = "CLEAN BAND (no stage deviates beyond fp16 noise)"
        print(f"{key:10s}: {site}")
        report["arms"][key]["verdict"] = site
        report["arms"][key]["corrupt"] = {
            "gate_rows": gate_bad,
            "conv_faithfulness_bad_rows": faith_bad,
        }

    if JSON:
        with open(JSON, "w") as f:
            json.dump(report, f, indent=1, default=float)
        print(f"\nthe machine record: {JSON}")

    if "--bx" in sys.argv:
        report["bx"] = bx_analysis(BANDX)
        if JSON:
            with open(JSON, "w") as f:
                json.dump(report, f, indent=1, default=float)


if __name__ == "__main__":
    main()
