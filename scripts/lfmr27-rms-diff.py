#!/usr/bin/env python3
"""lfmr27-rms-diff.py — the RMS-statistic MEASUREMENT (the r27 wave-3
probe's step 7, the shared conv-path defect hunt, zeolite#1 item 1).

THE QUESTION: is the per-row RMS statistic (the only per-row scalar in
the RMSNorm path) the carrier of the shared defect — the per-token
attenuation continuum the wave-2 bracket localized to the mask-gated
norm output — or does the corruption enter between the statistic and
the normgated output (the multiply chain / the mask gate), or is the
statistic exonerated entirely? AND: does the SAME attenuation fire at
every layer's norm (the per-layer compounding hypothesis), or is the
layer-1+ degradation pure inheritance?

THE ARMS: {ref, org} x {rmsn, rmsx} x {zs, zs-c2, seeded}:
  rmsn — the fusion-neutral variant (the REAL fused-RMS lowering;
  exposes the chain's boundary: emb / normout / normgated at layers
  0+1) — the CONTINUITY gate arms (main outputs must reproduce the
  recorded r26 dumps bit-identically; the defect measured is THE REAL
  DEFECT).
  rmsx — the de-fusion variant (layers 0+1's norms run the explicit
  Power/ReduceMean/Add/Sqrt/Divide/Multiply chain; the statistic, the
  mean, the eps-add, the rsqrt-divide, the x.rsqrt product all
  exposed) — the EXPERIMENT arms (continuity NOT expected a priori;
  the fingerprints vanishing = the fused RMS kernel is the carrier).

THE DECISION TREE:
  emb.0 clean + normout.0 corrupt           -> the NORM PATH is the
     carrier (rmsx then localizes the stage: pow/mean/add/sqrt/div/
     mulx/normout — the first deviating stage).
  emb.0 corrupt                              -> the embedding path
     (the Gather/dequant) — a NEW locus, upstream of the norm.
  normout.0 clean + normgated.0 corrupt      -> THE STATISTIC
     EXONERATED — the mask-gate multiply is the site.
  THE STATISTIC's own face (rmsx): blob_sqrt vs truth beyond f16
     rounding (>0.5%) at the attenuated tokens = the statistic is the
     carrier; the RECONSTRUCTION tests split the error: normout ≈
     emb_blob x div_blob x gamma (f32) -> the chain is faithful and
     the statistic's error IS the corruption; residual beyond that =
     the multiply chain's own error.
  LAYER 1: faithful_norm(in.1_blob) vs normout.1_blob — corr 1.0 =
     the norm MACHINERY is faithful at layer 1 (the compounding is
     INHERITANCE only); a deviation = the defect FIRES ANEW at every
     layer's norm (the compounding hypothesis CONFIRMED at the
     mechanism level).
  ORG-VS-REF at every stage: the ×2's first appearance (free evidence
     for the next round's item 2).

THE ORACLE DISCIPLINE (the r26 faithfulness-check precedent): the
faithful-norm reconstruction uses the export's OWN gamma (f32 const at
.bin offset 124416 for layer 0, 116224 for layer 1) and eps (1e-5) —
self-validated against the CPU truth's own chain before any verdict.

usage: lfmr27-rms-diff.py [<rms-dir>] [--json PATH]
"""
import json
import os
import sys

import numpy as np

RMS = (
    sys.argv[1]
    if len(sys.argv) > 1 and not sys.argv[1].startswith("--")
    else os.path.expanduser("~/.cache/zeolite/refdump/lfm/r27-rms")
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
KV = 6
CONV = 10
EPS = 1e-5  # Constant_71576/71584 (f32 @ 134546968) — read back below

CARRIERS = ("ref", "org")
VARIANTS = ("rmsn", "rmsx")
STAGINGS = ("zs", "zs-c2", "seeded")
# the exposed tensors: the blob's arg-table name (the PRODUCER's full
# friendly name), the squeezed shape, and the time axis (0 = row-major
# [T, C]; 1 = [C, T] — none here are, the norm chain is [T, C])
TENSORS = {
    "emb.0": ("__module.model.model.embed_tokens/ov_ext::embedding/Gather", (16, 2048)),
    "pow.0": ("__module.model.model.layers.0.operator_norm/aten::pow/Power", (16, 2048)),
    "mean.0": ("__module.model.model.layers.0.operator_norm/aten::mean/ReduceMean", (16, 1)),
    "add.0": ("__module.model.model.layers.0.operator_norm/aten::add/Add", (16, 1)),
    "sqrt.0": ("__module.model.model.layers.0.operator_norm/aten::rsqrt/Sqrt", (16, 1)),
    "div.0": ("__module.model.model.layers.0.operator_norm/aten::rsqrt/Divide", (16, 1)),
    "mulx.0": ("__module.model.model.layers.0.operator_norm/aten::mul/Multiply", (16, 2048)),
    "normout.0": ("__module.model.model.layers.0.operator_norm/aten::mul/Multiply_1", (16, 2048)),
    "normgated.0": ("__module.model.model.layers.0.conv/aten::mul/Multiply_1", (16, 2048)),
    "in.1": ("__module.model.model.layers.0/aten::add/Add_1", (16, 2048)),
    "mean.1": ("__module.model.model.layers.1.operator_norm/aten::mean/ReduceMean", (16, 1)),
    "sqrt.1": ("__module.model.model.layers.1.operator_norm/aten::rsqrt/Sqrt", (16, 1)),
    "div.1": ("__module.model.model.layers.1.operator_norm/aten::rsqrt/Divide", (16, 1)),
    "normout.1": ("__module.model.model.layers.1.operator_norm/aten::mul/Multiply_1", (16, 2048)),
    "normgated.1": ("__module.model.model.layers.1.conv/aten::mul/Multiply_1", (16, 2048)),
}
# which tensors each variant carries
VARIANT_TENSORS = {
    "rmsn": ("emb.0", "normout.0", "normgated.0", "in.1", "normout.1", "normgated.1"),
    "rmsx": tuple(TENSORS),
}
TOKENS = {
    "zs": [int(x) for x in open(f"{SEED}/chunk1.txt").read().split()],
    "zs-c2": [int(x) for x in open(f"{SEED}/chunk2.txt").read().split()],
    "seeded": [int(x) for x in open(f"{SEED}/chunk2.txt").read().split()],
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


def rms(a):
    return float(np.sqrt((np.asarray(a, dtype=np.float64) ** 2).mean()))


def scale_fit(b, a):
    """b ~ alpha*a? returns (alpha, max residual, corr)."""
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
                )
                + ".f32",
            }
    return out


def find_tensor(args, name, shape):
    """the one output with this EXACT producer name and shape."""
    dims = "1x" + "x".join(str(d) for d in shape)
    hits = [v for n, v in args.items() if n == name and v["dims"] == dims]
    assert len(hits) == 1, f"{name}: {len(hits)} candidates (dims {dims})"
    return hits[0]["file"]


def load_export_consts():
    """the export's own gamma/eps (the faithful-norm oracle)."""
    with open(f"{RMS}/openvino_model.bin", "rb") as f:
        f.seek(124416)
        gamma0 = np.frombuffer(f.read(8192), dtype=np.float32).copy()
        f.seek(116224)
        gamma1 = np.frombuffer(f.read(8192), dtype=np.float32).copy()
        f.seek(134546968)
        eps = float(np.frombuffer(f.read(4), dtype=np.float32)[0])
    return gamma0, gamma1, eps


def faithful_norm(x, gamma, eps):
    """the export's own RMSNorm algebra in f32: x [T,C] -> [T,C]."""
    ms = (x.astype(np.float64) ** 2).mean(axis=1, keepdims=True) + eps
    inv = 1.0 / np.sqrt(ms)
    return ((x * inv.astype(np.float32)) * gamma[None, :]).astype(np.float32)


def faithful_stat(x, eps):
    """the per-row RMS statistic of x [T,C] -> [T,1] (f32)."""
    ms = (x.astype(np.float64) ** 2).mean(axis=1, keepdims=True) + eps
    return np.sqrt(ms).astype(np.float32)


def per_row_stats(blob, truth):
    """per-row stats for a [T,C] (or [T,1]) tensor: corr/alpha/rms_err."""
    rows = []
    for t in range(blob.shape[0]):
        b = blob[t].astype(np.float64).ravel()
        a = truth[t].astype(np.float64).ravel()
        alpha, resid, c = scale_fit(b, a)
        rows.append({"t": t, "corr": c, "scale": alpha, "rms_err": rms(b - a)})
    return rows


def fmt(rows, key="corr"):
    return " ".join(
        "nan" if np.isnan(r[key]) else f"{r[key]:.2f}" for r in rows
    )


def f16(x):
    return np.asarray(x, dtype=np.float16).astype(np.float32)


def main():
    gamma0, gamma1, eps = load_export_consts()
    print(f"export consts: eps={eps} (expect 1e-5), gamma0[0:3]={gamma0[:3]}")
    report = {"arms": {}, "org_vs_ref": {}, "statistic": {}, "reconstruction": {}, "layer1": {}}

    # the f32-reconstruction self-validation: faithful_norm(truth emb)
    # vs the CPU truth's own normout (the oracle calibration)
    for stage in STAGINGS:
        tdir = f"{RMS}/cpu-{stage}"
        emb = load(f"{tdir}/truth_emb.0.f32").reshape(16, CH)
        nout = load(f"{tdir}/truth_normout.0.f32").reshape(16, CH)
        recon = faithful_norm(emb, gamma0, eps)
        c = corr(recon.ravel(), nout.ravel())
        r = float(np.abs(recon - nout).max())
        report["reconstruction"][f"selfval-{stage}"] = {"corr": c, "max_resid": r}
        print(f"faithful-norm self-validation ({stage}): corr {c:.7f}, max resid {r:.3e}")
        stat_t = faithful_stat(emb, eps)
        sqrt_t = load(f"{tdir}/truth_sqrt.0.f32").reshape(16, 1)
        cs = corr(stat_t.ravel(), sqrt_t.ravel())
        print(f"faithful-statistic self-validation ({stage}): corr {cs:.7f}, "
              f"max resid {float(np.abs(stat_t - sqrt_t).max()):.3e}")

    all_arms = {}
    for variant in VARIANTS:
        for carrier in CARRIERS:
            for stage in STAGINGS:
                dump = f"{RMS}/npu-{carrier}-{variant}-{stage}"
                if not os.path.isdir(dump):
                    print(f"(no {dump} — skipped)")
                    continue
                args = band_args(dump)
                tdir = f"{RMS}/cpu-{stage}"
                arm = {}
                print(f"\n--- {carrier.upper()} {variant}, staging {stage} " + "-" * 40)

                # (0) the continuity: k0 vs the recorded dump + fingerprint
                k0 = load(find_tensor(args, "__module.model.model.layers.2.self_attn/aten::to/Convert_1", (8, W, 64))).reshape(8, W, 64)
                tdir_rec = f"{ROOT}/r26-{carrier}-f16-{stage}"
                if os.path.isdir(tdir_rec):
                    rec_k0 = load(f"{tdir_rec}/present_k0.f32").reshape(8, W, 64)
                    bit = bool(np.array_equal(k0, rec_k0))
                    rows = [corr(k0[:, PAST + r, :].ravel(), rec_k0[:, PAST + r, :].ravel()) for r in range(CHUNK)]
                    arm["continuity_bit_identical_k0"] = bit
                    arm["continuity_k0_vs_recorded"] = rows
                    print(f"  continuity k0 vs recorded: {'BIT-IDENTICAL' if bit else 'DIFFERS'} "
                          f"(rows 0-1: {rows[0]:.3f}/{rows[1]:.3f})")
                tk0 = load(f"{tdir}/present_k0.f32").reshape(8, W, 64)
                fp = [corr(k0[:, PAST + r, :].ravel(), tk0[:, PAST + r, :].ravel()) for r in range(CHUNK)]
                arm["l0k_per_row_vs_truth"] = fp
                print(f"  L0-K per-row corr vs truth: {['nan' if np.isnan(c) else f'{c:.2f}' for c in fp]}")
                logits = load(find_tensor(args, "__module.model.lm_head/ov_ext::linear/MatMul", (CHUNK, 65536))).reshape(CHUNK, 65536)
                stg = "st_logits_prompt" if stage == "zs" else "st_logits_full"
                st_row = load(f"{SEED}/{stg}.f32")
                arm["logits_corr"] = corr(logits[-1], st_row)
                print(f"  logits corr vs stateful truth: {arm['logits_corr']:.4f}")

                # (1) the stage bracket: every exposed tensor vs the truth
                tensors = {}
                for name in VARIANT_TENSORS[variant]:
                    producer, shape = TENSORS[name]
                    blob = load(find_tensor(args, producer, shape)).reshape(shape)
                    truth = load(f"{tdir}/truth_{name}.f32").reshape(shape)
                    rows = per_row_stats(blob, truth)
                    tensors[name] = {"blob": blob, "truth": truth, "rows": rows}
                    alpha_s = " ".join(f"{r['scale']:.3f}" for r in rows)
                    print(f"  {name:12s} per-row alpha: {alpha_s}")
                    print(f"  {name:12s} per-row corr : {fmt(rows)}")
                arm["tensors"] = {k: v["rows"] for k, v in tensors.items()}
                all_arms[(carrier, variant, stage)] = tensors

                # (2) THE STATISTIC (rmsx): the 16 scalars vs the truth,
                # the f16-rounding bar, and the token keying
                if variant == "rmsx":
                    stat = {}
                    for name in ("mean.0", "add.0", "sqrt.0", "div.0", "mean.1", "sqrt.1", "div.1"):
                        blob = tensors[name]["blob"]
                        truth = tensors[name]["truth"]
                        ratio = (blob / truth).ravel()
                        f16match = int(np.sum(f16(truth) == blob))
                        # the f16-rounding bar: the ratio within f16 eps
                        within_f16 = bool(np.all(np.abs(ratio - 1.0) < 2 ** -10))
                        stat[name] = {
                            "blob": blob.ravel().tolist(),
                            "truth": truth.ravel().tolist(),
                            "ratio": ratio.tolist(),
                            "f16_exact_matches": f16match,
                            "ratio_max_dev_pct": float(np.max(np.abs(ratio - 1.0)) * 100),
                            "all_within_f16_rounding": within_f16,
                        }
                        worst = int(np.argmax(np.abs(ratio - 1.0)))
                        print(f"  STATISTIC {name}: worst row {worst} ratio {ratio[worst]:.6f} "
                              f"(max dev {stat[name]['ratio_max_dev_pct']:.3f}%, "
                              f"f16-exact {f16match}/16, within-f16 {within_f16})")
                    arm["statistic"] = stat

                    # (3) THE RECONSTRUCTION (the decisive decomposition):
                    # normout ≈ emb_blob x div_blob x gamma?
                    emb_b = tensors["emb.0"]["blob"]
                    div_b = tensors["div.0"]["blob"]
                    nout_b = tensors["normout.0"]["blob"]
                    rec_own = (emb_b * div_b * gamma0[None, :]).astype(np.float32)
                    a_own, r_own, c_own = scale_fit(rec_own.ravel(), nout_b.ravel())
                    rec_truthstat = (emb_b * tensors["div.0"]["truth"] * gamma0[None, :]).astype(np.float32)
                    a_ts, r_ts, c_ts = scale_fit(rec_truthstat.ravel(), nout_b.ravel())
                    rec_faithful = faithful_norm(emb_b, gamma0, eps)
                    a_f, r_f, c_f = scale_fit(rec_faithful.ravel(), nout_b.ravel())
                    arm["reconstruction"] = {
                        "own_stat": {"alpha": a_own, "resid": r_own, "corr": c_own},
                        "truth_stat": {"alpha": a_ts, "resid": r_ts, "corr": c_ts},
                        "faithful": {"alpha": a_f, "resid": r_f, "corr": c_f},
                    }
                    print(f"  RECONSTRUCTION normout vs (emb_blob x div_blob x gamma): "
                          f"alpha {a_own:.4f} corr {c_own:.4f} resid {r_own:.4f}")
                    print(f"  RECONSTRUCTION normout vs (emb_blob x div_TRUTH x gamma): "
                          f"alpha {a_ts:.4f} corr {c_ts:.4f} resid {r_ts:.4f}")
                    print(f"  RECONSTRUCTION normout vs faithful_norm(emb_blob):      "
                          f"alpha {a_f:.4f} corr {c_f:.4f} resid {r_f:.4f}")

                # (4) LAYER 1 — the compounding test (both variants)
                in1_b = tensors["in.1"]["blob"]
                nout1_b = tensors["normout.1"]["blob"]
                rec1 = faithful_norm(in1_b, gamma1, eps)
                a1, r1, c1 = scale_fit(rec1.ravel(), nout1_b.ravel())
                per_row1 = [corr(rec1[t], nout1_b[t]) for t in range(CHUNK)]
                arm["layer1_faithful"] = {
                    "alpha": a1, "resid": r1, "corr": c1, "per_row": per_row1
                }
                print(f"  LAYER1 faithful_norm(in.1_blob) vs normout.1_blob: "
                      f"alpha {a1:.4f} corr {c1:.4f} resid {r1:.4f}")
                print(f"  LAYER1 per-row: {['nan' if np.isnan(c) else f'{c:.2f}' for c in per_row1]}")
                if variant == "rmsx":
                    # the statistic's own error at layer 1 (vs the
                    # faithful statistic of the BLOB's own input)
                    fs1 = faithful_stat(in1_b, eps)
                    sqrt1_b = tensors["sqrt.1"]["blob"]
                    a_s1, r_s1, c_s1 = scale_fit(sqrt1_b.ravel(), fs1.ravel())
                    arm["layer1_stat"] = {"alpha": a_s1, "resid": r_s1, "corr": c_s1}
                    print(f"  LAYER1 statistic: sqrt.1_blob vs faithful_stat(in.1_blob): "
                          f"alpha {a_s1:.6f} corr {c_s1:.6f} resid {r_s1:.6f}")

                # (5) the token-keyed attenuation table (zs arms)
                if stage == "zs":
                    toks = TOKENS[stage]
                    tab = []
                    for t in range(CHUNK):
                        row = {"t": t, "token": toks[t]}
                        for name in ("normout.0", "normgated.0", "emb.0"):
                            if name in tensors:
                                row[f"alpha_{name}"] = tensors[name]["rows"][t]["scale"]
                                row[f"corr_{name}"] = tensors[name]["rows"][t]["corr"]
                        tab.append(row)
                    arm["token_table"] = tab
                    print("  TOKEN-KEYED alpha (token -> normout.0 / normgated.0):")
                    for row in tab:
                        no = row.get("alpha_normout.0", float("nan"))
                        ng = row.get("alpha_normgated.0", float("nan"))
                        print(f"    t{row['t']:2d} tok {row['token']:5d}: normout {no:.3f}  normgated {ng:.3f}")

                # (6) the exact-zeroed-channel forensics (zs arms)
                if stage == "zs":
                    fore = {}
                    for name in ("normout.0", "normgated.0", "mulx.0", "emb.0"):
                        if name not in tensors:
                            continue
                        b = tensors[name]["blob"]
                        a = tensors[name]["truth"]
                        mid = (np.abs(a) > 0.1) & (np.abs(a) < 0.5)
                        zcount = [int(np.sum((b[t] == 0.0) & mid[t])) for t in range(CHUNK)]
                        fore[name] = zcount
                        print(f"  EXACT-ZERO mid-mag channels at {name}: {zcount}")
                    arm["zeroed_channels"] = fore

                report["arms"][f"{carrier}-{variant}-{stage}"] = arm

    # (7) THE ORG-VS-REF x2 DECOMPOSITION at every stage
    print("\n" + "=" * 100)
    print("THE ORG-VS-REF DECOMPOSITION (the x2's first appearance)")
    print("=" * 100)
    for variant in VARIANTS:
        for stage in STAGINGS:
            rd = f"{RMS}/npu-ref-{variant}-{stage}"
            od = f"{RMS}/npu-org-{variant}-{stage}"
            if not (os.path.isdir(rd) and os.path.isdir(od)):
                continue
            ra, oa = band_args(rd), band_args(od)
            print(f"--- {variant} {stage} " + "-" * 50)
            dec = {}
            for name in VARIANT_TENSORS[variant]:
                producer, shape = TENSORS[name]
                rb = load(find_tensor(ra, producer, shape)).reshape(shape)
                ob = load(find_tensor(oa, producer, shape)).reshape(shape)
                a = rb.astype(np.float64).ravel()
                b = ob.astype(np.float64).ravel()
                alpha = float((b @ a) / (a @ a)) if a @ a else float("nan")
                resid = float(np.abs(b - alpha * a).max())
                exact = int((ob == 2 * rb).sum())
                dec[name] = {"alpha": alpha, "resid": resid, "exact_x2": exact, "size": int(ob.size)}
                print(f"  {name:12s}: alpha {alpha:.6f}, max resid {resid:.6f}, "
                      f"exactly 2x ref: {exact}/{ob.size}")
            report["org_vs_ref"][f"{variant}-{stage}"] = dec

    # (8) THE VERDICT
    print("\n" + "=" * 100)
    print("THE VERDICT (the decision tree)")
    print("=" * 100)
    for key, arm in report["arms"].items():
        verdict = []
        tens = arm.get("tensors", {})
        emb_bad = [r["t"] for r in tens.get("emb.0", []) if not (np.isnan(r["corr"]) or r["corr"] > 0.999)]
        nout_bad = [r["t"] for r in tens.get("normout.0", []) if not (np.isnan(r["corr"]) or r["corr"] > 0.99)]
        ng_bad = [r["t"] for r in tens.get("normgated.0", []) if not (np.isnan(r["corr"]) or r["corr"] > 0.99)]
        if emb_bad:
            verdict.append(f"EMB CORRUPT at rows {emb_bad} — the embedding path is implicated")
        if nout_bad:
            verdict.append(f"NORMOUT CORRUPT at rows {nout_bad} — the norm path is the carrier (upstream of the gate)")
            if "statistic" in arm:
                stat = arm["statistic"]
                for nm in ("mean.0", "sqrt.0", "div.0"):
                    dev = stat[nm]["ratio_max_dev_pct"]
                    verdict.append(f"  {nm} max dev {dev:.3f}% ({'BEYOND f16 — THE STATISTIC IS THE CARRIER' if dev > 0.5 else 'within f16 rounding — exonerated'})")
                rec = arm.get("reconstruction", {}).get("own_stat", {})
                verdict.append(f"  reconstruction(own stat): alpha {rec.get('alpha', float('nan')):.4f} corr {rec.get('corr', float('nan')):.4f} — "
                               + ("the chain is FAITHFUL to its own statistic" if rec.get("corr", 0) > 0.99 else "the chain DEVIATES beyond its own statistic"))
        if not nout_bad and ng_bad:
            verdict.append(f"NORMOUT CLEAN + NORMGATED CORRUPT at rows {ng_bad} — THE STATISTIC EXONERATED, the mask-gate multiply is the site")
        if not emb_bad and not nout_bad and not ng_bad:
            verdict.append("CLEAN NORM BAND (every stage within fp16 noise)")
        l1 = arm.get("layer1_faithful", {})
        if l1:
            verdict.append(f"  layer1 faithful-norm: alpha {l1['alpha']:.4f} corr {l1['corr']:.4f} — "
                           + ("COMPOUNDING = INHERITANCE ONLY (the machinery is faithful at layer 1)" if l1["corr"] > 0.99 else "THE DEFECT FIRES ANEW AT LAYER 1 (compounding confirmed)"))
        cont = arm.get("continuity_bit_identical_k0")
        if cont is not None:
            verdict.append(f"  continuity: {'BIT-IDENTICAL to the recorded dump' if cont else 'DIFFERS from the recorded dump'}")
        print(f"{key}:")
        for v in verdict:
            print(f"  {v}")
        report["arms"][key]["verdict"] = verdict

    # (9) THE DEQUANT DECODE: the embedding offsets vs the export's own
    # per-token zero-point/scale consts — the decisive test. The NPU
    # blob's emb row = the truth's row + c_t*ones fits EXACTLY when
    # c_t = (zp_t - 128)*scale_t: the dequant subtracts the u8 midpoint
    # (the symmetric default) instead of the per-token asymmetric zp.
    print("\n" + "=" * 100)
    print("THE DEQUANT DECODE (the embedding offsets vs the export's own zp/scale consts)")
    print("=" * 100)
    with open(f"{RMS}/openvino_model.bin", "rb") as f:
        f.seek(132608)
        U8TAB = np.frombuffer(f.read(134217728), dtype=np.uint8).reshape(65536, CH)
        f.seek(134350336)
        ZPTAB = np.frombuffer(f.read(65536), dtype=np.uint8).reshape(65536, 1)
        f.seek(134415872)
        SCTAB = np.frombuffer(f.read(131072), dtype=np.float16).reshape(65536, 1)
    decode = {}
    for variant in VARIANTS:
        for stage in STAGINGS:
            dump = f"{RMS}/npu-ref-{variant}-{stage}"
            if not os.path.isdir(dump):
                continue
            toks = TOKENS[stage]
            args = band_args(dump)
            emb_b = load(find_tensor(args, TENSORS["emb.0"][0], (16, 2048))).reshape(16, 2048)
            truth = load(f"{RMS}/cpu-{stage}/truth_emb.0.f32").reshape(16, 2048)
            rows = []
            sym_exact = sym_1ulp = asym_exact = 0
            for r, tok in enumerate(toks):
                e = emb_b[r].astype(np.float64)
                te = truth[r].astype(np.float64)
                A = np.stack([te, np.ones_like(te)], axis=1)
                (m, c), *_ = np.linalg.lstsq(A, e, rcond=None)
                sc = float(np.float16(SCTAB[tok, 0]))
                zp = int(ZPTAB[tok, 0])
                u8 = U8TAB[tok].astype(np.float16)
                sym = ((u8 - np.float16(128)) * np.float16(sc)).astype(np.float16).astype(np.float32)
                asym = ((u8 - np.float16(zp)) * np.float16(sc)).astype(np.float16).astype(np.float32)
                sym_exact += int(np.sum(emb_b[r] == sym))
                sym_1ulp += int(np.sum(
                    np.abs(np.asarray(sym, np.float16).view(np.uint16).astype(np.int32)
                           - np.asarray(emb_b[r], np.float16).view(np.uint16).astype(np.int32)) <= 1
                ))
                asym_exact += int(np.sum(emb_b[r] == asym))
                rows.append({
                    "token": tok, "zp": zp, "scale": sc, "offset_c": c, "slope_m": m,
                    "dz": zp - 128, "c_over_scale": c / sc if sc else float("nan"),
                    "u8_eq_128": int(np.sum(U8TAB[tok] == 128)),
                    "emb_exact_zeros": int(np.sum(emb_b[r] == 0.0)),
                })
            decode[f"{variant}-{stage}"] = {
                "rows": rows,
                "sym_exact": sym_exact, "sym_within_1ulp": sym_1ulp,
                "asym_exact": asym_exact, "total": 16 * CH,
            }
            print(f"--- ref-{variant} {stage}: the offset table (c_t vs (zp_t-128)*scale_t)")
            for row in rows:
                print(f"  tok {row['token']:5d}: zp {row['zp']:3d} dz {row['dz']:+4d} "
                      f"c {row['offset_c']:+.6f} = dz*scale {row['dz'] * row['scale']:+.6f} "
                      f"(c/scale {row['c_over_scale']:+.3f}) | u8==128: {row['u8_eq_128']}, "
                      f"emb exact zeros: {row['emb_exact_zeros']}")
            print(f"  SYM-DEQUANT (u8-128)*scale: exact {sym_exact}/{16*CH}, "
                  f"within-1-ulp {sym_1ulp}/{16*CH}; ASYM (u8-zp)*scale: exact {asym_exact}/{16*CH}")
    report["dequant_decode"] = decode

    if JSON:
        with open(JSON, "w") as f:
            json.dump(report, f, indent=1, default=float)
        print(f"\nthe machine record: {JSON}")


if __name__ == "__main__":
    main()
