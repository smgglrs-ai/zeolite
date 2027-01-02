#!/usr/bin/env python3
"""lfmr26-two-carrier.py — the two-carrier seeded-state diff's analysis
(the shared conv-path defect hunt's evidence core, zeolite#1).

Reads the r26 run inventory under the refdump root — the blob state
dumps (r26-{ref,org}-*) and the CPU truths the seedgen round preserved
(r26-seed{,-f16}/truth-*) — and prints the two-carrier table:

1. THE PER-ROW L0-K CORR per arm (blob vs the matching CPU truth, chunk
   slots 1136+r), the conv-defect fingerprint's protocol. The lowering
   map's window arithmetic: the SE sliding-window pipeline computes
   chunk rows 2k, 2k+1 from window k = [3 carried ‖ 1 new]; the
   zero->real straddle at conv-input col c lands in ONE window — kept
   rows [c-3, c-1] — so the corrupt PAIR names the straddling window
   (full-16 cold: rows 0-1 = window 0; right-anchored 6-token: rows
   10-11 = window 5).
2. THE PER-LAYER CONV-STATE CORR (all 10) — the returned state = the
   last 3 conv INPUTS (a Slice of the pre-conv concat), so a match
   keeps the defect at/below the conv task; a mismatch moves it
   upstream (the gate/in_proj zero producer).
3. THE PER-LAYER PRESENT K/V CORR (all 6, K and V) — where the
   divergence starts upstream.
4. THE ORG-VS-REF DIRECT COMPARISON per block (the interleaved
   conv/attention execution order) — the FIRST block where the two
   carriers diverge from each other pins the org delta's entry point.
5. THE LOGITS CORR per arm vs the stateful truth of the matching form.
6. THE DISCRIMINATING READOUT: the seeded arms against the zero-state
   controls — does the left-edge corruption vanish when the zero region
   holds real state (the zero-block class) or persist regardless of
   content (the seam class)? — plus the ECHO readout (carried-state
   echo vs fresh garbage at the straddle rows) and the gated-rows zero
   check (the mask-gated head rows must compute to exact zeros).

usage: lfmr26-two-carrier.py [refdump-root]
"""
import json
import os
import sys

import numpy as np

ROOT = (
    sys.argv[1]
    if len(sys.argv) > 1
    else os.path.expanduser("~/.cache/zeolite/refdump/lfm")
)
W = 1152
CHUNK = 16
PAST = W - CHUNK
KV = 6
CONV = 10
# the interleaved execution order: (block kind, ordinal, model layer)
BLOCKS = [
    ("conv", 0, 0),
    ("conv", 1, 1),
    ("kv", 0, 2),
    ("conv", 2, 3),
    ("conv", 3, 4),
    ("kv", 1, 5),
    ("conv", 4, 6),
    ("conv", 5, 7),
    ("kv", 2, 8),
    ("conv", 6, 9),
    ("kv", 3, 10),
    ("conv", 7, 11),
    ("kv", 4, 12),
    ("conv", 8, 13),
    ("kv", 5, 14),
    ("conv", 9, 15),
]

# protocol -> (seed dir, [(arm tag, blob dump suffix, truth sub, logits file)])
PROTOCOLS = {
    "6+6": (
        "r26-seed",
        [
            ("zs", "-zs", "truth-zs", "st_logits_prompt"),
            ("zs-c2", "-zs-c2", "truth-zs-c2", "st_logits_full"),
            ("seeded", "-seeded", "truth-seeded", "st_logits_full"),
        ],
    ),
    "16+16": (
        "r26-seed-f16",
        [
            ("zs", "-f16-zs", "truth-zs", "st_logits_prompt"),
            ("zs-c2", "-f16-zs-c2", "truth-zs-c2", "st_logits_full"),
            ("seeded", "-f16-seeded", "truth-seeded", "st_logits_full"),
        ],
    ),
}


def load(path):
    return np.fromfile(path, dtype=np.float32)


def corr(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    sa, sb = a.std(), b.std()
    if sa == 0 or sb == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def rows_k(k0, r0=0, r1=CHUNK):
    """The L0-K chunk rows r0..r1-1 at window slots 1136+r."""
    return [k0[:, PAST + r, :].ravel() for r in range(r0, r1)]


def per_row_corr(blob_k0, truth_k0, r0=0, r1=CHUNK):
    return [corr(a, b) for a, b in zip(rows_k(blob_k0, r0, r1), rows_k(truth_k0, r0, r1))]


def fmt(xs):
    return " ".join("nan" if np.isnan(x) else f"{x:.2f}" for x in xs)


def band(n1):
    """The seeded past band's window slots (the deposited positions)."""
    return PAST - n1, PAST


table = {}
for proto, (seed, arms) in PROTOCOLS.items():
    sdir = os.path.join(ROOT, seed)
    n1 = json.load(open(f"{sdir}/manifest.json"))["n1"]
    b0, b1 = band(n1)
    print(f"\n{'=' * 72}\nPROTOCOL {proto}  (seed dir {seed}; past band slots {b0}..{b1 - 1})\n{'=' * 72}")
    for tag, suffix, truth, stfile in arms:
        tdir = f"{sdir}/{truth}"
        st_logits = load(f"{sdir}/{stfile}.f32")
        print(f"\n-- arm {tag}  (blob vs {truth}; logits vs {stfile}) --")
        per_blob = {}
        for blob in ("ref", "org"):
            d = f"{ROOT}/r26-{blob}{suffix}"
            if not os.path.isdir(d):
                print(f"  {blob}: MISSING ({d})")
                continue
            k0 = load(f"{d}/present_k0.f32").reshape(8, W, 64)
            tk0 = load(f"{tdir}/present_k0.f32").reshape(8, W, 64)
            rows = per_row_corr(k0, tk0)
            # the past band (the seeded deposition's pass-through rows)
            band_rows = [
                corr(k0[:, s, :].ravel(), tk0[:, s, :].ravel()) for s in range(b0, b1)
            ]
            # the returned conv states: the last-3 conv INPUTS (upstream
            # of the conv task — a mismatch moves the defect upstream)
            convs = [
                corr(load(f"{d}/conv{n}.f32"), load(f"{tdir}/conv{n}.f32"))
                for n in range(CONV)
            ]
            # the present K/V per attention layer
            kvs = {}
            for n in range(KV):
                kvs[f"K{n}"] = corr(
                    load(f"{d}/present_k{n}.f32"), load(f"{tdir}/present_k{n}.f32")
                )
                kvs[f"V{n}"] = corr(
                    load(f"{d}/present_v{n}.f32"), load(f"{tdir}/present_v{n}.f32")
                )
            logits = load(f"{d}/row0.f32")
            cl = corr(logits, st_logits)
            # the gated-rows zero check: the mask-gated head rows must
            # compute to exact zeros (the zero producer C5's own output)
            gz_blob = float(np.abs(k0[:, PAST : PAST + (CHUNK - (b1 - b0) if tag == "seeded" else CHUNK - 6 if proto == "6+6" else 0), :]).max()) if proto == "6+6" and tag in ("zs", "zs-c2", "seeded") else None
            per_blob[blob] = dict(
                rows=rows, band=band_rows, convs=convs, kvs=kvs, logits=cl
            )
            print(f"  [{blob}] logits corr {cl:.4f}")
            print(f"       per-row L0-K: {fmt(rows)}")
            print(f"       past band  : {fmt(band_rows)}")
            print(f"       conv-state : {fmt(convs)}")
            print(
                "       present KV : "
                + " ".join(f"{k}={v:.3f}" for k, v in kvs.items())
            )
        # the org-vs-ref direct comparison (both dumps vs each other)
        if "ref" in per_blob and "org" in per_blob:
            dref, dorg = f"{ROOT}/r26-ref{suffix}", f"{ROOT}/r26-org{suffix}"
            print("  -- org-vs-ref direct per-block (the divergence entry) --")
            first_div = None
            for kind, n, layer in BLOCKS:
                if kind == "conv":
                    a = load(f"{dref}/conv{n}.f32")
                    b = load(f"{dorg}/conv{n}.f32")
                    c = corr(a, b)
                else:
                    a = load(f"{dref}/present_k{n}.f32")
                    b = load(f"{dorg}/present_k{n}.f32")
                    ck = corr(a, b)
                    a = load(f"{dref}/present_v{n}.f32")
                    b = load(f"{dorg}/present_v{n}.f32")
                    cv = corr(a, b)
                    c = min(ck, cv)
                    print(f"       layer {layer:2d} KV{n}: K {ck:.4f} V {cv:.4f}")
                    if first_div is None and min(ck, cv) < 0.99:
                        first_div = (layer, f"KV{n}", min(ck, cv))
                if kind == "conv":
                    print(f"       layer {layer:2d} conv{n}: {c:.4f}")
                    if first_div is None and c < 0.99:
                        first_div = (layer, f"conv{n}", c)
            print(
                "       first org-vs-ref divergence (<0.99): "
                + (f"layer {first_div[0]} ({first_div[1]}) at {first_div[2]:.4f}" if first_div else "NONE — the carriers agree everywhere")
            )
        table[(proto, tag)] = per_blob

# --- THE DISCRIMINATING READOUT ---
print(f"\n{'=' * 72}\nTHE DISCRIMINATING READOUT\n{'=' * 72}")
for proto, (seed, arms) in PROTOCOLS.items():
    n1 = json.load(open(f"{ROOT}/{seed}/manifest.json"))["n1"]
    real0 = CHUNK - (6 if proto == "6+6" else CHUNK)  # first real chunk row
    zs, zsc2, sed = (
        table[(proto, "zs")],
        table[(proto, "zs-c2")],
        table[(proto, "seeded")],
    )
    print(f"\n-- {proto}: the straddle rows under zero state vs real state --")
    for blob in ("ref", "org"):
        if blob not in sed or blob not in zsc2:
            continue
        r_zs = zsc2[blob]["rows"]
        r_sd = sed[blob]["rows"]
        print(f"  [{blob}] zero-state rows : {fmt(r_zs)}")
        print(f"  [{blob}] SEEDED   rows : {fmt(r_sd)}")
        delta = [
            "-" if (np.isnan(a) or np.isnan(b)) else f"{b - a:+.2f}"
            for a, b in zip(r_zs, r_sd)
        ]
        print(f"  [{blob}] seed delta     : {' '.join(delta)}")

# --- THE ECHO READOUT (C2: carry bug vs window-compute bug) ---
print(f"\n{'=' * 72}\nTHE ECHO READOUT (the straddle rows' content)\n{'=' * 72}")
for proto, (seed, arms) in PROTOCOLS.items():
    sdir = f"{ROOT}/{seed}"
    n1 = json.load(open(f"{sdir}/manifest.json"))["n1"]
    b0, b1 = band(n1)
    # the straddle rows per protocol: 6+6 -> rows 10-11 (window 5,
    # cols [11,14]); 16+16 -> rows 0-1 (window 0, cols [1,4])
    srows = (10, 12) if proto == "6+6" else (0, 2)
    print(f"\n-- {proto}: rows {srows[0]}..{srows[1] - 1} (the straddling window's outputs) --")
    for blob in ("ref", "org"):
        d = f"{ROOT}/r26-{blob}-{'seeded' if proto == '6+6' else 'f16-seeded'}"
        if not os.path.isdir(d):
            continue
        k0 = load(f"{d}/present_k0.f32").reshape(8, W, 64)
        seed_truth = load(f"{sdir}/truth-seeded/present_k0.f32").reshape(8, W, 64)
        cold_truth = load(f"{sdir}/truth-zs-c2/present_k0.f32").reshape(8, W, 64)
        for r in range(*srows):
            row = k0[:, PAST + r, :].ravel()
            vs_seed = corr(row, seed_truth[:, PAST + r, :].ravel())
            vs_cold = corr(row, cold_truth[:, PAST + r, :].ravel())
            # shifted alignment: corr vs the truth's neighbouring rows
            # (a carry misalignment echoes a WRONG row, not garbage)
            shifts = {}
            for dr in (-2, -1, 1, 2):
                rr = r + dr
                if 0 <= rr < CHUNK:
                    shifts[dr] = corr(row, seed_truth[:, PAST + rr, :].ravel())
            sh = " ".join(f"{dr:+d}:{v:.2f}" for dr, v in shifts.items())
            print(
                f"  [{blob}] row {r:2d}: vs seeded-truth {vs_seed:.3f}  vs cold-truth {vs_cold:.3f}  shifts[{sh}]"
            )

# --- THE GATED-ROWS ZERO CHECK (C3-adjacent: the zero path's own output) ---
print(f"\n{'=' * 72}\nTHE GATED-ROWS ZERO CHECK (rows 0..9 of the 6+6 zs arm)\n{'=' * 72}")
sdir = f"{ROOT}/r26-seed"
for blob in ("ref", "org"):
    d = f"{ROOT}/r26-{blob}-zs"
    k0 = load(f"{d}/present_k0.f32").reshape(8, W, 64)
    tk0 = load(f"{sdir}/truth-zs/present_k0.f32").reshape(8, W, 64)
    mb = float(np.abs(k0[:, PAST : PAST + 10, :]).max())
    mt = float(np.abs(tk0[:, PAST : PAST + 10, :]).max())
    print(
        f"  [{blob}] max|K rows 0..9|: blob {mb:.6f}  CPU {mt:.6f}  "
        + ("BOTH EXACT ZERO" if mb == 0 and mt == 0 else "NON-ZERO CONTENT — the zero path is not clean")
    )
    c0b = load(f"{d}/conv0.f32")
    c0t = load(f"{sdir}/truth-zs/conv0.f32")
    print(
        f"       conv0 returned state: blob max|v| {float(np.abs(c0b).max()):.6f} "
        f"CPU max|v| {float(np.abs(c0t).max()):.6f} corr {corr(c0b, c0t):.4f}"
    )

print("\nDONE")
