#!/usr/bin/env python3
"""lfmr28-dec-diff.py — the DECODE per-position immunity measurement
(the r28 wave-4 probe's arm 1, zeolite#1 next-decision item 1a).

THE QUESTION: does the r27-decoded embedding-dequant zero-point
substitution (the constant 128 replacing the per-token zp_t) fire in
the DECODE graph? The recorded "decode immunity" verdicts were
stream-level (argmax-stable greedy parity); token 1 (zp 77, dz −51)
WAS in the r15/r26 decode prompts.

THE METHOD: the frozen decode blob (1cc0c07a…, read-only execution)
runs ONE fresh-context step per test token — its first-step present-K
row is a direct linear function of the token's embedding row (the conv
band's kept row 0 covers only [state, state, chunk-row-0] at position
0, and the K projection is per-position: K(pos 0) = f(token@row 0)
purely). The CPU truth: the PREFILL IR run with a 16-row chunk of the
test token (row 0 = the token at position 0, zero state — rows 1-15
cannot reach row 0's K), giving the per-position truth for ANY token.
The dz sweep (zp_t − 128) spans the continuum: if the substitution
fires in decode, the K-corr degrades with |dz| exactly as the
prefill's did; if the decode graph is immune, every token computes
clean.

usage: lfmr28-dec-diff.py [<r28-dir>] [--truths-only|--measure-only]
"""
import json
import os
import sys

import numpy as np

R28 = (
    sys.argv[1]
    if len(sys.argv) > 1 and not sys.argv[1].startswith("--")
    else os.path.expanduser("~/.cache/zeolite/refdump/lfm/r28-dec")
)
SEED = os.path.expanduser("~/.cache/zeolite/refdump/lfm/r26-seed-f16")
ORIG = os.path.expanduser("~/.cache/zeolite/lfm25-1.2b/repro-b/genai-pf16")
BINP = os.path.expanduser("~/.cache/zeolite/lfm25-1.2b/repro-b/genai-pf16/openvino_model.bin")

W = 1152
CHUNK = 16
PAST = W - CHUNK
DEC_SLOT = W - 1  # the decode graph's current-token slot
KV = 6
CH = 2048

# the dz sweep: token -> (zp, dz) — the r27 offset table's span
TOKENS = {
    1: (77, -51),
    768: (112, -16),
    803: (114, -14),
    523: (116, -12),
    941: (133, +5),
    1311: (131, +3),
    3771: (129, +1),
    810: (127, -1),
}


def corr(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    sa, sb = a.std(), b.std()
    if sa == 0 and sb == 0:
        return 1.0
    if sa == 0 or sb == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def gen_truths():
    """the prefill-IR CPU truths: row 0 = the test token at position 0."""
    import openvino as ov

    core = ov.Core()
    pf = core.compile_model(core.read_model(f"{ORIG}/openvino_model.xml", BINP), "CPU")
    mask = np.zeros((1, W), dtype=np.int64)
    mask[0, W - CHUNK:] = 1
    os.makedirs(f"{R28}/cpu", exist_ok=True)
    for tok in TOKENS:
        tdir = f"{R28}/cpu/tok{tok}"
        if os.path.isdir(tdir):
            continue
        ids = np.full((1, CHUNK), tok, dtype=np.int64)
        pos = np.arange(CHUNK, dtype=np.int64)[None, :]
        inputs = {"input_ids": ids, "position_ids": pos, "attention_mask": mask}
        for p in pf.inputs:
            name = p.get_node().get_friendly_name()
            if name.startswith("past_key_values.") or name.startswith("cache_params.past.conv."):
                inputs[name] = np.zeros(p.get_partial_shape().to_shape(), dtype=np.float32)
        res = pf(inputs)
        os.makedirs(tdir, exist_ok=True)
        for o in pf.outputs:
            name = o.get_node().get_friendly_name()
            v = np.array(res[o], dtype=np.float32)
            if name.startswith("present.") and name.endswith(".key"):
                n = int(name.split(".")[1])
                v.tofile(f"{tdir}/present_k{n}.f32")
            elif v.size % 65536 == 0 and v.size // 65536 == CHUNK:
                v.reshape(-1, 65536)[0].tofile(f"{tdir}/logits_row0.f32")
        print(f"  truth tok {tok}: dumped to {tdir}")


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


def dec_outputs(dump):
    """the decode dump's per-layer K rows + the logits row."""
    args = band_args(dump)
    ks = {}
    for name, v in args.items():
        if "aten::to/Convert_1" in name and v["dims"] == "1x8x1152x64":
            layer = int(name.split("layers.")[1].split(".")[0])
            ks[layer] = np.fromfile(v["file"], dtype=np.float32).reshape(8, W, 64)[:, DEC_SLOT, :]
    lg = None
    for name, v in args.items():
        if "lm_head" in name:
            lg = np.fromfile(v["file"], dtype=np.float32).reshape(-1, 65536)[-1]
    return ks, lg


def main():
    mode = [a for a in sys.argv[1:] if a.startswith("--")]
    if "--measure-only" not in mode:
        print("=== the CPU truths (the prefill IR, row 0 = the test token) ===")
        gen_truths()

    # the cross-validation: the fresh truth's ROW 0 (position 0 — the
    # causal structure makes position 0 a pure function of the row-0
    # token through EVERY layer: position 0 attends only to itself)
    # vs the recorded r26 truth-zs — all 6 K layers must be
    # BIT-IDENTICAL
    ok = True
    for n in range(KV):
        rec = np.fromfile(f"{SEED}/truth-zs/present_k{n}.f32", dtype=np.float32).reshape(8, W, 64)
        fresh = np.fromfile(f"{R28}/cpu/tok1/present_k{n}.f32", dtype=np.float32).reshape(8, W, 64)
        same = bool(np.array_equal(rec[:, PAST, :], fresh[:, PAST, :]))
        if not same:
            ok = False
            print(f"  FAIL: K{n} row 0 differs from the recorded truth")
    print(f"cross-validation tok1-truth ROW 0 vs the recorded truth-zs: "
          f"{'BIT-IDENTICAL (all 6 K layers)' if ok else 'DIFFERS'}")
    if not ok:
        sys.exit("FAIL: the truth generation drifted from the recorded protocol")

    print("\n=== THE DECODE BLOB's PER-TOKEN FIRST-STEP K (the dz sweep) ===")
    print("token |  zp |  dz | L0-K corr | L1-K corr | logits corr")
    table = []
    for tok, (zp, dz) in TOKENS.items():
        dump = f"{R28}/dec-tok{tok}"
        if not os.path.isdir(dump):
            print(f"  (no {dump} — run the decode probe first)")
            continue
        ks, lg = dec_outputs(dump)
        tdir = f"{R28}/cpu/tok{tok}"
        c_k = []
        for n in range(KV):
            t = np.fromfile(f"{tdir}/present_k{n}.f32", dtype=np.float32).reshape(8, W, 64)[:, PAST, :]
            layer = 2 + 3 * n
            if layer in ks:
                c_k.append((layer, corr(ks[layer], t)))
        t_lg = np.fromfile(f"{tdir}/logits_row0.f32", dtype=np.float32)
        c_lg = corr(lg, t_lg)
        row = {"token": tok, "zp": zp, "dz": dz,
               "k_corrs": {l: c for l, c in c_k}, "logits_corr": c_lg}
        table.append(row)
        l0 = c_k[0][1] if c_k else float("nan")
        l1 = c_k[1][1] if len(c_k) > 1 else float("nan")
        print(f"{tok:5d} | {zp:3d} | {dz:+3d} | {l0:9.4f} | {l1:9.4f} | {c_lg:.4f}")

    print("\nTHE VERDICT: the K-corr degradation ordered by |dz| = the")
    print("substitution FIRES in decode; flat ~0.99 across the sweep = the")
    print("decode graph is GENUINELY IMMUNE (the prefill-vs-decode")
    print("lowering differential localizes the fault).")

    # the DIRECT dequant test (the exposure blobs): dec.emb vs the
    # export's own (u8-128)*scale / (u8-zp)*scale — the r27 identity
    print("\n=== THE DIRECT DEQUANT TEST (the exposure blobs, both carriers) ===")
    with open(BINP, "rb") as f:
        f.seek(132608)
        TAB = np.frombuffer(f.read(134217728), dtype=np.uint8).reshape(65536, CH)
        f.seek(134350336)
        ZPT = np.frombuffer(f.read(65536), dtype=np.uint8).reshape(65536, 1)
        f.seek(134415872)
        SCT = np.frombuffer(f.read(131072), dtype=np.float16).reshape(65536, 1)
    direct = {}
    for carrier in ("ref", "org"):
        for tok in TOKENS:
            dump = f"{R28}/exp-{carrier}-tok{tok}"
            if not os.path.isdir(dump):
                continue
            emb = None
            for line in open(f"{dump}/manifest.tsv"):
                if line.startswith("#"):
                    continue
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 6:
                    continue
                idx, _t, _p, dims, _b, name = parts[:6]
                if "embedding/Gather" in name and dims == "1x1x2048":
                    fn = f"{dump}/arg{idx}_" + "".join(
                        c if (c.isalnum() or c in ".-") else "_" for c in name
                    ) + ".f32"
                    emb = np.fromfile(fn, dtype=np.float32)
            if emb is None:
                continue
            row = TAB[tok].astype(np.float16)
            sc = np.float16(SCT[tok, 0])
            sym = ((row - np.float16(128)) * sc).astype(np.float16).astype(np.float32)
            asym = ((row - np.float16(int(ZPT[tok, 0]))) * sc).astype(np.float16).astype(np.float32)
            ulp = np.abs(
                np.asarray(sym, np.float16).view(np.uint16).astype(np.int32)
                - np.asarray(emb, np.float16).view(np.uint16).astype(np.int32)
            )
            rec = {
                "token": tok,
                "sym_within_1ulp": int(np.sum(ulp <= 1)),
                "sym_exact": int(np.sum(emb == sym)),
                "asym_exact": int(np.sum(emb == asym)),
            }
            direct[f"{carrier}-{tok}"] = rec
            print(f"  {carrier} tok {tok:5d}: (u8-128)*scale within-1ulp {rec['sym_within_1ulp']}/2048 "
                  f"(exact {rec['sym_exact']}), (u8-zp)*scale exact {rec['asym_exact']}/2048")
    # the cross-carrier bit-identity at the embedding
    for tok in TOKENS:
        a = f"{R28}/exp-ref-tok{tok}"
        b = f"{R28}/exp-org-tok{tok}"
        if os.path.isdir(a) and os.path.isdir(b):
            ea, eb = None, None
            for d, which in ((a, "a"), (b, "b")):
                for line in open(f"{d}/manifest.tsv"):
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) >= 6 and "embedding/Gather" in parts[5] and parts[3] == "1x1x2048":
                        fn = f"{d}/arg{parts[0]}_" + "".join(
                            c if (c.isalnum() or c in ".-") else "_" for c in parts[5]
                        ) + ".f32"
                        if which == "a":
                            ea = np.fromfile(fn, dtype=np.float32)
                        else:
                            eb = np.fromfile(fn, dtype=np.float32)
            if ea is not None and eb is not None:
                direct[f"org-eq-ref-{tok}"] = bool(np.array_equal(ea, eb))
    with open(f"{R28}/dec-analysis.json", "w") as f:
        json.dump({"k_sweep": table, "direct_dequant": direct}, f, indent=1, default=float)
    print(f"the machine record: {R28}/dec-analysis.json")


if __name__ == "__main__":
    main()
