#!/usr/bin/env python3
"""lfmr27-rms-patch.py — the RMSNorm chain's INTERMEDIATE-EXPOSURE patch
(the r27 wave-3 probe's step 1, the RMS-statistic bracket, zeolite#1
next-decision item 1).

THE PROBE (the r15 xml-patch precedent, the r26 bandx pattern): the
wave-2 measurement localized the shared defect to the mask-gated norm
output (Multiply_1 id=94, the in_proj input) — a per-token attenuation
continuum with exact-zeroed mid-magnitude channels and one collapsed
orthogonal-garbage row. THE PRIME SUSPECT is the per-row RMS statistic
(Sqrt id=65's output, [1,16,1]): the only per-row scalar in the path.
This patch exposes the RMSNorm chain's internals to a COPY of the
genai-pf16 export as extra graph outputs, in TWO variants:

  --rmsn (fusion-neutral, the boundary bracket): the chain's INPUT and
    OUTPUT only — the fused IE.RMS lowering is PRESERVED (the fuse-
    rms-norm pattern's has_one_use constraint is untouched), so the
    probe measures the REAL defect's carrier:
      rmsn.emb.0       <- Gather (id=57) port 3   [1,16,2048]
                          (the raw embedding row — the norm input)
      rmsn.normout.0   <- Multiply_1 (id=68) port 2  [1,16,2048]
                          (the norm output, pre-mask-gate = the fused
                          IE.RMS's output)
      rmsn.normgated.0 <- Multiply_1 (id=94) port 2  [1,16,2048]
                          (continuity with the r26 bx arm)
      rmsn.in.1        <- Add_1 (id=192) port 2  [1,16,2048]
                          (layer 1's norm input — layer 0's residual)
      rmsn.normout.1   <- Multiply_1 (id=203) port 2  [1,16,2048]
      rmsn.normgated.1 <- Multiply_1 (id=221) port 2  [1,16,2048]

  --rmsx (the de-fusion + statistic bracket): the rmsn six PLUS the
    chain's INTERNALS for both layers — every internal exposure adds a
    second use to a chain op, BLOCKING the fuse-rms-norm pattern for
    that instance (has_one_use) — the walk's IE.fuse-rms-norm census
    line goes +45 -> +43, directly observable. The de-fused norm runs
    the explicit Power/ReduceMean/Add/Sqrt/Divide/Multiply chain:
      rmsx.pow.0   <- Power (id=60) port 2      [1,16,2048]  x^2
      rmsx.mean.0  <- ReduceMean (id=62) port 2 [1,16,1]     mean(x^2)
      rmsx.add.0   <- Add (id=64) port 2        [1,16,1]     mean+eps
      rmsx.sqrt.0  <- Sqrt (id=65) port 1       [1,16,1]     THE STATISTIC
      rmsx.div.0   <- Divide (id=66) port 2     [1,16,1]     1/sqrt
      rmsx.mulx.0  <- Multiply (id=67) port 2   [1,16,2048]  x.rsqrt
      rmsx.mean.1  <- ReduceMean (id=197) port 2 [1,16,1]
      rmsx.sqrt.1  <- Sqrt (id=200) port 1      [1,16,1]
      rmsx.div.1   <- Divide (id=201) port 2    [1,16,1]

THE DECISION TREE the two variants answer (the continuity check —
bit-identity of the main outputs vs the recorded r26 dumps — is the
arbiter, fail closed):
  rmsn: normout.0 corrupt while emb.0 clean -> the RMS op (fused) is
        the carrier; normout.0 clean while normgated.0 corrupt -> the
        statistic EXONERATED, the mask-gate multiply is the site.
  rmsx: fingerprints VANISH (main outputs clean) -> the fused RMS
        kernel is the carrier (the de-fused chain computes clean);
        fingerprints REPRODUCE + a stage deviates -> the stage is the
        carrier in the explicit chain; all stages clean + fingerprints
        reproduce -> the defect is fusion-internal (recorded either
        way — the rmsx arms are an EXPERIMENT, not a continuity gate).
  layer 1 (both variants): the faithful-norm check (CPU-norm of the
        blob's OWN in.1 row, the export's own gamma/eps) vs the blob's
        normout.1 decides whether the per-layer compounding is the
        SAME defect firing anew at every norm or inheritance only.

THE ORACLE DISCIPLINE (the r15 incident's lesson): the frozen export
at ~/.cache/zeolite/lfm25-1.2b/repro-b/genai-pf16/ is READ-ONLY. This
script operates ONLY on the working copy under refdump/lfm/r27-rms/
and verifies both files' sha256 against the pristine source BEFORE and
AFTER patching — the .bin must never differ, and the script refuses to
run against a copy whose shas are not the pristine pair.

usage: lfmr27-rms-patch.py [--rmsn|--rmsx] [<rms-dir>]
"""
import hashlib
import os
import re
import sys

RMS = os.path.expanduser("~/.cache/zeolite/refdump/lfm/r27-rms")
SRC = os.path.expanduser("~/.cache/zeolite/lfm25-1.2b/repro-b/genai-pf16")

# the pristine oracle pair (sha256) — the copy must match BEFORE patching
PRISTINE_XML = "af33fcfd9341549c57d80aa2b00aef9d38e7080b6ff997f274215c24ecc5439d"
PRISTINE_BIN = "63f14cdad5dad3876b274b98e26268073a1a0158622386a719344b9f8b333fe3"

# the exposure sets: (result name, producer layer id, producer out port,
#                    the port's dims). RMSN = the fusion-neutral boundary
# (input/output only — has_one_use untouched); RMSX = RMSN's six plus the
# chain internals (each blocking the fuse-rms-norm pattern for that
# instance via the added use).
RMSN_EXPOSURES = [
    ("rmsn.emb.0", 57, 3, [1, 16, 2048]),
    ("rmsn.normout.0", 68, 2, [1, 16, 2048]),
    ("rmsn.normgated.0", 94, 2, [1, 16, 2048]),
    ("rmsn.in.1", 192, 2, [1, 16, 2048]),
    ("rmsn.normout.1", 203, 2, [1, 16, 2048]),
    ("rmsn.normgated.1", 221, 2, [1, 16, 2048]),
]
RMSX_EXTRA = [
    ("rmsx.pow.0", 60, 2, [1, 16, 2048]),
    ("rmsx.mean.0", 62, 2, [1, 16, 1]),
    ("rmsx.add.0", 64, 2, [1, 16, 1]),
    ("rmsx.sqrt.0", 65, 1, [1, 16, 1]),
    ("rmsx.div.0", 66, 2, [1, 16, 1]),
    ("rmsx.mulx.0", 67, 2, [1, 16, 2048]),
    ("rmsx.mean.1", 197, 2, [1, 16, 1]),
    ("rmsx.sqrt.1", 200, 1, [1, 16, 1]),
    ("rmsx.div.1", 201, 2, [1, 16, 1]),
]
RMSX_EXPOSURES = [(n.replace("rmsn.", "rmsx."), l, p, d) for n, l, p, d in RMSN_EXPOSURES] + RMSX_EXTRA
NEXT_ID = 2664  # one past the export's last layer id (2663)

_variant = None
_argv = [a for a in sys.argv[1:]]
if "--rmsn" in _argv:
    _variant = "rmsn"
    _argv.remove("--rmsn")
elif "--rmsx" in _argv:
    _variant = "rmsx"
    _argv.remove("--rmsx")
if _variant is None:
    print(__doc__)
    sys.exit(1)
RMS = _argv[0] if _argv else RMS
EXPOSURES = RMSN_EXPOSURES if _variant == "rmsn" else RMSX_EXPOSURES
XML_NAME = f"openvino_model-{_variant}.xml"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    binp = os.path.join(RMS, "openvino_model.bin")
    src_xml = os.path.join(SRC, "openvino_model.xml")
    xml = os.path.join(RMS, XML_NAME)
    if not os.path.exists(binp):
        sys.exit(f"FAIL: {binp} missing (copy the export .bin into {RMS} first)")
    # the oracle discipline: the SOURCE pair must be the pristine shas,
    # the working .bin must match — the patch reads the oracle XML
    # (read-only) and writes ONLY the scratch dir's variant file
    if sha256(src_xml) != PRISTINE_XML:
        sys.exit("FAIL: the oracle's own xml moved — re-pin the pristine shas first")
    if sha256(binp) != PRISTINE_BIN:
        sys.exit(f"FAIL: {binp} is not the pristine .bin — refusing to patch")

    with open(src_xml, "r", encoding="utf-8") as f:
        doc = f.read()

    # the anchors (fail closed: every anchor must appear EXACTLY once)
    def anchor(pat):
        n = doc.count(pat)
        if n != 1:
            sys.exit(f"FAIL: anchor {pat!r} appears {n}x (want 1) — the copy is not the pristine form")
        return doc.index(pat)

    # (a) each producer's output port block — proves the layer ids, ports
    # and shapes the edges will reference (the dims must appear in the
    # layer's OUTPUT port, not merely anywhere in the block: the band's
    # input ports carry the same shapes)
    for name, lid, port, dims in EXPOSURES:
        port_pat = f'<layer id="{lid}" '
        if doc.count(port_pat) != 1:
            sys.exit(f"FAIL: layer id={lid} not unique")
        lstart = doc.index(port_pat)
        lend = doc.index("</layer>", lstart)
        block = doc[lstart:lend]
        ostart = block.index("<output>")
        oblock = block[ostart:]
        pstart = oblock.index(f'<port id="{port}"')
        pend = oblock.index("</port>", pstart)
        pblock = oblock[pstart:pend]
        port_dims = [int(m.group(1)) for m in re.finditer(r"<dim>(-?\d+)</dim>", pblock)]
        if port_dims != dims:
            sys.exit(f"FAIL: layer {lid} output port {port} dims {port_dims} != {dims}")

    close_layers = anchor("</layers>")
    close_edges = anchor("</edges>")

    # the insertion points sit BEFORE the closing tags' own leading tab
    # (\t\t</layer>\n\t</layers>): insert right after the newline so the
    # new blocks carry exactly the surrounding indentation
    ins_layers = doc.rfind("\n", 0, close_layers) + 1
    ins_edges = doc.rfind("\n", 0, close_edges) + 1

    # (b) the Result layers, replicating the export's own Result form
    # exactly (rt_info fused_names + the FP32 input port)
    layers = []
    edges = []
    for i, (name, lid, port, dims) in enumerate(EXPOSURES):
        rid = NEXT_ID + i
        dim_lines = "".join(f"\t\t\t\t\t<dim>{d}</dim>\n" for d in dims)
        layers.append(
            f'\t\t<layer id="{rid}" name="{name}" type="Result" version="opset1" '
            f'output_names="{name}">\n'
            f"\t\t\t<rt_info>\n"
            f'\t\t\t\t<attribute name="fused_names" version="0" value="{name}" />\n'
            f"\t\t\t</rt_info>\n"
            f"\t\t\t<input>\n"
            f'\t\t\t\t<port id="0" precision="FP32">\n'
            f"{dim_lines}"
            f"\t\t\t\t</port>\n"
            f"\t\t\t</input>\n"
            f"\t\t</layer>\n"
        )
        edges.append(
            f'\t\t<edge from-layer="{lid}" from-port="{port}" to-layer="{rid}" to-port="0" />\n'
        )

    patched = (
        doc[:ins_layers]
        + "".join(layers)
        + doc[ins_layers:ins_edges]
        + "".join(edges)
        + doc[ins_edges:]
    )

    # the in-place rewrite of the WORKING COPY only
    with open(xml, "w", encoding="utf-8") as f:
        f.write(patched)

    # post-conditions: the .bin untouched, the main Results untouched
    if sha256(binp) != PRISTINE_BIN:
        sys.exit("FAIL: the .bin changed — the patch must not touch it")
    for i, (name, lid, port, dims) in enumerate(EXPOSURES):
        rid = NEXT_ID + i
        if patched.count(f'to-layer="{rid}"') != 1:
            sys.exit(f"FAIL: result {rid} edge missing")
    n_results = patched.count('type="Result"')
    if n_results != 23 + len(EXPOSURES):
        sys.exit(f"FAIL: {n_results} Result layers (want 23 main + {len(EXPOSURES)} rms)")

    print(f"patched {xml} (variant {_variant})")
    print(
        f"  +{len(EXPOSURES)} Result layers (ids {NEXT_ID}..{NEXT_ID + len(EXPOSURES) - 1}), "
        f"+{len(EXPOSURES)} edges; {n_results} Results total"
    )
    if _variant == "rmsx":
        print("  NOTE: the internal exposures block IE.fuse-rms-norm for layers 0+1")
        print("        (has_one_use) — expect the walk's [+N IE.RMS] to drop by 2")
    print(f"  .bin untouched: {sha256(binp)}")
    print(f"  patched xml sha256: {sha256(xml)}")


if __name__ == "__main__":
    main()
