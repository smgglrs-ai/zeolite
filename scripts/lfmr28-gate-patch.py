#!/usr/bin/env python3
"""lfmr28-gate-patch.py — the MASK-GATE chain's EXPOSURE patch (the r28
wave-4 probe's arm 3, the org ×2 marshalling round, zeolite#1 item 2).

THE PROBE: the r27 bracket narrowed the org's bit-exact ×2 to the
tensor BETWEEN Multiply_1 id=68's output (normout — BIT-IDENTICAL
between the carriers) and id=94's output (normgated — EXACTLY
2.000000× on all 32,768 elements). Between them sits the gate-value
machinery (ids 82-93: the mask-window slice, the T==1 machinery, the
gate = f32(mask)·(1−eq)+eq) and the gate multiply itself (id=94).
This patch exposes the gate chain's internals on a COPY of the
genai-pf16 export so the two carriers' blobs can be diffed directly:

  gate.mw.0       <- Convert (id=85) port 1, [1,16,1]  — the mask
                     window as f32 (the gate's mask term)
  gate.final.0    <- Add (id=93) port 2, [1,16,1]     — THE GATE VALUE
  normout.0       <- Multiply_1 (id=68) port 2        — the ×2's clean
  normgated.0     <- Multiply_1 (id=94) port 2        — the ×2's face
  gate.final.1    <- Add (id=220) port 2, [1,16,1]    — layer 1's gate
  normout.1       <- Multiply_1 (id=203) port 2
  normgated.1     <- Multiply_1 (id=221) port 2

ALL exposures are fusion-neutral (downstream of the RMS fusion's
has_one_use constraints — the [+45 IE.RMS] census line must not move).
THE DECISION TREE: org gate = 2.0 → the ×2 enters the GATE-VALUE
computation (ids 82-93 — the mask-window machinery); org gate = 1.0
and normgated = 2·normout → the ×2 is the MULTIPLY's own marshalling
(the eltwise task's output staging). The ACTIVATIONS_SCALE_FACTOR=8.0
runtime option (an ov::hint property that NOTHING in the NPU plugin or
compiler reads — the r28 preflight) is tested by implication: a
gate-value ×2 with no code reading the option kills the suspect.

usage: lfmr28-gate-patch.py [<rms-dir>]
"""
import hashlib
import os
import re
import sys

RMS = os.path.expanduser("~/.cache/zeolite/refdump/lfm/r27-rms")
SRC = os.path.expanduser("~/.cache/zeolite/lfm25-1.2b/repro-b/genai-pf16")

# the pristine oracle pair (sha256)
PRISTINE_XML = "af33fcfd9341549c57d80aa2b00aef9d38e7080b6ff997f274215c24ecc5439d"
PRISTINE_BIN = "63f14cdad5dad3876b274b98e26268073a1a0158622386a719344b9f8b333fe3"

GATE_EXPOSURES = [
    ("gate.mw.0", 85, 1, [1, 16, 1]),
    ("gate.final.0", 93, 2, [1, 16, 1]),
    ("gate.normout.0", 68, 2, [1, 16, 2048]),
    ("gate.normgated.0", 94, 2, [1, 16, 2048]),
    ("gate.final.1", 220, 2, [1, 16, 1]),
    ("gate.normout.1", 203, 2, [1, 16, 2048]),
    ("gate.normgated.1", 221, 2, [1, 16, 2048]),
]
NEXT_ID = 2664


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    if len(sys.argv) > 1 and not sys.argv[1].startswith("--"):
        global RMS
        RMS = sys.argv[1]
    binp = os.path.join(RMS, "openvino_model.bin")
    src_xml = os.path.join(SRC, "openvino_model.xml")
    xml = os.path.join(RMS, "openvino_model-gate.xml")
    if not os.path.exists(binp):
        sys.exit(f"FAIL: {binp} missing")
    if sha256(src_xml) != PRISTINE_XML:
        sys.exit("FAIL: the oracle's own xml moved — re-pin the pristine shas first")
    if sha256(binp) != PRISTINE_BIN:
        sys.exit(f"FAIL: {binp} is not the pristine .bin — refusing to patch")

    with open(src_xml, "r", encoding="utf-8") as f:
        doc = f.read()

    for name, lid, port, dims in GATE_EXPOSURES:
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

    if doc.count("</layers>") != 1 or doc.count("</edges>") != 1:
        sys.exit("FAIL: the structure anchors are not unique")
    ins_layers = doc.rfind("\n", 0, doc.index("</layers>")) + 1
    ins_edges = doc.rfind("\n", 0, doc.index("</edges>")) + 1

    layers = []
    edges = []
    for i, (name, lid, port, dims) in enumerate(GATE_EXPOSURES):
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

    with open(xml, "w", encoding="utf-8") as f:
        f.write(patched)

    if sha256(binp) != PRISTINE_BIN:
        sys.exit("FAIL: the .bin changed — the patch must not touch it")
    n_results = patched.count('type="Result"')
    if n_results != 23 + len(GATE_EXPOSURES):
        sys.exit(f"FAIL: {n_results} Result layers (want 23 main + {len(GATE_EXPOSURES)})")

    print(f"patched {xml}")
    print(f"  +{len(GATE_EXPOSURES)} Result layers (ids {NEXT_ID}..{NEXT_ID + len(GATE_EXPOSURES) - 1}); "
          f"{n_results} Results total")
    print(f"  .bin untouched: {sha256(binp)[:16]}…")
    print(f"  patched xml sha256: {sha256(xml)}")


if __name__ == "__main__":
    main()
