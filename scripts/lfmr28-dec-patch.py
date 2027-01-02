#!/usr/bin/env python3
"""lfmr28-dec-patch.py — the DECODE export's EMBEDDING-EXPOSURE patch
(the r28 wave-4 probe's arm 1 confirmation, zeolite#1 item 1a).

THE PROBE: the per-position K sweep (lfmr28-dec-diff.py) settled that
the zp substitution fires in the decode graph (the K-corr degrades
ordered by |dz|: token 1 at 0.2031, the |dz|<=5 tokens at 0.99+). This
patch makes the evidence DIRECT: one Result on the decode export's
Gather output (id=57 port 3, [1,1,2048] — the dequantized embedding
row) exposes the dequant values themselves, so the (u8−128)·scale
identity is testable on the decode blob exactly as r27 did on the
prefill.

THE ORACLE DISCIPLINE: the genai decode export
(~/.cache/zeolite/lfm25-1.2b/repro-b/genai/) is the SOURCE of the
frozen decode oracle (blob 1cc0c07a…) — READ-ONLY. This script works
on a COPY under refdump/lfm/r28-dec/ and verifies the source pair's
sha256 against the pinned values BEFORE and AFTER patching (the .bin
is the SHARED frozen oracle bin 63f14cda… — never touched).

usage: lfmr28-dec-patch.py [<r28-dir>]
"""
import hashlib
import os
import re
import sys

R28 = os.path.expanduser("~/.cache/zeolite/refdump/lfm/r28-dec")
SRC = os.path.expanduser("~/.cache/zeolite/lfm25-1.2b/repro-b/genai")

# the pristine decode-export pair (sha256) — the .bin is the shared
# frozen oracle bin
PRISTINE_XML = "634023938f7142bf313b0c348129b395c2decd641d5f7263a36e2d41dfab96b2"
PRISTINE_BIN = "63f14cdad5dad3876b274b98e26268073a1a0158622386a719344b9f8b333fe3"

EXPOSURES = [
    ("dec.emb", 57, 3, [1, 1, 2048]),
]
NEXT_ID = 2664  # one past the decode export's last layer id (2663)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    if len(sys.argv) > 1 and not sys.argv[1].startswith("--"):
        global R28
        R28 = sys.argv[1]
    binp = os.path.join(R28, "openvino_model.bin")
    src_xml = os.path.join(SRC, "openvino_model.xml")
    xml = os.path.join(R28, "openvino_model-dec.xml")
    if not os.path.exists(binp):
        sys.exit(f"FAIL: {binp} missing (copy the export .bin into {R28} first)")
    if sha256(src_xml) != PRISTINE_XML:
        sys.exit("FAIL: the decode oracle's own xml moved — re-pin the pristine shas first")
    if sha256(binp) != PRISTINE_BIN:
        sys.exit(f"FAIL: {binp} is not the pristine .bin — refusing to patch")

    with open(src_xml, "r", encoding="utf-8") as f:
        doc = f.read()

    # the anchors (fail closed)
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

    if doc.count("</layers>") != 1 or doc.count("</edges>") != 1:
        sys.exit("FAIL: the structure anchors are not unique")
    ins_layers = doc.rfind("\n", 0, doc.index("</layers>")) + 1
    ins_edges = doc.rfind("\n", 0, doc.index("</edges>")) + 1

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

    with open(xml, "w", encoding="utf-8") as f:
        f.write(patched)

    if sha256(binp) != PRISTINE_BIN:
        sys.exit("FAIL: the .bin changed — the patch must not touch it")
    n_results = patched.count('type="Result"')
    if n_results != 23 + len(EXPOSURES):
        sys.exit(f"FAIL: {n_results} Result layers (want 23 main + {len(EXPOSURES)})")

    print(f"patched {xml}")
    print(f"  +{len(EXPOSURES)} Result layer (id {NEXT_ID}); {n_results} Results total")
    print(f"  .bin untouched: {sha256(binp)[:16]}…")
    print(f"  patched xml sha256: {sha256(xml)}")


if __name__ == "__main__":
    main()
