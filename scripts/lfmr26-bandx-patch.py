#!/usr/bin/env python3
"""lfmr26-bandx-patch.py — the conv band's INTERMEDIATE-EXPOSURE patch
(the r26 wave-2 probe's step 1, the shared conv-path defect hunt).

THE PROBE (zeolite#1, the r15 xml-patch precedent): the wave-1 evidence
cannot split "the pre-conv gate miscomputes the (1,1098) content and the
conv propagates it" (the map's C5) from "the gate is clean and the SE
sliding-window conv task miscomputes its window-0 rows" (C1/C3) — the
blob's dumpable outputs only show downstream aggregates. This patch adds
THREE Result nodes to a COPY of the genai-pf16 export, exposing the conv0
band's intermediates as extra graph outputs:

  bandx.conv_in.0  <- Multiply_2 (id=120), the pre-conv gate B⊙x
                      [1,2048,16] f32 — the conv's gated input
  bandx.concat.0   <- Concat (id=121), state ‖ conv_in
                      [1,2048,19] f32 — the conv's full input (the state
                      is its [..., :3] slice)
  bandx.conv_out.0 <- GroupConvolution (id=130), the depthwise k=3
                      [1,2048,17] f32 — post-dequant f32, pre-Slice

The MAIN outputs stay untouched (23 Results, same order, same indices);
the new Results append at ids 2664-2666. The .bin is shared verbatim
(no new constants). The patch is a pure READ-side exposure: the same IR
arithmetic, three extra outputs — validated semantically inert on CPU
by lfmr26-bandx-cpu.py (main outputs BIT-IDENTICAL to the unpatched IR
under the same staging) before any blob is compiled.

THE ORACLE DISCIPLINE (the r15 incident's lesson): the frozen export at
~/.cache/zeolite/lfm25-1.2b/repro-b/genai-pf16/ is READ-ONLY. This
script operates ONLY on the working copy under refdump/lfm/r26-bandx/
and verifies both files' sha256 against the pristine source BEFORE and
AFTER patching — the .bin must never differ, and the script refuses to
run against a copy whose shas are not the pristine pair.

usage: lfmr26-bandx-patch.py [<bandx-dir>]
"""
import hashlib
import os
import re
import sys

BANDX = (
    sys.argv[1]
    if len(sys.argv) > 1 and not sys.argv[1].startswith("--")
    else os.path.expanduser("~/.cache/zeolite/refdump/lfm/r26-bandx")
)
SRC = os.path.expanduser("~/.cache/zeolite/lfm25-1.2b/repro-b/genai-pf16")

# the pristine oracle pair (sha256) — the copy must match BEFORE patching
PRISTINE_XML = "af33fcfd9341549c57d80aa2b00aef9d38e7080b6ff997f274215c24ecc5439d"
PRISTINE_BIN = "63f14cdad5dad3876b274b98e26268073a1a0158622386a719344b9f8b333fe3"

# the exposure set: (result name, producer layer id, producer out port,
#                    the port's dims) — the CORE set brackets the conv
# band (gate output / conv input / conv output); the BX set adds the
# gate's INPUTS (the VariadicSplit's B and x slices) and the mask-gated
# norm output (the in_proj input), extending the bracket upstream
CORE_EXPOSURES = [
    ("bandx.conv_in.0", 120, 2, [1, 2048, 16]),
    ("bandx.concat.0", 121, 2, [1, 2048, 19]),
    ("bandx.conv_out.0", 130, 2, [1, 2048, 17]),
]
BX_EXPOSURES = CORE_EXPOSURES + [
    ("bandx.B.0", 119, 3, [1, 2048, 16]),
    ("bandx.x.0", 119, 5, [1, 2048, 16]),
    ("bandx.normgated.0", 94, 2, [1, 16, 2048]),
]
NEXT_ID = 2664  # one past the export's last layer id (2663)

import sys

_variant = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].startswith("--") else None
if _variant == "--bx":
    EXPOSURES = BX_EXPOSURES
    XML_NAME = "openvino_model-bx.xml"
    sys.argv.pop(1)
else:
    EXPOSURES = CORE_EXPOSURES
    XML_NAME = "openvino_model.xml"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    binp = os.path.join(BANDX, "openvino_model.bin")
    src_xml = os.path.join(SRC, "openvino_model.xml")
    xml = os.path.join(BANDX, XML_NAME)
    if not os.path.exists(binp):
        sys.exit(f"FAIL: {binp} missing (copy the export .bin into {BANDX} first)")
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

    # (b) the three Result layers, replicating the export's own Result
    # form exactly (rt_info fused_names + the FP32 input port)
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
    for name, lid, port, dims in EXPOSURES:
        rid = NEXT_ID + EXPOSURES.index((name, lid, port, dims))
        if patched.count(f'to-layer="{rid}"') != 1:
            sys.exit(f"FAIL: result {rid} edge missing")
    n_results = patched.count('type="Result"')
    if n_results != 23 + len(EXPOSURES):
        sys.exit(f"FAIL: {n_results} Result layers (want 23 main + {len(EXPOSURES)} bandx)")

    print(f"patched {xml} (variant {XML_NAME})")
    print(
        f"  +{len(EXPOSURES)} Result layers (ids {NEXT_ID}..{NEXT_ID + len(EXPOSURES) - 1}), "
        f"+{len(EXPOSURES)} edges; {n_results} Results total"
    )
    print(f"  .bin untouched: {sha256(binp)}")
    print(f"  patched xml sha256: {sha256(xml)}")


if __name__ == "__main__":
    main()
