#!/usr/bin/env python3
"""Extracts a single Conv (with its real, trained weights) from a
downloaded ONNX model into a standalone fixture the zeolite compiler
accepts TODAY — weight-preserving: the f32 weight/bias payloads are
copied BYTE-EXACT from the source model.

What it does (and why each transformation is legal):

1. Picks the Nth Conv node (default: the first).
2. Folds a following constant `Add` into the conv's B input as bias —
   the same fusion the npu_compiler performs (IE.ConvolutionOp bias
   folding into the KG weight table, nce_sparsity.cpp getWeightsTable).
   The ONNX zoo's MNIST carries the conv bias as a separate Add.
3. Declares the graph input/output as FLOAT16 — the NCE compute path is
   f16 (compile.rs envelope constraint 1). Weights stay f32: the
   compiler takes f32 weights with a single RNE f16 conversion at table
   build, so no precision decision is made here.
4. Optionally crops the input spatial dims (--crop H W, default none):
   today's envelope has no output tiling (max 16x16), and real models
   have larger feature maps. A crop keeps the REAL weights while
   shrinking the activation window — documented in docs/real-models.md.

Usage:
    python3 scripts/extract-conv.py <model.onnx> <out.onnx> [--crop H W] [--conv-index N]

Pure-stdlib lenient protobuf decoding (no `onnx` package), the same
wire-format builders as scripts/gen-onnx-fixtures.py.
"""

import argparse
import struct
import sys


# --- lenient wire-format decoding --------------------------------------------


def rd_varint(b, i):
    r = 0
    s = 0
    while True:
        x = b[i]
        i += 1
        r |= (x & 0x7F) << s
        if not (x & 0x80):
            return r, i
        s += 7


def fields(b):
    i = 0
    while i < len(b):
        key, i = rd_varint(b, i)
        f, wt = key >> 3, key & 7
        if wt == 0:
            v, i = rd_varint(b, i)
            yield f, wt, v
        elif wt == 1:
            v = b[i : i + 8]
            i += 8
            yield f, wt, v
        elif wt == 2:
            n, i = rd_varint(b, i)
            yield f, wt, b[i : i + n]
            i += n
        elif wt == 5:
            v = b[i : i + 4]
            i += 4
            yield f, wt, v
        else:
            raise ValueError(f"unsupported wire type {wt} at byte {i}")


def parse_node(b):
    name = ""
    op = ""
    ins, outs, attrs = [], [], []
    for f, wt, v in fields(b):
        if f == 1:
            ins.append(v.decode("utf8"))
        elif f == 2:
            outs.append(v.decode("utf8"))
        elif f == 3:
            name = v.decode("utf8")
        elif f == 4:
            op = v.decode("utf8")
        elif f == 5:
            attrs.append(parse_attr(v))
    return {"name": name, "op": op, "inputs": ins, "outputs": outs, "attrs": attrs}


def parse_attr(b):
    name = ""
    t = 0
    i = 0
    s = None
    ints = []
    for f, wt, v in fields(b):
        if f == 1:
            name = v.decode("utf8")
        elif f == 20:
            t = v
        elif f == 3:
            i = v
        elif f == 4:
            s = v
        elif f == 8:
            if wt == 2:
                j = 0
                while j < len(v):
                    x, j = rd_varint(v, j)
                    ints.append(x)
            else:
                ints.append(v)
    return {"name": name, "type": t, "i": i, "s": s, "ints": ints}


def parse_tensor(b):
    name = ""
    dt = 0
    dims = []
    raw = None
    floats = []
    for f, wt, v in fields(b):
        if f == 1:
            if wt == 2:
                j = 0
                while j < len(v):
                    x, j = rd_varint(v, j)
                    dims.append(x)
            else:
                dims.append(v)
        elif f == 2:
            dt = v
        elif f == 4:
            if wt == 2:  # packed floats
                for j in range(0, len(v), 4):
                    floats.append(struct.unpack("<f", v[j : j + 4])[0])
            else:
                floats.append(struct.unpack("<f", v)[0])
        elif f == 8:
            name = v.decode("utf8")
        elif f == 9:
            raw = v
    return {"name": name, "dt": dt, "dims": dims, "raw": raw, "floats": floats}


def parse_graph(b):
    g = {"name": "", "nodes": [], "inits": {}, "inputs": [], "outputs": []}
    for f, wt, v in fields(b):
        if f == 1:
            g["nodes"].append(parse_node(v))
        elif f == 2:
            g["name"] = v.decode("utf8")
        elif f == 5:
            t = parse_tensor(v)
            g["inits"][t["name"]] = t
        elif f == 11:
            g["inputs"].append(parse_vi(v))
        elif f == 12:
            g["outputs"].append(parse_vi(v))
    return g


def parse_vi(b):
    name = ""
    et = 0
    dims = []
    for f, wt, v in fields(b):
        if f == 1:
            name = v.decode("utf8")
        elif f == 2:
            for f2, wt2, v2 in fields(v):
                if f2 == 1:
                    for f3, wt3, v3 in fields(v2):
                        if f3 == 1:
                            et = v3
                        elif f3 == 2:
                            for f4, wt4, v4 in fields(v3):
                                if f4 == 1:
                                    for f5, wt5, v5 in fields(v4):
                                        if f5 == 1:
                                            dims.append(v5)
                                        else:
                                            dims.append(None)
                                elif f4 == 2:
                                    dims.append(None)
    return {"name": name, "et": et, "dims": dims}


def parse_model(b):
    for f, wt, v in fields(b):
        if f == 7:
            return parse_graph(v)
    raise ValueError("no graph in model")


# --- wire-format encoding (same as scripts/gen-onnx-fixtures.py) --------------


def varint(n):
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n == 0:
            out.append(b)
            return bytes(out)
        out.append(b | 0x80)


def tag(field, wire_type):
    return varint((field << 3) | wire_type)


def field_varint(field, v):
    return tag(field, 0) + varint(v)


def field_bytes(field, payload):
    return tag(field, 2) + varint(len(payload)) + payload


def field_str(field, s):
    return field_bytes(field, s.encode())


def packed_varints(field, vals):
    return field_bytes(field, b"".join(varint(v) for v in vals))


def value_info(name, elem, dims):
    shape = b"".join(field_bytes(1, field_varint(1, d)) for d in dims)
    tt = field_varint(1, elem) + field_bytes(2, shape)
    return field_str(1, name) + field_bytes(2, field_bytes(1, tt))


def tensor_raw(name, elem, dims, raw):
    return packed_varints(1, dims) + field_varint(2, elem) + field_str(8, name) + field_bytes(9, raw)


def attr_ints(name, vals):
    return field_str(1, name) + field_varint(20, 7) + packed_varints(8, vals)


def attr_int(name, v):
    return field_str(1, name) + field_varint(20, 2) + field_varint(3, v)


def attr_str(name, v):
    return field_str(1, name) + field_varint(20, 3) + field_str(4, v)


def node(name, op, inputs, outputs, attrs=()):
    b = b"".join(field_str(1, i) for i in inputs)
    b += b"".join(field_str(2, o) for o in outputs)
    b += field_str(3, name)
    b += field_str(4, op)
    b += b"".join(field_bytes(5, a) for a in attrs)
    return b


def model(nodes, inputs, outputs, inits):
    g = (
        b"".join(field_bytes(1, n) for n in nodes)
        + field_str(2, "extracted")
        + b"".join(field_bytes(5, t) for t in inits)
        + b"".join(field_bytes(11, i) for i in inputs)
        + b"".join(field_bytes(12, o) for o in outputs)
    )
    opset = field_str(1, "") + field_varint(2, 13)
    return field_varint(1, 8) + field_bytes(7, g) + field_bytes(8, opset)


# --- extraction ---------------------------------------------------------------

FLOAT, FLOAT16 = 1, 10


def tensor_f32_bytes(t):
    """The f32 payload of an initializer, byte-exact."""
    if t["raw"] is not None:
        assert t["dt"] == FLOAT, f"{t['name']}: expected f32 raw_data"
        return t["raw"]
    assert t["dt"] == FLOAT and t["floats"], f"{t['name']}: expected float_data"
    return b"".join(struct.pack("<f", v) for v in t["floats"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--crop", nargs=2, type=int, metavar=("H", "W"), default=None)
    ap.add_argument("--conv-index", type=int, default=0)
    ap.add_argument(
        "--relu",
        action="store_true",
        help="keep the conv's following Relu as a second node (Conv -> Relu) — "
        "the compiler folds it into the conv as a PPE post-op "
        "(attributizePostOp; docs/real-models.md §5)",
    )
    ap.add_argument(
        "--pad-channels",
        type=int,
        default=None,
        metavar="N",
        help="zero-pad C_in up to N channels (numerically identical: zero "
        "input channels with zero weights contribute nothing). Needed "
        "because only C_in=4 is hardware-proven on the cm-compressed "
        "path — C_in 1..3 mismatch (probed 2026-11-27, docs/real-models.md).",
    )
    ap.add_argument(
        "--pad-out-channels",
        type=int,
        default=None,
        metavar="N",
        help="zero-pad C_out up to N channels (numerically identical). "
        "Needed when the conv feeds a MaxPool: pooled intermediates must "
        "be a multiple of 16 for the NCE z-line chaining contract.",
    )
    ap.add_argument(
        "--maxpool",
        nargs=4,
        type=int,
        default=None,
        metavar=("KH", "KW", "SH", "SW"),
        help="keep the pool following the conv (through its Relu, if any) "
        "as a MaxPool node — the native NCETaskType::MAXPOOL DPU task. "
        "The pool must be unpadded (the IDU zero-pad wins the max "
        "against negative data — the npu_compiler's own workaround is a "
        "slice+concat, not compiled here).",
    )
    args = ap.parse_args()

    g = parse_model(open(args.src, "rb").read())
    convs = [n for n in g["nodes"] if n["op"] == "Conv"]
    if not convs:
        sys.exit(f"{args.src}: no Conv node")
    conv = convs[args.conv_index]
    name = conv["name"] or f"Conv[{args.conv_index}]"

    w = g["inits"].get(conv["inputs"][1])
    if w is None:
        sys.exit(f"{name}: weight '{conv['inputs'][1]}' is not an initializer")
    if w["dt"] != FLOAT:
        sys.exit(f"{name}: weight element type {w['dt']} (only f32 sources supported)")
    out_c, in_c, kh, kw = w["dims"]
    wbytes = tensor_f32_bytes(w)
    assert len(wbytes) == out_c * in_c * kh * kw * 4, "weight payload size mismatch"

    # Zero-pad the input-channel dimension (OIYX: channel is dim 1).
    in_c_real = in_c
    if args.pad_channels is not None:
        if args.pad_channels < in_c:
            sys.exit(f"--pad-channels {args.pad_channels} < C_in {in_c}")
        padded = args.pad_channels
        if padded > in_c:
            elem = struct.Struct("<f")
            rows = [wbytes[j * 4 : j * 4 + 4] for j in range(len(wbytes) // 4)]
            newrows = []
            for o in range(out_c):
                for i in range(padded):
                    for ky in range(kh):
                        for kx in range(kw):
                            src = ((o * in_c + i) * kh + ky) * kw + kx if i < in_c else None
                            newrows.append(rows[src] if src is not None else elem.pack(0.0))
            wbytes = b"".join(newrows)
            in_c = padded

    # Bias: the conv's 3rd input, or a following constant Add folded in.
    bias_bytes, bias_note = None, "none"
    relu_follows = False
    if len(conv["inputs"]) >= 3:
        b = g["inits"][conv["inputs"][2]]
        bias_bytes = tensor_f32_bytes(b)
        assert len(bias_bytes) == out_c * 4
        bias_note = f"conv bias '{b['name']}'"
    else:
        out = conv["outputs"][0]
        for n in g["nodes"]:
            if n["op"] == "Add" and n["inputs"] and n["inputs"][0] == out:
                addend = g["inits"].get(n["inputs"][1])
                if addend is None:
                    sys.exit(
                        f"{name}: following Add '{n['name']}' addend is not a "
                        f"constant — cannot fold as bias"
                    )
                b = tensor_f32_bytes(addend)
                # [out_c], [out_c,1,1] ... — same element count folds.
                if len(b) != out_c * 4:
                    sys.exit(
                        f"{name}: following Add '{n['name']}' addend has "
                        f"{len(b)//4} elements, expected {out_c} — cannot fold as bias"
                    )
                bias_bytes = b
                bias_note = f"Add '{n['name']}' folded as bias"
                out = n["outputs"][0]
                break
        # The --relu emission must mirror the source: a Relu has to
        # actually follow the conv (through the folded Add) in the model.
        relu_follows = any(
            n["op"] == "Relu" and n["inputs"] and n["inputs"][0] == out
            for n in g["nodes"]
        )
    if args.relu and not relu_follows:
        sys.exit(
            f"{name}: --relu given but no Relu follows the conv in the source "
            f"model — the extraction never invents activations"
        )

    # Zero-pad the output-channel dimension (OIYX: channel is dim 0).
    out_c_real = out_c
    if args.pad_out_channels is not None:
        if args.pad_out_channels < out_c:
            sys.exit(f"--pad-out-channels {args.pad_out_channels} < C_out {out_c}")
        padded = args.pad_out_channels
        if padded > out_c:
            elem = struct.Struct("<f")
            rows = [wbytes[j * 4 : j * 4 + 4] for j in range(len(wbytes) // 4)]
            newrows = []
            for o in range(padded):
                for i in range(in_c):
                    for ky in range(kh):
                        for kx in range(kw):
                            src = ((o * in_c + i) * kh + ky) * kw + kx if o < out_c else None
                            newrows.append(rows[src] if src is not None else elem.pack(0.0))
            wbytes = b"".join(newrows)
            out_c = padded
        if bias_bytes is not None and len(bias_bytes) == out_c_real * 4:
            bias_bytes = bias_bytes + b"\x00" * (4 * (out_c - out_c_real))
        # A --maxpool extraction requires the pool's channels to be a
        # multiple of 16 (the z-line chaining contract).
        if args.maxpool is not None and out_c % 16 != 0:
            sys.exit(
                f"--maxpool with C_out {out_c}: pooled intermediates must be a "
                f"multiple of 16 — use --pad-out-channels"
            )

    # Input dims: from the source model's value info, optionally cropped.
    src_in = next((v for v in g["inputs"] if v["name"] == conv["inputs"][0]), None)
    if src_in is None or any(d is None for d in src_in["dims"]) or len(src_in["dims"]) != 4:
        sys.exit(f"{name}: no static NCHW shape for input '{conv['inputs'][0]}'")
    n, c, h, wd = src_in["dims"]
    if args.crop:
        h, wd = args.crop
    if in_c != in_c_real:
        c = in_c  # the declared input carries the zero-padded channel count
    if n != 1:
        sys.exit(f"{name}: batch {n} (single-batch only)")

    # Output dims from the conv attributes (auto_pad resolved the same
    # way the front-end's infer.rs does).
    def attr(name_):
        for a in conv["attrs"]:
            if a["name"] == name_:
                return a
        return None

    strides = attr("strides")["ints"] if attr("strides") else [1, 1]
    dilations = attr("dilations")["ints"] if attr("dilations") else [1, 1]
    pads = attr("pads")["ints"] if attr("pads") else [0, 0, 0, 0]
    auto_pad_attr = attr("auto_pad")
    auto_pad = auto_pad_attr["s"].decode() if auto_pad_attr and auto_pad_attr["s"] else "NOTSET"

    # The emitted fixture keeps auto_pad verbatim — the strict front-end
    # (infer::effective_pads) resolves it, so this script never
    # re-implements pad math. Only the OUTPUT ValueInfo extent is
    # computed here (the compiler cross-checks it).
    def out_extent(extent, k, s, d, pt, pb):
        k_eff = (k - 1) * d + 1
        return (extent + pt + pb - k_eff) // s + 1

    if auto_pad in ("SAME_UPPER", "SAME_LOWER"):
        out_h = (h + strides[0] - 1) // strides[0]
        out_w = (wd + strides[1] - 1) // strides[1]
    elif auto_pad == "VALID":
        out_h = out_extent(h, kh, strides[0], dilations[0], 0, 0)
        out_w = out_extent(wd, kw, strides[1], dilations[1], 0, 0)
    else:
        out_h = out_extent(h, kh, strides[0], dilations[0], pads[0], pads[2])
        out_w = out_extent(wd, kw, strides[1], dilations[1], pads[1], pads[3])

    if args.maxpool is not None:
        kh_, kw_, sh_, sw_ = args.maxpool
        if out_h < kh_ or out_w < kw_:
            sys.exit(f"--maxpool {kh_}x{kw_} does not fit the {out_h}x{out_w} output")
        out_h = (out_h - kh_) // sh_ + 1
        out_w = (out_w - kw_) // sw_ + 1

    attrs = [
        attr_ints("pads", pads),
        attr_ints("strides", strides),
        attr_ints("dilations", dilations),
        attr_int("group", attr("group")["i"] if attr("group") else 1),
        attr_str("auto_pad", auto_pad),
    ]

    conv_inputs = ["input", "conv.weight"] + (["conv.bias"] if bias_bytes else [])
    if args.relu or args.maxpool:
        nodes = [node("Conv", "Conv", conv_inputs, ["conv_out"], attrs)]
        cur = "conv_out"
        if args.relu:
            # Conv -> Relu (the front-end folds it into the conv's PPE).
            nxt = "pool_out" if args.maxpool else "output"
            nodes.append(node("Relu", "Relu", [cur], [nxt]))
            cur = nxt
        if args.maxpool is not None:
            kh_, kw_, sh_, sw_ = args.maxpool
            pool_attrs = (
                attr_ints("kernel_shape", [kh_, kw_]),
                attr_ints("strides", [sh_, sw_]),
                attr_ints("pads", [0, 0, 0, 0]),
                attr_int("ceil_mode", 0),
            )
            nodes.append(node("MaxPool", "MaxPool", [cur], ["output"], pool_attrs))
    else:
        nodes = [node("Conv", "Conv", conv_inputs, ["output"], attrs)]
    inits = [tensor_raw("conv.weight", FLOAT, [out_c, in_c, kh, kw], wbytes)]
    if bias_bytes:
        inits.append(tensor_raw("conv.bias", FLOAT, [out_c], bias_bytes))
    blob = model(
        nodes,
        [value_info("input", FLOAT16, [1, in_c, h, wd])],
        [value_info("output", FLOAT16, [1, out_c, out_h, out_w])],
        inits,
    )
    with open(args.dst, "wb") as f:
        f.write(blob)
    print(
        f"{args.dst}: {len(blob)} bytes — Conv {in_c}->{out_c}ch k{kh}x{kw} "
        f"s{strides[0]}x{strides[1]} pads {pads}, input [1,{in_c},{h},{wd}] -> "
        f"output [1,{out_c},{out_h},{out_w}] f16, bias: {bias_note}; "
        f"weights byte-exact from '{w['name']}' ({len(wbytes)} B f32"
        + (
            f", C_in zero-padded {in_c_real}->{in_c})"
            if in_c != in_c_real
            else ")"
        )
        + ("; followed by Relu (fused as a PPE post-op)" if args.relu else "")
    )


if __name__ == "__main__":
    main()
