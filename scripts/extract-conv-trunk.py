#!/usr/bin/env python3
"""Extracts a two-conv TRUNK — conv1 (+ folded bias + Relu + MaxPool)
followed by conv2 (+ folded bias + Relu) — from a downloaded ONNX model
into a standalone fixture the zeolite compiler accepts, REAL trained
weights byte-exact.

The MNIST conv trunk (real-models.md §5-6): Conv -> Relu -> MaxPool ->
Conv -> Relu. Channel zero-padding makes every intermediate a multiple
of 16 (the NCE z-line chaining contract): conv1's C_in 1->4 and C_out
8->16, conv2's C_in 8->16 (numerically identical — zero input channels
with zero weights contribute nothing; conv2's extra input channels read
the zero pad conv1's ODU lines carry above its real 8 outputs).

Usage:
    python3 scripts/extract-conv-trunk.py <model.onnx> <out.onnx> \
        --crop H W [--pad-in1 N] [--pad-out1 N] [--pad-in2 N]

Pure-stdlib lenient protobuf decoding + the same wire-format builders
as scripts/gen-onnx-fixtures.py (no `onnx` package).
"""

import argparse
import os
import struct
import sys


# --- lenient wire-format decoding (as extract-conv.py) ----------------------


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
            v = b[i : i + n]
            i += n
            yield f, wt, v
        elif wt == 5:
            v = b[i : i + 4]
            i += 4
            yield f, wt, v
        else:
            raise ValueError(f"wire type {wt}")


def parse_tensor(b):
    """TensorProto: dims (1), data_type (2), float_data (4), raw_data (9)."""
    t = {"dims": [], "dt": None, "raw": None, "floats": None}
    for f, wt, v in fields(b):
        if f == 1:
            t["dims"].append(v)
        elif f == 2:
            t["dt"] = v
        elif f == 4:
            vals = (
                [struct.unpack("<f", v)[0]] if wt == 5 and len(v) == 4
                else [struct.unpack_from("<f", v, j)[0] for j in range(0, len(v), 4)]
            )
            t["floats"] = (t["floats"] or []) + vals
        elif f == 9:
            t["raw"] = v
    return t


def parse_node(b):
    """NodeProto: input (1), output (2), name (3), op_type (4),
    attribute (5)."""
    n = {"inputs": [], "outputs": [], "name": "", "op": "", "attrs": []}
    for f, wt, v in fields(b):
        if f == 1:
            n["inputs"].append(v.decode())
        elif f == 2:
            n["outputs"].append(v.decode())
        elif f == 3:
            n["name"] = v.decode()
        elif f == 4:
            n["op"] = v.decode()
        elif f == 5:
            n["attrs"].append(parse_attr(v))
    return n


def parse_attr(b):
    """AttributeProto: name (1), i (3), f (2), s (4), ints (8) — ints may
    arrive packed (wire type 2) or as repeated bare varints (CNTK style)."""
    a = {"name": "", "i": None, "f": None, "s": None, "ints": None}
    for f, wt, v in fields(b):
        if f == 1:
            a["name"] = v.decode()
        elif f == 2:
            a["f"] = struct.unpack("<f", v)[0]
        elif f == 3:
            a["i"] = v
        elif f == 4:
            a["s"] = v
        elif f == 8:
            if wt == 2:
                ints = []
                for _, _, iv in fields(v):
                    ints.append(iv)
                a["ints"] = (a["ints"] or []) + ints
            else:
                a["ints"] = (a["ints"] or []) + [v]
    return a


def parse_value_info(b):
    """ValueInfoProto: name (1), type (2 -> TensorType: elem_type 1,
    shape 2 -> dims)."""
    vi = {"name": "", "dims": None}
    for f, wt, v in fields(b):
        if f == 1:
            vi["name"] = v.decode()
        elif f == 2:
            # TypeProto: tensor_type (1) -> TensorType{elem_type (1),
            # shape (2) -> dims}.
            for f2, wt2, v2 in fields(v):
                if f2 == 1:
                    for f3, wt3, v3 in fields(v2):
                        if f3 == 1:
                            vi["dt"] = v3
                        elif f3 == 2:
                            dims = []
                            for f4, wt4, v4 in fields(v3):
                                if f4 == 1:
                                    # The dim is either a nested message
                                    # (Dimension{dim_value = 1}) or a bare
                                    # varint (the repo's own wire builders
                                    # emit the latter).
                                    d = None
                                    if wt4 == 0:
                                        d = v4
                                    else:
                                        for f5, wt5, v5 in fields(v4):
                                            if f5 == 1 and wt5 == 0:
                                                d = v5
                                    dims.append(d)
                                elif f4 == 2:
                                    dims.append(None)  # symbolic
                            vi["dims"] = dims
    return vi


def parse_tensor_full(b):
    t = parse_tensor(b)
    t.setdefault("name", "")
    # TensorProto name is field 8
    for f, wt, v in fields(b):
        if f == 8:
            t["name"] = v.decode()
    return t


def parse_model(b):
    """ModelProto: graph (7). GraphProto: node (1), initializer (5),
    input (11), output (12), value_info (13)."""
    m = {"nodes": [], "inits": {}, "inputs": [], "outputs": [], "vis": []}
    for f, wt, v in fields(b):
        if f == 7:
            for f2, wt2, v2 in fields(v):
                if f2 == 1:
                    m["nodes"].append(parse_node(v2))
                elif f2 == 5:
                    t = parse_tensor_full(v2)
                    m["inits"][t["name"]] = t
                elif f2 == 11:
                    m["inputs"].append(parse_value_info(v2))
                elif f2 == 12:
                    m["outputs"].append(parse_value_info(v2))
                elif f2 == 13:
                    m["vis"].append(parse_value_info(v2))
    return m


def tensor_f32_bytes(t):
    """The f32 payload of an initializer, byte-exact (raw_data or
    float_data — CNTK emits the latter)."""
    if t["raw"] is not None:
        assert t["dt"] == 1, "f32 raw_data only"
        return t["raw"]
    assert t["dt"] == 1 and t["floats"], "expected float_data"
    return b"".join(struct.pack("<f", v) for v in t["floats"])


# --- wire-format builders (as gen-onnx-fixtures.py) -------------------------


def varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n == 0:
            out.append(b)
            return bytes(out)
        out.append(b | 0x80)


def tag(field: int, wire_type: int) -> bytes:
    return varint((field << 3) | wire_type)


def field_varint(field: int, v: int) -> bytes:
    return tag(field, 0) + varint(v)


def field_bytes(field: int, payload: bytes) -> bytes:
    return tag(field, 2) + varint(len(payload)) + payload


def field_str(field: int, s: str) -> bytes:
    return field_bytes(field, s.encode())


def dim(v: int) -> bytes:
    return field_varint(1, v)


def shape(dims) -> bytes:
    # TensorShapeProto.dim = 1 (repeated Dimension)
    return b"".join(field_bytes(1, dim(d)) for d in dims)


def tensor_type(elem: int, dims) -> bytes:
    # TypeProto.Tensor { elem_type = 1, shape = 2 }
    return field_varint(1, elem) + field_bytes(2, shape(dims))


def value_info(name: str, elem: int, dims) -> bytes:
    # ValueInfoProto { name = 1, type = 2 }
    # TypeProto { Tensor tensor_type = 1 }
    return field_str(1, name) + field_bytes(2, field_bytes(1, tensor_type(elem, dims)))


def tensor_raw(name: str, elem: int, dims, raw: bytes) -> bytes:
    # TensorProto { dims = 1, data_type = 2, name = 8, raw_data = 9 }
    return (
        b"".join(dim(d) for d in dims)
        + field_varint(2, elem)
        + field_str(8, name)
        + field_bytes(9, raw)
    )


def attr_ints(name: str, vals) -> bytes:
    # AttributeProto { name = 1, type = 20 (INTS=7), ints = 8 }
    return field_str(1, name) + field_varint(20, 7) + field_bytes(8, b"".join(varint(v) for v in vals))


def attr_int(name: str, v: int) -> bytes:
    # AttributeProto { name = 1, type = 20 (INT=2), i = 3 }
    return field_str(1, name) + field_varint(20, 2) + field_varint(3, v)


def attr_str(name: str, s: str) -> bytes:
    # AttributeProto { name = 1, type = 20 (STRING=3), s = 4 }
    return field_str(1, name) + field_varint(20, 3) + field_str(4, s)


def node(name: str, op: str, inputs, outputs, attrs=()) -> bytes:
    # NodeProto { input = 1, output = 2, name = 3, op_type = 4, attribute = 5 }
    return (
        b"".join(field_str(1, i) for i in inputs)
        + b"".join(field_str(2, o) for o in outputs)
        + field_str(3, name)
        + field_str(4, op)
        + b"".join(field_bytes(5, a) for a in attrs)
    )


def graph(name: str, nodes, inputs, outputs, initializers=()) -> bytes:
    # GraphProto { node = 1, name = 2, initializer = 5, input = 11, output = 12 }
    return (
        b"".join(field_bytes(1, n) for n in nodes)
        + field_str(2, name)
        + b"".join(field_bytes(5, t) for t in initializers)
        + b"".join(field_bytes(11, i) for i in inputs)
        + b"".join(field_bytes(12, o) for o in outputs)
    )


def model(g: bytes, ir_version: int = 8, opset_version: int = 13) -> bytes:
    # ModelProto { ir_version = 1, graph = 7, opset_import = 8 }
    opset = field_bytes(8, field_str(1, "") + field_varint(2, opset_version))
    return field_varint(1, ir_version) + opset + field_bytes(7, g)


# --- extraction ---------------------------------------------------------------


def conv_attrs_strided(pads, strides) -> list:
    return [
        attr_ints("pads", pads),
        attr_ints("strides", strides),
        attr_ints("dilations", [1, 1]),
        attr_int("group", 1),
    ]


def pad_weights(wbytes: bytes, out_c: int, in_c: int, kh: int, kw: int,
                new_out: int, new_in: int) -> bytes:
    """Zero-pads an OIYX f32 weight tensor on the channel dims."""
    elem = struct.Struct("<f")
    rows = [wbytes[j * 4 : j * 4 + 4] for j in range(len(wbytes) // 4)]
    out = bytearray()
    for o in range(new_out):
        for i in range(new_in):
            for ky in range(kh):
                for kx in range(kw):
                    if o < out_c and i < in_c:
                        src = ((o * in_c + i) * kh + ky) * kw + kx
                        out += rows[src]
                    else:
                        out += elem.pack(0.0)
    return bytes(out)


def fold_bias(g, conv):
    """The conv's 3rd input, or a following constant Add folded as bias."""
    if len(conv["inputs"]) >= 3:
        b = g["inits"][conv["inputs"][2]]
        return tensor_f32_bytes(b)
    out = conv["outputs"][0]
    for n in g["nodes"]:
        if n["op"] == "Add" and n["inputs"] and n["inputs"][0] == out:
            addend = g["inits"].get(n["inputs"][1])
            if addend is not None:
                return tensor_f32_bytes(addend)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--crop", nargs=2, type=int, metavar=("H", "W"), default=None)
    ap.add_argument("--pad-in1", type=int, default=None, help="zero-pad conv1's C_in up to N")
    ap.add_argument("--pad-out1", type=int, default=None, help="zero-pad conv1's C_out up to N")
    ap.add_argument("--pad-in2", type=int, default=None, help="zero-pad conv2's C_in up to N")
    ap.add_argument(
        "--maxpool2",
        nargs=4,
        type=int,
        default=None,
        metavar=("KH", "KW", "SH", "SW"),
        help="keep the pool following conv2's Relu as a MaxPool node (the "
        "native NCETaskType::MAXPOOL task; MNIST's pool2 is 3x3 s3). "
        "Unpadded windows only.",
    )
    args = ap.parse_args()

    g = parse_model(open(args.src, "rb").read())
    convs = [n for n in g["nodes"] if n["op"] == "Conv"]
    if len(convs) < 2:
        sys.exit(f"{args.src}: needs >= 2 Conv nodes for a trunk extraction")
    c1, c2 = convs[0], convs[1]

    w1 = g["inits"][c1["inputs"][1]]
    w2 = g["inits"][c2["inputs"][1]]
    if w1["dt"] != 1 or w2["dt"] != 1:
        sys.exit("f32 source weights only")
    o1, i1, kh1, kw1 = w1["dims"]
    o2, i2, kh2, kw2 = w2["dims"]
    if o1 != i2:
        sys.exit(f"conv1 C_out {o1} != conv2 C_in {i2} — not a trunk")
    b1 = fold_bias(g, c1)
    b2 = fold_bias(g, c2)

    # The pattern check: c1 -> (Add) -> Relu -> MaxPool -> c2 -> (Add) -> Relu.
    def follows(op, frm):
        for n in g["nodes"]:
            if n["op"] == op and n["inputs"] and n["inputs"][0] == frm:
                return n
        return None

    cur = c1["outputs"][0]
    add1 = follows("Add", cur)
    if add1:
        cur = add1["outputs"][0]
    relu1 = follows("Relu", cur)
    if relu1 is None:
        sys.exit("conv1 has no following Relu — the trunk pattern is Conv->Relu->Pool->Conv->Relu")
    pool = follows("MaxPool", relu1["outputs"][0])
    if pool is None:
        sys.exit("conv1's Relu has no following MaxPool")
    if pool["outputs"][0] != c2["inputs"][0]:
        sys.exit("conv2 does not consume the pool output — not a trunk")
    cur2 = c2["outputs"][0]
    add2 = follows("Add", cur2)
    if add2:
        cur2 = add2["outputs"][0]
    relu2 = follows("Relu", cur2)
    if relu2 is None:
        sys.exit("conv2 has no following Relu")
    pool2 = follows("MaxPool", relu2["outputs"][0])
    if args.maxpool2 is not None and pool2 is None:
        sys.exit("--maxpool2 given but no MaxPool follows conv2's Relu in the source")

    def pool_attr(n, name):
        for a in n["attrs"]:
            if a["name"] == name:
                return a
        return None

    pk = pool_attr(pool, "kernel_shape")["ints"]
    ps = pool_attr(pool, "strides")["ints"] or [1, 1]
    ppads = pool_attr(pool, "pads")["ints"] if pool_attr(pool, "pads") else [0, 0, 0, 0]
    if any(ppads):
        sys.exit("padded MaxPool not supported (the IDU zero-pad wins the max)")

    # Channel pads.
    pi1 = args.pad_in1 if args.pad_in1 is not None else i1
    po1 = args.pad_out1 if args.pad_out1 is not None else o1
    pi2 = args.pad_in2 if args.pad_in2 is not None else i2
    if pi1 < i1 or po1 < o1 or pi2 < i2:
        sys.exit("channel pads must not shrink")
    if po1 % 16 != 0:
        sys.exit(f"conv1 C_out {po1}: pooled intermediates must be a multiple of 16")
    if pi2 != po1:
        sys.exit(f"conv2 C_in {pi2} must equal the pooled channel count {po1}")

    w1b = pad_weights(tensor_f32_bytes(w1), o1, i1, kh1, kw1, po1, pi1)
    w2b = pad_weights(tensor_f32_bytes(w2), o2, i2, kh2, kw2, o2, pi2)
    elem = struct.Struct("<f")
    if b1 is not None:
        b1 = b1 + b"\x00" * (4 * (po1 - o1))

    # Input dims: conv1's source input, cropped.
    src_in = next((v for v in g["inputs"] if v["name"] == c1["inputs"][0]), None)
    if src_in is None or src_in["dims"] is None or len(src_in["dims"]) != 4:
        sys.exit("no static NCHW shape for conv1's input")
    n, c, h, wd = src_in["dims"]
    if n != 1:
        sys.exit("single-batch only")
    if args.crop:
        h, wd = args.crop
    if pi1 != i1:
        c = pi1

    # The convs' auto_pad/pads kept verbatim — the strict front-end
    # (infer::effective_pads) resolves them. Only the OUTPUT extents are
    # computed here for the ValueInfo cross-check.
    def cattr(conv, name):
        for a in conv["attrs"]:
            if a["name"] == name:
                return a
        return None

    def out_extent(extent, k, s, d, pt, pb):
        k_eff = (k - 1) * d + 1
        return (extent + pt + pb - k_eff) // s + 1

    def same_pads(extent, k, s):
        # SAME_UPPER: total pad = (out-1)*s + k - extent
        out = (extent + s - 1) // s
        tot = max(0, (out - 1) * s + k - extent)
        return out, tot // 2, tot - tot // 2

    def conv_out(conv, h, wd):
        kh, kw = conv["_kdims"]
        s = cattr(conv, "strides")["ints"] if cattr(conv, "strides") else [1, 1]
        ap = cattr(conv, "auto_pad")
        ap = ap["s"].decode() if ap and ap.get("s") else "NOTSET"
        pads = cattr(conv, "pads")["ints"] if cattr(conv, "pads") else [0, 0, 0, 0]
        if ap in ("SAME_UPPER", "SAME_LOWER"):
            oh, pt, pb = same_pads(h, kh, s[0])
            ow, pl, pr = same_pads(wd, kw, s[1])
        else:
            oh = out_extent(h, kh, s[0], 1, pads[0], pads[2])
            ow = out_extent(wd, kw, s[1], 1, pads[1], pads[3])
        return oh, ow

    c1["_kdims"] = [kh1, kw1]
    c2["_kdims"] = [kh2, kw2]
    oh1, ow1 = conv_out(c1, h, wd)
    ph = (oh1 - pk[0]) // ps[0] + 1
    pw = (ow1 - pk[1]) // ps[1] + 1
    oh2, ow2 = conv_out(c2, ph, pw)
    if args.maxpool2 is not None:
        qk, qs = args.maxpool2[0:2], args.maxpool2[2:4]
        if pool2 is not None:
            src_qk = pool_attr(pool2, "kernel_shape")["ints"]
            src_qs = pool_attr(pool2, "strides")["ints"] or [1, 1]
            if [int(q) for q in qk] != src_qk or [int(q) for q in qs] != src_qs:
                sys.exit(
                    f"--maxpool2 {qk} s{qs} does not match the source pool2 "
                    f"{src_qk} s{src_qs}"
                )
        if oh2 < qk[0] or ow2 < qk[1]:
            sys.exit(f"--maxpool2 {qk[0]}x{qk[1]} does not fit the {oh2}x{ow2} output")
        oh2 = (oh2 - qk[0]) // qs[0] + 1
        ow2 = (ow2 - qk[1]) // qs[1] + 1

    c1_attrs = conv_attrs_strided(
        (cattr(c1, "pads")["ints"] if cattr(c1, "pads") else [0, 0, 0, 0]),
        (cattr(c1, "strides")["ints"] if cattr(c1, "strides") else [1, 1]),
    ) + [attr_str("auto_pad", (cattr(c1, "auto_pad")["s"].decode() if cattr(c1, "auto_pad") and cattr(c1, "auto_pad").get("s") else "NOTSET"))]
    c2_attrs = conv_attrs_strided(
        (cattr(c2, "pads")["ints"] if cattr(c2, "pads") else [0, 0, 0, 0]),
        (cattr(c2, "strides")["ints"] if cattr(c2, "strides") else [1, 1]),
    ) + [attr_str("auto_pad", (cattr(c2, "auto_pad")["s"].decode() if cattr(c2, "auto_pad") and cattr(c2, "auto_pad").get("s") else "NOTSET"))]
    pool_attrs = (
        attr_ints("kernel_shape", pk),
        attr_ints("strides", ps),
        attr_ints("pads", ppads),
        attr_int("ceil_mode", 0),
    )

    c1_in = ["input", "conv1.weight"] + (["conv1.bias"] if b1 else [])
    c2_in = ["pool1_out", "conv2.weight"] + (["conv2.bias"] if b2 else [])
    final_out = ["output"]
    pool2_attrs = None
    if args.maxpool2 is not None:
        qk, qs = args.maxpool2[0:2], args.maxpool2[2:4]
        pool2_attrs = (
            attr_ints("kernel_shape", qk),
            attr_ints("strides", qs),
            attr_ints("pads", [0, 0, 0, 0]),
            attr_int("ceil_mode", 0),
        )
    nodes = [
        node("Conv_0", "Conv", c1_in, ["conv1_out"], c1_attrs),
        node("Conv_0_relu", "Relu", ["conv1_out"], ["relu1_out"]),
        node("Pool_0", "MaxPool", ["relu1_out"], ["pool1_out"], pool_attrs),
        node("Conv_1", "Conv", c2_in, ["conv2_out"], c2_attrs),
        node("Conv_1_relu", "Relu", ["conv2_out"], ["relu2_out"]),
    ]
    if pool2_attrs is not None:
        nodes.append(node("Pool_1", "MaxPool", ["relu2_out"], final_out, pool2_attrs))
    else:
        final_out = ["relu2_out"]
        nodes[-1] = node("Conv_1_relu", "Relu", ["conv2_out"], final_out[0:1])
    inits = [
        tensor_raw("conv1.weight", 1, [po1, pi1, kh1, kw1], w1b),
        tensor_raw("conv2.weight", 1, [o2, pi2, kh2, kw2], w2b),
    ]
    if b1:
        inits.append(tensor_raw("conv1.bias", 1, [po1], b1))
    if b2:
        inits.append(tensor_raw("conv2.bias", 1, [o2], b2))
    gg = graph(
        "conv-trunk",
        nodes,
        [value_info("input", 10, [1, c, h, wd])],
        [value_info("output", 10, [1, o2, oh2, ow2])],
        inits,
    )
    data = model(gg)
    with open(args.dst, "wb") as f:
        f.write(data)
    tail = (
        f" -> MaxPool {args.maxpool2[0]}x{args.maxpool2[1]} s{args.maxpool2[2]}x{args.maxpool2[3]}"
        if args.maxpool2 is not None
        else ""
    )
    print(
        f"{args.dst}: {len(data)} bytes — input [1,{c},{h},{wd}] f16 -> "
        f"Conv({pi1}->{po1}, {kh1}x{kw1}) -> Relu -> MaxPool {pk[0]}x{pk[1]} "
        f"s{ps[0]}x{ps[1]} -> Conv({pi2}->{o2}, {kh2}x{kw2}) -> Relu{tail} -> "
        f"[1,{o2},{oh2},{ow2}]"
    )


if __name__ == "__main__":
    main()
