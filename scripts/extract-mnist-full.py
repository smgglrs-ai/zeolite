#!/usr/bin/env python3
"""Extracts the COMPLETE mnist-12 graph — the conv trunk (conv1 -> Relu
-> pool1 -> conv2 -> Relu -> pool2) PLUS the classifier head (Reshape ->
MatMul -> Add) — into a standalone fixture the zeolite compiler accepts,
REAL trained weights byte-exact.

The head analysis (stage11-head): Pooling160_Output_0 [1,16,4,4] is
reshaped flat [1,256], multiplied by Parameter193 (reshaped [256,10],
source layout [16,4,4,10] — the SAME C-order flatten as the pool output,
so W[k][j] with k = c*16+h*4+w) and biased by Parameter194 [1,10]. A
single ~5-KMAC GEMV — trivially fast on the host; the NCE-MatMul is a
different MPE mode class, deliberately deferred. The CPU-head hybrid is
the sanctioned design (the NPU computes the trunk; the host applies the
head).

Transformations, each legal and documented:
  1. f16 graph declaration — all weights stay f32, byte-exact; the
     compiler's single RNE f16 conversion (weights table, head weights)
     is the only rounding.
  2. Add-bias folding for the convs (the standard fusion).
  3. C_in zero-pad 1->4 (conv1) and C_out/C_in zero-pad 8->16 across
     pool1 (numerically exact — zero channels contribute nothing).
  4. The head's WEIGHT Reshape (Times212_reshape1, [16,4,4,10] ->
     [256,10]) is folded into the initializer declaration: a pure
     metadata op on a constant. The DATA Reshape ([1,16,4,4] -> [1,256])
     is kept as a node — the front-end's head contract.
  5. The head bias Parameter194 [1,10] is re-declared [10].

Usage:
    python3 scripts/extract-mnist-full.py <model.onnx> <out.onnx>

Pure-stdlib lenient protobuf decoding + the same wire-format builders
as extract-conv-trunk.py (no `onnx` package).
"""

import struct
import sys


# --- lenient wire-format decoding (as extract-conv-trunk.py) ------------------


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


def parse_tensor_full(b):
    t = {"dims": [], "dt": None, "raw": None, "floats": None, "name": ""}
    for f, wt, v in fields(b):
        if f == 1:
            t["dims"].append(v)
        elif f == 2:
            t["dt"] = v
        elif f == 4:
            vals = (
                [struct.unpack("<f", v)[0]]
                if wt == 5 and len(v) == 4
                else [struct.unpack_from("<f", v, j)[0] for j in range(0, len(v), 4)]
            )
            t["floats"] = (t["floats"] or []) + vals
        elif f == 8:
            t["name"] = v.decode()
        elif f == 9:
            t["raw"] = v
    return t


def parse_node(b):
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
            n["attrs"].append(v)
    return n


def parse_value_info(b):
    vi = {"name": "", "dims": None, "dt": None}
    for f, wt, v in fields(b):
        if f == 1:
            vi["name"] = v.decode()
        elif f == 2:
            for f2, wt2, v2 in fields(v):
                if f2 == 1:
                    for f3, wt3, v3 in fields(v2):
                        if f3 == 1:
                            vi["dt"] = v3
                        elif f3 == 2:
                            dims = []
                            for f4, wt4, v4 in fields(v3):
                                if f4 == 1:
                                    d = None
                                    if wt4 == 0:
                                        d = v4
                                    else:
                                        for f5, wt5, v5 in fields(v4):
                                            if f5 == 1 and wt5 == 0:
                                                d = v5
                                    dims.append(d)
                                elif f4 == 2:
                                    dims.append(None)
                            vi["dims"] = dims
    return vi


def parse_model(b):
    m = {"nodes": [], "inits": {}, "inputs": [], "outputs": []}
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
    return m


def tensor_f32_bytes(t):
    if t["raw"] is not None:
        assert t["dt"] == 1, "f32 raw_data only"
        return t["raw"]
    assert t["dt"] == 1 and t["floats"], "expected float_data"
    return b"".join(struct.pack("<f", v) for v in t["floats"])


# --- wire-format builders (as gen-onnx-fixtures.py) --------------------------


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
    return b"".join(field_bytes(1, dim(d)) for d in dims)


def tensor_type(elem: int, dims) -> bytes:
    return field_varint(1, elem) + field_bytes(2, shape(dims))


def value_info(name: str, elem: int, dims) -> bytes:
    return field_str(1, name) + field_bytes(2, field_bytes(1, tensor_type(elem, dims)))


def tensor_raw(name: str, elem: int, dims, raw: bytes) -> bytes:
    return (
        b"".join(dim(d) for d in dims)
        + field_varint(2, elem)
        + field_str(8, name)
        + field_bytes(9, raw)
    )


def attr_ints(name: str, vals) -> bytes:
    return (
        field_str(1, name)
        + field_varint(20, 7)
        + field_bytes(8, b"".join(varint(v) for v in vals))
    )


def attr_str(name: str, s: str) -> bytes:
    return field_str(1, name) + field_varint(20, 3) + field_str(4, s)


def node(name: str, op: str, inputs, outputs, attrs=()) -> bytes:
    return (
        b"".join(field_str(1, i) for i in inputs)
        + b"".join(field_str(2, o) for o in outputs)
        + field_str(3, name)
        + field_str(4, op)
        + b"".join(field_bytes(5, a) for a in attrs)
    )


def graph(name: str, nodes, inputs, outputs, initializers=()) -> bytes:
    return (
        b"".join(field_bytes(1, n) for n in nodes)
        + field_str(2, name)
        + b"".join(field_bytes(5, t) for t in initializers)
        + b"".join(field_bytes(11, i) for i in inputs)
        + b"".join(field_bytes(12, o) for o in outputs)
    )


def model(g: bytes, ir_version: int = 8, opset_version: int = 13) -> bytes:
    opset = field_bytes(8, field_str(1, "") + field_varint(2, opset_version))
    return field_varint(1, ir_version) + opset + field_bytes(7, g)


# --- extraction ---------------------------------------------------------------


def pad_weights(wbytes, out_c, in_c, kh, kw, new_out, new_in):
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


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: extract-mnist-full.py <model.onnx> <out.onnx>")
    src, dst = sys.argv[1], sys.argv[2]
    g = parse_model(open(src, "rb").read())

    convs = [n for n in g["nodes"] if n["op"] == "Conv"]
    if len(convs) != 2:
        sys.exit(f"{src}: expected the 2-conv MNIST graph, found {len(convs)} Conv nodes")
    c1, c2 = convs[0], convs[1]
    w1 = g["inits"][c1["inputs"][1]]
    w2 = g["inits"][c2["inputs"][1]]
    if w1["dt"] != 1 or w2["dt"] != 1:
        sys.exit("f32 source weights only")
    o1, i1, kh1, kw1 = w1["dims"]
    o2, i2, kh2, kw2 = w2["dims"]
    if (o1, i1, kh1, kw1) != (8, 1, 5, 5) or (o2, i2, kh2, kw2) != (16, 8, 5, 5):
        sys.exit(f"unexpected MNIST geometry: conv1 {w1['dims']}, conv2 {w2['dims']}")

    def fold_bias(conv):
        if len(conv["inputs"]) >= 3:
            return tensor_f32_bytes(g["inits"][conv["inputs"][2]])
        out = conv["outputs"][0]
        for n in g["nodes"]:
            if n["op"] == "Add" and n["inputs"] and n["inputs"][0] == out:
                return tensor_f32_bytes(g["inits"][n["inputs"][1]])
        return None

    b1 = fold_bias(c1)
    b2 = fold_bias(c2)

    # The head: MatMul weights Parameter193 [16,4,4,10] (the reshape
    # [256,10] is the same C-order flatten), bias Parameter194 [1,10].
    hw = g["inits"].get("Parameter193")
    hb = g["inits"].get("Parameter194")
    if hw is None or hb is None:
        sys.exit("head initializers Parameter193/Parameter194 not found")
    if hw["dims"] != [16, 4, 4, 10] or hb["dims"] != [1, 10]:
        sys.exit(f"unexpected head geometry: {hw['dims']}, {hb['dims']}")
    hw_b = tensor_f32_bytes(hw)
    hb_b = tensor_f32_bytes(hb)

    # Channel pads: conv1 C_in 1->4, pool1-side 8->16 (numerically exact).
    pi1, po1, pi2 = 4, 16, 16
    w1b = pad_weights(tensor_f32_bytes(w1), o1, i1, kh1, kw1, po1, pi1)
    w2b = pad_weights(tensor_f32_bytes(w2), o2, i2, kh2, kw2, o2, pi2)
    if b1 is not None:
        b1 = b1 + b"\x00" * (4 * (po1 - o1))

    src_in = next((v for v in g["inputs"] if v["name"] == c1["inputs"][0]), None)
    if src_in is None or src_in["dims"] != [1, 1, 28, 28]:
        sys.exit("no [1,1,28,28] input for conv1")
    c, h, wd = pi1, 28, 28

    # SAME_UPPER 5x5 s1 on 28x28: out 28x28; pool1 2x2 s2 -> 14x14;
    # conv2 SAME_UPPER 5x5 s1 -> 14x14; pool2 3x3 s3 -> 4x4.
    oh1 = ow1 = 28
    ph = pw = 14
    oh2 = ow2 = 14
    qh = qw = 4
    flat = 16 * 4 * 4
    if flat != 256:
        sys.exit("flat head input is not 256")

    c1_attrs = [
        attr_ints("pads", [0, 0, 0, 0]),
        attr_ints("strides", [1, 1]),
        attr_ints("dilations", [1, 1]),
        attr_str("auto_pad", "SAME_UPPER"),
    ]
    c2_attrs = [
        attr_ints("pads", [0, 0, 0, 0]),
        attr_ints("strides", [1, 1]),
        attr_ints("dilations", [1, 1]),
        attr_str("auto_pad", "SAME_UPPER"),
    ]
    pool1_attrs = (
        attr_ints("kernel_shape", [2, 2]),
        attr_ints("strides", [2, 2]),
        attr_ints("pads", [0, 0, 0, 0]),
    )
    pool2_attrs = (
        attr_ints("kernel_shape", [3, 3]),
        attr_ints("strides", [3, 3]),
        attr_ints("pads", [0, 0, 0, 0]),
    )

    nodes = [
        node("Conv_0", "Conv", ["input", "conv1.weight", "conv1.bias"], ["conv1_out"], c1_attrs),
        node("Conv_0_relu", "Relu", ["conv1_out"], ["relu1_out"]),
        node("Pool_0", "MaxPool", ["relu1_out"], ["pool1_out"], pool1_attrs),
        node("Conv_1", "Conv", ["pool1_out", "conv2.weight", "conv2.bias"], ["conv2_out"], c2_attrs),
        node("Conv_1_relu", "Relu", ["conv2_out"], ["relu2_out"]),
        node("Pool_1", "MaxPool", ["relu2_out"], ["pool2_out"], pool2_attrs),
        node(
            "Head_reshape",
            "Reshape",
            ["pool2_out", "head.shape"],
            ["head_flat"],
        ),
        node("Head_matmul", "MatMul", ["head_flat", "head.weight"], ["head_mm"]),
        node("Head_add", "Add", ["head_mm", "head.bias"], ["output"]),
    ]
    inits = [
        tensor_raw("conv1.weight", 1, [po1, pi1, kh1, kw1], w1b),
        tensor_raw("conv2.weight", 1, [o2, pi2, kh2, kw2], w2b),
        tensor_raw("conv1.bias", 1, [po1], b1),
        tensor_raw("conv2.bias", 1, [o2], b2),
        # The head weights: [256, 10] — the source weight-Reshape folded
        # into the declaration (a metadata op on a constant).
        tensor_raw("head.weight", 1, [flat, 10], hw_b),
        tensor_raw("head.bias", 1, [10], hb_b),
        # The data Reshape's shape constant, i64 raw (8 B/element).
        tensor_raw("head.shape", 7, [2], struct.pack("<qq", 1, flat)),
    ]
    gg = graph(
        "mnist-full",
        nodes,
        [value_info("input", 10, [1, c, h, wd])],
        [value_info("output", 10, [1, 10])],
        inits,
    )
    data = model(gg)
    with open(dst, "wb") as f:
        f.write(data)
    print(
        f"{dst}: {len(data)} bytes — input [1,{c},{h},{wd}] f16 -> "
        f"Conv({pi1}->{po1}, {kh1}x{kw1}) -> Relu -> MaxPool 2x2 s2 -> "
        f"Conv({pi2}->{o2}, {kh2}x{kw2}) -> Relu -> MaxPool 3x3 s3 -> "
        f"Reshape -> MatMul({flat}x10) -> Add -> [1,10]"
    )


if __name__ == "__main__":
    main()
