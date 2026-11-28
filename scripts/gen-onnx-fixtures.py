#!/usr/bin/env python3
"""Generates the ONNX test fixtures under src/onnx/testdata/ with a
hand-rolled protobuf wire-format encoder — no dependencies (the repo has
a zero-external-crate discipline; the python `onnx` package is not
assumed either). Field numbers follow onnx.proto3 (the reference spec).

Run from the repo root:
    python3 scripts/gen-onnx-fixtures.py
"""

import os
import struct

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "src", "onnx", "testdata")

FLOAT = 1
FLOAT16 = 10

# --- wire-format encoder ---------------------------------------------------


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


def field_f32(field: int, v: float) -> bytes:
    return tag(field, 5) + struct.pack("<f", v)


def packed_varints(field: int, vals) -> bytes:
    return field_bytes(field, b"".join(varint(v) for v in vals))


def packed_f32(field: int, vals) -> bytes:
    return field_bytes(field, b"".join(struct.pack("<f", v) for v in vals))


# --- onnx.proto3 message builders -------------------------------------------


def dim(v: int) -> bytes:
    return field_varint(1, v)  # Dimension.dim_value


def shape(dims) -> bytes:
    # TensorShapeProto.dim = 1 (repeated Dimension)
    return b"".join(field_bytes(1, dim(d)) for d in dims)


def tensor_type(elem: int, dims) -> bytes:
    # TypeProto.Tensor { elem_type = 1, shape = 2 }
    return field_varint(1, elem) + field_bytes(2, shape(dims))


def type_proto(elem: int, dims) -> bytes:
    # TypeProto { Tensor tensor_type = 1 }
    return field_bytes(1, tensor_type(elem, dims))


def value_info(name: str, elem: int, dims) -> bytes:
    # ValueInfoProto { name = 1, type = 2 (TypeProto) }
    return field_str(1, name) + field_bytes(2, type_proto(elem, dims))


def tensor_raw(name: str, elem: int, dims, raw: bytes) -> bytes:
    # TensorProto { dims = 1, data_type = 2, name = 8, raw_data = 9 }
    return (
        packed_varints(1, dims)
        + field_varint(2, elem)
        + field_str(8, name)
        + field_bytes(9, raw)
    )


def tensor_floats(name: str, dims, vals) -> bytes:
    # TensorProto with float_data = 4 (packed)
    return (
        packed_varints(1, dims)
        + field_varint(2, FLOAT)
        + field_str(8, name)
        + packed_f32(4, vals)
    )


def attr_ints(name: str, vals) -> bytes:
    # AttributeProto { name = 1, type = 20 (INTS=7), ints = 8 }
    return field_str(1, name) + field_varint(20, 7) + packed_varints(8, vals)


def attr_int(name: str, v: int) -> bytes:
    # AttributeProto { name = 1, type = 20 (INT=2), i = 3 }
    return field_str(1, name) + field_varint(20, 2) + field_varint(3, v)


def node(name: str, op: str, inputs, outputs, attrs=()) -> bytes:
    # NodeProto { input = 1, output = 2, name = 3, op_type = 4, attribute = 5 }
    b = b"".join(field_str(1, i) for i in inputs)
    b += b"".join(field_str(2, o) for o in outputs)
    b += field_str(3, name)
    b += field_str(4, op)
    b += b"".join(field_bytes(5, a) for a in attrs)
    return b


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
    opset = field_str(1, "") + field_varint(2, opset_version)
    return field_varint(1, ir_version) + field_bytes(7, g) + field_bytes(8, opset)


# --- fixtures ----------------------------------------------------------------


def golden_weights_f16() -> bytes:
    """W[o][i][y][x] = o*16 + i*4 + y*2 + x (docs/dpu-golden-decode.md),
    OIYX order, f16."""
    out = bytearray()
    for o in range(4):
        for i in range(4):
            for y in range(2):
                for x in range(2):
                    out += struct.pack("<e", float(o * 16 + i * 4 + y * 2 + x))
    return bytes(out)


def golden_conv() -> bytes:
    w = tensor_raw("conv.weight", FLOAT16, [4, 4, 2, 2], golden_weights_f16())
    n = node(
        "Convolution_6",
        "Conv",
        ["input", "conv.weight"],
        ["output"],
        [
            attr_ints("pads", [0, 0, 0, 0]),
            attr_ints("strides", [1, 1]),
            attr_ints("dilations", [1, 1]),
            attr_int("group", 1),
        ],
    )
    g = graph(
        "golden-conv",
        [n],
        [value_info("input", FLOAT16, [1, 4, 2, 2])],
        [value_info("output", FLOAT16, [1, 4, 1, 1])],
        [w],
    )
    return model(g)


def single_conv() -> bytes:
    weights = [
        float(o * 16 + i * 4 + y * 2 + x)
        for o in range(4)
        for i in range(4)
        for y in range(2)
        for x in range(2)
    ]
    w = tensor_floats("conv.weight", [4, 4, 2, 2], weights)
    b = tensor_floats("conv.bias", [4], [0.5, 1.5, -2.0, 3.0])
    n = node(
        "Conv_0",
        "Conv",
        ["input", "conv.weight", "conv.bias"],
        ["output"],
        [
            attr_ints("pads", [0, 0, 1, 1]),
            attr_ints("strides", [2, 2]),
            attr_ints("dilations", [1, 1]),
            attr_int("group", 1),
        ],
    )
    g = graph(
        "single-conv",
        [n],
        [value_info("input", FLOAT, [1, 4, 8, 8])],
        [value_info("output", FLOAT, [1, 4, 4, 4])],
        [w, b],
    )
    return model(g)


def corrupt() -> bytes:
    """A ModelProto whose graph field claims 1000 bytes but only 10
    follow — the length-delimited bounds check must reject it."""
    return tag(7, 2) + varint(1000) + b"\x00" * 10


def matmul() -> bytes:
    w = tensor_floats("matmul.weight", [8, 8], [0.0] * 64)
    n = node("MatMul_0", "MatMul", ["input", "matmul.weight"], ["output"])
    g = graph(
        "matmul",
        [n],
        [value_info("input", FLOAT, [1, 8])],
        [value_info("output", FLOAT, [1, 8])],
        [w],
    )
    return model(g)


def compile_gate() -> bytes:
    """The stage10-integration hardware-gate model: 16->32ch, 2x2,
    stride 2, no pad, input [1,16,12,12] f16 (out [1,32,6,6] = 1152
    elements), pseudorandom integer weights in [-8, 8) and bias in
    [-4, 4) — f16/f32-exact values so the only rounding in the CPU
    reference is the single PPE f32->f16 conversion. NOT the golden
    shape and NOT the codegen agent's second shape: dense C_in=16
    z-line activations, C_out=32 (64-B ODU lines), stride 2, bias
    present."""
    rng_state = 0xC0FFEE

    def rng() -> int:
        nonlocal rng_state
        rng_state = (rng_state * 1664525 + 1013904223) & 0xFFFFFFFF
        return rng_state

    weights = bytearray()
    for _ in range(32 * 16 * 2 * 2):  # OIYX
        weights += struct.pack("<e", float(rng() % 17 - 8))
    bias_vals = [float(rng() % 9 - 4) for _ in range(32)]
    bias = b"".join(struct.pack("<e", v) for v in bias_vals)
    w = tensor_raw("conv.weight", FLOAT16, [32, 16, 2, 2], bytes(weights))
    b = tensor_raw("conv.bias", FLOAT16, [32], bias)
    n = node(
        "Conv_0",
        "Conv",
        ["input", "conv.weight", "conv.bias"],
        ["output"],
        [
            attr_ints("pads", [0, 0, 0, 0]),
            attr_ints("strides", [2, 2]),
            attr_ints("dilations", [1, 1]),
            attr_int("group", 1),
        ],
    )
    g = graph(
        "compile-gate",
        [n],
        [value_info("input", FLOAT16, [1, 16, 12, 12])],
        [value_info("output", FLOAT16, [1, 32, 6, 6])],
        [w, b],
    )
    return model(g)


def conv_attrs(pads, strides) -> list:
    return [
        attr_ints("pads", pads),
        attr_ints("strides", strides),
        attr_ints("dilations", [1, 1]),
        attr_int("group", 1),
    ]


def conv_chain() -> bytes:
    return conv_chain_impl(relu_after=None)


def conv_chain_relu() -> bytes:
    """The stage11-relu chain+post-op model: the SAME 3-conv chain with a
    Relu on the middle conv (Conv_1, 32->16 1x1) — the relu'd ODU output
    is the CMX-resident activation conv2 reads, proving the PPE post-op
    composes with graph chaining. Same weights/inputs contract as
    conv_chain (exact-integer accumulations; the Relu is exact)."""
    return conv_chain_impl(relu_after="Conv_1")


def conv_chain_impl(relu_after) -> bytes:
    """The stage11 multi-conv hardware-gate model: a 3-conv chain,
    [1,16,12,12] f16 -> Conv(16->32, 3x3, s1, p1, bias) -> [1,32,12,12]
    -> Conv(32->16, 1x1, bias) -> [1,16,12,12] -> Conv(16->8, 2x2, s2,
    bias) -> [1,8,6,6]. Every conv's C_in satisfies the per-conv rule
    (16, 32, 16 — all multiples of 16, the dense z-line path) and every
    INTERMEDIATE channel count is a multiple of 16 (32, 16 — the CMX
    chaining contract: conv j's z-padded ODU lines are conv j+1's dense
    activation). Pseudorandom integer weights/bias in {-1,0,1} (with the
    [-4,4) exec inputs every per-conv f32 accumulation stays an exact
    integer < 2^24, so the only rounding is the single PPE f32->f16
    conversion per conv — the same argument as the single-conv gates,
    applied per link). relu_after names a conv whose output feeds a Relu
    node (folded by the front-end into the conv's PPE post-op)."""
    rng_state = 0x5EED11

    def rng() -> int:
        nonlocal rng_state
        rng_state = (rng_state * 1664525 + 1013904223) & 0xFFFFFFFF
        return rng_state

    def weights_tensor(name: str, o: int, i: int, kh: int, kw: int) -> bytes:
        data = bytearray()
        for _ in range(o * i * kh * kw):  # OIYX
            data += struct.pack("<e", float(rng() % 3 - 1))
        return tensor_raw(name, FLOAT16, [o, i, kh, kw], bytes(data))

    def bias_tensor(name: str, n: int) -> bytes:
        data = b"".join(struct.pack("<e", float(rng() % 3 - 1)) for _ in range(n))
        return tensor_raw(name, FLOAT16, [n], data)

    convs = [
        (
            "Conv_0",
            ["input", "conv0.weight", "conv0.bias"],
            ["mid0"],
            [32, 16, 3, 3],
            [1, 1, 1, 1],
            [1, 1],
        ),
        (
            "Conv_1",
            ["mid0", "conv1.weight", "conv1.bias"],
            ["mid1"],
            [16, 32, 1, 1],
            [0, 0, 0, 0],
            [1, 1],
        ),
        (
            "Conv_2",
            ["mid1", "conv2.weight", "conv2.bias"],
            ["output"],
            [8, 16, 2, 2],
            [0, 0, 0, 0],
            [2, 2],
        ),
    ]
    nodes = []
    inits = []
    for name, inputs, outputs, wdims, pads, strides in convs:
        out = outputs[0]
        if name == relu_after:
            # Conv -> Relu (the front-end folds it into the conv).
            conv_out = f"{out}_c"
            nodes.append(
                node(name, "Conv", inputs, [conv_out], conv_attrs(pads, strides))
            )
            nodes.append(node(f"{name}_relu", "Relu", [conv_out], [out]))
        else:
            # Rewire the consumer of a relu'd value (same names — the
            # Relu keeps the chain value).
            nodes.append(node(name, "Conv", inputs, outputs, conv_attrs(pads, strides)))
        inits.append(weights_tensor(inputs[1], *wdims))
        inits.append(bias_tensor(inputs[2], wdims[0]))
    g = graph(
        "conv-chain",
        nodes,
        [value_info("input", FLOAT16, [1, 16, 12, 12])],
        [value_info("output", FLOAT16, [1, 8, 6, 6])],
        inits,
    )
    return model(g)


def conv_relu_pool() -> bytes:
    """The stage11-maxpool gate model: Conv -> Relu -> MaxPool — the
    MNIST conv1 prefix pattern with the pool at the chain TAIL (the
    supported envelope: the pool is a native NCETaskType::MAXPOOL DPU
    task; docs/real-models.md §5). [1,16,8,8] f16 -> Conv(16->16, 3x3,
    s1, p1, bias) -> Relu -> MaxPool 2x2 s2 -> [1,16,4,4]. The pool's
    input is the relu'd conv's ODU output (16 channels — the z-line
    chaining contract); the result DMA gathers the pool's packed output.
    Same exact-integer weights/bias contract as conv_chain (pooling
    copies bits verbatim — no rounding at all in the pool layer)."""
    rng_state = 0x5EED22

    def rng() -> int:
        nonlocal rng_state
        rng_state = (rng_state * 1664525 + 1013904223) & 0xFFFFFFFF
        return rng_state

    def weights_tensor(name: str, o: int, i: int, kh: int, kw: int) -> bytes:
        data = bytearray()
        for _ in range(o * i * kh * kw):  # OIYX
            data += struct.pack("<e", float(rng() % 3 - 1))
        return tensor_raw(name, FLOAT16, [o, i, kh, kw], bytes(data))

    def bias_tensor(name: str, n: int) -> bytes:
        data = b"".join(struct.pack("<e", float(rng() % 3 - 1)) for _ in range(n))
        return tensor_raw(name, FLOAT16, [n], data)

    pool_attrs = (
        attr_ints("kernel_shape", [2, 2]),
        attr_ints("strides", [2, 2]),
        attr_ints("pads", [0, 0, 0, 0]),
        attr_int("ceil_mode", 0),
    )
    nodes = [
        node("Conv_0", "Conv", ["input", "conv0.weight", "conv0.bias"], ["mid0_c"],
             conv_attrs([1, 1, 1, 1], [1, 1])),
        node("Conv_0_relu", "Relu", ["mid0_c"], ["mid0"]),
        node("Pool_0", "MaxPool", ["mid0"], ["output"], pool_attrs),
    ]
    inits = [
        weights_tensor("conv0.weight", 16, 16, 3, 3),
        bias_tensor("conv0.bias", 16),
    ]
    g = graph(
        "conv-relu-pool",
        nodes,
        [value_info("input", FLOAT16, [1, 16, 8, 8])],
        [value_info("output", FLOAT16, [1, 16, 4, 4])],
        inits,
    )
    return model(g)


def conv_relu_pool_conv() -> bytes:
    """The stage11-poolconv gate model: Conv -> Relu -> MaxPool -> Conv —
    THE pool->conv composition (the 2026-11-28 blocker, resolved the same
    day; docs/dpu-field-derivation.md "The MAXPOOL -> CONV boundary
    (RESOLVED)"). [1,16,8,8] f16 -> Conv(16->16, 3x3, s1, p1, bias) ->
    Relu -> MaxPool 2x2 s2 -> Conv(16->16, 1x1, bias) -> [1,16,4,4].
    The consuming conv reads the pool's ODU z-line output directly as
    its dense activation (C_in 16, the chaining contract). Same
    exact-integer weights/bias contract as conv_chain."""
    rng_state = 0x5EED33

    def rng() -> int:
        nonlocal rng_state
        rng_state = (rng_state * 1664525 + 1013904223) & 0xFFFFFFFF
        return rng_state

    def weights_tensor(name: str, o: int, i: int, kh: int, kw: int) -> bytes:
        data = bytearray()
        for _ in range(o * i * kh * kw):  # OIYX
            data += struct.pack("<e", float(rng() % 3 - 1))
        return tensor_raw(name, FLOAT16, [o, i, kh, kw], bytes(data))

    def bias_tensor(name: str, n: int) -> bytes:
        data = b"".join(struct.pack("<e", float(rng() % 3 - 1)) for _ in range(n))
        return tensor_raw(name, FLOAT16, [n], bytes(data))

    pool_attrs = (
        attr_ints("kernel_shape", [2, 2]),
        attr_ints("strides", [2, 2]),
        attr_ints("pads", [0, 0, 0, 0]),
        attr_int("ceil_mode", 0),
    )
    nodes = [
        node("Conv_0", "Conv", ["input", "conv0.weight", "conv0.bias"], ["mid0_c"],
             conv_attrs([1, 1, 1, 1], [1, 1])),
        node("Conv_0_relu", "Relu", ["mid0_c"], ["mid0"]),
        node("Pool_0", "MaxPool", ["mid0"], ["mid0_p"], pool_attrs),
        node("Conv_1", "Conv", ["mid0_p", "conv1.weight", "conv1.bias"], ["output"],
             conv_attrs([0, 0, 0, 0], [1, 1])),
    ]
    inits = [
        weights_tensor("conv0.weight", 16, 16, 3, 3),
        bias_tensor("conv0.bias", 16),
        weights_tensor("conv1.weight", 16, 16, 1, 1),
        bias_tensor("conv1.bias", 16),
    ]
    g = graph(
        "conv-relu-pool-conv",
        nodes,
        [value_info("input", FLOAT16, [1, 16, 8, 8])],
        [value_info("output", FLOAT16, [1, 16, 4, 4])],
        inits,
    )
    return model(g)


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    for name, data in [
        ("golden_conv.onnx", golden_conv()),
        ("single_conv.onnx", single_conv()),
        ("compile_gate.onnx", compile_gate()),
        ("conv_chain.onnx", conv_chain()),
        ("conv_chain_relu.onnx", conv_chain_relu()),
        ("conv_relu_pool.onnx", conv_relu_pool()),
        ("conv_relu_pool_conv.onnx", conv_relu_pool_conv()),
        ("corrupt.onnx", corrupt()),
        ("matmul.onnx", matmul()),
    ]:
        path = os.path.join(OUT_DIR, name)
        with open(path, "wb") as f:
            f.write(data)
        print(f"{path}: {len(data)} bytes")


if __name__ == "__main__":
    main()
