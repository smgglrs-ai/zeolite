//! The compiler IR: the typed, validated structure the codegen stage
//! consumes. `ModelIr::from_proto` lowers a parsed onnx.proto3 subset —
//! every op outside the Conv milestone, every dynamic dimension, every
//! unsupported attribute is rejected here with a named error, so a model
//! that produces IR is one the codegen can actually emit.

use crate::onnx::proto::{
    Attribute, Dim, ModelProto, OnnxError, OnnxResult, TensorProto, ValueInfoProto,
    DATA_TYPE_FLOAT, DATA_TYPE_FLOAT16, DATA_TYPE_INT64,
};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElemType {
    F32,
    F16,
    /// INT64 initializers only (a Reshape's shape constant) — never a
    /// graph input/output or a weight.
    I64,
}

/// Tensor element data. f16 is stored as raw bits (the NCE weight path is
/// bit-exact; never round-trips through f32).
#[derive(Debug, Clone, PartialEq)]
pub enum TensorData {
    F32(Vec<f32>),
    F16(Vec<u16>),
    I64(Vec<i64>),
}

impl TensorData {
    pub fn len(&self) -> usize {
        match self {
            TensorData::F32(v) => v.len(),
            TensorData::F16(v) => v.len(),
            TensorData::I64(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Element as f32 (f16 widened exactly).
    pub fn elem_f32(&self, idx: usize) -> f32 {
        match self {
            TensorData::F32(v) => v[idx],
            TensorData::F16(v) => f16_bits_to_f32(v[idx]),
            TensorData::I64(_) => panic!("elem_f32 on an I64 tensor"),
        }
    }

    /// Element as i64 (I64 tensors only — the Reshape shape constants).
    pub fn elem_i64(&self, idx: usize) -> i64 {
        match self {
            TensorData::I64(v) => v[idx],
            _ => panic!("elem_i64 on a non-I64 tensor"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Tensor {
    pub name: String,
    pub elem: ElemType,
    pub dims: Vec<i64>,
    pub data: TensorData,
}

/// A graph input or output: name, element type, static shape.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorIr {
    pub name: String,
    pub elem: ElemType,
    pub dims: Vec<i64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AutoPad {
    NotSet,
    Valid,
    SameUpper,
    SameLower,
}

/// One 2-D convolution, NCHW. The NCE codegen contract.
#[derive(Debug, Clone)]
pub struct ConvSpec {
    pub input: String,
    pub output: String,
    /// Initializer name of the OIYX weight tensor [out_c, in_c, kh, kw].
    pub weights: String,
    /// Optional per-output-channel bias initializer [out_c].
    pub bias: Option<String>,
    /// ONNX pads order: [begin_h, begin_w, end_h, end_w].
    pub pads: [i64; 4],
    pub strides: [i64; 2],
    pub dilations: [i64; 2],
    pub group: i64,
    pub auto_pad: AutoPad,
    pub in_channels: i64,
    pub out_channels: i64,
    pub kernel: [i64; 2],
    /// A Relu directly following this conv, FOLDED into it as a PPE
    /// post-op (the standard fusion: IE::attributizePostOp,
    /// ops_interfaces.cpp:186-194 — the npu_compiler never emits a
    /// standalone Relu after an NCE conv). Set by the chain walk when the
    /// conv's (possibly Identity-renamed) output feeds a Relu.
    pub post_relu: bool,
    /// A MaxPool directly following this conv (after the folded Relu, if
    /// any): a NATIVE NCE task (VPUIP::NCETaskType::MAXPOOL = 2,
    /// VPUIP/attributes.td:62-77 — max is not expressible as a conv, so
    /// no fusion exists; the pool is its own DPU task in the chain).
    /// Set by the chain walk when the conv's output (through Relu /
    /// Identity renames) feeds a MaxPool.
    pub pool: Option<PoolSpec>,
}

/// One MaxPool window spec, attached to the producing conv (the pool's
/// input is the conv's CMX-resident ODU output — the z-line chaining
/// contract, channels unchanged).
#[derive(Debug, Clone)]
pub struct PoolSpec {
    pub input: String,
    pub output: String,
    /// ONNX pads order: [begin_h, begin_w, end_h, end_w]. Must be all
    /// zero at lowering (the IDU zero-pad wins the max against negative
    /// data — the npu_compiler's own padded-pool workaround is a
    /// slice+concat, handle_large_kernels.cpp:578-611, not compiled).
    pub pads: [i64; 4],
    pub strides: [i64; 2],
    pub auto_pad: AutoPad,
    pub kernel: [i64; 2],
}

/// The classifier head: `Reshape(flat) -> MatMul(K x N, constant) ->
/// Add(constant)` at the chain tail — a single K*N-MAC GEMV, applied on
/// the HOST (the NPU computes the conv trunk; NCE-MatMul is a different
/// MPE mode class, deliberately deferred — the CPU-head hybrid is the
/// sanctioned design). The Reshape is a no-op on the flat buffer; the
/// Add folds into the MatMul bias.
#[derive(Debug, Clone)]
pub struct HeadSpec {
    /// The trunk-tail value feeding the Reshape (the NPU blob's output).
    pub input: String,
    /// The graph output (the Add's output).
    pub output: String,
    /// Initializer name of the [in_features, out_features] weight matrix.
    pub weights: String,
    /// Initializer name of the [out_features] (or [1, out_features]) bias.
    pub bias: String,
    pub in_features: i64,
    pub out_features: i64,
}

#[derive(Debug, Clone)]
pub struct ModelIr {
    pub graph_name: String,
    pub inputs: Vec<TensorIr>,
    pub outputs: Vec<TensorIr>,
    pub tensors: Vec<Tensor>,
    pub convs: Vec<ConvSpec>,
    /// The host-side classifier head, when the chain tail runs into one.
    pub head: Option<HeadSpec>,
}

impl ModelIr {
    pub fn tensor(&self, name: &str) -> Option<&Tensor> {
        self.tensors.iter().find(|t| t.name == name)
    }
}

fn err(message: String) -> OnnxError {
    OnnxError { message, offset: 0 }
}

/// A node's display name (its name, or its op type when anonymous).
fn display_name(node: &crate::onnx::proto::NodeProto) -> &str {
    if node.name.is_empty() {
        &node.op_type
    } else {
        &node.name
    }
}

/// f16 bits -> f32 (exact widening).
fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as i32;
    let mant = (h & 0x3ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign << 31);
        }
        // Subnormal: value = mant * 2^-24 (exactly representable in f32).
        let v = (mant as f32) * 2f32.powi(-24);
        return if sign == 1 { -v } else { v };
    }
    if exp == 31 {
        return f32::from_bits((sign << 31) | (0xff << 23) | (mant << 13));
    }
    f32::from_bits((sign << 31) | (((exp - 15 + 127) as u32) << 23) | (mant << 13))
}

fn elem_type_of(v: i32, what: &str) -> OnnxResult<ElemType> {
    match v {
        DATA_TYPE_FLOAT => Ok(ElemType::F32),
        DATA_TYPE_FLOAT16 => Ok(ElemType::F16),
        t => Err(err(format!(
            "{what}: element type {t} not supported (only FLOAT=1, FLOAT16=10)"
        ))),
    }
}

fn tensor_from_proto(t: &TensorProto) -> OnnxResult<Tensor> {
    // Initializers accept INT64 too (a Reshape's shape constant); graph
    // inputs/outputs stay FLOAT/FLOAT16 (tensor_ir_from_value_info).
    let elem = match t.data_type {
        DATA_TYPE_FLOAT => ElemType::F32,
        DATA_TYPE_FLOAT16 => ElemType::F16,
        DATA_TYPE_INT64 => ElemType::I64,
        other => {
            return Err(err(format!(
                "TensorProto '{}': element type {other} not supported (only FLOAT=1, \
                 FLOAT16=10, INT64=7 for Reshape shape constants)",
                t.name
            )))
        }
    };
    let n_elems: i64 = t.dims.iter().product();
    if n_elems < 0 {
        return Err(err(format!("TensorProto '{}': negative dims", t.name)));
    }
    let data = match elem {
        ElemType::I64 => {
            // onnx.proto3: INT64 lives in raw_data (8 B/element).
            if t.raw_data.len() % 8 != 0 || t.raw_data.len() as i64 != n_elems * 8 {
                return Err(err(format!(
                    "TensorProto '{}': raw_data holds {} i64 elements, dims say {}",
                    t.name,
                    t.raw_data.len() / 8,
                    n_elems
                )));
            }
            TensorData::I64(
                t.raw_data
                    .chunks_exact(8)
                    .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                    .collect(),
            )
        }
        ElemType::F16 => {
            // onnx.proto3: FLOAT16 data lives in raw_data (there is no
            // float16 packed field).
            if t.raw_data.len() % 2 != 0 {
                return Err(err(format!(
                    "TensorProto '{}': odd raw_data length {} for FLOAT16",
                    t.name,
                    t.raw_data.len()
                )));
            }
            if t.raw_data.len() as i64 != n_elems * 2 {
                return Err(err(format!(
                    "TensorProto '{}': raw_data holds {} elements, dims say {}",
                    t.name,
                    t.raw_data.len() / 2,
                    n_elems
                )));
            }
            TensorData::F16(
                t.raw_data
                    .chunks_exact(2)
                    .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
                    .collect(),
            )
        }
        ElemType::F32 => {
            if !t.raw_data.is_empty() {
                if t.raw_data.len() % 4 != 0 {
                    return Err(err(format!(
                        "TensorProto '{}': raw_data length {} not a multiple of 4",
                        t.name,
                        t.raw_data.len()
                    )));
                }
                if t.raw_data.len() as i64 != n_elems * 4 {
                    return Err(err(format!(
                        "TensorProto '{}': raw_data holds {} elements, dims say {}",
                        t.name,
                        t.raw_data.len() / 4,
                        n_elems
                    )));
                }
                TensorData::F32(
                    t.raw_data
                        .chunks_exact(4)
                        .map(|c| f32::from_bits(u32::from_le_bytes(c.try_into().unwrap())))
                        .collect(),
                )
            } else {
                if t.float_data.len() as i64 != n_elems {
                    return Err(err(format!(
                        "TensorProto '{}': float_data holds {} elements, dims say {}",
                        t.name,
                        t.float_data.len(),
                        n_elems
                    )));
                }
                TensorData::F32(t.float_data.clone())
            }
        }
    };
    for &d in &t.dims {
        if d < 0 {
            return Err(err(format!("TensorProto '{}': negative dim {}", t.name, d)));
        }
    }
    Ok(Tensor {
        name: t.name.clone(),
        elem,
        dims: t.dims.clone(),
        data,
    })
}

fn tensor_ir_from_value_info(v: &ValueInfoProto) -> OnnxResult<TensorIr> {
    let elem = elem_type_of(v.elem_type, &format!("ValueInfo '{}'", v.name))?;
    let mut dims = Vec::with_capacity(v.dims.len());
    for (i, d) in v.dims.iter().enumerate() {
        match d {
            Dim::Fixed(n) => {
                if *n < 0 {
                    return Err(err(format!(
                        "ValueInfo '{}': negative dim {} at index {}",
                        v.name, n, i
                    )));
                }
                dims.push(*n);
            }
            Dim::Dynamic => {
                return Err(err(format!(
                    "ValueInfo '{}': dynamic dimension at index {} — \
                     static shapes required",
                    v.name, i
                )))
            }
        }
    }
    Ok(TensorIr {
        name: v.name.clone(),
        elem,
        dims,
    })
}

fn lower_conv(
    node: &crate::onnx::proto::NodeProto,
    tensors: &HashMap<String, &Tensor>,
    graph_inputs: &HashMap<String, &TensorIr>,
) -> OnnxResult<ConvSpec> {
    let node_name = if node.name.is_empty() {
        node.op_type.clone()
    } else {
        node.name.clone()
    };
    if node.inputs.len() < 2 || node.inputs.len() > 3 {
        return Err(err(format!(
            "{node_name}: Conv takes 2 or 3 inputs, got {}",
            node.inputs.len()
        )));
    }
    if node.outputs.len() != 1 {
        return Err(err(format!(
            "{node_name}: Conv has exactly 1 output, got {}",
            node.outputs.len()
        )));
    }
    let weights = tensors.get(&node.inputs[1]).ok_or_else(|| {
        err(format!(
            "{node_name}: weight initializer '{}' not found",
            node.inputs[1]
        ))
    })?;
    if weights.dims.len() != 4 {
        return Err(err(format!(
            "{node_name}: 2-D conv weights must be OIYX rank 4, got rank {} \
             for '{}'",
            weights.dims.len(),
            weights.name
        )));
    }
    let [out_c, in_c, kh, kw] = [
        weights.dims[0],
        weights.dims[1],
        weights.dims[2],
        weights.dims[3],
    ];

    let mut pads = [0i64; 4];
    let mut strides = [1i64; 2];
    let mut dilations = [1i64; 2];
    let mut group = 1i64;
    let mut auto_pad = AutoPad::NotSet;
    for attr in &node.attributes {
        match attr.name.as_str() {
            "pads" => {
                let v = ints_of(attr)?;
                if v.len() != 4 {
                    return Err(err(format!("{node_name}: pads must have 4 entries")));
                }
                pads.copy_from_slice(&v);
            }
            "strides" => {
                let v = ints_of(attr)?;
                if v.len() != 2 {
                    return Err(err(format!("{node_name}: strides must have 2 entries")));
                }
                strides.copy_from_slice(&v);
            }
            "dilations" => {
                let v = ints_of(attr)?;
                if v.len() != 2 {
                    return Err(err(format!("{node_name}: dilations must have 2 entries")));
                }
                dilations.copy_from_slice(&v);
            }
            "group" => group = int_of(attr, &node_name, "group")?,
            "auto_pad" => {
                let s = string_of(attr, &node_name)?;
                auto_pad = match s.as_str() {
                    "NOTSET" | "" => AutoPad::NotSet,
                    "VALID" => AutoPad::Valid,
                    "SAME_UPPER" => AutoPad::SameUpper,
                    "SAME_LOWER" => AutoPad::SameLower,
                    other => {
                        return Err(err(format!(
                            "{node_name}: unknown auto_pad value '{other}'"
                        )))
                    }
                };
            }
            "kernel_shape" => {
                let v = ints_of(attr)?;
                if v.len() != 2 || v[0] != kh || v[1] != kw {
                    return Err(err(format!(
                        "{node_name}: kernel_shape {:?} disagrees with weight \
                         dims [{kh}, {kw}]",
                        v
                    )));
                }
            }
            other => {
                return Err(err(format!(
                    "{node_name}: Conv attribute '{other}' not supported by \
                     this front-end"
                )))
            }
        }
    }
    if group != 1 {
        return Err(err(format!(
            "{node_name}: grouped conv (group={group}) not supported"
        )));
    }
    if strides[0] < 1 || strides[1] < 1 {
        return Err(err(format!("{node_name}: strides must be >= 1")));
    }
    if dilations[0] < 1 || dilations[1] < 1 {
        return Err(err(format!("{node_name}: dilations must be >= 1")));
    }
    if pads.iter().any(|&p| p < 0) {
        return Err(err(format!("{node_name}: pads must be >= 0")));
    }
    // Cross-check the weight channels against the graph input when the conv
    // consumes one directly.
    if let Some(inp) = graph_inputs.get(&node.inputs[0]) {
        if inp.dims.len() != 4 {
            return Err(err(format!(
                "{node_name}: conv input '{}' must be NCHW rank 4",
                inp.name
            )));
        }
        if inp.dims[1] != in_c {
            return Err(err(format!(
                "{node_name}: weight in_channels {in_c} != input channels {}",
                inp.dims[1]
            )));
        }
    }
    let bias = if node.inputs.len() == 3 {
        let b = tensors.get(&node.inputs[2]).ok_or_else(|| {
            err(format!(
                "{node_name}: bias initializer '{}' not found",
                node.inputs[2]
            ))
        })?;
        if b.dims.len() != 1 || b.dims[0] != out_c {
            return Err(err(format!(
                "{node_name}: bias '{}' must be [{out_c}], got {:?}",
                b.name, b.dims
            )));
        }
        Some(node.inputs[2].clone())
    } else {
        None
    };
    Ok(ConvSpec {
        input: node.inputs[0].clone(),
        output: node.outputs[0].clone(),
        weights: node.inputs[1].clone(),
        bias,
        pads,
        strides,
        dilations,
        group,
        auto_pad,
        in_channels: in_c,
        out_channels: out_c,
        kernel: [kh, kw],
        post_relu: false,
        pool: None,
    })
}

/// Lowers a MaxPool node to a PoolSpec (the chain walk attaches it to
/// the producing conv). Attribute checks mirror
/// VPU::NCEMaxPoolOp::isSupported (nce_max_pool.cpp:82-142): 4D comes
/// from the chain context, FLOOR rounding is pinned (ceil_mode == 0,
/// :88-91), and the kernel/stride/pad register-field limits are
/// enforced at lowering like conv.
fn lower_pool(node: &crate::onnx::proto::NodeProto) -> OnnxResult<PoolSpec> {
    let node_name = if node.name.is_empty() {
        node.op_type.clone()
    } else {
        node.name.clone()
    };
    if node.inputs.len() != 1 || node.outputs.len() != 1 {
        return Err(err(format!(
            "{node_name}: MaxPool takes exactly 1 input and 1 output, \
             got {} -> {}",
            node.inputs.len(),
            node.outputs.len()
        )));
    }
    let mut kernel = None;
    let mut strides = vec![1i64, 1];
    let mut pads = vec![0i64; 4];
    let mut auto_pad = AutoPad::NotSet;
    for attr in &node.attributes {
        match attr.name.as_str() {
            "kernel_shape" => {
                let v = ints_of(attr)?;
                if v.len() != 2 {
                    return Err(err(format!(
                        "{node_name}: kernel_shape must have 2 entries, got {}",
                        v.len()
                    )));
                }
                kernel = Some([v[0], v[1]]);
            }
            "strides" => {
                let v = ints_of(attr)?;
                if v.len() != 2 {
                    return Err(err(format!(
                        "{node_name}: strides must have 2 entries, got {}",
                        v.len()
                    )));
                }
                strides = v;
            }
            "pads" => {
                let v = ints_of(attr)?;
                if v.len() != 4 {
                    return Err(err(format!(
                        "{node_name}: pads must have 4 entries, got {}",
                        v.len()
                    )));
                }
                pads = v;
            }
            "auto_pad" => {
                let s = string_of(attr, &node_name)?;
                auto_pad = match s.as_str() {
                    "NOTSET" | "" => AutoPad::NotSet,
                    "VALID" => AutoPad::Valid,
                    "SAME_UPPER" => AutoPad::SameUpper,
                    "SAME_LOWER" => AutoPad::SameLower,
                    other => {
                        return Err(err(format!(
                            "{node_name}: unknown auto_pad value '{other}'"
                        )))
                    }
                };
            }
            "ceil_mode" => {
                // ONNX ceil_mode 1 = CEIL output rounding — the NCE pool
                // is FLOOR only (nce_max_pool.cpp:88-91).
                let v = int_of(attr, &node_name, "ceil_mode")?;
                if v != 0 {
                    return Err(err(format!(
                        "{node_name}: ceil_mode {v} not supported — the NCE \
                         MaxPool is FLOOR-rounding only (nce_max_pool.cpp:88-91)"
                    )));
                }
            }
            "dilations" => {
                let v = ints_of(attr)?;
                if v != vec![1, 1] {
                    return Err(err(format!(
                        "{node_name}: pool dilations {v:?} not supported — the \
                         NCE IDU has no dilation"
                    )));
                }
            }
            "storage_order" => {
                let v = int_of(attr, &node_name, "storage_order")?;
                if v != 0 {
                    return Err(err(format!(
                        "{node_name}: storage_order {v} not supported — only \
                         row-major (0) pooling"
                    )));
                }
            }
            other => {
                return Err(err(format!(
                    "{node_name}: MaxPool attribute '{other}' not supported"
                )))
            }
        }
    }
    let Some(kernel) = kernel else {
        return Err(err(format!(
            "{node_name}: MaxPool requires a kernel_shape attribute"
        )));
    };
    Ok(PoolSpec {
        input: node.inputs[0].clone(),
        output: node.outputs[0].clone(),
        pads: [pads[0], pads[1], pads[2], pads[3]],
        strides: [strides[0], strides[1]],
        auto_pad,
        kernel,
    })
}

fn int_of(attr: &crate::onnx::proto::AttributeProto, node: &str, name: &str) -> OnnxResult<i64> {
    match &attr.value {
        Attribute::Int(v) => Ok(*v),
        _ => Err(err(format!("{node}: attribute '{name}' must be an INT"))),
    }
}

fn ints_of(attr: &crate::onnx::proto::AttributeProto) -> OnnxResult<Vec<i64>> {
    match &attr.value {
        Attribute::Ints(v) => Ok(v.clone()),
        _ => Err(err(format!("attribute '{}' must be INTS", attr.name))),
    }
}

fn string_of(attr: &crate::onnx::proto::AttributeProto, node: &str) -> OnnxResult<String> {
    match &attr.value {
        Attribute::String(v) => String::from_utf8(v.clone())
            .map_err(|_| err(format!("{node}: attribute '{}' is not UTF-8", attr.name))),
        _ => Err(err(format!(
            "{node}: attribute '{}' must be a STRING",
            attr.name
        ))),
    }
}

/// Lower a parsed model to the IR. The supported graph shape is a LINEAR
/// CHAIN of Conv nodes (`conv1.out -> conv2.in -> ...`) plus any number
/// of Identity pass-throughs and a Relu DIRECTLY after any Conv (folded
/// into the conv as a PPE post-op); every other op and every branching
/// structure is rejected here with a named error, so a model that
/// produces IR is one the codegen can actually emit.
pub fn lower_model(model: &ModelProto) -> OnnxResult<ModelIr> {
    let mut tensors = Vec::new();
    for t in &model.graph.initializers {
        tensors.push(tensor_from_proto(t)?);
    }
    let tensor_map: HashMap<String, &Tensor> =
        tensors.iter().map(|t| (t.name.clone(), t)).collect();
    let inputs: Vec<TensorIr> = model
        .graph
        .inputs
        .iter()
        .map(tensor_ir_from_value_info)
        .collect::<OnnxResult<_>>()?;
    let outputs: Vec<TensorIr> = model
        .graph
        .outputs
        .iter()
        .map(tensor_ir_from_value_info)
        .collect::<OnnxResult<_>>()?;
    let graph_inputs: HashMap<String, &TensorIr> =
        inputs.iter().map(|i| (i.name.clone(), i)).collect();

    // Op classification: Conv + Identity only (the dataflow-irrelevant
    // pass-through); everything else names its op in the rejection.
    let mut conv_specs: Vec<Option<ConvSpec>> = Vec::new();
    let mut pools: Vec<Option<PoolSpec>> = Vec::new();
    // The head ops (Reshape/MatMul/Add), eagerly validated; the walk
    // decides placement (the tail sequence Reshape -> MatMul -> Add).
    let mut reshapes: Vec<Option<Vec<i64>>> = Vec::new();
    let mut matmuls: Vec<Option<(String, String, [i64; 2])>> = Vec::new();
    let mut adds: Vec<Option<(usize, String)>> = Vec::new();
    let mut node_ops: Vec<&str> = Vec::new();
    for node in &model.graph.nodes {
        match node.op_type.as_str() {
            "Conv" => {
                conv_specs.push(Some(lower_conv(node, &tensor_map, &graph_inputs)?));
                pools.push(None);
                reshapes.push(None);
                matmuls.push(None);
                adds.push(None);
                node_ops.push("Conv");
            }
            "Identity" => {
                let node_name = if node.name.is_empty() {
                    node.op_type.clone()
                } else {
                    node.name.clone()
                };
                if node.inputs.len() != 1 || node.outputs.len() != 1 {
                    return Err(err(format!(
                        "{node_name}: Identity takes exactly 1 input and 1 output, \
                         got {} -> {}",
                        node.inputs.len(),
                        node.outputs.len()
                    )));
                }
                if !node.attributes.is_empty() {
                    return Err(err(format!(
                        "{node_name}: Identity with attributes is not a reshape-free \
                         pass-through (attribute '{}')",
                        node.attributes[0].name
                    )));
                }
                conv_specs.push(None);
                pools.push(None);
                reshapes.push(None);
                matmuls.push(None);
                adds.push(None);
                node_ops.push("Identity");
            }
            "Relu" => {
                // A Relu is only ever a Conv POST-OP here: the chain walk
                // folds it into the producing conv (the npu_compiler's own
                // fusion — attributizePostOp; a standalone Relu is rejected
                // at the walk, with the precise reason).
                let node_name = if node.name.is_empty() {
                    node.op_type.clone()
                } else {
                    node.name.clone()
                };
                if node.inputs.len() != 1 || node.outputs.len() != 1 {
                    return Err(err(format!(
                        "{node_name}: Relu takes exactly 1 input and 1 output, \
                                                  got {} -> {}",
                        node.inputs.len(),
                        node.outputs.len()
                    )));
                }
                if !node.attributes.is_empty() {
                    return Err(err(format!(
                        "{node_name}: Relu with attributes is not a plain max(0,x) \
                         (attribute '{}')",
                        node.attributes[0].name
                    )));
                }
                conv_specs.push(None);
                pools.push(None);
                reshapes.push(None);
                matmuls.push(None);
                adds.push(None);
                node_ops.push("Relu");
            }
            "MaxPool" => {
                // A native NCE task (NCETaskType::MAXPOOL = 2): the chain
                // walk attaches it to the producing conv — the pool's
                // input is that conv's CMX-resident ODU output. Lowered
                // eagerly (attribute errors surface verbatim); the walk
                // decides placement.
                conv_specs.push(None);
                pools.push(Some(lower_pool(node)?));
                reshapes.push(None);
                matmuls.push(None);
                adds.push(None);
                node_ops.push("MaxPool");
            }
            "Reshape" => {
                // The head entry: a no-op on the flat buffer, legal only
                // as the first op of the tail Reshape -> MatMul -> Add
                // (the walk enforces the placement).
                let node_name = display_name(node);
                if node.inputs.len() != 2 || node.outputs.len() != 1 {
                    return Err(err(format!(
                        "{node_name}: Reshape takes exactly 2 inputs and 1 output, \
                          got {} -> {}",
                        node.inputs.len(),
                        node.outputs.len()
                    )));
                }
                if !node.attributes.is_empty() {
                    return Err(err(format!(
                        "{node_name}: Reshape with attributes is not supported \
                          (attribute '{}')",
                        node.attributes[0].name
                    )));
                }
                let shape = tensor_map.get(node.inputs[1].as_str()).ok_or_else(|| {
                    err(format!(
                        "{node_name}: Reshape shape initializer '{}' not found",
                        node.inputs[1]
                    ))
                })?;
                if shape.elem != ElemType::I64 {
                    return Err(err(format!(
                        "{node_name}: Reshape shape '{}' must be an INT64 constant, \
                          got element type {:?}",
                        shape.name, shape.elem
                    )));
                }
                if (shape.dims.iter().product::<i64>()) != 2 {
                    return Err(err(format!(
                        "{node_name}: Reshape shape constant '{}' has dims {:?} — the \
                          head's flat reshape declares exactly 2 entries",
                        shape.name, shape.dims
                    )));
                }
                let d0 = shape.data.elem_i64(0);
                let d1 = shape.data.elem_i64(1);
                if (d0 != 1 && d0 != -1) || d1 < 1 {
                    return Err(err(format!(
                        "{node_name}: Reshape shape [{d0}, {d1}] not supported — the \
                          head's flat reshape is [1, K] or [-1, K] with K >= 1"
                    )));
                }
                conv_specs.push(None);
                pools.push(None);
                reshapes.push(Some(vec![d0, d1]));
                matmuls.push(None);
                adds.push(None);
                node_ops.push("Reshape");
            }
            "MatMul" => {
                // The head GEMV: data [1, K] x constant [K, N]. Only the
                // B-constant form is the head contract (A-constant is a
                // different op shape, named in the rejection).
                let node_name = display_name(node);
                if node.inputs.len() != 2 || node.outputs.len() != 1 {
                    return Err(err(format!(
                        "{node_name}: MatMul takes exactly 2 inputs and 1 output, \
                          got {} -> {}",
                        node.inputs.len(),
                        node.outputs.len()
                    )));
                }
                if !node.attributes.is_empty() {
                    return Err(err(format!(
                        "{node_name}: MatMul with attributes is not supported \
                          (attribute '{}')",
                        node.attributes[0].name
                    )));
                }
                let w = tensor_map.get(node.inputs[1].as_str()).ok_or_else(|| {
                    err(format!(
                        "{node_name}: MatMul weight initializer '{}' not found — the \
                          head is MatMul(data, constant_weights)",
                        node.inputs[1]
                    ))
                })?;
                if w.dims.len() != 2 || w.dims[0] < 1 || w.dims[1] < 1 {
                    return Err(err(format!(
                        "{node_name}: MatMul weight '{}' must be rank 2 [K, N] with \
                          positive dims, got dims {:?}",
                        w.name, w.dims
                    )));
                }
                conv_specs.push(None);
                pools.push(None);
                reshapes.push(None);
                matmuls.push(Some((
                    node.inputs[0].clone(),
                    node.inputs[1].clone(),
                    [w.dims[0], w.dims[1]],
                )));
                adds.push(None);
                node_ops.push("MatMul");
            }
            "Add" => {
                // The head bias: exactly one constant addend (either
                // side; CNTK emits data-first).
                let node_name = display_name(node);
                if node.inputs.len() != 2 || node.outputs.len() != 1 {
                    return Err(err(format!(
                        "{node_name}: Add takes exactly 2 inputs and 1 output, got \
                          {} -> {}",
                        node.inputs.len(),
                        node.outputs.len()
                    )));
                }
                if !node.attributes.is_empty() {
                    return Err(err(format!(
                        "{node_name}: Add with attributes is not supported (attribute \
                          '{}')",
                        node.attributes[0].name
                    )));
                }
                let const_side = if tensor_map.contains_key(node.inputs[1].as_str()) {
                    1
                } else if tensor_map.contains_key(node.inputs[0].as_str()) {
                    0
                } else {
                    return Err(err(format!(
                        "{node_name}: Add needs exactly one constant addend — neither \
                          '{}' nor '{}' is an initializer",
                        node.inputs[0], node.inputs[1]
                    )));
                };
                conv_specs.push(None);
                pools.push(None);
                reshapes.push(None);
                matmuls.push(None);
                adds.push(Some((const_side, node.inputs[const_side].clone())));
                node_ops.push("Add");
            }
            other => {
                return Err(err(format!(
                    "node '{}': op '{other}' not supported — this front-end \
                     covers Conv (chained), Identity pass-throughs, a fused \
                     Relu after a Conv, and the Reshape -> MatMul -> Add \
                     classifier head at the chain tail",
                    if node.name.is_empty() {
                        &node.op_type
                    } else {
                        &node.name
                    }
                )))
            }
        }
    }

    if inputs.len() != 1 {
        return Err(err(format!(
            "graph '{}' has {} inputs — a conv chain is single-input (got{})",
            model.graph.name,
            inputs.len(),
            inputs
                .iter()
                .map(|i| format!(" '{}'", i.name))
                .collect::<String>()
        )));
    }
    if outputs.len() != 1 {
        return Err(err(format!(
            "graph '{}' has {} outputs — a conv chain is single-output (got{})",
            model.graph.name,
            outputs.len(),
            outputs
                .iter()
                .map(|o| format!(" '{}'", o.name))
                .collect::<String>()
        )));
    }

    // Chain walk from the graph input to the graph output. The data
    // edge of node k is its inputs[0] (weights/bias are initializers) —
    // except an Add whose CONSTANT is inputs[0] (the data is the other
    // side; CNTK emits data-first, but either side is legal ONNX).
    let mut consumers: HashMap<&str, Vec<usize>> = HashMap::new();
    for (k, node) in model.graph.nodes.iter().enumerate() {
        let data_input = match adds[k] {
            Some((const_side, _)) if const_side == 0 => &node.inputs[1],
            _ => &node.inputs[0],
        };
        consumers.entry(data_input.as_str()).or_default().push(k);
    }
    for (value, cs) in &consumers {
        if cs.len() > 1 {
            let names: Vec<String> = cs
                .iter()
                .map(|&k| {
                    let n = &model.graph.nodes[k];
                    if n.name.is_empty() {
                        n.op_type.clone()
                    } else {
                        n.name.clone()
                    }
                })
                .collect();
            return Err(err(format!(
                "value '{value}' is consumed by {} nodes ({}) — branching graphs are \
                 not compiled yet; only a linear chain of Convs (plus Identity \
                 pass-throughs) is supported",
                cs.len(),
                names.join(", ")
            )));
        }
    }

    let mut convs: Vec<ConvSpec> = Vec::new();
    let mut visited = vec![false; model.graph.nodes.len()];
    let mut cur: &str = &inputs[0].name;
    // The conv whose output (possibly through Identity renames) feeds the
    // current value — the fold target of a following Relu. Cleared after a
    // fold (a second Relu is not a Conv post-op) and at the graph input.
    let mut conv_src: Option<usize> = None;
    // The head walk state: the tail sequence Reshape -> MatMul -> Add.
    // `head_input` is the trunk-tail value feeding the Reshape (the NPU
    // blob's output — the head itself is host-side).
    let mut head_input: Option<String> = None;
    let mut pending_reshape_k: Option<i64> = None;
    let mut head_matmul: Option<(String, String, i64, i64)> = None; // (input, weights, K, N)
    let mut head: Option<HeadSpec> = None;
    for _ in 0..=model.graph.nodes.len() {
        let consumer = consumers.get(cur).map(|c| c[0]);
        let Some(k) = consumer else {
            // Dead end: fine iff we reached the graph output.
            if cur == outputs[0].name {
                break;
            }
            return Err(err(format!(
                "value '{cur}' does not reach the graph output '{}' — dead end in the \
                 conv chain (a chain must run input -> Conv* -> output)",
                outputs[0].name
            )));
        };
        if visited[k] {
            return Err(err(format!(
                "cycle through value '{cur}' — the graph is not a linear chain"
            )));
        }
        visited[k] = true;
        // The completed head ends the graph — anything after the Add is
        // off-contract.
        if head.is_some() {
            return Err(err(format!(
                "node '{}' (op '{}') follows the completed classifier head — the head \
                 ends at its Add (the graph output)",
                display_name(&model.graph.nodes[k]),
                node_ops[k]
            )));
        }
        // Once the head starts, only MatMul/Add may follow (the head is
        // exactly Reshape -> MatMul -> Add at the chain tail).
        if head_input.is_some() && !matches!(node_ops[k], "MatMul" | "Add") {
            return Err(err(format!(
                "node '{}' (op '{}') follows the head's Reshape — the classifier head \
                 is exactly Reshape -> MatMul -> Add at the chain tail",
                display_name(&model.graph.nodes[k]),
                node_ops[k]
            )));
        }
        match node_ops[k] {
            "Identity" => cur = &model.graph.nodes[k].outputs[0],
            "MaxPool" => {
                // The pool attaches to the immediately preceding conv
                // (possibly through the folded Relu / Identity renames):
                // its input is that conv's ODU output, CMX-resident.
                let Some(ci) = conv_src else {
                    let n = &model.graph.nodes[k];
                    let name = if n.name.is_empty() {
                        n.op_type.clone()
                    } else {
                        n.name.clone()
                    };
                    return Err(err(format!(
                        "MaxPool '{name}' consumes '{cur}' which does not come from a \
                         Conv — a MaxPool is only supported after a Conv (its input is \
                         the conv's CMX-resident ODU output); a MaxPool on the graph \
                         input, or directly after another MaxPool, is not compiled"
                    )));
                };
                if convs[ci].pool.is_some() {
                    let n = &model.graph.nodes[k];
                    let name = if n.name.is_empty() {
                        n.op_type.clone()
                    } else {
                        n.name.clone()
                    };
                    return Err(err(format!(
                        "MaxPool '{name}' follows another MaxPool on '{cur}' — \
                         consecutive pools are not compiled (fold them into one \
                         window)"
                    )));
                }
                let pool = pools[k].take().expect("MaxPool node");
                convs[ci].pool = Some(pool);
                conv_src = None; // a Relu/MaxPool after a pool has no conv to attach to
                cur = &model.graph.nodes[k].outputs[0];
            }
            "Relu" => {
                let Some(ci) = conv_src else {
                    let n = &model.graph.nodes[k];
                    let name = if n.name.is_empty() {
                        n.op_type.clone()
                    } else {
                        n.name.clone()
                    };
                    return Err(err(format!(
                        "Relu '{name}' consumes '{cur}' which does not come from a Conv — \
                         a Relu is only supported FUSED as a Conv post-op (Conv -> Relu); \
                         a standalone Relu, a Relu on the graph input, or a Relu after a \
                         MaxPool or a folded one is not compiled"
                    )));
                };
                if convs[ci].post_relu {
                    let n = &model.graph.nodes[k];
                    let name = if n.name.is_empty() {
                        n.op_type.clone()
                    } else {
                        n.name.clone()
                    };
                    return Err(err(format!(
                        "Relu '{name}' follows an already-folded Relu on '{cur}' — a \
                         double Relu is not a Conv post-op (fold the two Relus into one)"
                    )));
                }
                // Fold: the conv carries the post-op and its chain output
                // becomes the Relu's output value. conv_src STAYS set: a
                // following MaxPool attaches to the same conv (the pool's
                // input is the relu'd ODU output).
                convs[ci].post_relu = true;
                convs[ci].output = model.graph.nodes[k].outputs[0].clone();
                cur = &model.graph.nodes[k].outputs[0];
            }
            "Reshape" => {
                // The head entry: the reshape's input is the trunk tail
                // (a conv's or pool's output value).
                head_input = Some(cur.to_string());
                let shape = reshapes[k].take().expect("Reshape node");
                pending_reshape_k = Some(shape[1]);
                cur = &model.graph.nodes[k].outputs[0];
            }
            "MatMul" => {
                let Some(hin) = head_input.clone() else {
                    return Err(err(format!(
                        "MatMul '{}' consumes '{cur}' outside the classifier head — a \
                         MatMul is only supported as the head's Reshape -> MatMul -> Add \
                         at the chain tail (a standalone MatMul graph is not compiled)",
                        display_name(&model.graph.nodes[k])
                    )));
                };
                if head_matmul.is_some() {
                    return Err(err(format!(
                        "MatMul '{}' follows the head's MatMul — the classifier head is \
                         exactly Reshape -> MatMul -> Add",
                        display_name(&model.graph.nodes[k])
                    )));
                }
                let (_, wname, [wk, wn]) = matmuls[k].take().expect("MatMul node");
                if let Some(rk) = pending_reshape_k {
                    if rk != wk {
                        return Err(err(format!(
                            "MatMul '{}' weight is [{wk}, {wn}] but the Reshape \
                             declares K = {rk} — the head shapes disagree",
                            display_name(&model.graph.nodes[k])
                        )));
                    }
                }
                head_matmul = Some((hin, wname, wk, wn));
                cur = &model.graph.nodes[k].outputs[0];
            }
            "Add" => {
                let Some((hin, wname, wk, wn)) = head_matmul.take() else {
                    return Err(err(format!(
                        "Add '{}' has no preceding head MatMul — the classifier head \
                         is Reshape -> MatMul -> Add",
                        display_name(&model.graph.nodes[k])
                    )));
                };
                let (_, bname) = adds[k].take().expect("Add node");
                let b = tensor_map.get(bname.as_str()).expect("Add constant");
                let bn: i64 = b.dims.iter().product();
                if bn != wn || b.dims.len() > 2 {
                    return Err(err(format!(
                        "Add '{}' bias '{}' has dims {:?} — the head bias must be \
                         [{wn}] (or [1, {wn}])",
                        display_name(&model.graph.nodes[k]),
                        bname,
                        b.dims
                    )));
                }
                head = Some(HeadSpec {
                    input: hin,
                    output: model.graph.nodes[k].outputs[0].clone(),
                    weights: wname,
                    bias: bname,
                    in_features: wk,
                    out_features: wn,
                });
                cur = &model.graph.nodes[k].outputs[0];
            }
            _ => {
                let spec = conv_specs[k].take().expect("Conv node");
                cur = &model.graph.nodes[k].outputs[0];
                convs.push(spec);
                conv_src = Some(convs.len() - 1);
            }
        }
    }
    // Every node must be on the chain.
    for (k, was) in visited.iter().enumerate() {
        if !was {
            let n = &model.graph.nodes[k];
            let name = if n.name.is_empty() {
                n.op_type.clone()
            } else {
                n.name.clone()
            };
            return Err(err(format!(
                "node '{name}' (op '{}') is not on the input->output chain — its \
                 input '{}' is neither the graph input nor produced on the path",
                n.op_type, n.inputs[0]
            )));
        }
    }
    // The head, once started, must be complete (a dangling Reshape or
    // MatMul would otherwise fall through the walk silently).
    if head_input.is_some() && head.is_none() {
        return Err(err(format!(
            "the classifier head starting at '{}' is incomplete — it must run \
             Reshape -> MatMul -> Add to the graph output '{}'",
            head_input.unwrap(),
            outputs[0].name
        )));
    }
    // Channel continuity through the chain (shape inference proper
    // happens at lowering; this is the structural contract).
    for w in convs.windows(2) {
        if w[0].out_channels != w[1].in_channels {
            return Err(err(format!(
                "chain mismatch: '{}' produces {} channels but '{}' expects {} \
                 (weights [{}][{}]..)",
                w[0].output,
                w[0].out_channels,
                w[1].output,
                w[1].in_channels,
                w[0].out_channels,
                w[1].in_channels
            )));
        }
    }

    Ok(ModelIr {
        graph_name: model.graph.name.clone(),
        inputs,
        outputs,
        tensors,
        convs,
        head,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const SINGLE_CONV: &[u8] = include_bytes!("testdata/single_conv.onnx");
    const GOLDEN_CONV: &[u8] = include_bytes!("testdata/golden_conv.onnx");
    const MATMUL: &[u8] = include_bytes!("testdata/matmul.onnx");
    const CONV_CHAIN: &[u8] = include_bytes!("testdata/conv_chain.onnx");
    const CONV_CHAIN_RELU: &[u8] = include_bytes!("testdata/conv_chain_relu.onnx");

    fn parse(bytes: &[u8]) -> ModelIr {
        let model = crate::onnx::proto::parse_model(bytes).unwrap();
        lower_model(&model).unwrap()
    }

    #[test]
    fn single_conv_ir() {
        let ir = parse(SINGLE_CONV);
        assert_eq!(ir.inputs.len(), 1);
        assert_eq!(ir.inputs[0].dims, vec![1, 4, 8, 8]);
        assert_eq!(ir.inputs[0].elem, ElemType::F32);
        assert_eq!(ir.outputs[0].dims, vec![1, 4, 4, 4]);
        assert_eq!(ir.convs.len(), 1);
        let c = &ir.convs[0];
        assert_eq!(c.input, "input");
        assert_eq!(c.output, "output");
        assert_eq!(c.in_channels, 4);
        assert_eq!(c.out_channels, 4);
        assert_eq!(c.kernel, [2, 2]);
        assert_eq!(c.pads, [0, 0, 1, 1]);
        assert_eq!(c.strides, [2, 2]);
        assert_eq!(c.dilations, [1, 1]);
        assert_eq!(c.group, 1);
        assert_eq!(c.bias.as_deref(), Some("conv.bias"));
        let w = ir.tensor("conv.weight").unwrap();
        assert_eq!(w.dims, vec![4, 4, 2, 2]);
        assert_eq!(w.data.len(), 16 * 4);
        assert_eq!(w.data.elem_f32(0), 0.0);
        assert_eq!(w.data.elem_f32(63), 63.0);
        let b = ir.tensor("conv.bias").unwrap();
        assert_eq!(b.data.elem_f32(0), 0.5);
        assert_eq!(b.data.elem_f32(2), -2.0);
    }

    #[test]
    fn golden_conv_ir() {
        let ir = parse(GOLDEN_CONV);
        let c = &ir.convs[0];
        assert_eq!(c.in_channels, 4);
        assert_eq!(c.out_channels, 4);
        assert_eq!(c.kernel, [2, 2]);
        assert_eq!(c.pads, [0, 0, 0, 0]);
        assert_eq!(c.strides, [1, 1]);
        assert!(c.bias.is_none());
        let w = ir.tensor("conv.weight").unwrap();
        assert_eq!(w.elem, ElemType::F16);
        assert_eq!(w.data.len(), 64);
        // OIYX: W[o][i][y][x] = o*16 + i*4 + y*2 + x (decode doc).
        for o in 0..4i64 {
            for i in 0..4i64 {
                for y in 0..2i64 {
                    for x in 0..2i64 {
                        let idx = ((o * 4 + i) * 2 + y) * 2 + x;
                        assert_eq!(
                            w.data.elem_f32(idx as usize),
                            (o * 16 + i * 4 + y * 2 + x) as f32
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn unsupported_op_rejected() {
        let model = crate::onnx::proto::parse_model(MATMUL).unwrap();
        let err = lower_model(&model).unwrap_err();
        assert!(err.message.contains("MatMul"), "{err}");
        assert!(err.message.contains("outside the classifier head"), "{err}");
    }

    #[test]
    fn dynamic_dim_rejected() {
        // Hand-build a model whose graph input has a dim_param dimension.
        let model = ModelProto {
            ir_version: 8,
            opset_import: Vec::new(),
            graph: crate::onnx::proto::GraphProto {
                name: "g".into(),
                nodes: Vec::new(),
                initializers: Vec::new(),
                inputs: vec![ValueInfoProto {
                    name: "x".into(),
                    elem_type: DATA_TYPE_FLOAT,
                    dims: vec![Dim::Fixed(1), Dim::Dynamic],
                }],
                outputs: Vec::new(),
            },
        };
        let err = lower_model(&model).unwrap_err();
        assert!(err.message.contains("dynamic dimension"), "{err}");
    }

    #[test]
    fn f16_f32_widening_exact() {
        assert_eq!(f16_bits_to_f32(0x0000), 0.0);
        assert_eq!(f16_bits_to_f32(0x3c00), 1.0);
        assert_eq!(f16_bits_to_f32(0x4c00), 16.0);
        assert_eq!(f16_bits_to_f32(0xbc00), -1.0);
        assert_eq!(f16_bits_to_f32(0x8000), -0.0);
        assert!(f16_bits_to_f32(0x7e00).is_nan());
        assert!(f16_bits_to_f32(0x7c00).is_infinite());
        // smallest subnormal: 2^-24.
        assert_eq!(f16_bits_to_f32(0x0001), 2f32.powi(-24));
    }

    // --- the multi-conv chain walk ------------------------------------------

    fn weight_tensor(name: &str, o: i64, i: i64, kh: i64, kw: i64) -> TensorProto {
        TensorProto {
            name: name.into(),
            dims: vec![o, i, kh, kw],
            data_type: DATA_TYPE_FLOAT16,
            raw_data: vec![0u8; (o * i * kh * kw * 2) as usize],
            float_data: Vec::new(),
        }
    }

    fn conv_node(
        name: &str,
        input: &str,
        output: &str,
        w: &str,
        _o: i64,
        _i: i64,
    ) -> crate::onnx::proto::NodeProto {
        crate::onnx::proto::NodeProto {
            name: name.into(),
            op_type: "Conv".into(),
            inputs: vec![input.into(), w.into()],
            outputs: vec![output.into()],
            attributes: vec![
                crate::onnx::proto::AttributeProto {
                    name: "pads".into(),
                    value: crate::onnx::proto::Attribute::Ints(vec![0, 0, 0, 0]),
                },
                crate::onnx::proto::AttributeProto {
                    name: "strides".into(),
                    value: crate::onnx::proto::Attribute::Ints(vec![1, 1]),
                },
            ],
        }
    }

    fn identity_node(name: &str, input: &str, output: &str) -> crate::onnx::proto::NodeProto {
        crate::onnx::proto::NodeProto {
            name: name.into(),
            op_type: "Identity".into(),
            inputs: vec![input.into()],
            outputs: vec![output.into()],
            attributes: Vec::new(),
        }
    }

    fn relu_node(name: &str, input: &str, output: &str) -> crate::onnx::proto::NodeProto {
        crate::onnx::proto::NodeProto {
            name: name.into(),
            op_type: "Relu".into(),
            inputs: vec![input.into()],
            outputs: vec![output.into()],
            attributes: Vec::new(),
        }
    }

    fn chain_model(
        nodes: Vec<crate::onnx::proto::NodeProto>,
        in_dims: Vec<i64>,
        out_dims: Vec<i64>,
        initializers: Vec<TensorProto>,
    ) -> ModelProto {
        ModelProto {
            ir_version: 8,
            opset_import: Vec::new(),
            graph: crate::onnx::proto::GraphProto {
                name: "g".into(),
                nodes,
                initializers,
                inputs: vec![ValueInfoProto {
                    name: "input".into(),
                    elem_type: DATA_TYPE_FLOAT16,
                    dims: in_dims.into_iter().map(Dim::Fixed).collect(),
                }],
                outputs: vec![ValueInfoProto {
                    name: "output".into(),
                    elem_type: DATA_TYPE_FLOAT16,
                    dims: out_dims.into_iter().map(Dim::Fixed).collect(),
                }],
            },
        }
    }

    // The 3-conv chain fixture parses to 3 ordered convs with the
    // channel chain 16 -> 32 -> 16 -> 8.
    #[test]
    fn conv_chain_ir() {
        let ir = parse(CONV_CHAIN);
        assert_eq!(ir.convs.len(), 3);
        let c = &ir.convs[0];
        assert_eq!(c.input, "input");
        assert_eq!((c.in_channels, c.out_channels), (16, 32));
        assert_eq!(ir.convs[1].input, "mid0");
        assert_eq!(
            (ir.convs[1].in_channels, ir.convs[1].out_channels),
            (32, 16)
        );
        assert_eq!(ir.convs[2].input, "mid1");
        assert_eq!((ir.convs[2].in_channels, ir.convs[2].out_channels), (16, 8));
        assert_eq!(ir.convs[2].output, "output");
        assert!(ir.convs.iter().all(|c| c.bias.is_some()));
    }

    // The chain+Relu fixture: the middle conv carries the folded post-op
    // and the chain value flows through the Relu's output name.
    #[test]
    fn conv_chain_relu_ir() {
        let ir = parse(CONV_CHAIN_RELU);
        assert_eq!(ir.convs.len(), 3);
        assert!(!ir.convs[0].post_relu);
        assert!(ir.convs[1].post_relu, "Conv_1's Relu folds into it");
        assert!(!ir.convs[2].post_relu);
        assert_eq!(ir.convs[1].output, "mid1");
        assert_eq!(ir.convs[2].input, "mid1");
        assert_eq!(ir.convs[2].output, "output");
    }

    // Node ORDER in the file is irrelevant: the walk is topological.
    #[test]
    fn chain_order_irrelevant() {
        let mut nodes = vec![
            conv_node("c1", "mid", "output", "w1", 4, 16),
            conv_node("c0", "input", "mid", "w0", 16, 4),
        ];
        nodes.reverse(); // c1 listed first in the file
        let m = chain_model(
            nodes,
            vec![1, 4, 8, 8],
            vec![1, 4, 7, 7],
            vec![
                weight_tensor("w0", 16, 4, 2, 2),
                weight_tensor("w1", 4, 16, 1, 1),
            ],
        );
        let ir = lower_model(&m).unwrap();
        assert_eq!(ir.convs.len(), 2);
        assert_eq!(ir.convs[0].output, "mid");
        assert_eq!(ir.convs[1].output, "output");
    }

    // Identity pass-throughs anywhere in the chain are accepted and
    // resolved away.
    #[test]
    fn identity_passthrough_accepted() {
        let m = chain_model(
            vec![
                identity_node("i0", "input", "t0"),
                conv_node("c0", "t0", "mid", "w0", 16, 4),
                identity_node("i1", "mid", "t1"),
                conv_node("c1", "t1", "output", "w1", 4, 16),
            ],
            vec![1, 4, 8, 8],
            vec![1, 4, 7, 7],
            vec![
                weight_tensor("w0", 16, 4, 2, 2),
                weight_tensor("w1", 4, 16, 1, 1),
            ],
        );
        let ir = lower_model(&m).unwrap();
        assert_eq!(ir.convs.len(), 2);
        assert_eq!(ir.convs[0].input, "t0");
        assert_eq!(ir.convs[0].output, "mid");
        assert_eq!(ir.convs[1].input, "t1");
    }

    #[test]
    fn identity_wrong_arity_rejected() {
        let mut n = identity_node("i0", "input", "t0");
        n.inputs.push("input2".into());
        let m = chain_model(vec![n], vec![1, 4, 8, 8], vec![1, 4, 8, 8], Vec::new());
        let e = lower_model(&m).unwrap_err();
        assert!(e.message.contains("Identity takes exactly 1 input"), "{e}");
    }

    // A conv output feeding two consumers is branching — rejected with
    // the value and both consumer names.
    #[test]
    fn branching_rejected() {
        let m = chain_model(
            vec![
                conv_node("c0", "input", "mid", "w0", 16, 4),
                conv_node("c1", "mid", "output", "w1", 4, 16),
                conv_node("c2", "mid", "dead", "w1", 4, 16),
            ],
            vec![1, 4, 8, 8],
            vec![1, 4, 7, 7],
            vec![
                weight_tensor("w0", 16, 4, 2, 2),
                weight_tensor("w1", 4, 16, 1, 1),
            ],
        );
        let e = lower_model(&m).unwrap_err();
        assert!(e.message.contains("'mid' is consumed by 2 nodes"), "{e}");
        assert!(e.message.contains("c1, c2"), "{e}");
        assert!(e.message.contains("branching"), "{e}");
    }

    // The chain must reach the graph output.
    #[test]
    fn dangling_rejected() {
        let m = chain_model(
            vec![
                conv_node("c0", "input", "mid", "w0", 16, 4),
                conv_node("c1", "mid", "other", "w1", 4, 16),
            ],
            vec![1, 4, 8, 8],
            vec![1, 4, 7, 7],
            vec![
                weight_tensor("w0", 16, 4, 2, 2),
                weight_tensor("w1", 4, 16, 1, 1),
            ],
        );
        let e = lower_model(&m).unwrap_err();
        assert!(
            e.message
                .contains("'other' does not reach the graph output"),
            "{e}"
        );
    }

    // A node off the chain is rejected even when the chain itself is
    // complete.
    #[test]
    fn offchain_node_rejected() {
        let m = chain_model(
            vec![
                conv_node("c0", "input", "output", "w0", 4, 4),
                conv_node("c_stray", "stray_in", "stray_out", "w1", 4, 4),
            ],
            vec![1, 4, 8, 8],
            vec![1, 4, 7, 7],
            vec![
                weight_tensor("w0", 4, 4, 2, 2),
                weight_tensor("w1", 4, 4, 2, 2),
            ],
        );
        let e = lower_model(&m).unwrap_err();
        assert!(e.message.contains("not on the input->output chain"), "{e}");
        assert!(e.message.contains("c_stray"), "{e}");
    }

    // Channel continuity through the chain is a structural check.
    #[test]
    fn channel_mismatch_rejected() {
        let m = chain_model(
            vec![
                conv_node("c0", "input", "mid", "w0", 16, 4),
                conv_node("c1", "mid", "output", "w1", 4, 8),
            ],
            vec![1, 4, 8, 8],
            vec![1, 4, 7, 7],
            vec![
                weight_tensor("w0", 16, 4, 2, 2),
                weight_tensor("w1", 4, 8, 1, 1),
            ],
        );
        let e = lower_model(&m).unwrap_err();
        assert!(e.message.contains("produces 16 channels but"), "{e}");
        assert!(e.message.contains("expects 8"), "{e}");
    }

    // A Relu between convs is FOLDED into the producing conv as a PPE
    // post-op — the standard fusion (the chain continues from the Relu's
    // output value).
    #[test]
    fn relu_between_convs_folded() {
        let relu = relu_node("r0", "mid", "t1");
        let m = chain_model(
            vec![
                conv_node("c0", "input", "mid", "w0", 16, 4),
                relu,
                conv_node("c1", "t1", "output", "w1", 4, 16),
            ],
            vec![1, 4, 8, 8],
            vec![1, 4, 7, 7],
            vec![
                weight_tensor("w0", 16, 4, 2, 2),
                weight_tensor("w1", 4, 16, 1, 1),
            ],
        );
        let ir = lower_model(&m).unwrap();
        assert_eq!(ir.convs.len(), 2);
        assert!(ir.convs[0].post_relu, "the Relu folds into c0");
        assert!(!ir.convs[1].post_relu);
        assert_eq!(ir.convs[0].output, "t1");
        assert_eq!(ir.convs[1].input, "t1");
    }

    // A Relu on the GRAPH INPUT has no producing conv — rejected with the
    // fusion contract named.
    #[test]
    fn relu_on_input_rejected() {
        let m = chain_model(
            vec![
                relu_node("r0", "input", "t0"),
                conv_node("c0", "t0", "output", "w0", 4, 4),
            ],
            vec![1, 4, 8, 8],
            vec![1, 4, 7, 7],
            vec![weight_tensor("w0", 4, 4, 2, 2)],
        );
        let e = lower_model(&m).unwrap_err();
        assert!(e.message.contains("Relu 'r0' consumes 'input'"), "{e}");
        assert!(e.message.contains("does not come from a Conv"), "{e}");
        assert!(e.message.contains("Conv -> Relu"), "{e}");
    }

    // A second Relu after a folded one is not a Conv post-op.
    #[test]
    fn double_relu_rejected() {
        let m = chain_model(
            vec![
                conv_node("c0", "input", "mid", "w0", 4, 4),
                relu_node("r0", "mid", "t0"),
                relu_node("r1", "t0", "output"),
            ],
            vec![1, 4, 8, 8],
            vec![1, 4, 7, 7],
            vec![weight_tensor("w0", 4, 4, 2, 2)],
        );
        let e = lower_model(&m).unwrap_err();
        assert!(e.message.contains("follows an already-folded Relu"), "{e}");
    }

    // A Relu after an Identity that follows a conv still folds (the
    // Identity is a transparent rename).
    #[test]
    fn relu_after_identity_folds() {
        let m = chain_model(
            vec![
                conv_node("c0", "input", "mid", "w0", 4, 4),
                identity_node("i0", "mid", "t0"),
                relu_node("r0", "t0", "output"),
            ],
            vec![1, 4, 8, 8],
            vec![1, 4, 7, 7],
            vec![weight_tensor("w0", 4, 4, 2, 2)],
        );
        let ir = lower_model(&m).unwrap();
        assert_eq!(ir.convs.len(), 1);
        assert!(ir.convs[0].post_relu);
        assert_eq!(ir.convs[0].output, "output");
    }

    // A Relu with attributes is not a plain max(0,x).
    #[test]
    fn relu_with_attributes_rejected() {
        let mut n = relu_node("r0", "mid", "output");
        n.attributes.push(crate::onnx::proto::AttributeProto {
            name: "alpha".into(),
            value: crate::onnx::proto::Attribute::Int(1),
        });
        let m = chain_model(
            vec![conv_node("c0", "input", "mid", "w0", 4, 4), n],
            vec![1, 4, 8, 8],
            vec![1, 4, 7, 7],
            vec![weight_tensor("w0", 4, 4, 2, 2)],
        );
        let e = lower_model(&m).unwrap_err();
        assert!(e.message.contains("Relu with attributes"), "{e}");
    }

    // Two graph inputs are rejected by the chain front-end.
    #[test]
    fn two_graph_inputs_rejected() {
        let mut m = chain_model(
            vec![conv_node("c0", "input", "output", "w0", 4, 4)],
            vec![1, 4, 8, 8],
            vec![1, 4, 7, 7],
            vec![weight_tensor("w0", 4, 4, 2, 2)],
        );
        m.graph.inputs.push(ValueInfoProto {
            name: "extra".into(),
            elem_type: DATA_TYPE_FLOAT16,
            dims: vec![Dim::Fixed(1), Dim::Fixed(4), Dim::Fixed(8), Dim::Fixed(8)],
        });
        let e = lower_model(&m).unwrap_err();
        assert!(e.message.contains("has 2 inputs"), "{e}");
        assert!(e.message.contains("single-input"), "{e}");
    }

    mod head_tests {
        use super::*;
        use crate::onnx::proto::{Attribute, AttributeProto, DATA_TYPE_INT64};

        /// THE FULL MNIST MODEL fixture (stage11-head): the complete
        /// conv trunk + the classifier head, real trained weights.
        const MNIST_FULL: &[u8] = include_bytes!("testdata/mnist_full_28x28.onnx");

        fn int64_tensor(name: &str, dims: Vec<i64>, vals: Vec<i64>) -> TensorProto {
            TensorProto {
                name: name.into(),
                dims,
                data_type: DATA_TYPE_INT64,
                raw_data: vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
                float_data: Vec::new(),
            }
        }

        fn f32_tensor(name: &str, dims: Vec<i64>, vals: Vec<f32>) -> TensorProto {
            TensorProto {
                name: name.into(),
                dims,
                data_type: crate::onnx::proto::DATA_TYPE_FLOAT,
                raw_data: vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
                float_data: Vec::new(),
            }
        }

        fn reshape_node(
            name: &str,
            data: &str,
            shape: &str,
            out: &str,
        ) -> crate::onnx::proto::NodeProto {
            crate::onnx::proto::NodeProto {
                name: name.into(),
                op_type: "Reshape".into(),
                inputs: vec![data.into(), shape.into()],
                outputs: vec![out.into()],
                attributes: Vec::new(),
            }
        }

        fn matmul_node(
            name: &str,
            data: &str,
            w: &str,
            out: &str,
        ) -> crate::onnx::proto::NodeProto {
            crate::onnx::proto::NodeProto {
                name: name.into(),
                op_type: "MatMul".into(),
                inputs: vec![data.into(), w.into()],
                outputs: vec![out.into()],
                attributes: Vec::new(),
            }
        }

        fn add_node(name: &str, data: &str, b: &str, out: &str) -> crate::onnx::proto::NodeProto {
            crate::onnx::proto::NodeProto {
                name: name.into(),
                op_type: "Add".into(),
                inputs: vec![data.into(), b.into()],
                outputs: vec![out.into()],
                attributes: Vec::new(),
            }
        }

        /// conv (4->4, 2x2, 8x8 -> 7x7) -> Reshape [1,196] -> MatMul
        /// [196, 10] -> Add [10] -> output.
        fn head_model(
            extra: Option<crate::onnx::proto::NodeProto>,
            shape: Vec<i64>,
            w_dims: Vec<i64>,
            bias_dims: Vec<i64>,
        ) -> ModelProto {
            let k = w_dims[0];
            let n = w_dims[1];
            let mut nodes = vec![
                conv_node("c0", "input", "mid", "w0", 4, 4),
                reshape_node("r0", "mid", "head.shape", "flat"),
                matmul_node("mm0", "flat", "head.w", "mm"),
                add_node("ad0", "mm", "head.b", "output"),
            ];
            if let Some(x) = extra {
                nodes.push(x);
            }
            chain_model(
                nodes,
                vec![1, 4, 8, 8],
                vec![1, n],
                vec![
                    weight_tensor("w0", 4, 4, 2, 2),
                    int64_tensor("head.shape", vec![2], shape),
                    f32_tensor("head.w", w_dims, vec![0.0; (k * n) as usize]),
                    f32_tensor(
                        "head.b",
                        bias_dims.clone(),
                        vec![0.0; bias_dims[0] as usize],
                    ),
                ],
            )
        }

        // THE fixture: the full MNIST graph lowers with the head
        // attached — trunk 2 convs + 2 pools, head 256->10, the real
        // initializer names.
        #[test]
        fn mnist_full_head_ir() {
            let ir = parse(MNIST_FULL);
            assert_eq!(ir.convs.len(), 2);
            assert!(ir.convs[0].pool.is_some());
            assert!(ir.convs[1].pool.is_some());
            let h = ir.head.as_ref().expect("head");
            assert_eq!(h.input, "pool2_out");
            assert_eq!(h.output, "output");
            assert_eq!(h.weights, "head.weight");
            assert_eq!(h.bias, "head.bias");
            assert_eq!((h.in_features, h.out_features), (256, 10));
            // The head weights are REAL (nonzero) — 2560 f32 elements.
            let w = ir.tensor("head.weight").unwrap();
            assert_eq!(w.dims, vec![256, 10]);
            assert_eq!(w.data.len(), 2560);
            assert!(w.data.elem_f32(0) != 0.0 || w.data.elem_f32(1) != 0.0);
            let b = ir.tensor("head.bias").unwrap();
            assert_eq!(b.dims, vec![10]);
            assert_eq!(b.data.len(), 10);
        }

        // A well-formed synthetic head lowers to a HeadSpec.
        #[test]
        fn head_accepted() {
            let m = head_model(None, vec![1, 196], vec![196, 10], vec![10]);
            let ir = lower_model(&m).unwrap();
            assert_eq!(ir.convs.len(), 1);
            let h = ir.head.as_ref().expect("head");
            assert_eq!(h.input, "mid");
            assert_eq!((h.in_features, h.out_features), (196, 10));
        }

        // The Reshape's -1 dim is accepted (K from the MatMul weight).
        #[test]
        fn head_reshape_minus_one() {
            let m = head_model(None, vec![-1, 196], vec![196, 10], vec![10]);
            assert!(lower_model(&m).unwrap().head.is_some());
        }

        // The Reshape's K must agree with the MatMul weight's K.
        #[test]
        fn head_shape_disagrees_rejected() {
            let m = head_model(None, vec![1, 64], vec![196, 10], vec![10]);
            let e = lower_model(&m).unwrap_err();
            assert!(e.message.contains("head shapes disagree"), "{e}");
        }

        // Anything but MatMul/Add after the head's Reshape is rejected
        // (a conv inserted between the Reshape and the MatMul).
        #[test]
        fn conv_after_reshape_rejected() {
            let nodes = vec![
                conv_node("c0", "input", "mid", "w0", 4, 4),
                reshape_node("r0", "mid", "head.shape", "flat"),
                conv_node("c1", "flat", "mm_in", "w0", 4, 4),
                matmul_node("mm0", "mm_in", "head.w", "mm"),
                add_node("ad0", "mm", "head.b", "output"),
            ];
            let m = chain_model(
                nodes,
                vec![1, 4, 8, 8],
                vec![1, 10],
                vec![
                    weight_tensor("w0", 4, 4, 2, 2),
                    int64_tensor("head.shape", vec![2], vec![1, 196]),
                    f32_tensor("head.w", vec![196, 10], vec![0.0; 1960]),
                    f32_tensor("head.b", vec![10], vec![0.0; 10]),
                ],
            );
            let e = lower_model(&m).unwrap_err();
            assert!(e.message.contains("follows the head's Reshape"), "{e}");
        }

        // A head that does not complete (Reshape -> MatMul but no Add
        // to the graph output) is rejected.
        #[test]
        fn incomplete_head_rejected() {
            let nodes = vec![
                conv_node("c0", "input", "mid", "w0", 4, 4),
                reshape_node("r0", "mid", "head.shape", "flat"),
                matmul_node("mm0", "flat", "head.w", "output"),
            ];
            let m = chain_model(
                nodes,
                vec![1, 4, 8, 8],
                vec![1, 10],
                vec![
                    weight_tensor("w0", 4, 4, 2, 2),
                    int64_tensor("head.shape", vec![2], vec![1, 196]),
                    f32_tensor("head.w", vec![196, 10], vec![0.0; 1960]),
                ],
            );
            let e = lower_model(&m).unwrap_err();
            assert!(e.message.contains("incomplete"), "{e}");
        }

        // An Add without the preceding head MatMul is rejected.
        #[test]
        fn add_without_matmul_rejected() {
            let nodes = vec![
                conv_node("c0", "input", "mid", "w0", 4, 4),
                reshape_node("r0", "mid", "head.shape", "flat"),
                add_node("ad0", "flat", "head.b", "output"),
            ];
            let m = chain_model(
                nodes,
                vec![1, 4, 8, 8],
                vec![1, 10],
                vec![
                    weight_tensor("w0", 4, 4, 2, 2),
                    int64_tensor("head.shape", vec![2], vec![1, 196]),
                    f32_tensor("head.b", vec![10], vec![0.0; 10]),
                ],
            );
            let e = lower_model(&m).unwrap_err();
            assert!(e.message.contains("no preceding head MatMul"), "{e}");
        }

        // The head bias must have exactly N elements.
        #[test]
        fn head_bias_size_rejected() {
            let m = head_model(None, vec![1, 196], vec![196, 10], vec![3]);
            let e = lower_model(&m).unwrap_err();
            assert!(e.message.contains("head bias must be"), "{e}");
        }

        // A Reshape shape constant of the wrong element type is
        // rejected at the tensor parse.
        #[test]
        fn head_shape_not_int64_rejected() {
            let m = head_model(None, vec![1, 196], vec![196, 10], vec![10]);
            // Swap the shape constant for an f32 one.
            let mut model = m;
            for t in model.graph.initializers.iter_mut() {
                if t.name == "head.shape" {
                    t.data_type = crate::onnx::proto::DATA_TYPE_FLOAT;
                    t.raw_data = vec![0u8; 8];
                }
            }
            let e = lower_model(&model).unwrap_err();
            assert!(e.message.contains("must be an INT64 constant"), "{e}");
        }

        // An Add with the constant on the LEFT is still the head (the
        // data edge is the other side).
        #[test]
        fn head_add_const_first() {
            let nodes = vec![
                conv_node("c0", "input", "mid", "w0", 4, 4),
                reshape_node("r0", "mid", "head.shape", "flat"),
                matmul_node("mm0", "flat", "head.w", "mm"),
                add_node("ad0", "mm", "head.b", "output"),
            ];
            let mut m = chain_model(
                nodes,
                vec![1, 4, 8, 8],
                vec![1, 10],
                vec![
                    weight_tensor("w0", 4, 4, 2, 2),
                    int64_tensor("head.shape", vec![2], vec![1, 196]),
                    f32_tensor("head.w", vec![196, 10], vec![0.0; 1960]),
                    f32_tensor("head.b", vec![10], vec![0.0; 10]),
                ],
            );
            // Flip the Add's inputs: constant first.
            for n in m.graph.nodes.iter_mut() {
                if n.op_type == "Add" {
                    n.inputs.reverse();
                }
            }
            let ir = lower_model(&m).unwrap();
            assert_eq!(ir.head.as_ref().unwrap().bias, "head.b");
        }

        // A second MatMul after the completed head is rejected.
        #[test]
        fn head_double_matmul_rejected() {
            let extra = matmul_node("mm1", "output", "head.w", "dead");
            let m = head_model(Some(extra), vec![1, 196], vec![196, 10], vec![10]);
            let e = lower_model(&m).unwrap_err();
            assert!(e.message.contains("completed classifier head"), "{e}");
        }

        // The unused Attribute import mirror (keeps the helper honest).
        #[test]
        fn head_attributes_rejected() {
            let mut n = reshape_node("r0", "mid", "head.shape", "flat");
            n.attributes.push(AttributeProto {
                name: "x".into(),
                value: Attribute::Int(1),
            });
            let nodes = vec![
                conv_node("c0", "input", "mid", "w0", 4, 4),
                n,
                matmul_node("mm0", "flat", "head.w", "output"),
            ];
            let m = chain_model(
                nodes,
                vec![1, 4, 8, 8],
                vec![1, 10],
                vec![
                    weight_tensor("w0", 4, 4, 2, 2),
                    int64_tensor("head.shape", vec![2], vec![1, 196]),
                    f32_tensor("head.w", vec![196, 10], vec![0.0; 1960]),
                ],
            );
            let e = lower_model(&m).unwrap_err();
            assert!(e.message.contains("Reshape with attributes"), "{e}");
        }
    }

    mod maxpool_tests {
        use super::*;
        use crate::onnx::proto::{Attribute, AttributeProto};

        fn attr_ints(name: &str, v: Vec<i64>) -> AttributeProto {
            AttributeProto {
                name: name.into(),
                value: Attribute::Ints(v),
            }
        }

        fn attr_int(name: &str, v: i64) -> AttributeProto {
            AttributeProto {
                name: name.into(),
                value: Attribute::Int(v),
            }
        }

        const CONV_RELU_POOL: &[u8] = include_bytes!("testdata/conv_relu_pool.onnx");

        fn maxpool_node(
            name: &str,
            input: &str,
            output: &str,
            k: [i64; 2],
            s: [i64; 2],
        ) -> crate::onnx::proto::NodeProto {
            crate::onnx::proto::NodeProto {
                name: name.into(),
                op_type: "MaxPool".into(),
                inputs: vec![input.into()],
                outputs: vec![output.into()],
                attributes: vec![
                    attr_ints("kernel_shape", k.to_vec()),
                    attr_ints("strides", s.to_vec()),
                    attr_ints("pads", vec![0, 0, 0, 0]),
                ],
            }
        }

        #[test]
        fn conv_relu_pool_ir() {
            let ir = parse(CONV_RELU_POOL);
            assert_eq!(ir.convs.len(), 1);
            let c = &ir.convs[0];
            assert!(c.post_relu, "the Relu folds into the conv");
            let pool = c.pool.as_ref().expect("the MaxPool attaches to the conv");
            assert_eq!(pool.kernel, [2, 2]);
            assert_eq!(pool.strides, [2, 2]);
            assert_eq!(pool.pads, [0, 0, 0, 0]);
            assert_eq!(pool.input, "mid0");
            assert_eq!(pool.output, "output");
        }

        #[test]
        fn pool_on_input_rejected() {
            let m = chain_model(
                vec![
                    maxpool_node("p0", "input", "t0", [2, 2], [2, 2]),
                    conv_node("c0", "t0", "output", "w0", 4, 4),
                ],
                vec![1, 4, 8, 8],
                vec![1, 4, 7, 7],
                vec![weight_tensor("w0", 4, 4, 2, 2)],
            );
            let e = lower_model(&m).unwrap_err();
            assert!(e.message.contains("MaxPool 'p0' consumes 'input'"), "{e}");
            assert!(e.message.contains("does not come from a Conv"), "{e}");
        }

        #[test]
        fn consecutive_pools_rejected() {
            let m = chain_model(
                vec![
                    conv_node("c0", "input", "mid", "w0", 4, 4),
                    maxpool_node("p0", "mid", "t0", [2, 2], [2, 2]),
                    maxpool_node("p1", "t0", "output", [1, 1], [1, 1]),
                ],
                vec![1, 4, 8, 8],
                vec![1, 4, 4, 4],
                vec![weight_tensor("w0", 4, 4, 2, 2)],
            );
            let e = lower_model(&m).unwrap_err();
            assert!(e.message.contains("MaxPool 'p1' consumes 't0'"), "{e}");
            assert!(e.message.contains("directly after another MaxPool"), "{e}");
        }

        #[test]
        fn pool_ceil_mode_rejected() {
            let m = chain_model(
                vec![
                    conv_node("c0", "input", "mid", "w0", 4, 4),
                    crate::onnx::proto::NodeProto {
                        name: "p0".into(),
                        op_type: "MaxPool".into(),
                        inputs: vec!["mid".into()],
                        outputs: vec!["output".into()],
                        attributes: vec![
                            attr_ints("kernel_shape", vec![2, 2]),
                            attr_ints("strides", vec![2, 2]),
                            attr_int("ceil_mode", 1),
                        ],
                    },
                ],
                vec![1, 4, 8, 8],
                vec![1, 4, 4, 4],
                vec![weight_tensor("w0", 4, 4, 2, 2)],
            );
            let e = lower_model(&m).unwrap_err();
            assert!(e.message.contains("ceil_mode 1 not supported"), "{e}");
        }

        #[test]
        fn pool_dilations_rejected() {
            let m = chain_model(
                vec![
                    conv_node("c0", "input", "mid", "w0", 4, 4),
                    crate::onnx::proto::NodeProto {
                        name: "p0".into(),
                        op_type: "MaxPool".into(),
                        inputs: vec!["mid".into()],
                        outputs: vec!["output".into()],
                        attributes: vec![
                            attr_ints("kernel_shape", vec![2, 2]),
                            attr_ints("strides", vec![2, 2]),
                            attr_ints("dilations", vec![2, 2]),
                        ],
                    },
                ],
                vec![1, 4, 8, 8],
                vec![1, 4, 4, 4],
                vec![weight_tensor("w0", 4, 4, 2, 2)],
            );
            let e = lower_model(&m).unwrap_err();
            assert!(e.message.contains("pool dilations"), "{e}");
        }

        #[test]
        fn pool_kernel_missing_rejected() {
            let m = chain_model(
                vec![
                    conv_node("c0", "input", "mid", "w0", 4, 4),
                    crate::onnx::proto::NodeProto {
                        name: "p0".into(),
                        op_type: "MaxPool".into(),
                        inputs: vec!["mid".into()],
                        outputs: vec!["output".into()],
                        attributes: vec![attr_ints("strides", vec![2, 2])],
                    },
                ],
                vec![1, 4, 8, 8],
                vec![1, 4, 4, 4],
                vec![weight_tensor("w0", 4, 4, 2, 2)],
            );
            let e = lower_model(&m).unwrap_err();
            assert!(e.message.contains("requires a kernel_shape"), "{e}");
        }
    }
}
