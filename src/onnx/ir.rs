//! The compiler IR: the typed, validated structure the codegen stage
//! consumes. `ModelIr::from_proto` lowers a parsed onnx.proto3 subset —
//! every op outside the Conv milestone, every dynamic dimension, every
//! unsupported attribute is rejected here with a named error, so a model
//! that produces IR is one the codegen can actually emit.

use crate::onnx::proto::{
    Attribute, Dim, ModelProto, OnnxError, OnnxResult, TensorProto, ValueInfoProto,
    DATA_TYPE_FLOAT, DATA_TYPE_FLOAT16,
};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElemType {
    F32,
    F16,
}

/// Tensor element data. f16 is stored as raw bits (the NCE weight path is
/// bit-exact; never round-trips through f32).
#[derive(Debug, Clone, PartialEq)]
pub enum TensorData {
    F32(Vec<f32>),
    F16(Vec<u16>),
}

impl TensorData {
    pub fn len(&self) -> usize {
        match self {
            TensorData::F32(v) => v.len(),
            TensorData::F16(v) => v.len(),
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

#[derive(Debug, Clone)]
pub struct ModelIr {
    pub graph_name: String,
    pub inputs: Vec<TensorIr>,
    pub outputs: Vec<TensorIr>,
    pub tensors: Vec<Tensor>,
    pub convs: Vec<ConvSpec>,
}

impl ModelIr {
    pub fn tensor(&self, name: &str) -> Option<&Tensor> {
        self.tensors.iter().find(|t| t.name == name)
    }
}

fn err(message: String) -> OnnxError {
    OnnxError { message, offset: 0 }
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
    let elem = elem_type_of(t.data_type, &format!("TensorProto '{}'", t.name))?;
    let n_elems: i64 = t.dims.iter().product();
    if n_elems < 0 {
        return Err(err(format!("TensorProto '{}': negative dims", t.name)));
    }
    let data = match elem {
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
    let mut node_ops: Vec<&str> = Vec::new();
    for node in &model.graph.nodes {
        match node.op_type.as_str() {
            "Conv" => {
                conv_specs.push(Some(lower_conv(node, &tensor_map, &graph_inputs)?));
                pools.push(None);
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
                node_ops.push("MaxPool");
            }
            other => {
                return Err(err(format!(
                    "node '{}': op '{other}' not supported — this front-end \
                     covers Conv (chained), Identity pass-throughs and a fused \
                     Relu after a Conv only",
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
    // edge of node k is its inputs[0] (weights/bias are initializers).
    let mut consumers: HashMap<&str, Vec<usize>> = HashMap::new();
    for (k, node) in model.graph.nodes.iter().enumerate() {
        consumers
            .entry(node.inputs[0].as_str())
            .or_default()
            .push(k);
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
        assert!(err.message.contains("not supported"), "{err}");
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
        o: i64,
        i: i64,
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
