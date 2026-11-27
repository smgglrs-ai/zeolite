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

/// Lower a parsed model to the IR. Rejects every op this milestone does
/// not cover (Conv only — MatMul/eltwise arrive with the follow-up
/// front-end stages).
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

    let mut convs = Vec::new();
    for node in &model.graph.nodes {
        match node.op_type.as_str() {
            "Conv" => convs.push(lower_conv(node, &tensor_map, &graph_inputs)?),
            other => {
                return Err(err(format!(
                    "node '{}': op '{other}' not supported — this front-end \
                     covers Conv only",
                    if node.name.is_empty() {
                        &node.op_type
                    } else {
                        &node.name
                    }
                )))
            }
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
}
