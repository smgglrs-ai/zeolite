//! Model inspection: `zeolite inspect-model <model.onnx>`. A SEPARATE,
//! LENIENT walk over the protobuf wire format — deliberately NOT the
//! compiler's strict path. proto.rs (the compile front-end) rejects every
//! field it does not model, which is the right discipline for compilation
//! (a parser that silently drops fields produces wrong models), but real
//! models carry producer metadata (ModelProto fields 2-6), doc strings,
//! external-data annotations and unknown ops that inspection must be able
//! to LOOK AT to report what blocks compilation. This module skips
//! unknown fields instead of rejecting them and never lowers to the
//! compiler IR — the compile path (parse_onnx_model -> ir::lower_model ->
//! compile::lower) is untouched, and `inspect-model` on a model the
//! compiler accepts prints exactly the same op list the strict parser
//! would produce.
//!
//! The report: op list in execution order, graph inputs/outputs and every
//! ValueInfo shape, initializer sizes, and FOR EACH CONV the envelope
//! check against today's supported family (compile.rs's constraints,
//! re-derived here so inspection can report ALL failed constraints, not
//! just the first — compile::lower stops at the first violation, an
//! inspector should list them all).

use crate::onnx::ir::{AutoPad, ConvSpec, ElemType};
use crate::onnx::pb::{PbErrorAt, Reader, WIRE_FIXED32, WIRE_FIXED64, WIRE_LEN, WIRE_VARINT};
use crate::onnx::proto::OnnxError;

/// onnx.proto3 TensorProto.DataType names (the ones the report prints).
fn data_type_name(t: i32) -> &'static str {
    match t {
        1 => "f32",
        2 => "u8",
        3 => "i8",
        4 => "u16",
        5 => "i16",
        6 => "i32",
        7 => "i64",
        8 => "string",
        9 => "bool",
        10 => "f16",
        11 => "f64",
        12 => "u32",
        13 => "u64",
        14 => "bf16",
        _ => "other",
    }
}

fn elem_type(t: i32) -> Option<ElemType> {
    match t {
        1 => Some(ElemType::F32),
        10 => Some(ElemType::F16),
        _ => None,
    }
}

#[derive(Debug, Clone)]
pub struct InspNode {
    pub name: String,
    pub op_type: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub attrs: Vec<(String, InspAttr)>,
}

#[derive(Debug, Clone)]
pub enum InspAttr {
    Int(i64),
    Float(f32),
    Str(String),
    Ints(Vec<i64>),
    Floats(Vec<f32>),
    Other(i64),
}

impl InspAttr {
    fn ints(&self) -> Option<&[i64]> {
        match self {
            InspAttr::Ints(v) => Some(v),
            InspAttr::Int(v) => Some(std::slice::from_ref(v)),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct InspTensor {
    pub name: String,
    pub data_type: i32,
    pub dims: Vec<i64>,
    /// Payload size in bytes (raw_data length, or float/double data
    /// elements * width). External-data tensors report 0 with a note.
    pub data_bytes: usize,
    pub external: bool,
}

#[derive(Debug, Clone)]
pub struct InspValueInfo {
    pub name: String,
    pub elem_type: i32,
    /// None = dynamic (dim_param) dimension.
    pub dims: Vec<Option<i64>>,
}

#[derive(Debug, Clone)]
pub struct InspModel {
    pub ir_version: i64,
    pub producer: String,
    pub opset_version: i64,
    pub graph_name: String,
    pub nodes: Vec<InspNode>,
    pub initializers: Vec<InspTensor>,
    pub inputs: Vec<InspValueInfo>,
    pub outputs: Vec<InspValueInfo>,
    pub value_info: Vec<InspValueInfo>,
}

fn at(offset: usize, message: String) -> OnnxError {
    OnnxError { message, offset }
}

/// Skip one field value of the given wire type (the lenient part:
/// unknown fields are stepped over, not rejected).
fn skip_field(r: &mut Reader<'_>, wire_type: u32) -> Result<(), PbErrorAt> {
    match wire_type {
        WIRE_VARINT => {
            r.varint()?;
        }
        WIRE_FIXED64 => {
            r.fixed64()?;
        }
        WIRE_LEN => {
            r.len_delim()?;
        }
        WIRE_FIXED32 => {
            r.fixed32()?;
        }
        w => {
            let pos = r.pos();
            return Err(PbErrorAt {
                kind: crate::onnx::pb::PbError::BadWireType(w),
                offset: pos,
            });
        }
    }
    Ok(())
}

/// Repeated int64 (packed or unpacked).
fn ints_field(r: &mut Reader<'_>, wire_type: u32, out: &mut Vec<i64>) -> Result<(), PbErrorAt> {
    match wire_type {
        WIRE_VARINT => out.push(r.varint()? as i64),
        WIRE_LEN => {
            let s = r.len_delim()?;
            let mut sub = Reader::new(s);
            while !sub.at_end() {
                out.push(sub.varint()? as i64);
            }
        }
        WIRE_FIXED32 => {
            r.fixed32()?;
        }
        WIRE_FIXED64 => {
            r.fixed64()?;
        }
        w => {
            let pos = r.pos();
            return Err(PbErrorAt {
                kind: crate::onnx::pb::PbError::BadWireType(w),
                offset: pos,
            });
        }
    }
    Ok(())
}

fn parse_node(buf: &[u8]) -> Result<InspNode, OnnxError> {
    let mut r = Reader::new(buf);
    let mut node = InspNode {
        name: String::new(),
        op_type: String::new(),
        inputs: Vec::new(),
        outputs: Vec::new(),
        attrs: Vec::new(),
    };
    while !r.at_end() {
        let (field, wt) = r.tag().map_err(|e| wire_err("NodeProto", e))?;
        match (field, wt) {
            (1, WIRE_LEN) => node.inputs.push(r.string()?.to_owned()),
            (2, WIRE_LEN) => node.outputs.push(r.string()?.to_owned()),
            (3, WIRE_LEN) => node.name = r.string()?.to_owned(),
            (4, WIRE_LEN) => node.op_type = r.string()?.to_owned(),
            (5, WIRE_LEN) => {
                let a = r.len_delim().map_err(|e| wire_err("NodeProto", e))?;
                node.attrs.push(parse_attribute(a)?);
            }
            _ => skip_field(&mut r, wt).map_err(|e| wire_err("NodeProto", e))?,
        }
    }
    Ok(node)
}

fn parse_attribute(buf: &[u8]) -> Result<(String, InspAttr), OnnxError> {
    let mut r = Reader::new(buf);
    let mut name = String::new();
    let mut attr_type = 0i64;
    let mut i = 0i64;
    let mut f = 0f32;
    let mut s = Vec::new();
    let mut ints = Vec::new();
    let mut floats = Vec::new();
    while !r.at_end() {
        let (field, wt) = r.tag().map_err(|e| wire_err("AttributeProto", e))?;
        match (field, wt) {
            (1, WIRE_LEN) => name = r.string()?.to_owned(),
            (2, WIRE_FIXED32) => f = f32::from_bits(r.fixed32()?),
            (2, WIRE_LEN) => {
                // packed floats
                let p = r.len_delim().map_err(|e| wire_err("AttributeProto", e))?;
                for c in p.chunks_exact(4) {
                    floats.push(f32::from_bits(u32::from_le_bytes(c.try_into().unwrap())));
                }
            }
            (3, WIRE_VARINT) => i = r.varint()? as i64,
            (4, WIRE_LEN) => s = r.len_delim()?.to_vec(),
            (7, WIRE_FIXED32) => floats.push(f32::from_bits(r.fixed32()?)),
            (7, WIRE_LEN) => {
                let p = r.len_delim().map_err(|e| wire_err("AttributeProto", e))?;
                for c in p.chunks_exact(4) {
                    floats.push(f32::from_bits(u32::from_le_bytes(c.try_into().unwrap())));
                }
            }
            (8, _) => {
                ints_field(&mut r, wt, &mut ints).map_err(|e| wire_err("AttributeProto", e))?
            }
            (20, WIRE_VARINT) => attr_type = r.varint()? as i64,
            _ => skip_field(&mut r, wt).map_err(|e| wire_err("AttributeProto", e))?,
        }
    }
    // onnx.proto3 AttributeProto type enum: FLOAT=1, INT=2, STRING=3,
    // TENSOR=4, GRAPH=5, FLOATS=6, INTS=7, STRINGS=8, TENSORS=9, ...
    let value = match attr_type {
        1 => InspAttr::Float(f),
        2 => InspAttr::Int(i),
        3 => InspAttr::Str(String::from_utf8_lossy(&s).into_owned()),
        6 => InspAttr::Floats(floats),
        7 => InspAttr::Ints(ints),
        t => InspAttr::Other(t),
    };
    Ok((name, value))
}

fn parse_value_info(buf: &[u8]) -> Result<InspValueInfo, OnnxError> {
    let mut r = Reader::new(buf);
    let mut vi = InspValueInfo {
        name: String::new(),
        elem_type: 0,
        dims: Vec::new(),
    };
    while !r.at_end() {
        let (field, wt) = r.tag().map_err(|e| wire_err("ValueInfoProto", e))?;
        match (field, wt) {
            (1, WIRE_LEN) => vi.name = r.string()?.to_owned(),
            (2, WIRE_LEN) => {
                let t = r.len_delim().map_err(|e| wire_err("ValueInfoProto", e))?;
                // TypeProto: only the tensor arm (field 1) is decoded;
                // sequence/map arms leave elem_type 0 (printed "other").
                let mut tr = Reader::new(t);
                while !tr.at_end() {
                    let (tf, twt) = tr.tag().map_err(|e| wire_err("TypeProto", e))?;
                    match (tf, twt) {
                        (1, WIRE_LEN) => {
                            let tt = tr.len_delim().map_err(|e| wire_err("TypeProto", e))?;
                            let mut ttr = Reader::new(tt);
                            while !ttr.at_end() {
                                let (f2, w2) =
                                    ttr.tag().map_err(|e| wire_err("TypeProto.Tensor", e))?;
                                match (f2, w2) {
                                    (1, WIRE_VARINT) => vi.elem_type = ttr.varint()? as i32,
                                    (2, WIRE_LEN) => {
                                        let sh = ttr
                                            .len_delim()
                                            .map_err(|e| wire_err("TypeProto.Tensor", e))?;
                                        vi.dims = parse_shape(sh)?;
                                    }
                                    _ => skip_field(&mut ttr, w2)
                                        .map_err(|e| wire_err("TypeProto.Tensor", e))?,
                                }
                            }
                        }
                        _ => skip_field(&mut tr, twt).map_err(|e| wire_err("TypeProto", e))?,
                    }
                }
            }
            _ => skip_field(&mut r, wt).map_err(|e| wire_err("ValueInfoProto", e))?,
        }
    }
    Ok(vi)
}

fn parse_shape(buf: &[u8]) -> Result<Vec<Option<i64>>, OnnxError> {
    let mut r = Reader::new(buf);
    let mut dims = Vec::new();
    while !r.at_end() {
        let (field, wt) = r.tag().map_err(|e| wire_err("TensorShapeProto", e))?;
        match (field, wt) {
            (1, WIRE_LEN) => {
                let d = r.len_delim().map_err(|e| wire_err("TensorShapeProto", e))?;
                let mut dr = Reader::new(d);
                let mut dim: Option<i64> = None; // no dim_value => dynamic
                while !dr.at_end() {
                    let (df, dwt) = dr.tag().map_err(|e| wire_err("Dimension", e))?;
                    match (df, dwt) {
                        (1, WIRE_VARINT) => dim = Some(dr.varint()? as i64),
                        _ => skip_field(&mut dr, dwt).map_err(|e| wire_err("Dimension", e))?,
                    }
                }
                dims.push(dim);
            }
            _ => skip_field(&mut r, wt).map_err(|e| wire_err("TensorShapeProto", e))?,
        }
    }
    Ok(dims)
}

fn parse_tensor(buf: &[u8]) -> Result<InspTensor, OnnxError> {
    let mut r = Reader::new(buf);
    let mut t = InspTensor {
        name: String::new(),
        data_type: 0,
        dims: Vec::new(),
        data_bytes: 0,
        external: false,
    };
    let mut float_elems = 0usize;
    let mut double_elems = 0usize;
    while !r.at_end() {
        let (field, wt) = r.tag().map_err(|e| wire_err("TensorProto", e))?;
        match (field, wt) {
            (1, _) => {
                ints_field(&mut r, wt, &mut t.dims).map_err(|e| wire_err("TensorProto", e))?
            }
            (2, WIRE_VARINT) => t.data_type = r.varint()? as i32,
            (4, WIRE_FIXED32) => {
                r.fixed32()?;
                float_elems += 1;
            }
            (4, WIRE_LEN) => {
                let p = r.len_delim().map_err(|e| wire_err("TensorProto", e))?;
                float_elems += p.len() / 4;
            }
            (5, WIRE_LEN) => {
                // Segment { begin = 1, end = 2 } — skipped (raw_data size
                // is what the report needs).
                r.len_delim()?;
            }
            (8, WIRE_LEN) => t.name = r.string()?.to_owned(),
            (9, WIRE_LEN) => t.data_bytes = r.len_delim()?.len(),
            (11, WIRE_FIXED64) => {
                r.fixed64()?;
                double_elems += 1;
            }
            (11, WIRE_LEN) => {
                let p = r.len_delim().map_err(|e| wire_err("TensorProto", e))?;
                double_elems += p.len() / 8;
            }
            (13, WIRE_LEN) => {
                // external_data (StringStringEntryProto) — mark external.
                r.len_delim()?;
                t.external = true;
            }
            (14, WIRE_VARINT) => {
                r.varint()?; // data_location
            }
            _ => skip_field(&mut r, wt).map_err(|e| wire_err("TensorProto", e))?,
        }
    }
    if t.data_bytes == 0 && t.external {
        // size unknown without loading the external file
    } else if t.data_bytes == 0 {
        t.data_bytes = float_elems * 4 + double_elems * 8;
    }
    Ok(t)
}

fn wire_err(msg: &str, e: PbErrorAt) -> OnnxError {
    OnnxError {
        message: format!("{msg}: {e}"),
        offset: e.offset,
    }
}

fn parse_graph(buf: &[u8]) -> Result<InspModel, OnnxError> {
    let mut r = Reader::new(buf);
    let mut m = InspModel {
        ir_version: 0,
        producer: String::new(),
        opset_version: 0,
        graph_name: String::new(),
        nodes: Vec::new(),
        initializers: Vec::new(),
        inputs: Vec::new(),
        outputs: Vec::new(),
        value_info: Vec::new(),
    };
    while !r.at_end() {
        let (field, wt) = r.tag().map_err(|e| wire_err("GraphProto", e))?;
        match (field, wt) {
            (1, WIRE_LEN) => m.nodes.push(parse_node(
                r.len_delim().map_err(|e| wire_err("GraphProto", e))?,
            )?),
            (2, WIRE_LEN) => m.graph_name = r.string()?.to_owned(),
            (5, WIRE_LEN) => m.initializers.push(parse_tensor(
                r.len_delim().map_err(|e| wire_err("GraphProto", e))?,
            )?),
            (11, WIRE_LEN) => m.inputs.push(parse_value_info(
                r.len_delim().map_err(|e| wire_err("GraphProto", e))?,
            )?),
            (12, WIRE_LEN) => m.outputs.push(parse_value_info(
                r.len_delim().map_err(|e| wire_err("GraphProto", e))?,
            )?),
            (13, WIRE_LEN) => m.value_info.push(parse_value_info(
                r.len_delim().map_err(|e| wire_err("GraphProto", e))?,
            )?),
            _ => skip_field(&mut r, wt).map_err(|e| wire_err("GraphProto", e))?,
        }
    }
    Ok(m)
}

/// The lenient entry point: real-world ONNX in, a structural view out.
pub fn parse_lenient(bytes: &[u8]) -> Result<InspModel, OnnxError> {
    let mut r = Reader::new(bytes);
    let mut graph: Option<InspModel> = None;
    let mut ir_version = 0i64;
    let mut producer = String::new();
    let mut opset_version = 0i64;
    while !r.at_end() {
        let (field, wt) = r.tag().map_err(|e| wire_err("ModelProto", e))?;
        match (field, wt) {
            (1, WIRE_VARINT) => ir_version = r.varint()? as i64,
            (2, WIRE_LEN) => producer = r.string()?.to_owned(),
            (7, WIRE_LEN) => {
                graph = Some(parse_graph(
                    r.len_delim().map_err(|e| wire_err("ModelProto", e))?,
                )?)
            }
            (8, WIRE_LEN) => {
                // OperatorSetIdProto { domain = 1, version = 2 }
                let op = r.len_delim().map_err(|e| wire_err("ModelProto", e))?;
                let mut or = Reader::new(op);
                while !or.at_end() {
                    let (of, owt) = or.tag().map_err(|e| wire_err("OperatorSetIdProto", e))?;
                    match (of, owt) {
                        (2, WIRE_VARINT) => opset_version = or.varint()? as i64,
                        _ => skip_field(&mut or, owt)
                            .map_err(|e| wire_err("OperatorSetIdProto", e))?,
                    }
                }
            }
            _ => skip_field(&mut r, wt).map_err(|e| wire_err("ModelProto", e))?,
        }
    }
    let mut m = graph.ok_or_else(|| at(0, "ModelProto: no graph".into()))?;
    m.ir_version = ir_version;
    m.producer = producer;
    m.opset_version = opset_version;
    Ok(m)
}

// --- the envelope check ------------------------------------------------------
//
// compile::lower's constraints (docs/dpu-field-derivation.md section (e)),
// re-derived so ALL failures are reported at once. The limits are
// compile.rs's public constants — import them, never re-define.

fn conv_attr<'a>(node: &'a InspNode, name: &str) -> Option<&'a InspAttr> {
    node.attrs.iter().find(|(n, _)| n == name).map(|(_, v)| v)
}

fn conv_attr_ints(node: &InspNode, name: &str) -> Vec<i64> {
    conv_attr(node, name)
        .and_then(|a| a.ints())
        .map(|v| v.to_vec())
        .unwrap_or_default()
}

/// All failed envelope constraints for one Conv node, in compile.rs's
/// order. Empty = the conv fits today's supported family (as far as
/// static analysis can tell).
pub fn conv_envelope_failures(m: &InspModel, node: &InspNode) -> Vec<String> {
    let mut fail = Vec::new();
    let node_name = if node.name.is_empty() {
        &node.op_type
    } else {
        &node.name
    };

    // Resolve the input's shape: graph input > value_info > unknown.
    let find_vi = |name: &str| -> Option<&InspValueInfo> {
        m.inputs
            .iter()
            .chain(m.value_info.iter())
            .chain(m.outputs.iter())
            .find(|v| v.name == name)
    };
    let weights = m
        .initializers
        .iter()
        .find(|t| node.inputs.get(1) == Some(&t.name));
    let Some(w) = weights else {
        fail.push(format!(
            "{node_name}: weight '{}' is not a constant initializer",
            node.inputs.get(1).map(String::as_str).unwrap_or("?")
        ));
        return fail;
    };
    if w.dims.len() != 4 {
        fail.push(format!(
            "{node_name}: weights are rank {} (2-D conv needs OIYX rank 4)",
            w.dims.len()
        ));
        return fail;
    }
    let (out_c, in_c, kh, kw) = (w.dims[0], w.dims[1], w.dims[2], w.dims[3]);

    // Element types.
    let w_elem = elem_type(w.data_type);
    if w_elem.is_none() {
        fail.push(format!(
            "{node_name}: weight element type {} ({}) — only FLOAT/FLOAT16",
            w.data_type,
            data_type_name(w.data_type)
        ));
    }
    if let Some(vi) = find_vi(&node.inputs[0]) {
        if vi.elem_type != 10 {
            fail.push(format!(
                "{node_name}: input '{}' is {} — the NCE compute path is f16 \
                 (re-export the graph with FLOAT16 inputs; the extraction \
                 script does this)",
                node.inputs[0],
                data_type_name(vi.elem_type)
            ));
        }
    } else {
        fail.push(format!(
            "{node_name}: no shape information for input '{}' (not a graph \
             input and not in value_info)",
            node.inputs[0]
        ));
    }

    // Attributes.
    let pads = conv_attr_ints(node, "pads");
    let strides = if conv_attr(node, "strides").is_some() {
        conv_attr_ints(node, "strides")
    } else {
        vec![1, 1]
    };
    let dilations = if conv_attr(node, "dilations").is_some() {
        conv_attr_ints(node, "dilations")
    } else {
        vec![1, 1]
    };
    let group = match conv_attr(node, "group") {
        Some(InspAttr::Int(v)) => *v,
        _ => 1,
    };
    let auto_pad = match conv_attr(node, "auto_pad") {
        Some(InspAttr::Str(s)) => s.clone(),
        _ => String::new(),
    };
    if group != 1 {
        fail.push(format!("{node_name}: grouped conv (group={group})"));
    }
    if dilations != [1, 1] {
        fail.push(format!(
            "{node_name}: dilations {:?} — the NCE IDU has no dilation",
            dilations
        ));
    }
    if kh < 1
        || kh > crate::onnx::compile::MAX_KERNEL
        || kw < 1
        || kw > crate::onnx::compile::MAX_KERNEL
    {
        fail.push(format!(
            "{node_name}: kernel {kh}x{kw} outside 1..={} (4-bit register fields)",
            crate::onnx::compile::MAX_KERNEL
        ));
    }
    for (axis, s) in [
        ("h", strides[0]),
        ("w", strides.get(1).copied().unwrap_or(1)),
    ] {
        if s < 1 || s > crate::onnx::compile::MAX_STRIDE {
            fail.push(format!(
                "{node_name}: stride_{axis} {s} outside 1..={} (3-bit field)",
                crate::onnx::compile::MAX_STRIDE
            ));
        }
    }
    if in_c > 4 && in_c % 16 != 0 {
        fail.push(format!(
            "{node_name}: C_in = {in_c} — 5..15 (non-multiple-of-16) needs the \
             cm z-group interleave (open item); supported: <= 4 or multiple of 16"
        ));
    } else if in_c < 4 && in_c >= 1 {
        // Hardware-probed 2026-11-27 (docs/real-models.md): C_in=4 passes,
        // C_in 1..3 mismatches — the cm-compressed packed-activation path
        // is only proven at C_in=4. Zero-padding the channels to 4 (the
        // extraction script's --pad-channels 4) is numerically identical.
        fail.push(format!(
            "{node_name}: C_in = {in_c} — only C_in=4 is hardware-proven on \
             the cm-compressed path (C_in 1..3 mismatch, probed 2026-11-27); \
             zero-pad the channels to 4 (extract-conv.py --pad-channels 4)"
        ));
    }

    // Shape math through the strict front-end's inference helpers.
    if let Some(vi) = find_vi(&node.inputs[0]) {
        let static_dims: Option<Vec<i64>> = if vi.dims.iter().all(|d| d.is_some()) {
            Some(vi.dims.iter().map(|d| d.unwrap()).collect())
        } else {
            None
        };
        if vi.dims.len() != 4 {
            fail.push(format!(
                "{node_name}: input '{}' is rank {} (NCHW rank 4 required)",
                node.inputs[0],
                vi.dims.len()
            ));
        } else if static_dims.is_none() {
            fail.push(format!(
                "{node_name}: input '{}' has a dynamic dimension",
                node.inputs[0]
            ));
        } else {
            let input_dims = static_dims.unwrap();
            if input_dims[0] != 1 {
                fail.push(format!(
                    "{node_name}: batch size {} — the NCE workload is single-batch",
                    input_dims[0]
                ));
            }
            let ap = match auto_pad.as_str() {
                "SAME_UPPER" => AutoPad::SameUpper,
                "SAME_LOWER" => AutoPad::SameLower,
                "VALID" => AutoPad::Valid,
                _ => AutoPad::NotSet,
            };
            // auto_pad models carry no explicit pads — default zeros;
            // effective_pads derives them.
            let p4 = if pads.len() == 4 {
                [pads[0], pads[1], pads[2], pads[3]]
            } else if ap == AutoPad::NotSet {
                [0, 0, 0, 0]
            } else {
                [0, 0, 0, 0]
            };
            let s2 = if strides.len() == 2 {
                [strides[0], strides[1]]
            } else {
                [1, 1]
            };
            let d2 = if dilations.len() == 2 {
                [dilations[0], dilations[1]]
            } else {
                [1, 1]
            };
            let spec = ConvSpec {
                input: node.inputs[0].clone(),
                output: node.outputs[0].clone(),
                weights: node.inputs[1].clone(),
                bias: node.inputs.get(2).cloned(),
                pads: p4,
                strides: s2,
                dilations: d2,
                group,
                auto_pad: ap,
                in_channels: in_c,
                out_channels: out_c,
                kernel: [kh, kw],
                post_relu: false,
                pool: None,
            };
            match crate::onnx::infer::effective_pads(
                [input_dims[2], input_dims[3]],
                spec.kernel,
                spec.strides,
                spec.dilations,
                spec.auto_pad,
                spec.pads,
            ) {
                Ok(p) => {
                    for (axis, side) in [("h", 0usize), ("w", 1usize)] {
                        for v in [p[side][0], p[side][1]] {
                            if v > crate::onnx::compile::MAX_PAD {
                                fail.push(format!(
                                    "{node_name}: {axis} pad {v} exceeds the 3-bit \
                                     IDU pad_count field (max {})",
                                    crate::onnx::compile::MAX_PAD
                                ));
                            }
                        }
                    }
                    match crate::onnx::infer::conv_output_shape(&spec, &input_dims) {
                        Ok(shape) => {
                            let n_tiles = crate::workload_dpu_gen::DpuConvSpec {
                                task: crate::workload_dpu_gen::DpuTaskType::Conv,
                                c_in: spec.in_channels.max(1) as usize,
                                c_out: spec.out_channels.max(1) as usize,
                                kernel_h: spec.kernel[0] as usize,
                                kernel_w: spec.kernel[1] as usize,
                                stride_y: spec.strides[0] as usize,
                                stride_x: spec.strides[1] as usize,
                                pad_top: p[0][0] as usize,
                                pad_bottom: p[0][1] as usize,
                                pad_left: p[1][0] as usize,
                                pad_right: p[1][1] as usize,
                                in_h: input_dims[2] as usize,
                                in_w: input_dims[3] as usize,
                                post_op: crate::workload_dpu_gen::DpuPostOp::None,
                                pallet: None,
                                fp_scale: None,
                            }
                            .tiles()
                            .len();
                            if n_tiles > crate::onnx::compile::MAX_TILES_PER_LAYER {
                                fail.push(format!(
                                    "{node_name}: output {}x{} needs {} \
                                     workload-split tiles (limit {} per layer — the \
                                     NPU40XX SplitLargeInvariants threshold)",
                                    shape[2],
                                    shape[3],
                                    n_tiles,
                                    crate::onnx::compile::MAX_TILES_PER_LAYER
                                ));
                            }
                        }
                        Err(e) => fail.push(format!("{node_name}: {}", e.0)),
                    }
                }
                Err(e) => fail.push(format!("{node_name}: {}", e.0)),
            }
        }
    }

    // Bias: constant initializer of [out_c], or a following Add (which the
    // extraction script folds).
    if let Some(bias_name) = node.inputs.get(2) {
        match m.initializers.iter().find(|t| t.name == *bias_name) {
            Some(b) if b.dims.len() == 1 && b.dims[0] == out_c => {}
            Some(b) => fail.push(format!(
                "{node_name}: bias '{}' has dims {:?} (expected [{out_c}])",
                b.name, b.dims
            )),
            None => fail.push(format!(
                "{node_name}: bias '{}' is not a constant initializer",
                bias_name
            )),
        }
    } else {
        // Look for a constant-Add consumer (the ONNX zoo's MNIST carries
        // the conv bias as a separate Add node).
        let out = &node.outputs[0];
        if let Some(add) = m
            .nodes
            .iter()
            .find(|n| n.op_type == "Add" && n.inputs.first().map(|i| i == out).unwrap_or(false))
        {
            let addend = &add.inputs[1];
            let b = m.initializers.iter().find(|t| t.name == *addend);
            match b {
                Some(b) if b.dims.iter().product::<i64>() == out_c => {
                    // foldable — note it in the report, not a failure
                }
                _ => fail.push(format!(
                    "{node_name}: the following Add '{}' has a non-constant or \
                     shape-mismatched addend — cannot fold as bias",
                    add.name
                )),
            }
        }
    }
    fail
}

fn fmt_dims(dims: &[Option<i64>]) -> String {
    dims.iter()
        .map(|d| match d {
            Some(v) => v.to_string(),
            None => "?".into(),
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// The full inspection report.
pub fn report(bytes: &[u8]) -> Result<String, OnnxError> {
    let m = parse_lenient(bytes)?;
    let mut out = String::new();
    out.push_str(&format!(
        "model: ir_version={} producer={:?} opset={} graph={:?}\n",
        m.ir_version, m.producer, m.opset_version, m.graph_name
    ));
    out.push_str(&format!(
        "nodes: {} ({} Conv), initializers: {}\n",
        m.nodes.len(),
        m.nodes.iter().filter(|n| n.op_type == "Conv").count(),
        m.initializers.len()
    ));

    out.push_str("inputs:\n");
    for vi in &m.inputs {
        out.push_str(&format!(
            "  {}: {} [{}]\n",
            vi.name,
            data_type_name(vi.elem_type),
            fmt_dims(&vi.dims)
        ));
    }
    out.push_str("outputs:\n");
    for vi in &m.outputs {
        out.push_str(&format!(
            "  {}: {} [{}]\n",
            vi.name,
            data_type_name(vi.elem_type),
            fmt_dims(&vi.dims)
        ));
    }
    if !m.value_info.is_empty() {
        out.push_str("value_info:\n");
        for vi in &m.value_info {
            out.push_str(&format!(
                "  {}: {} [{}]\n",
                vi.name,
                data_type_name(vi.elem_type),
                fmt_dims(&vi.dims)
            ));
        }
    }

    out.push_str("ops (execution order):\n");
    for (i, n) in m.nodes.iter().enumerate() {
        out.push_str(&format!(
            "  {:2}. {:12} {:24} {} -> {}\n",
            i,
            n.op_type,
            if n.name.is_empty() { "-" } else { &n.name },
            n.inputs.join(", "),
            n.outputs.join(", ")
        ));
    }

    out.push_str("initializers:\n");
    for t in &m.initializers {
        let elems: i64 = t.dims.iter().product();
        out.push_str(&format!(
            "  {}: {} {:?} = {} elems, {}{}\n",
            t.name,
            data_type_name(t.data_type),
            t.dims,
            elems,
            if t.external {
                "external data".to_string()
            } else {
                format!("{} B", t.data_bytes)
            },
            ""
        ));
    }

    let convs: Vec<&InspNode> = m.nodes.iter().filter(|n| n.op_type == "Conv").collect();
    if convs.len() != 1 {
        out.push_str(&format!(
            "envelope: {} Conv nodes — this compiler covers exactly one Conv \
             (multi-conv chains are the parallel worktree's extension)\n",
            convs.len()
        ));
    }
    for (idx, n) in convs.iter().enumerate() {
        let failures = conv_envelope_failures(&m, n);
        if failures.is_empty() {
            out.push_str(&format!(
                "envelope conv {idx} ('{}'): FITS today's supported family\n",
                if n.name.is_empty() {
                    &n.op_type
                } else {
                    &n.name
                }
            ));
        } else {
            out.push_str(&format!(
                "envelope conv {idx} ('{}'): {} constraint(s) fail:\n",
                if n.name.is_empty() {
                    &n.op_type
                } else {
                    &n.name
                },
                failures.len()
            ));
            for f in &failures {
                out.push_str(&format!("    - {f}\n"));
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GOLDEN_CONV: &[u8] = include_bytes!("testdata/golden_conv.onnx");
    const COMPILE_GATE: &[u8] = include_bytes!("testdata/compile_gate.onnx");
    const MATMUL: &[u8] = include_bytes!("testdata/matmul.onnx");
    const MNIST_CONV1: &[u8] = include_bytes!("testdata/mnist_conv1_16x16.onnx");
    const MNIST_CONV1_RELU: &[u8] = include_bytes!("testdata/mnist_conv1_relu_16x16.onnx");

    #[test]
    fn fixtures_inspect() {
        // The fixtures the strict compiler accepts must inspect cleanly,
        // with the same op list and a FITS verdict.
        for (name, bytes) in [
            ("golden_conv.onnx", GOLDEN_CONV),
            ("compile_gate.onnx", COMPILE_GATE),
        ] {
            let rep = report(bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(rep.contains("Conv"), "{name}: {rep}");
            assert!(rep.contains("FITS"), "{name}: {rep}");
        }
    }

    #[test]
    fn matmul_inspects_without_lowering() {
        // matmul.onnx is REJECTED by the compiler front-end (Conv only) —
        // inspection still walks it and reports the op.
        let rep = report(MATMUL).unwrap();
        assert!(rep.contains("MatMul"), "{rep}");
        assert!(!rep.contains("FITS"), "{rep}");
    }

    #[test]
    fn lenient_skips_producer_metadata() {
        // A model carrying producer_name (ModelProto field 2) — refused by
        // the strict parser, walked by the lenient one.
        let strict = crate::onnx::proto::parse_model(&[
            0x12, 0x06, b'p', b'y', b't', b'o', b'r', b'c', 0x3a, 0x00,
        ]);
        assert!(strict.is_err());
        let m =
            parse_lenient(&[0x12, 0x06, b'p', b'y', b't', b'o', b'r', b'c', 0x3a, 0x00]).unwrap();
        assert_eq!(m.producer, "pytorc");
    }

    #[test]
    fn mnist_conv1_fixture_fits() {
        // The real-MNIST-weights extraction (scripts/extract-conv.py):
        // must inspect as a single f16 Conv that FITS, and the strict
        // compiler must accept it — the inspect/compile pair on real
        // weights. C_in zero-padded 1->4 (the hardware-proven count),
        // input cropped 28x28 -> 16x16 (the single-workload tile limit).
        let rep = report(MNIST_CONV1).unwrap();
        assert!(rep.contains("Conv"), "{rep}");
        assert!(rep.contains("FITS"), "{rep}");
        let (compiled, _blob) = crate::onnx::compile::compile_model(MNIST_CONV1).unwrap();
        let c = &compiled.convs[0];
        assert_eq!(c.spec.c_in, 4);
        assert_eq!(c.spec.c_out, 8);
        assert_eq!(c.spec.kernel_h, 5);
        assert_eq!(c.bias.len(), 8);
        assert_eq!(compiled.input_dims, [1, 4, 16, 16]);
        assert_eq!(compiled.output_dims, [1, 8, 16, 16]);
        // The real weights: channel 0 of every KG slot is the trained
        // value, channels 1..3 are exact zeros (the padding).
        for o in 0..8usize {
            let w0 = c.weight_f32(o, 0, 0, 0);
            assert_ne!(w0, 0.0, "real weights must be nonzero (out ch {o})");
            assert_eq!(c.weight_f32(o, 1, 0, 0), 0.0);
            assert_eq!(c.weight_f32(o, 2, 0, 0), 0.0);
            assert_eq!(c.weight_f32(o, 3, 0, 0), 0.0);
        }
    }

    #[test]
    fn mnist_conv1_relu_fixture_fits() {
        // The conv1+Relu extraction: inspects as Conv + Relu with a FITS
        // verdict, and the strict compiler accepts it (the Relu folds).
        let rep = report(MNIST_CONV1_RELU).unwrap();
        assert!(rep.contains("Relu"), "{rep}");
        assert!(rep.contains("FITS"), "{rep}");
        let (compiled, _blob) = crate::onnx::compile::compile_model(MNIST_CONV1_RELU).unwrap();
        assert_eq!(
            compiled.convs[0].spec.post_op,
            crate::workload_dpu_gen::DpuPostOp::Relu
        );
    }

    #[test]
    fn cin_below_4_reported_as_gap() {
        // A synthetic C_in=1 conv (the unpadded MNIST conv1 shape): the
        // inspector must name the hardware-probed C_in 1..3 gap.
        let m = parse_lenient(MNIST_CONV1).unwrap();
        let mut node = m.nodes[0].clone();
        // Shrink the declared channels to 1 by hand: the weight dims drive
        // the check.
        let mut m2 = m.clone();
        m2.initializers[0].dims = vec![8, 1, 5, 5];
        m2.inputs[0].dims[1] = Some(1);
        node.inputs[0] = m2.inputs[0].name.clone();
        let failures = conv_envelope_failures(&m2, &node);
        assert!(
            failures
                .iter()
                .any(|f| f.contains("C_in = 1") && f.contains("hardware-proven")),
            "{failures:?}"
        );
    }
}
