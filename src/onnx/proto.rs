//! ONNX model subset — the messages the Conv front-end needs, decoded from
//! the protobuf wire format (pb.rs). Field numbers are translated from the
//! official onnx.proto3 (onnx/onnx.proto3 in the ONNX repo) — the proto file
//! is the reference spec; the protobuf library is NOT linked (repo rule:
//! libc only).
//!
//! Design rule: every field this module does not model is REJECTED with an
//! error naming the message, field number and byte offset. A parser that
//! silently drops fields produces wrong models, not errors. The trade-off
//! is deliberate: files carrying producer metadata (ModelProto fields
//! 2-6) or doc strings are refused rather than half-parsed.

use crate::onnx::pb::{PbErrorAt, Reader, WIRE_FIXED32, WIRE_LEN, WIRE_VARINT};
use std::fmt;

/// onnx.proto3: TensorProto.DataType — the only element types this
/// front-end consumes (the NCE weight/activation path).
pub const DATA_TYPE_FLOAT: i32 = 1;
pub const DATA_TYPE_INT64: i32 = 7;
pub const DATA_TYPE_FLOAT16: i32 = 10;

#[derive(Debug, Clone)]
pub struct OnnxError {
    pub message: String,
    pub offset: usize,
}

impl OnnxError {
    fn at(offset: usize, message: String) -> Self {
        OnnxError { message, offset }
    }

    pub fn unknown_field(msg: &str, field: u32, wire_type: u32, offset: usize) -> Self {
        Self::at(
            offset,
            format!(
                "{msg}: unknown/unsupported field {field} (wire type {wire_type}) — \
                 this ONNX subset rejects fields it does not model"
            ),
        )
    }

    pub fn missing(msg: &str, what: &str) -> Self {
        Self::at(0, format!("{msg}: required field {what} is absent"))
    }
}

impl fmt::Display for OnnxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} (at byte {})", self.message, self.offset)
    }
}

impl std::error::Error for OnnxError {}

impl From<PbErrorAt> for OnnxError {
    fn from(e: PbErrorAt) -> Self {
        OnnxError {
            message: format!("wire format: {e}"),
            offset: e.offset,
        }
    }
}

pub type OnnxResult<T> = Result<T, OnnxError>;

// onnx.proto3: ModelProto { int64 ir_version = 1; string producer_name = 2;
//   string producer_version = 3; string domain = 4; ... GraphProto graph = 7;
//   OperatorSetIdProto opset_import = 8; ... } — 2..6, 9+ rejected.
#[derive(Debug, Clone)]
pub struct ModelProto {
    pub ir_version: i64,
    pub opset_import: Vec<OperatorSetId>,
    pub graph: GraphProto,
}

// onnx.proto3: OperatorSetIdProto { string domain = 1; int64 version = 2; }
#[derive(Debug, Clone)]
pub struct OperatorSetId {
    pub domain: String,
    pub version: i64,
}

// onnx.proto3: GraphProto { NodeProto node = 1; string name = 2;
//   TensorProto initializer = 5; ValueInfoProto input = 11;
//   ValueInfoProto output = 12; ValueInfoProto value_info = 13; ... }
#[derive(Debug, Clone)]
pub struct GraphProto {
    pub name: String,
    pub nodes: Vec<NodeProto>,
    pub initializers: Vec<TensorProto>,
    pub inputs: Vec<ValueInfoProto>,
    pub outputs: Vec<ValueInfoProto>,
}

// onnx.proto3: NodeProto { string input = 1; string output = 2;
//   string name = 3; string op_type = 4; AttributeProto attribute = 5;
//   string doc_string = 6; string domain = 7; }
#[derive(Debug, Clone)]
pub struct NodeProto {
    pub name: String,
    pub op_type: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub attributes: Vec<AttributeProto>,
}

// onnx.proto3: AttributeProto { string name = 1; float f = 2; int64 i = 3;
//   bytes s = 4; ... int64 ints = 8; ... int32 type = 20; ... } — this
// front-end decodes INT (2), STRING (3) and INTS (7) attributes only.
#[derive(Debug, Clone, PartialEq)]
pub enum Attribute {
    Int(i64),
    String(Vec<u8>),
    Ints(Vec<i64>),
}

#[derive(Debug, Clone)]
pub struct AttributeProto {
    pub name: String,
    pub value: Attribute,
}

// onnx.proto3: ValueInfoProto { string name = 1; TypeProto type = 2;
//   string doc_string = 3; }
#[derive(Debug, Clone)]
pub struct ValueInfoProto {
    pub name: String,
    pub elem_type: i32,
    pub dims: Vec<Dim>,
}

/// onnx.proto3: TensorShapeProto.Dimension — dim_value = 1, dim_param = 2.
/// A dimension with neither field (or a dim_param) is dynamic.
#[derive(Debug, Clone, PartialEq)]
pub enum Dim {
    Fixed(i64),
    Dynamic,
}

// onnx.proto3: TensorProto { repeated int64 dims = 1; int32 data_type = 2;
//   Segment segment = 3; repeated float float_data = 4; ... string name = 8;
//   bytes raw_data = 9; ... }
#[derive(Debug, Clone)]
pub struct TensorProto {
    pub name: String,
    pub dims: Vec<i64>,
    pub data_type: i32,
    /// raw_data (field 9), when present.
    pub raw_data: Vec<u8>,
    /// float_data (field 4), packed or unpacked.
    pub float_data: Vec<f32>,
}

fn annotate(msg: &str, e: PbErrorAt) -> OnnxError {
    OnnxError {
        message: format!("{msg}: {e}"),
        offset: e.offset,
    }
}

/// Repeated int64 field: the wire format allows packed (one
/// length-delimited blob) or unpacked (one varint per occurrence).
fn ints_field(msg: &str, r: &mut Reader<'_>, wire_type: u32, out: &mut Vec<i64>) -> OnnxResult<()> {
    match wire_type {
        WIRE_VARINT => out.push(r.varint().map_err(|e| annotate(msg, e))? as i64),
        WIRE_LEN => {
            let s = r.len_delim().map_err(|e| annotate(msg, e))?;
            let mut sub = Reader::new(s);
            while !sub.at_end() {
                out.push(sub.varint().map_err(|e| annotate(msg, e))? as i64);
            }
        }
        w => {
            return Err(OnnxError::unknown_field(msg, 0, w, r.pos()));
        }
    }
    Ok(())
}

/// Repeated float field (fixed32 elements, packed or unpacked).
fn floats_field(
    msg: &str,
    r: &mut Reader<'_>,
    wire_type: u32,
    out: &mut Vec<f32>,
) -> OnnxResult<()> {
    match wire_type {
        WIRE_FIXED32 => out.push(f32::from_bits(r.fixed32().map_err(|e| annotate(msg, e))?)),
        WIRE_LEN => {
            let s = r.len_delim().map_err(|e| annotate(msg, e))?;
            if s.len() % 4 != 0 {
                return Err(annotate(
                    msg,
                    PbErrorAt {
                        kind: crate::onnx::pb::PbError::Truncated,
                        offset: r.pos() - s.len(),
                    },
                ));
            }
            for chunk in s.chunks_exact(4) {
                out.push(f32::from_bits(u32::from_le_bytes(
                    chunk.try_into().unwrap(),
                )));
            }
        }
        w => {
            return Err(OnnxError::unknown_field(msg, 0, w, r.pos()));
        }
    }
    Ok(())
}

/// Repeated string field (always length-delimited).
fn string_field(msg: &str, r: &mut Reader<'_>, out: &mut Vec<String>) -> OnnxResult<()> {
    out.push(r.string().map_err(|e| annotate(msg, e))?.to_owned());
    Ok(())
}

/// Entry point: decode a whole ModelProto.
pub fn parse_model(buf: &[u8]) -> OnnxResult<ModelProto> {
    let msg = "ModelProto";
    let mut r = Reader::new(buf);
    let mut ir_version = 0i64;
    let mut opset_import = Vec::new();
    let mut graph = None;
    while !r.at_end() {
        let (field, wt) = r.tag().map_err(|e| annotate(msg, e))?;
        match (field, wt) {
            (1, WIRE_VARINT) => ir_version = r.varint().map_err(|e| annotate(msg, e))? as i64,
            (7, WIRE_LEN) => {
                let s = r.len_delim().map_err(|e| annotate(msg, e))?;
                graph = Some(parse_graph(s)?);
            }
            (8, WIRE_LEN) => {
                let s = r.len_delim().map_err(|e| annotate(msg, e))?;
                opset_import.push(parse_opset(s)?);
            }
            _ => return Err(OnnxError::unknown_field(msg, field, wt, r.pos() - 1)),
        }
    }
    let graph = graph.ok_or_else(|| OnnxError::missing(msg, "graph"))?;
    Ok(ModelProto {
        ir_version,
        opset_import,
        graph,
    })
}

fn parse_opset(buf: &[u8]) -> OnnxResult<OperatorSetId> {
    let msg = "OperatorSetIdProto";
    let mut r = Reader::new(buf);
    let mut domain = String::new();
    let mut version = 0i64;
    while !r.at_end() {
        let (field, wt) = r.tag().map_err(|e| annotate(msg, e))?;
        match (field, wt) {
            (1, WIRE_LEN) => domain = r.string().map_err(|e| annotate(msg, e))?.to_owned(),
            (2, WIRE_VARINT) => version = r.varint().map_err(|e| annotate(msg, e))? as i64,
            _ => return Err(OnnxError::unknown_field(msg, field, wt, r.pos() - 1)),
        }
    }
    Ok(OperatorSetId { domain, version })
}

fn parse_graph(buf: &[u8]) -> OnnxResult<GraphProto> {
    let msg = "GraphProto";
    let mut r = Reader::new(buf);
    let mut name = String::new();
    let mut nodes = Vec::new();
    let mut initializers = Vec::new();
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    while !r.at_end() {
        let (field, wt) = r.tag().map_err(|e| annotate(msg, e))?;
        match (field, wt) {
            (1, WIRE_LEN) => {
                let s = r.len_delim().map_err(|e| annotate(msg, e))?;
                nodes.push(parse_node(s)?);
            }
            (2, WIRE_LEN) => name = r.string().map_err(|e| annotate(msg, e))?.to_owned(),
            (5, WIRE_LEN) => {
                let s = r.len_delim().map_err(|e| annotate(msg, e))?;
                initializers.push(parse_tensor(s)?);
            }
            (11, WIRE_LEN) => {
                let s = r.len_delim().map_err(|e| annotate(msg, e))?;
                inputs.push(parse_value_info(s)?);
            }
            (12, WIRE_LEN) => {
                let s = r.len_delim().map_err(|e| annotate(msg, e))?;
                outputs.push(parse_value_info(s)?);
            }
            _ => return Err(OnnxError::unknown_field(msg, field, wt, r.pos() - 1)),
        }
    }
    Ok(GraphProto {
        name,
        nodes,
        initializers,
        inputs,
        outputs,
    })
}

fn parse_node(buf: &[u8]) -> OnnxResult<NodeProto> {
    let msg = "NodeProto";
    let mut r = Reader::new(buf);
    let mut name = String::new();
    let mut op_type = String::new();
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    let mut attributes = Vec::new();
    while !r.at_end() {
        let (field, wt) = r.tag().map_err(|e| annotate(msg, e))?;
        match (field, wt) {
            (1, WIRE_LEN) => string_field(msg, &mut r, &mut inputs)?,
            (2, WIRE_LEN) => string_field(msg, &mut r, &mut outputs)?,
            (3, WIRE_LEN) => name = r.string().map_err(|e| annotate(msg, e))?.to_owned(),
            (4, WIRE_LEN) => op_type = r.string().map_err(|e| annotate(msg, e))?.to_owned(),
            (5, WIRE_LEN) => {
                let s = r.len_delim().map_err(|e| annotate(msg, e))?;
                attributes.push(parse_attribute(s)?);
            }
            _ => return Err(OnnxError::unknown_field(msg, field, wt, r.pos() - 1)),
        }
    }
    if op_type.is_empty() {
        return Err(OnnxError::missing(msg, "op_type"));
    }
    Ok(NodeProto {
        name,
        op_type,
        inputs,
        outputs,
        attributes,
    })
}

// onnx.proto3: AttributeProto type enum — INT = 2, STRING = 3, INTS = 7.
const ATTR_TYPE_INT: i64 = 2;
const ATTR_TYPE_STRING: i64 = 3;
const ATTR_TYPE_INTS: i64 = 7;

fn parse_attribute(buf: &[u8]) -> OnnxResult<AttributeProto> {
    let msg = "AttributeProto";
    let mut r = Reader::new(buf);
    let mut name = String::new();
    let mut attr_type = 0i64;
    let mut i = 0i64;
    let mut s = Vec::new();
    let mut ints = Vec::new();
    while !r.at_end() {
        let (field, wt) = r.tag().map_err(|e| annotate(msg, e))?;
        match (field, wt) {
            (1, WIRE_LEN) => name = r.string().map_err(|e| annotate(msg, e))?.to_owned(),
            (3, WIRE_VARINT) => i = r.varint().map_err(|e| annotate(msg, e))? as i64,
            (4, WIRE_LEN) => s = r.len_delim().map_err(|e| annotate(msg, e))?.to_vec(),
            (8, WIRE_VARINT) => ints.push(r.varint().map_err(|e| annotate(msg, e))? as i64),
            (8, WIRE_LEN) => ints_field(msg, &mut r, wt, &mut ints)?,
            (20, WIRE_VARINT) => attr_type = r.varint().map_err(|e| annotate(msg, e))? as i64,
            _ => return Err(OnnxError::unknown_field(msg, field, wt, r.pos() - 1)),
        }
    }
    let value = match attr_type {
        ATTR_TYPE_INT => Attribute::Int(i),
        ATTR_TYPE_STRING => Attribute::String(s),
        ATTR_TYPE_INTS => Attribute::Ints(ints),
        t => {
            return Err(OnnxError {
                message: format!(
                    "AttributeProto '{name}': attribute type {t} not supported \
                     (only INT=2, STRING=3, INTS=7)"
                ),
                offset: 0,
            })
        }
    };
    Ok(AttributeProto { name, value })
}

fn parse_value_info(buf: &[u8]) -> OnnxResult<ValueInfoProto> {
    let msg = "ValueInfoProto";
    let mut r = Reader::new(buf);
    let mut name = String::new();
    let mut elem_type = 0i32;
    let mut dims = Vec::new();
    let mut have_type = false;
    while !r.at_end() {
        let (field, wt) = r.tag().map_err(|e| annotate(msg, e))?;
        match (field, wt) {
            (1, WIRE_LEN) => name = r.string().map_err(|e| annotate(msg, e))?.to_owned(),
            (2, WIRE_LEN) => {
                let s = r.len_delim().map_err(|e| annotate(msg, e))?;
                (elem_type, dims) = parse_tensor_type(s)?;
                have_type = true;
            }
            _ => return Err(OnnxError::unknown_field(msg, field, wt, r.pos() - 1)),
        }
    }
    if name.is_empty() {
        return Err(OnnxError::missing(msg, "name"));
    }
    if !have_type {
        return Err(OnnxError::missing(msg, "type"));
    }
    Ok(ValueInfoProto {
        name,
        elem_type,
        dims,
    })
}

// onnx.proto3: TypeProto { TypeProto.Tensor tensor_type = 1;
//   TypeProto.Sequence sequence_type = 4; TypeProto.Map map_type = 5; ... }
// — only the dense tensor arm is decoded.
fn parse_tensor_type(buf: &[u8]) -> OnnxResult<(i32, Vec<Dim>)> {
    let msg = "TypeProto";
    let mut r = Reader::new(buf);
    let mut elem_type = 0i32;
    let mut dims = Vec::new();
    while !r.at_end() {
        let (field, wt) = r.tag().map_err(|e| annotate(msg, e))?;
        match (field, wt) {
            (1, WIRE_LEN) => {
                let s = r.len_delim().map_err(|e| annotate(msg, e))?;
                // onnx.proto3: TypeProto.Tensor { int32 elem_type = 1;
                //   TensorShapeProto shape = 2; }
                let mut tr = Reader::new(s);
                while !tr.at_end() {
                    let (tf, twt) = tr.tag().map_err(|e| annotate("TypeProto.Tensor", e))?;
                    match (tf, twt) {
                        (1, WIRE_VARINT) => {
                            elem_type = tr.varint().map_err(|e| annotate(msg, e))? as i32
                        }
                        (2, WIRE_LEN) => {
                            let sh = tr.len_delim().map_err(|e| annotate(msg, e))?;
                            dims = parse_tensor_shape(sh)?;
                        }
                        _ => {
                            return Err(OnnxError::unknown_field(
                                "TypeProto.Tensor",
                                tf,
                                twt,
                                tr.pos() - 1,
                            ))
                        }
                    }
                }
            }
            _ => return Err(OnnxError::unknown_field(msg, field, wt, r.pos() - 1)),
        }
    }
    Ok((elem_type, dims))
}

// onnx.proto3: TensorShapeProto { repeated Dimension dim = 1; }
fn parse_tensor_shape(buf: &[u8]) -> OnnxResult<Vec<Dim>> {
    let msg = "TensorShapeProto";
    let mut r = Reader::new(buf);
    let mut dims = Vec::new();
    while !r.at_end() {
        let (field, wt) = r.tag().map_err(|e| annotate(msg, e))?;
        match (field, wt) {
            (1, WIRE_LEN) => {
                let s = r.len_delim().map_err(|e| annotate(msg, e))?;
                // onnx.proto3: Dimension { int64 dim_value = 1;
                //   string dim_param = 2; }
                let mut dr = Reader::new(s);
                let mut dim = Dim::Dynamic;
                while !dr.at_end() {
                    let (df, dwt) = dr.tag().map_err(|e| annotate("Dimension", e))?;
                    match (df, dwt) {
                        (1, WIRE_VARINT) => {
                            dim = Dim::Fixed(
                                dr.varint().map_err(|e| annotate("Dimension", e))? as i64
                            )
                        }
                        (2, WIRE_LEN) => {
                            dr.string().map_err(|e| annotate("Dimension", e))?;
                        }
                        _ => {
                            return Err(OnnxError::unknown_field(
                                "Dimension",
                                df,
                                dwt,
                                dr.pos() - 1,
                            ))
                        }
                    }
                }
                dims.push(dim);
            }
            _ => return Err(OnnxError::unknown_field(msg, field, wt, r.pos() - 1)),
        }
    }
    Ok(dims)
}

fn parse_tensor(buf: &[u8]) -> OnnxResult<TensorProto> {
    let msg = "TensorProto";
    let mut r = Reader::new(buf);
    let mut name = String::new();
    let mut dims = Vec::new();
    let mut data_type = 0i32;
    let mut raw_data = Vec::new();
    let mut float_data = Vec::new();
    while !r.at_end() {
        let (field, wt) = r.tag().map_err(|e| annotate(msg, e))?;
        match (field, wt) {
            (1, WIRE_VARINT) => dims.push(r.varint().map_err(|e| annotate(msg, e))? as i64),
            (1, WIRE_LEN) => ints_field(msg, &mut r, wt, &mut dims)?,
            (2, WIRE_VARINT) => data_type = r.varint().map_err(|e| annotate(msg, e))? as i32,
            (4, WIRE_FIXED32) => floats_field(msg, &mut r, wt, &mut float_data)?,
            (4, WIRE_LEN) => floats_field(msg, &mut r, wt, &mut float_data)?,
            (8, WIRE_LEN) => name = r.string().map_err(|e| annotate(msg, e))?.to_owned(),
            (9, WIRE_LEN) => raw_data = r.len_delim().map_err(|e| annotate(msg, e))?.to_vec(),
            _ => return Err(OnnxError::unknown_field(msg, field, wt, r.pos() - 1)),
        }
    }
    if name.is_empty() {
        return Err(OnnxError::missing(msg, "name"));
    }
    if data_type == 0 {
        return Err(OnnxError::missing(msg, "data_type"));
    }
    // Both raw_data and float_data present is ambiguous — reject rather
    // than pick one (onnx.proto3 says raw_data takes precedence, but a
    // file that sets both is producer garbage).
    if !raw_data.is_empty() && !float_data.is_empty() {
        return Err(OnnxError {
            message: format!("TensorProto '{name}': both raw_data and float_data set"),
            offset: 0,
        });
    }
    Ok(TensorProto {
        name,
        dims,
        data_type,
        raw_data,
        float_data,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // Minimal hand-crafted wire bytes (field builders shared with the
    // fixture generator in scripts/gen-onnx-fixtures.py).
    fn varint(mut n: u64) -> Vec<u8> {
        let mut out = Vec::new();
        loop {
            let b = (n & 0x7f) as u8;
            n >>= 7;
            if n == 0 {
                out.push(b);
                return out;
            }
            out.push(b | 0x80);
        }
    }

    fn tag(f: u32, wt: u32) -> Vec<u8> {
        varint(((f as u64) << 3) | wt as u64)
    }

    fn field_varint(f: u32, v: u64) -> Vec<u8> {
        let mut b = tag(f, 0);
        b.extend(varint(v));
        b
    }

    fn field_bytes(f: u32, payload: &[u8]) -> Vec<u8> {
        let mut b = tag(f, 2);
        b.extend(varint(payload.len() as u64));
        b.extend_from_slice(payload);
        b
    }

    fn field_str(f: u32, s: &str) -> Vec<u8> {
        field_bytes(f, s.as_bytes())
    }

    #[test]
    fn minimal_model_roundtrip() {
        // graph{ name="g", node{ op_type="Conv" } } → ModelProto{ graph }.
        let mut node = field_str(4, "Conv");
        let mut graph = field_str(2, "g");
        graph.extend(field_bytes(1, &node));
        let mut model = field_bytes(7, &graph);
        model.extend(field_varint(1, 8)); // ir_version
        let m = parse_model(&model).unwrap();
        assert_eq!(m.ir_version, 8);
        assert_eq!(m.graph.name, "g");
        assert_eq!(m.graph.nodes.len(), 1);
        assert_eq!(m.graph.nodes[0].op_type, "Conv");
    }

    #[test]
    fn missing_graph_rejected() {
        let model = field_varint(1, 8);
        let err = parse_model(&model).unwrap_err();
        assert!(err.message.contains("graph"), "{err}");
    }

    #[test]
    fn unknown_model_field_rejected() {
        // producer_name (field 2) is not modeled — must be refused.
        let mut model = field_str(2, "pytorch");
        model.extend(field_varint(1, 8));
        let err = parse_model(&model).unwrap_err();
        assert!(err.message.contains("field 2"), "{err}");
        assert_eq!(err.offset, 0);
    }

    #[test]
    fn tensor_packed_and_unpacked_dims() {
        // dims as packed field, then as two unpacked varints — both decode
        // to [4, 2].
        let packed = {
            let mut b = tag(1, 2);
            b.extend(varint(2));
            b.extend(varint(4));
            b.extend(varint(2));
            b.extend(field_str(8, "w"));
            b.extend(field_varint(2, 1));
            b
        };
        let t = parse_tensor(&packed).unwrap();
        assert_eq!(t.dims, vec![4, 2]);
        assert_eq!(t.data_type, 1);

        let mut unpacked = field_varint(1, 4);
        unpacked.extend(field_varint(1, 2));
        unpacked.extend(field_str(8, "w"));
        unpacked.extend(field_varint(2, 1));
        let t = parse_tensor(&unpacked).unwrap();
        assert_eq!(t.dims, vec![4, 2]);
    }

    #[test]
    fn tensor_float_data_packed() {
        let mut payload = Vec::new();
        for v in [1.0f32, -2.5, 0.25] {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let mut t = field_bytes(4, &payload);
        t.extend(field_str(8, "w"));
        t.extend(field_varint(2, 1));
        let tp = parse_tensor(&t).unwrap();
        assert_eq!(tp.float_data, vec![1.0, -2.5, 0.25]);
        assert!(tp.raw_data.is_empty());
    }

    #[test]
    fn tensor_float_data_unpacked_fixed32() {
        let mut t = Vec::new();
        t.extend(tag(4, 5));
        t.extend_from_slice(&1.5f32.to_le_bytes());
        t.extend(field_str(8, "w"));
        t.extend(field_varint(2, 1));
        let tp = parse_tensor(&t).unwrap();
        assert_eq!(tp.float_data, vec![1.5]);
    }

    #[test]
    fn tensor_raw_data() {
        let mut t = field_bytes(9, &[0x00, 0x3c, 0x00, 0x3d]);
        t.extend(field_str(8, "w"));
        t.extend(field_varint(2, 10));
        let tp = parse_tensor(&t).unwrap();
        assert_eq!(tp.raw_data, vec![0x00, 0x3c, 0x00, 0x3d]);
        assert_eq!(tp.data_type, 10);
    }

    #[test]
    fn tensor_raw_and_float_both_set_rejected() {
        let mut payload = Vec::new();
        payload.extend_from_slice(&1.0f32.to_le_bytes());
        let mut t = field_bytes(4, &payload);
        t.extend(field_bytes(9, &[0, 0]));
        t.extend(field_str(8, "w"));
        t.extend(field_varint(2, 1));
        let err = parse_tensor(&t).unwrap_err();
        assert!(err.message.contains("raw_data and float_data"), "{err}");
    }

    #[test]
    fn tensor_external_data_rejected() {
        // field 13 = external_data (StringStringEntryProto) — refused.
        let mut t = field_str(8, "w");
        t.extend(field_varint(2, 1));
        let mut with_ext = t.clone();
        with_ext.extend(field_bytes(13, &field_str(1, "location")));
        let err = parse_tensor(&with_ext).unwrap_err();
        assert!(err.message.contains("field 13"), "{err}");
    }

    #[test]
    fn value_info_with_shape() {
        // TypeProto{ tensor_type{ elem_type=10, shape{ dim{1} dim{4} } } }.
        let dim1 = field_varint(1, 1);
        let dim4 = field_varint(1, 4);
        let mut shape = field_bytes(1, &dim1);
        shape.extend(field_bytes(1, &dim4));
        let mut tt = field_varint(1, 10);
        tt.extend(field_bytes(2, &shape));
        let mut ty = field_bytes(1, &tt);
        let mut vi = field_str(1, "input");
        vi.extend(field_bytes(2, &ty));
        let v = parse_value_info(&vi).unwrap();
        assert_eq!(v.name, "input");
        assert_eq!(v.elem_type, 10);
        assert_eq!(v.dims, vec![Dim::Fixed(1), Dim::Fixed(4)]);
    }

    #[test]
    fn value_info_dynamic_dim() {
        let dim_param = field_str(2, "batch");
        let mut shape = field_bytes(1, &dim_param);
        let mut tt = field_varint(1, 1);
        tt.extend(field_bytes(2, &shape));
        let ty = field_bytes(1, &tt);
        let mut vi = field_str(1, "x");
        vi.extend(field_bytes(2, &ty));
        let v = parse_value_info(&vi).unwrap();
        assert_eq!(v.dims, vec![Dim::Dynamic]);
    }

    #[test]
    fn attribute_ints_and_string() {
        let mut a = field_str(1, "pads");
        a.extend(field_varint(20, 7));
        a.extend(field_bytes(8, &{
            let mut p = varint(1);
            p.extend(varint(1));
            p
        }));
        let attr = parse_attribute(&a).unwrap();
        assert_eq!(attr.name, "pads");
        assert_eq!(attr.value, Attribute::Ints(vec![1, 1]));

        let mut a = field_str(1, "auto_pad");
        a.extend(field_varint(20, 3));
        a.extend(field_str(4, "VALID"));
        let attr = parse_attribute(&a).unwrap();
        assert_eq!(attr.value, Attribute::String(b"VALID".to_vec()));
    }

    #[test]
    fn attribute_unsupported_field_rejected() {
        // AttributeProto field 2 (float f) is not modeled — refused at the
        // field level, before the type check.
        let mut a = field_str(1, "alpha");
        a.extend(field_varint(20, 1));
        a.extend(tag(2, 5));
        a.extend_from_slice(&1.0f32.to_le_bytes());
        let err = parse_attribute(&a).unwrap_err();
        assert!(err.message.contains("field 2"), "{err}");
    }

    #[test]
    fn attribute_unsupported_type_rejected() {
        // type = 1 (FLOAT) with no modeled value field: the type check
        // fires with a named message.
        let a = {
            let mut b = field_str(1, "alpha");
            b.extend(field_varint(20, 1));
            b
        };
        let err = parse_attribute(&a).unwrap_err();
        assert!(err.message.contains("type 1"), "{err}");
    }

    #[test]
    fn opset_import_parsed() {
        let mut opset = field_str(1, "");
        opset.extend(field_varint(2, 13));
        let mut model = field_bytes(8, &opset);
        let empty_graph = Vec::new();
        model.extend(field_bytes(7, &empty_graph));
        let m = parse_model(&model).unwrap();
        assert_eq!(m.opset_import.len(), 1);
        assert_eq!(m.opset_import[0].version, 13);
    }
}
