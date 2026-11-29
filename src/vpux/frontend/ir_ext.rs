//! Frontend-local IR extensions (wave 2).
//!
//! // WAVE-3 RECONCILE: the core IR substrate (`src/vpux/ir/`, owned by the
//! // parallel agent) carries `Type::Opaque` + `Attribute::{Unit,Opaque}` —
//! // the full NDTypeInterface type system (shape/elemType/bounds/memSpace)
//! // and the typed attribute universe are wave-3 work. Everything the
//! // frontend needs beyond the substrate lives HERE, so the wave-3 merge has
//! // one place to absorb:
//! //   - `TensorType`          → core/IR/types (BoundedTensorType + the
//! //                             NDTypeInterface fields)
//! //   - `IeAttr`              → mlir::Attribute subclasses (BoolAttr,
//! //                             IntegerAttr, ArrayAttr, FloatAttr, StringAttr,
//! //                             the IE enum attrs, TypeAttr)
//! //   - `IeOp`/`IeModule`     → the real Operation/ModuleOp with use-lists
//! //                             and regions (the substrate's ValueId is
//! //                             already shared and stays)
//! //   - `DataInfo`            → net::DataInfoOp fields
//! //   - `Loc`                 → the LayerLocation attr (utils/locations.cpp)

use crate::vpux::ir::{
    Attribute as SubstrateAttr, Module, OpName, Operation, Region, Type as SubstrateType, ValueId,
};
use std::fmt::Write as _;

use super::ov_ir::ElemType;

/// mlir::ShapedType::kDynamic — the dynamic-dim sentinel the frontend's
/// `importShape` produces (IE.cpp:354-363).
pub const K_DYNAMIC: i64 = i64::MIN;

/// The NDTypeInterface fields the frontend exercises: a ranked shape with
/// dynamic sentinels, the element type, and (for function arguments with
/// dynamic shapes) the bounds (Core::BoundedTensorType, IE.cpp:747-760).
#[derive(Clone, Debug, PartialEq)]
pub struct TensorType {
    pub shape: Vec<i64>,
    pub elem: ElemType,
    pub bounds: Option<Vec<i64>>,
}

impl TensorType {
    pub fn new(shape: Vec<i64>, elem: ElemType) -> TensorType {
        TensorType {
            shape,
            elem,
            bounds: None,
        }
    }

    pub fn is_static(&self) -> bool {
        !self.shape.iter().any(|&d| d < 0)
    }

    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    /// The byte size the IE Constant importer checks
    /// (`getExpectedBufferSize`, IE.cpp:1219-1223): shape product × elem
    /// size, rounded up to whole bytes.
    pub fn expected_buffer_size(&self) -> u64 {
        let bits: u128 = self.shape.iter().map(|&d| d.max(0) as u128).product();
        (((bits * self.elem.bit_width() as u128) + 7) / 8) as u64
    }
}

/// The typed attribute universe the IE importers build
/// (IE.cpp getIntAttr/getIntArrayAttr/getFPAttr/BoolAttr/StringAttr + the IE
/// enum attrs). `Enum` carries the attr payload as the IE dialect's
/// string spelling (e.g. "NUMPY") — the .td-typed attrs are wave 4.
#[derive(Clone, Debug, PartialEq)]
pub enum IeAttr<'a> {
    Unit,
    Bool(bool),
    I64(i64),
    I64Array(Vec<i64>),
    F64(f64),
    F32(f32),
    Str(String),
    /// An IE/VPU enum attribute value (the dialect's spelling).
    Enum(&'static str),
    /// mlir::TypeAttr of a tensor type (IE::ConvertOp dstType etc.).
    TensorType(TensorType),
    /// const.ContentAttr: the raw constant buffer (zero-copy window into the
    /// model's `.bin`).
    Content(Content<'a>),
}

/// A constant payload: the `.bin` window + the declared type. Borrows the
/// model's weights — the DeepSeek-scale models must not copy 1.1 GB.
#[derive(Clone)]
pub struct Content<'a> {
    pub bytes: &'a [u8],
    pub offset: u64,
    pub size: u64,
}

impl std::fmt::Debug for Content<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Content({} bytes @ {})", self.size, self.offset)
    }
}

impl PartialEq for Content<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.size == other.size && self.as_slice() == other.as_slice()
    }
}

impl Content<'_> {
    pub fn as_slice(&self) -> &[u8] {
        let end = (self.offset + self.size) as usize;
        &self.bytes[self.offset as usize..end]
    }
}

/// `vpux::createLayerLocation(ctx, name, nodeType)` — the op location the
/// reference attaches (IE.cpp:5296-5298 via createLayerLocation); some
/// emitted names read it back, so it is carried, not dropped.
#[derive(Clone, Debug, PartialEq)]
pub struct Loc {
    pub name: String,
    pub node_type: String,
}

/// One imported op: the IE/const-dialect op instance. Operand identity uses
/// the substrate's `ValueId` (block args + op results) — shared with wave 3.
#[derive(Clone)]
pub struct IeOp<'a> {
    pub name: OpName,
    pub loc: Loc,
    pub operands: Vec<ValueId>,
    /// Result types, one per op output (addOutputs — IE.cpp:5285-5292).
    pub result_types: Vec<TensorType>,
    pub attrs: Vec<(&'static str, IeAttr<'a>)>,
    /// The producing op index (into IeModule::ops) — the def-use list the
    /// pattern rewrites will walk; substrate ValueId::OpResult{op} mirrors it.
    pub index: usize,
}

impl IeOp<'_> {
    pub fn attr(&self, name: &str) -> Option<&IeAttr<'_>> {
        self.attrs.iter().find(|(k, _)| *k == name).map(|(_, v)| v)
    }
}

/// net::DataInfoOp fields (IE.cpp:6398-6433 createDataInfoOp).
#[derive(Clone, Debug)]
pub struct DataInfo {
    /// createPrimaryNameAttr: for Parameter/Result nodes the tensor output
    /// name (friendly name + ".i" when multi-output), else friendly name
    /// (IE.cpp:6366-6372).
    pub primary_name: String,
    /// importUserTensor — the user-facing tensor type.
    pub user_type: TensorType,
    pub original_shape: Option<TensorType>,
    pub friendly_name: Option<String>,
    pub input_name: Option<String>,
    /// createTensorNamesAttr: the output tensor names, SORTED
    /// (llvm::sort, IE.cpp:6389-6397).
    pub tensor_names: Vec<String>,
}

/// The imported module: the net::NetworkInfoOp IO descriptors + the `main`
/// function (block args, imported ops in order, the func.return operands).
#[derive(Clone, Default)]
pub struct IeModule<'a> {
    pub net_name: String,
    pub input_infos: Vec<DataInfo>,
    pub output_infos: Vec<DataInfo>,
    /// Number of main-func block arguments (= parameters).
    pub num_args: usize,
    pub ops: Vec<IeOp<'a>>,
    /// The func.return operands (IE.cpp:924-937).
    pub output_values: Vec<ValueId>,
    /// friendly name of the func ("main").
    pub func_name: String,
}

impl IeModule<'_> {
    /// Map onto the wave-0 substrate `ir::Module`: one block, ops in import
    /// order, types/attrs lowered to their opaque payloads (lossless for the
    /// wave-3 reconciliation; the rich forms stay on `IeModule`).
    // WAVE-3 RECONCILE: delete this lowering once the substrate carries the
    // real type/attribute universe.
    pub fn to_substrate(&self) -> Module {
        let mut block = crate::vpux::ir::Block::default();
        block.arg_types = (0..self.num_args)
            .map(|i| SubstrateType::Opaque(format!("arg{i}")))
            .collect();
        for op in &self.ops {
            let mut sop = Operation {
                name: op.name.clone(),
                operands: op.operands.clone(),
                result_types: op
                    .result_types
                    .iter()
                    .map(|t| SubstrateType::Opaque(format!("{t:?}")))
                    .collect(),
                attributes: Default::default(),
                regions: Vec::new(),
            };
            for (k, v) in &op.attrs {
                let payload = match v {
                    IeAttr::Unit => "unit".to_string(),
                    other => format!("{other:?}"),
                };
                sop.attributes.insert(k, SubstrateAttr::Opaque(payload));
            }
            block.ops.push(sop);
        }
        Module {
            body: Region {
                blocks: vec![block],
            },
        }
    }

    /// An MLIR-shaped debug dump (op names, operand ids, result shapes,
    /// attributes) — the smoke tool prints this, and the gate test diffs
    /// its op-inventory section against the reference characterization.
    pub fn dump_mlir(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "module @\"{}\" {{", self.net_name);
        let _ = writeln!(
            out,
            "  net.NetworkInfo main @\"{}\" inputs={} outputs={}",
            self.func_name,
            self.input_infos.len(),
            self.output_infos.len()
        );
        for i in &self.input_infos {
            let _ = writeln!(
                out,
                "    net.DataInfo {} : {:?}{}",
                i.primary_name,
                i.user_type.shape,
                i.tensor_names
                    .iter()
                    .map(|n| format!(" \"{n}\""))
                    .collect::<String>()
            );
        }
        for o in &self.output_infos {
            let _ = writeln!(
                out,
                "    net.DataInfo {} : {:?}",
                o.primary_name, o.user_type.shape
            );
        }
        let _ = writeln!(out, "  func.func @{}(", self.func_name);
        for op in &self.ops {
            let operands: Vec<String> = op.operands.iter().map(|v| value_to_string(*v)).collect();
            let results: Vec<String> = op
                .result_types
                .iter()
                .map(|t| {
                    let dims: Vec<String> = t
                        .shape
                        .iter()
                        .map(|&d| {
                            if d == K_DYNAMIC {
                                "?".into()
                            } else {
                                d.to_string()
                            }
                        })
                        .collect();
                    format!("{}x{}", dims.join("x"), elem_spelling(t.elem))
                })
                .collect();
            let attrs: Vec<String> = op
                .attrs
                .iter()
                .map(|(k, v)| format!("{k} = {v:?}"))
                .collect();
            let _ = writeln!(
                out,
                "    {} = \"{}.{}\"({}) {{{}}}) : ({}) -> ({})",
                if results.is_empty() {
                    "_".to_string()
                } else {
                    (0..results.len())
                        .map(|i| format!("%{}", value_id_of_op(op.index, i)))
                        .collect::<Vec<_>>()
                        .join(", ")
                },
                op.name.dialect,
                op.name.op,
                operands.join(", "),
                attrs.join(", "),
                operands.len(),
                results.join(", ")
            );
        }
        let rets: Vec<String> = self
            .output_values
            .iter()
            .map(|v| value_to_string(*v))
            .collect();
        let _ = writeln!(out, "    func.return {}", rets.join(", "));
        let _ = writeln!(out, "  )");
        let _ = writeln!(out, "}}");
        out
    }
}

fn value_id_of_op(op_index: usize, result: usize) -> usize {
    // Stable printable id: op index * 1024 + result (matches ValueId::OpResult
    // construction in the importer).
    op_index * 1024 + result
}

pub fn value_to_string(v: ValueId) -> String {
    match v {
        ValueId::BlockArg { index, .. } => format!("%arg{index}"),
        ValueId::OpResult { op, index } => format!("%{}", op * 1024 + index),
    }
}

fn elem_spelling(e: ElemType) -> &'static str {
    match e {
        ElemType::Dynamic => "dynamic",
        ElemType::Boolean => "i1",
        ElemType::Bf16 => "bf16",
        ElemType::F16 => "f16",
        ElemType::F32 => "f32",
        ElemType::F64 => "f64",
        ElemType::F8E4M3 => "f8e4m3",
        ElemType::F8E5M2 => "f8e5m2",
        ElemType::F4E2M1 => "f4e2m1",
        ElemType::I4 => "i4",
        ElemType::I8 => "i8",
        ElemType::I16 => "i16",
        ElemType::I32 => "i32",
        ElemType::I64 => "i64",
        ElemType::U4 => "ui4",
        ElemType::U8 => "ui8",
        ElemType::U16 => "ui16",
        ElemType::U32 => "ui32",
        ElemType::U64 => "ui64",
        ElemType::Nf4 => "nf4",
        ElemType::String => "string",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expected_buffer_size_sub_byte() {
        // IE.cpp:1219-1223: byte-aligned sizes; i4 with 2 elems = 1 byte.
        let t = TensorType::new(vec![2], ElemType::I4);
        assert_eq!(t.expected_buffer_size(), 1);
        let t = TensorType::new(vec![128, 8], ElemType::F16);
        assert_eq!(t.expected_buffer_size(), 2048);
    }

    #[test]
    fn content_is_zero_copy_view() {
        let bytes = vec![1u8, 2, 3, 4, 5, 6];
        let c = Content {
            bytes: &bytes,
            offset: 2,
            size: 3,
        };
        assert_eq!(c.as_slice(), &[3, 4, 5]);
    }
}
