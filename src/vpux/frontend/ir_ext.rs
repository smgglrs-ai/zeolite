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

use crate::vpux::ir::OpName;
use std::fmt::Write as _;

use super::ov_ir::ElemType;

// WAVE-3 RECONCILE (resolved 2026-11-29): the substrate's ValueId became a
// flat arena id (u32 newtype) with `ValueDef` as the def lookup. The
// frontend's importer identity stays this local enum — `to_substrate` maps
// it into the arena (block args first, then op results in import order).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ValueId {
    BlockArg { block: usize, index: usize },
    OpResult { op: usize, index: usize },
}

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
        let n: u128 = self.shape.iter().map(|&d| d.max(0) as u128).product();
        // ov::Constant byte size = shape_size * element size: boolean is
        // ONE BYTE per element (the canonical dump's folded boolean
        // constants pin this: 1152 elems → 1152 bytes); i4/u4 pack two
        // per byte; everything ≥ 8 bits is byte-aligned.
        match self.elem {
            ElemType::Boolean => n as u64,
            ElemType::I4 | ElemType::U4 => n.div_ceil(2) as u64,
            _ => (n * (self.elem.bit_width() as u128).div_ceil(8)) as u64,
        }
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
    /// A pre-rendered Opaque attr — the enum families whose substrate
    /// spelling is the reference's canonical print form (the Pad mode
    /// `#IE.pad_mode<CONSTANT>` — the three Pad-unwrapping passes and
    /// their lit forms read/write exactly that; the generic Enum
    /// Debug-print ride never matched them, the LFM mask-pad's first
    /// live sighting).
    Opaque(&'static str),
    /// mlir::TypeAttr of a tensor type (IE::ConvertOp dstType etc.).
    TensorType(TensorType),
    /// mlir::TypeAttr of a bare ELEMENT type — IE::ConvertOp's dstType
    /// (IE.cpp:1286-1287) and IE::ShapeOfOp's outputType (IE.cpp:4950-4951).
    ElemType(ElemType),
    /// A synthesized const payload: values computed at import time by the
    /// ConstantFolding reprise (shape_eval) — the reference materializes
    /// these as new Constant nodes BEFORE the import (runNGraphPasses,
    /// IE.cpp:6272), so they cannot be windows into the `.bin`.
    OwnedContent {
        elem: ElemType,
        shape: Vec<i64>,
        bytes: Vec<u8>,
    },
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
    /// createLayerLocation(node.get_friendly_name(), …) — the DataInfo
    /// op's OWN loc (IE.cpp:6402-6422): for a Result the RESULT layer's
    /// friendly name (NOT the producer's — the primary-name half), for a
    /// Parameter the parameter's. The AddBuffersForNetResults location
    /// provider and UseUserPrecision's result Converts read it
    /// (allocate_buffers_for_net_results.cpp:57-97,
    /// utils/rewriter.cpp:411-416).
    pub loc_name: String,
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
    /// Map onto the wave-3 substrate `ir::IrContext`: one func block, ops in
    /// import order, TensorType lowered to the real NdType, attrs lowered to
    /// their typed forms where the substrate models them (IeAttr::Enum /
    /// TensorType / Content ride as Opaque — lossless for later waves).
    // WAVE-3 RECONCILE (resolved): was the wave-0 Module/Block/Operation shim.
    pub fn to_substrate(&self) -> crate::vpux::ir::IrContext {
        use crate::vpux::ir::types::{DimsOrder, ElemType as IrElem, MemoryKind, NdType, Shape};

        fn lower_type(t: &TensorType) -> NdType {
            let elem = match t.elem {
                // IE.cpp:646-647 + utils/types.cpp:142-146: OV `boolean`
                // imports as Bool8 — a SIGNLESS 8-BIT integer (one byte per
                // element), not a packed 1-bit type. The MILE-50 root: the
                // layer-0 attention-mask chain (LessEqual/BitwiseAnd/
                // Convert/Select) carried I1 on this substrate — 1152-bit
                // (144-B) buffers where the reference carries 1152-B i8
                // buffers — which moved the mask DMAs' CMX ranges, their
                // feasible-scheduler control edges (Add_1.rope instead of
                // Multiply_1 as the overlap partner) and the whole
                // pre-split task order (the 30 [192..282]+[725..766]
                // mismatches).
                ElemType::Boolean => IrElem::I8,
                ElemType::Bf16 => IrElem::BF16,
                ElemType::F16 => IrElem::F16,
                ElemType::F32 => IrElem::F32,
                ElemType::F64 => IrElem::F64,
                ElemType::I4 => IrElem::I4,
                ElemType::I8 => IrElem::I8,
                ElemType::I16 => IrElem::I16,
                ElemType::I32 => IrElem::I32,
                ElemType::I64 => IrElem::I64,
                ElemType::U8 => IrElem::U8,
                ElemType::U16 => IrElem::U16,
                ElemType::U32 => IrElem::U32,
                ElemType::U64 => IrElem::U64,
                // dynamic/f8/f4/nf4/string: not yet in the substrate's
                // element universe — carried as F16 with the Opaque attr
                // preserving the real spelling on the defining op.
                _ => IrElem::F16,
            };
            NdType::new(
                Shape::new(t.shape.clone()),
                DimsOrder::from_num_dims(t.shape.len()),
                elem,
                MemoryKind::DDR,
            )
        }

        let mut ctx = crate::vpux::ir::IrContext::default();
        let module_block = ctx.module_block();
        let (func, body) = {
            let mut b = crate::vpux::ir::OpBuilder::new(&mut ctx);
            let (func, body) =
                b.create_with_body(OpName::new("func", "func"), vec![], vec![], module_block);
            (func, body)
        };
        // block args first (parameters), then ops in import order — the
        // importer's ValueId space maps 1:1 onto the arena's allocation
        // order, so the mapping is a direct index translation.
        let mut arg_ids = Vec::with_capacity(self.num_args);
        for info in self.input_infos.iter().take(self.num_args) {
            arg_ids.push(ctx.add_block_arg(body, lower_type(&info.user_type)));
        }
        // MNIST2 RECONCILE: the net.NetworkInfo user types ride the func
        // op as attrs — UseUserPrecision (use_user_precision.cpp:51-75)
        // reads netInfo.getInputsDataInfo()[i].getUserType() at IE member
        // 90, and this substrate has no net dialect op to carry them.
        // The data spellings match ElemType::from_data_str (ov_ir.rs).
        {
            let input_elems: Vec<String> = self
                .input_infos
                .iter()
                .take(self.num_args)
                .map(|i| elem_spelling(i.user_type.elem).to_string())
                .collect();
            let output_elems: Vec<String> = self
                .output_infos
                .iter()
                .map(|i| elem_spelling(i.user_type.elem).to_string())
                .collect();
            ctx.set_attr(
                func,
                "net_user_input_elems",
                crate::vpux::ir::Attribute::StrArray(input_elems),
            );
            ctx.set_attr(
                func,
                "net_user_output_elems",
                crate::vpux::ir::Attribute::StrArray(output_elems),
            );
            // the INPUT DataInfo LOCS (utils/locations.cpp:44-62
            // getValueLocation over a BlockArgument — the net.DataInfo
            // input's loc, IE.cpp:6402-6422 createLayerLocation over the
            // parameter's friendly name). Read by UseUserPrecision's
            // argument Converts (utils/rewriter.cpp:362-366: the
            // cvtOpBuilder's baseLoc — appendLoc(argLoc, "converted_to_{}")
            // at use_user_precision.cpp:70-71).
            let input_locs: Vec<String> = self
                .input_infos
                .iter()
                .take(self.num_args)
                .map(|i| i.loc_name.clone())
                .collect();
            ctx.set_attr(
                func,
                "net_input_locs",
                crate::vpux::ir::Attribute::StrArray(input_locs),
            );
            // the DataInfo LOCS (IE.cpp:6402-6422 createDataInfoOp —
            // createLayerLocation(node.get_friendly_name(), …)): for a
            // Result the RESULT layer's friendly name. Read by
            // UseUserPrecision's result Converts (utils/rewriter.cpp:
            // 411-416 cvtLoc = outputsInfo[i]->getLoc()) and the
            // AddBuffersForNetResults location provider
            // (allocate_buffers_for_net_results.cpp:57-97).
            let output_locs: Vec<String> = self
                .output_infos
                .iter()
                .map(|i| i.loc_name.clone())
                .collect();
            ctx.set_attr(
                func,
                "net_output_locs",
                crate::vpux::ir::Attribute::StrArray(output_locs),
            );
        }
        let mut result_ids: Vec<Vec<crate::vpux::ir::ValueId>> = Vec::new();
        {
            let mut b = crate::vpux::ir::OpBuilder::new(&mut ctx);
            for op in &self.ops {
                // map importer operands (BlockArg/OpResult) to arena ids
                let operands: Vec<crate::vpux::ir::ValueId> = op
                    .operands
                    .iter()
                    .map(|v| match v {
                        ValueId::BlockArg { index, .. } => arg_ids[*index],
                        ValueId::OpResult { op: p, index } => result_ids[*p][*index],
                    })
                    .collect();
                let tys: Vec<NdType> = op.result_types.iter().map(lower_type).collect();
                let sop = b.create(op.name.clone(), operands, tys, body);
                // createLayerLocation's FusedLoc — carried as the
                // location-string form (the layer NAME; appendLoc chains
                // append ".suffix" — utils/rewriter.cpp:450-461). The
                // node_type half of the FusedLoc metadata is not carried:
                // it is only read back by name-extraction utilities
                // (later waves model it if a consumer needs it).
                b.ctx().op_mut(sop).loc = Some(op.loc.name.clone());
                for (k, v) in &op.attrs {
                    let attr = match v {
                        IeAttr::Unit => crate::vpux::ir::Attribute::Unit,
                        IeAttr::Bool(x) => crate::vpux::ir::Attribute::Bool(*x),
                        IeAttr::I64(x) => crate::vpux::ir::Attribute::Int {
                            value: *x,
                            width: 64,
                        },
                        IeAttr::I64Array(xs) => crate::vpux::ir::Attribute::IntArray(xs.clone()),
                        IeAttr::Str(s) => crate::vpux::ir::Attribute::Str(s.clone()),
                        IeAttr::Opaque(s) => crate::vpux::ir::Attribute::Opaque(s.to_string()),
                        // const.ContentAttr — the Opaque print form rides
                        // as "content"; the raw byte window rides as
                        // "content_bytes" (the payload isSplat/clamp and
                        // the const-folding waves read).
                        IeAttr::Content(c) => {
                            b.ctx().set_attr(
                                sop,
                                "content_bytes",
                                crate::vpux::ir::Attribute::Bytes(c.as_slice().to_vec().into()),
                            );
                            // keep the pre-Bytes print form
                            // ("Content(Content(N bytes @ off))")
                            crate::vpux::ir::Attribute::Opaque(format!("Content({c:?})"))
                        }
                        other => crate::vpux::ir::Attribute::Opaque(format!("{other:?}")),
                    };
                    b.ctx().set_attr(sop, k, attr);
                }
                // The synthesized-constant path (shape_eval) — same lowering
                // as IeAttr::Content: the bytes ride as "content_bytes" and
                // the print form as "content".
                if let Some(IeAttr::OwnedContent { bytes, .. }) = op
                    .attrs
                    .iter()
                    .find(|(k, v)| *k == "content" && matches!(v, IeAttr::OwnedContent { .. }))
                    .map(|(_, v)| v)
                {
                    b.ctx().set_attr(
                        sop,
                        "content_bytes",
                        crate::vpux::ir::Attribute::Bytes(bytes.clone().into()),
                    );
                }
                let bctx = b.ctx();
                result_ids.push(bctx.op(sop).results.clone());
            }
            // func.return
            let ret_operands: Vec<crate::vpux::ir::ValueId> = self
                .output_values
                .iter()
                .map(|v| match v {
                    ValueId::BlockArg { index, .. } => arg_ids[*index],
                    ValueId::OpResult { op: p, index } => result_ids[*p][*index],
                })
                .collect();
            b.create(OpName::new("func", "return"), ret_operands, vec![], body);
        }
        let _ = func;
        ctx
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
