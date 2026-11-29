//! The IE dialect op surface (wave 4): typed accessors + builders for the
//! ops the translated IE passes match and create, transcribed from the
//! tablegen builders in `npu_compiler/src/vpux_compiler/tblgen/vpux/
//! compiler/dialect/IE/ops/*.td` + their semantic .cpp
//! (`dialect/IE/IR/ops.cpp`). Each helper cites the .td def it mirrors.

use crate::vpux::ir::rewriter::PatternRewriter;
use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};

pub const MATMUL: fn() -> OpName = || OpName::new("IE", "MatMul");
pub const SOFTMAX: fn() -> OpName = || OpName::new("IE", "SoftMax");
pub const RESHAPE: fn() -> OpName = || OpName::new("IE", "Reshape");
pub const TRANSPOSE: fn() -> OpName = || OpName::new("IE", "Transpose");
pub const MULTIPLY: fn() -> OpName = || OpName::new("IE", "Multiply");
pub const SIGMOID: fn() -> OpName = || OpName::new("IE", "Sigmoid");
pub const SWISH: fn() -> OpName = || OpName::new("IE", "Swish");
pub const VARIADIC_SPLIT: fn() -> OpName = || OpName::new("IE", "VariadicSplit");
pub const STRIDED_SLICE: fn() -> OpName = || OpName::new("IE", "StridedSlice");
pub const FULLY_CONNECTED: fn() -> OpName = || OpName::new("IE", "FullyConnected");
pub const PERMUTE_CAST: fn() -> OpName = || OpName::new("IE", "PermuteCast");
pub const CONVOLUTION: fn() -> OpName = || OpName::new("IE", "Convolution");

pub fn is(ctx: &IrContext, op: OpId, name: &OpName) -> bool {
    &ctx.op(op).name == name
}

/// utils/locations.hpp `appendLoc(loc, suffix)` — the pass-created ops
/// carry `<orig>.suffix` locations (part of emitted names, kept).
pub fn append_loc(ctx: &IrContext, op: OpId, suffix: &str) -> String {
    let base = ctx.op(op).loc.clone().unwrap_or_default();
    if base.is_empty() {
        suffix.to_string()
    } else {
        format!("{base}.{suffix}")
    }
}

// ---- IE.MatMulOp (IE/ops/arithmetic.td def IE_MatMulOp): operands
// input1/input2, results output, attrs transpose_a/transpose_b (Bool). ----

pub fn matmul_transpose_a(ctx: &IrContext, op: OpId) -> bool {
    ctx.get_attr(op, "transpose_a")
        .and_then(|a| match a {
            Attribute::Bool(b) => Some(*b),
            _ => None,
        })
        .unwrap_or(false)
}

pub fn matmul_transpose_b(ctx: &IrContext, op: OpId) -> bool {
    ctx.get_attr(op, "transpose_b")
        .and_then(|a| match a {
            Attribute::Bool(b) => Some(*b),
            _ => None,
        })
        .unwrap_or(false)
}

/// cloneMatMulOp (dialect/IE/utils/matmul.hpp: clone + set operands +
/// optional transpose flag overrides — attrs carried over).
pub fn clone_matmul(
    rw: &mut PatternRewriter,
    orig: OpId,
    input1: ValueId,
    input2: ValueId,
    transpose_a: Option<bool>,
    transpose_b: Option<bool>,
) -> OpId {
    let out_ty = rw.ctx.op(orig).results[0];
    let out_ty = rw.ctx.value(out_ty).ty.clone();
    let new = rw.create_before(orig, MATMUL(), vec![input1, input2], vec![out_ty]);
    for (k, v) in rw.ctx.op(orig).attrs.clone() {
        rw.ctx.set_attr(new, &k, v);
    }
    if let Some(ta) = transpose_a {
        rw.ctx.set_attr(new, "transpose_a", Attribute::Bool(ta));
    }
    if let Some(tb) = transpose_b {
        rw.ctx.set_attr(new, "transpose_b", Attribute::Bool(tb));
    }
    new
}

// ---- IE.SoftMaxOp (activation.td): attr axis (I64). ----

pub fn softmax_axis(ctx: &IrContext, op: OpId) -> i64 {
    ctx.get_attr(op, "axis")
        .and_then(|a| a.as_int())
        .unwrap_or(-1)
}

// ---- IE.ReshapeOp (shape_manipulation.td): operand input + the
// folded `shape` IntArray attr; the shape_value operand form is the
// dynamic case (not exercised by the static corpus). ----

/// builder.createOrFold<IE::ReshapeOp>(loc, input, shape_attr) — the
/// fold path (constant input) belongs to the canonicalizer's const
// dialect folding (recorded wave-5 gap); create is the non-fold
/// behavior, which is what the corpus paths take.
pub fn create_reshape(
    rw: &mut PatternRewriter,
    anchor: OpId,
    input: ValueId,
    shape: Vec<i64>,
) -> ValueId {
    let elem = rw.ctx.value(input).ty.elem_type;
    let rank = shape.len();
    let ty = NdType::new(
        Shape(shape.clone()),
        DimsOrder::from_num_dims(rank),
        elem,
        MemoryKind::DDR,
    );
    let op = rw.create_before(anchor, RESHAPE(), vec![input], vec![ty]);
    rw.ctx.set_attr(op, "shape", Attribute::IntArray(shape));
    rw.ctx.op(op).results[0]
}

/// IE::TransposeOp::create(builder, loc, input, /*shape_value=*/nullptr,
/// orderAttr) — the order rides as the `order` permutation IntArray
/// (mlir::AffineMapAttr permutation on this substrate).
pub fn create_transpose(
    rw: &mut PatternRewriter,
    anchor: OpId,
    input: ValueId,
    perm: Vec<i64>,
) -> ValueId {
    let in_ty = rw.ctx.value(input).ty.clone();
    // permuted shape: out[i] = in[perm[i]]
    let out_shape: Vec<i64> = perm
        .iter()
        .map(|&p| in_ty.shape.raw()[p as usize])
        .collect();
    let rank = out_shape.len();
    let ty = NdType::new(
        Shape(out_shape),
        DimsOrder::from_num_dims(rank),
        in_ty.elem_type,
        MemoryKind::DDR,
    );
    let op = rw.create_before(anchor, TRANSPOSE(), vec![input], vec![ty]);
    rw.ctx.set_attr(op, "order", Attribute::IntArray(perm));
    rw.ctx.op(op).results[0]
}

/// IE::SwishOp::create(rewriter, loc, input, /*beta_value=*/nullptr,
/// /*beta_attr=*/nullptr) — null beta = the 1.0 default spelled in the
/// printed form (swish_fusion.mlir: beta_value = 1.000000e+00 : f64).
pub fn create_swish(rw: &mut PatternRewriter, anchor: OpId, input: ValueId) -> ValueId {
    let ty = rw.ctx.value(input).ty.clone();
    let op = rw.create_before(anchor, SWISH(), vec![input], vec![ty]);
    // swish_fusion.cpp:90 — the Swish keeps the Multiply's location.
    let loc = rw.ctx.op(anchor).loc.clone();
    rw.ctx.op_mut(op).loc = loc;
    rw.ctx.set_attr(
        op,
        "beta_value",
        Attribute::Opaque("1.000000e+00 : f64".to_string()),
    );
    rw.ctx.op(op).results[0]
}

/// The NdType with `shape` and the rank-canonical order (the substrate
/// form of NDTypeInterface::changeShape + DimsOrder::fromNumDims).
pub fn retyped(shape: Vec<i64>, elem: ElemType) -> NdType {
    let rank = shape.len();
    NdType::new(
        Shape(shape),
        DimsOrder::from_num_dims(rank),
        elem,
        MemoryKind::DDR,
    )
}

// ---------------------------------------------------------------------------
// createOrFold — the builder-with-fold path the reference passes invoke
// (`builder.createOrFold<IE::ReshapeOp>` / `<IE::ConvertOp>`). The fold
// semantics are part of the observable IR (identity reshapes vanish,
// constant inputs fold into new const.Declare ops), transcribed from
// IE::ReshapeOp::fold (dialect/IE/IR/ops/reshape.cpp:123-137) and
// IE::ConvertOp::fold (dialect/IE/IR/ops/convert.cpp:59-68).
// ---------------------------------------------------------------------------

/// Is `value` the result of a `const.Declare` (the Const::ContentAttr
/// operand of the fold)?
fn const_declare_result(ctx: &IrContext, value: ValueId) -> Option<OpId> {
    let def = ctx.defining_op(value)?;
    if ctx.op(def).name == OpName::new("const", "Declare") {
        Some(def)
    } else {
        None
    }
}

/// builder.createOrFold<IE::ReshapeOp>(loc, input, shapeAttr) — the
/// non-dynamic form (`createReshape`, convert_shape_to_4d.cpp:481-490).
/// reshape.cpp:125-127: identity reshapes fold to the input;
/// :129-132: constant inputs fold into a reshaped const.Declare
/// (ContentAttr.transform().reshape — a metadata transform, the content
/// bytes ride along unchanged).
pub fn create_or_fold_reshape(
    ctx: &mut IrContext,
    pos: crate::vpux::ir::InsertPos,
    loc: &str,
    input: ValueId,
    shape: Vec<i64>,
) -> ValueId {
    let in_ty = ctx.value(input).ty.clone();
    let out_ty = retyped(shape, in_ty.elem_type);
    // reshape.cpp:125-127
    if in_ty == out_ty {
        return input;
    }
    if let Some(decl) = const_declare_result(ctx, input) {
        // reshape.cpp:129-132 — the folded const carries the same content
        // window with the reshaped type (materializeConstant at `loc`).
        let content = ctx.op(decl).attrs.get("content").cloned();
        let content_bytes = ctx.op(decl).attrs.get("content_bytes").cloned();
        let new = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("const", "Declare"),
            vec![],
            vec![out_ty],
            Some(loc.to_string()),
            pos,
        );
        if let Some(c) = content {
            ctx.set_attr(new, "content", c);
        }
        if let Some(cb) = content_bytes {
            ctx.set_attr(new, "content_bytes", cb);
        }
        return ctx.op(new).results[0];
    }
    let shape_attr = out_ty.shape.raw().to_vec();
    let op = crate::vpux::ir::create_op_at(
        ctx,
        RESHAPE(),
        vec![input],
        vec![out_ty],
        Some(loc.to_string()),
        pos,
    );
    ctx.set_attr(
        op,
        "shape",
        crate::vpux::ir::Attribute::IntArray(shape_attr),
    );
    ctx.op(op).results[0]
}

/// builder.createOrFold<IE::ConvertOp>(loc, input, dstElemType) — the
/// materializer `setupConvertPrecision` installs
/// (IE/utils/convert_op_types.cpp:171-185).
/// convert.cpp:63-65: constant inputs fold into a casted const.Declare
/// (ContentAttr.transform().castElemType — a value-transforming cast on
/// the content bytes, metadata-only on this substrate: the window rides
/// along, the RESULT TYPE carries the new element type). No identity fold
/// exists for Convert (the materialization is only built when the types
/// differ).
pub fn create_or_fold_convert(
    ctx: &mut IrContext,
    pos: crate::vpux::ir::InsertPos,
    loc: &str,
    input: ValueId,
    dst_elem: ElemType,
) -> ValueId {
    let in_ty = ctx.value(input).ty.clone();
    let out_ty = NdType::new(in_ty.shape.clone(), in_ty.order, dst_elem, in_ty.mem_kind);
    if let Some(decl) = const_declare_result(ctx, input) {
        let content = ctx.op(decl).attrs.get("content").cloned();
        let content_bytes = ctx.op(decl).attrs.get("content_bytes").cloned();
        let new = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("const", "Declare"),
            vec![],
            vec![out_ty],
            Some(loc.to_string()),
            pos,
        );
        if let Some(c) = content {
            ctx.set_attr(new, "content", c);
        }
        if let Some(cb) = content_bytes {
            ctx.set_attr(new, "content_bytes", cb);
        }
        return ctx.op(new).results[0];
    }
    let op = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("IE", "Convert"),
        vec![input],
        vec![out_ty],
        Some(loc.to_string()),
        pos,
    );
    ctx.set_attr(
        op,
        "dst_elem_type",
        crate::vpux::ir::Attribute::Str(dst_elem.name().to_string()),
    );
    ctx.op(op).results[0]
}

/// vpux::getValueLocation (utils/locations.cpp:28-52): the producing op's
/// location (per-result suffix for multi-result producers).
pub fn value_location(ctx: &IrContext, value: ValueId) -> String {
    match ctx.value(value).def {
        crate::vpux::ir::ValueDef::OpResult { op, index } => {
            let base = ctx.op(op).loc.clone().unwrap_or_default();
            if ctx.op(op).results.len() < 2 {
                base
            } else {
                format!("{base}.res_{index}")
            }
        }
        crate::vpux::ir::ValueDef::BlockArg { .. } => String::new(),
    }
}

/// vpux::appendLoc (utils/rewriter.cpp:440-461) on the substrate's
/// location-string form: "<base>.<suffix>".
pub fn append_loc_str(base: &str, suffix: &str) -> String {
    if base.is_empty() {
        suffix.to_string()
    } else {
        format!("{base}.{suffix}")
    }
}

/// takeOpLoc (utils/rewriter.hpp:68-75).
pub fn take_op_loc(ctx: &IrContext, op: OpId, suffix: &str) -> String {
    append_loc_str(&ctx.op(op).loc.clone().unwrap_or_default(), suffix)
}
