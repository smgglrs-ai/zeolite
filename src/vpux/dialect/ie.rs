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
