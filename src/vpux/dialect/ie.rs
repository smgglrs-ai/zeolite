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
pub const REORDER: fn() -> OpName = || OpName::new("IE", "Reorder");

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

/// cloneMatMulOp (dialect/IE/utils/matmul.hpp:16-57): clone + set the new
/// operands (+ optional transpose flag overrides), then
/// `vpux::inferReturnTypes(newOp, ALL)` — the result type is RE-INFERRED
/// from the new operands ([`matmul_result_shape`]), never the original's.
pub fn clone_matmul(
    rw: &mut PatternRewriter,
    orig: OpId,
    input1: ValueId,
    input2: ValueId,
    transpose_a: Option<bool>,
    transpose_b: Option<bool>,
) -> OpId {
    let (ta, tb) = (
        transpose_a.unwrap_or_else(|| matmul_transpose_a(rw.ctx, orig)),
        transpose_b.unwrap_or_else(|| matmul_transpose_b(rw.ctx, orig)),
    );
    let s1 = rw.ctx.value(input1).ty.shape.raw().to_vec();
    let s2 = rw.ctx.value(input2).ty.shape.raw().to_vec();
    let out_shape = matmul_result_shape(&s1, &s2, ta, tb);
    let elem = rw.ctx.value(input1).ty.elem_type;
    let out_ty = retyped(out_shape, elem);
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

/// IE::MatMulOp::inferReturnTypeComponents (dialect/IE/IR/ops/matmul.cpp:
/// 17-24 doc rules): 1D operands lift ([K]→[1,K] as lhs, [K]→[K,1] as
/// rhs); the transpose flags swap each operand's H/W; ranks align by
/// left-1-padding; batch dims broadcast elementwise; output = batch ++
/// [M, N]. The 1D squeeze-backs (vector-matrix drops the M axis,
/// matrix-vector drops N, [M]x[M]→[1]) follow the same doc.
pub fn matmul_result_shape(s1: &[i64], s2: &[i64], ta: bool, tb: bool) -> Vec<i64> {
    let a_was_1d = s1.len() == 1;
    let b_was_1d = s2.len() == 1;
    let mut a = if a_was_1d {
        vec![1, s1[0]]
    } else {
        s1.to_vec()
    };
    let mut b = if b_was_1d {
        vec![s2[0], 1]
    } else {
        s2.to_vec()
    };
    let m = if ta { a[a.len() - 1] } else { a[a.len() - 2] };
    let n = if tb { b[b.len() - 2] } else { b[b.len() - 1] };
    while a.len() < b.len() {
        a.insert(0, 1);
    }
    while b.len() < a.len() {
        b.insert(0, 1);
    }
    let mut out: Vec<i64> = a[..a.len() - 2]
        .iter()
        .zip(b[..b.len() - 2].iter())
        .map(|(&x, &y)| x.max(y))
        .collect();
    out.push(m);
    out.push(n);
    // the 1D squeeze-backs
    if a_was_1d && !b_was_1d {
        let mpos = out.len() - 2;
        out.remove(mpos);
    } else if b_was_1d && !a_was_1d {
        out.pop();
    } else if a_was_1d && b_was_1d {
        out = vec![1];
    }
    out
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

// ---------------------------------------------------------------------------
// IE.ReorderOp (IE/ops/data_movement.td def IE_ReorderOp: operand input,
// result output, the dst_order AffineMapAttr) + the adjust-layout utils
// (dialect/IE/utils/adjust_layouts_utils.cpp:24-62).
// ---------------------------------------------------------------------------

/// The order spelling used for order-carrying attrs (dst_order /
/// mem_perm) on this substrate: the canonical name when one exists, else
/// the permutation array — the printed form differs from the reference's
/// AffineMapAttr but carries the same information (recorded judgment; the
/// byte gate arbitrates when the emit side reads it).
pub fn order_attr_str(order: &DimsOrder) -> String {
    let name = order.canonical_name();
    if !name.is_empty() {
        name.to_string()
    } else {
        format!(
            "[{}]",
            order
                .to_permutation()
                .iter()
                .map(|d| d.0.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        )
    }
}

/// IE::ReorderOp::create(rewriter, loc, input, dstOrderAffineMap) —
/// output type = input type with the dims order changed
/// (data_movement.td: ReorderOp inferReturnTypes = changeDimsOrder).
pub fn create_reorder(
    ctx: &mut IrContext,
    pos: crate::vpux::ir::InsertPos,
    loc: &str,
    input: ValueId,
    dst_order: DimsOrder,
) -> OpId {
    let mut out_ty = ctx.value(input).ty.clone();
    out_ty.order = dst_order;
    let op = crate::vpux::ir::create_op_at(
        ctx,
        REORDER(),
        vec![input],
        vec![out_ty],
        Some(loc.to_string()),
        pos,
    );
    ctx.set_attr(
        op,
        "dst_order",
        Attribute::Opaque(order_attr_str(&dst_order)),
    );
    op
}

/// IE::PermuteCastOp::create(rewriter, loc, input, dstOrder, memPerm)
/// (specialized.td def IE_PermuteCastOp; result type from
/// VPU::inferPermuteReturnTypes, dialect/VPU/utils/type_infer.cpp:139-165:
/// outMemShape = applyPerm(inMemShape, memPerm); outShape =
/// outOrder.toLogicalOrder(outMemShape)).
pub fn create_permute_cast(
    ctx: &mut IrContext,
    pos: crate::vpux::ir::InsertPos,
    loc: &str,
    input: ValueId,
    dst_order: DimsOrder,
    mem_perm: DimsOrder,
) -> Result<OpId, String> {
    let in_ty = ctx.value(input).ty.clone();
    // applyPerm(inMemShape, memPerm) — the only memPerm this translation
    // builds is the minor identity (transpose_to_permute_cast.cpp:71-73);
    // a non-identity memPerm is a loud gap.
    let out_mem = if mem_perm.is_identity() {
        in_ty.mem_shape()
    } else {
        return Err(format!(
            "applyPerm with a non-identity mem_perm ('{mem_perm}') is not translated"
        ));
    };
    let out_shape = dst_order.to_logical_order(&out_mem);
    let out_ty = NdType::new(out_shape, dst_order, in_ty.elem_type, in_ty.mem_kind);
    let op = crate::vpux::ir::create_op_at(
        ctx,
        PERMUTE_CAST(),
        vec![input],
        vec![out_ty],
        Some(loc.to_string()),
        pos,
    );
    ctx.set_attr(
        op,
        "dst_order",
        Attribute::Opaque(order_attr_str(&dst_order)),
    );
    ctx.set_attr(op, "mem_perm", Attribute::Opaque(order_attr_str(&mem_perm)));
    Ok(op)
}

/// adjust_layouts_utils.cpp:56-62 `changeDimsOrder` — Value::setType to
/// the same type with a new order (strides reset to compact, matching
/// NDTypeInterface::changeDimsOrder).
pub fn change_dims_order(ctx: &mut IrContext, val: ValueId, new_order: DimsOrder) {
    let mut ty = ctx.value(val).ty.clone();
    ty.order = new_order;
    ty.strides = None;
    ctx.values[val.0 as usize].ty = ty;
}

/// mlir::OpOperand::set — swap one operand, maintaining the use list
/// (the substrate form of `input.set(reorderOp.getOutput())`,
/// adjust_layouts_utils.cpp:35).
pub fn set_operand(ctx: &mut IrContext, op: OpId, index: usize, new: ValueId) {
    let old = ctx.op(op).operands[index];
    ctx.values[old.0 as usize].uses.retain(|u| u.op != op);
    ctx.ops[op.0 as usize].operands[index] = new;
    ctx.values[new.0 as usize]
        .uses
        .insert(0, crate::vpux::ir::Use { op, operand: index });
}

/// mlir::Value::replaceAllUsesExcept (IR/Operation.cpp) — the
/// insertReorderForOutput form (the except-set has one member: the
/// just-created Reorder).
pub fn replace_all_uses_except(ctx: &mut IrContext, from: ValueId, to: ValueId, except: OpId) {
    let old_uses = std::mem::take(&mut ctx.values[from.0 as usize].uses);
    let mut moved = Vec::new();
    for u in &old_uses {
        if u.op != except {
            ctx.ops[u.op.0 as usize].operands[u.operand] = to;
            moved.push(*u);
        }
    }
    // the surviving uses of `from` keep their relative order
    let remaining: Vec<crate::vpux::ir::Use> =
        old_uses.into_iter().filter(|u| u.op == except).collect();
    ctx.values[from.0 as usize].uses = remaining;
    // prepend the moved uses onto the new value (splice-onto-front, same
    // as replaceAllUsesWith)
    let mut new_uses = moved;
    new_uses.extend(ctx.values[to.0 as usize].uses.iter().copied());
    ctx.values[to.0 as usize].uses = new_uses;
}

/// IE::TransposeOp order resolution — the shared `getOrder` utility
/// (dialect/IE/IR/ops/transpose.cpp:22-55): the order is EITHER the
/// `order_value` attr (the canonicalized form ConvertConstToAttr builds)
/// or a constant `order` operand (the imported form), never both; an
/// empty const order means the reversed-dims default.
pub fn transpose_order(ctx: &IrContext, op: OpId) -> Option<Vec<i64>> {
    let od = ctx.op(op);
    let attr_form = ctx
        .get_attr(op, "order")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec());
    let operand_form = od.operands.get(1).and_then(|&v| {
        let def = ctx.defining_op(v)?;
        if ctx.op(def).name != OpName::new("const", "Declare") {
            // :42-44 "Only constant input is supported"
            return None;
        }
        // the raw const content window, read as the const's element type
        let bytes = match ctx.op(def).attrs.get("content_bytes") {
            Some(crate::vpux::ir::Attribute::Bytes(b)) => b,
            _ => return None,
        };
        let elem = ctx.value(v).ty.elem_type;
        let width = (elem.bit_width() / 8) as usize;
        if bytes.len() % width != 0 {
            return None;
        }
        let mut vals = Vec::with_capacity(bytes.len() / width);
        for chunk in bytes.chunks_exact(width) {
            let mut b = [0u8; 8];
            b[..width].copy_from_slice(chunk);
            vals.push(i64::from_le_bytes(b));
        }
        Some(vals)
    });
    match (attr_form, operand_form) {
        // :35-37 "Ambiguous order representation" — the err surfaces as
        // a None (matchFailed in the callers)
        (Some(_), Some(_)) => None,
        (a, b) => a.or(b),
    }
}

/// transpose.cpp:28-33 `getDefaultOrder` — the reversed dims.
pub fn transpose_default_order(rank: usize) -> Vec<i64> {
    (0..rank as i64).rev().collect()
}

/// The full `getOrder` (transpose.cpp:22-55): resolve the order and apply
/// the empty-const default; Err mirrors the two errorAt cases.
pub fn transpose_get_order(ctx: &IrContext, op: OpId) -> Result<Vec<i64>, String> {
    let rank = ctx.value(ctx.op(op).operands[0]).ty.shape.rank();
    match transpose_order(ctx, op) {
        Some(order) if order.is_empty() => Ok(transpose_default_order(rank)),
        Some(order) => Ok(order),
        // :46-48 "Missed order representation"
        None => Err("TransposeOp missed order representation".to_string()),
    }
}
