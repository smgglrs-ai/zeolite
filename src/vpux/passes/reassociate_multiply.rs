//! `IE::createReassociateMultiplyPass` — dialect/IE/transforms/
//! passes/reassociate_multiply.cpp (174 l), 1:1.
//!
//! STATUS (pass-coverage round 4, unit-block A): COMPLETE —
//! registered (mod.rs), wired at the pinned buildConvertToEfficientOps
//! slot (pipelines.cpp:480, right after the IE.convert-divide-to-
//! multiply gap the reference's own NOTE declares this pass depends
//! on), lit-arbitrated VERBATIM (9 cases: 3 conversions, 6 declines,
//! all Pass), and the wave4 translated pin flipped 147 -> 148.
//!
//! THE PATTERN (MultiplyRewriter, :45-136) — the associativity
//! rewrite over a two-Multiply chain:
//!
//! ```text
//! //    1x32x1024x1024      1x32x1x1                            1x32x1x1        1x1x1x1
//! //              \          /                                       \        /
//! //                Multiply       1x1x1x1   =>   1x32x1024x1024       Multiply
//! //                      \         /                          \       /
//! //                        Multiply                            Multiply
//! ```
//!
//! The outer Multiply's smaller input joins the PRODUCER multiply's
//! smaller input first (multiply1), the producer's large input then
//! multiplies THAT (multiply2) — the small×small product computed at
//! the small shape instead of the large one. The gates, in the
//! reference's own order:
//!  - the two outer inputs differ in bounded size (:65-67);
//!  - the large input is produced by a single-use IE.Multiply whose
//!    own inputs differ in size and which carries no post_op/clamp
//!    (:72-83);
//!  - the middle×smallest broadcast succeeds under NUMPY (:96-101)
//!    and stays strictly smaller than the producer's output (:103-107);
//!  - the FP16 fused-scale guard (:109-122): when BOTH small inputs
//!    are splat constants whose product exceeds the FP16 max
//!    (65504), the reassociation is declined — HandleU16FakeQuantize
//!    deliberately splits such scales, and fusing them back would
//!    clamp the materialized f16.
//!
//! THE SUBSTRATE NOTES:
//!  - getBoundedShape (core/attributes/shape.cpp:64-89) — the
//!    BoundedTensorType's bounds, else the raw shape; the substrate's
//!    `ty.bounds`.
//!  - getSplatConstValue (:33-43) reads the const's folded ContentAttr
//!    splat as double. The substrate reads the base window through
//!    canonicalizer::const_value_window_parts (the value-neutral
//!    transform chains ride through; a Rescale-bearing chain declines
//!    the splat read, skipping only the FP16 guard — the reassociation
//!    itself proceeds, the reference's own behavior for a
//!    non-constant input).
//!  - createOrFold<IE::MultiplyOp> materializes (IE_MultiplyOp has no
//!    folder — eltwise.td).
//!
//! The driver: collectOpsAndApplyPatterns (walk_utils.cpp:65-68) —
//! the substrate's drivers::collect_ops_and_apply_patterns.

use crate::vpux::dialect::ie::append_loc_str;
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::Shape;
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers::collect_ops_and_apply_patterns;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const MULTIPLY: fn() -> OpName = || OpName::new("IE", "Multiply");

/// std::numeric_limits<vpux::type::float16>::max() — 65504 (the f16
/// largest finite value), checked_cast<float> before the compare.
const FP16_MAX: f64 = 65504.0;

/// vpux::getBoundedShape (core/attributes/shape.cpp:64-89) — the
/// BoundedTensorType bounds when present, else the raw shape.
fn get_bounded_shape(ctx: &IrContext, v: ValueId) -> Vec<i64> {
    let ty = &ctx.value(v).ty;
    ty.bounds.clone().unwrap_or_else(|| ty.shape.raw().to_vec())
}

/// totalSize() over the bounded shape.
fn total_size(shape: &[i64]) -> i64 {
    shape.iter().product::<i64>()
}

/// IE::broadcastEltwiseShape at NUMPY (shape_infer.cpp) — the
/// right-aligned numpy broadcast of two shapes (None on mismatch).
fn broadcast_eltwise_shape(a: &[i64], b: &[i64]) -> Option<Vec<i64>> {
    let n = a.len().max(b.len());
    let mut out = vec![0i64; n];
    for i in 0..n {
        let da = *a.get(a.len() - n + i).unwrap_or(&1);
        let db = *b.get(b.len() - n + i).unwrap_or(&1);
        out[i] = if da == db {
            da
        } else if da == 1 {
            db
        } else if db == 1 {
            da
        } else {
            return None;
        };
    }
    Some(out)
}

/// reassociate_multiply.cpp:33-43 `getSplatConstValue` — the splat
/// value of a constant input, None when not a splat constant. The
/// reference folds the ContentAttr first; the substrate reads the
/// base window (the value-neutral chains ride through, a
/// value-transforming chain declines — see the module doc).
fn get_splat_const_value(ctx: &IrContext, input: ValueId) -> Option<f64> {
    let def = ctx.defining_op(input)?;
    if ctx.op(def).name != OpName::new("const", "Declare") {
        return None;
    }
    let (bytes, off, len, elem) =
        crate::vpux::passes::canonicalizer::const_value_window_parts(ctx, def)?;
    let width = (elem.bit_width() / 8).max(1) as usize;
    if width == 0 || len == 0 || len % width != 0 {
        return None;
    }
    let window = &bytes[off..off + len];
    // the symbolic-splat parse form (one element + lit_splat_count)
    // is a splat by construction
    let symbolic_splat = matches!(ctx.get_attr(def, "lit_splat_count"), Some(_));
    let first = &window[..width];
    if !symbolic_splat && !window.chunks(width).all(|w| w == first) {
        return None;
    }
    crate::vpux::lit::mlir::elem_to_f64(first, elem)
}

/// MultiplyRewriter (:45-136).
struct MultiplyRewriter;

impl RewritePattern for MultiplyRewriter {
    fn name(&self) -> &'static str {
        "ReassociateMultiplyPass::MultiplyRewriter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/reassociate_multiply.cpp:45-136"
    }
    fn benefit(&self) -> u32 {
        1
    }
    fn root_op(&self) -> Option<OpName> {
        Some(MULTIPLY())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != MULTIPLY() {
            return Ok(false);
        }
        let od = rw.ctx.op(op);
        let operands = od.operands.clone();
        if operands.len() < 2 {
            return Ok(false);
        }
        let (orig_op_lhs, orig_op_rhs) = (operands[0], operands[1]);
        let bounded = |v: ValueId| -> Vec<i64> { get_bounded_shape(rw.ctx, v) };
        // (:65-67) — matchFailed "two inputs of multiply have the same
        // size"
        if total_size(&bounded(orig_op_lhs)) == total_size(&bounded(orig_op_rhs)) {
            return Ok(false);
        }
        // (:58-60 + :69-70) — getInputWithSmallerSize
        let orig_op_small = if total_size(&bounded(orig_op_lhs)) > total_size(&bounded(orig_op_rhs))
        {
            orig_op_rhs
        } else {
            orig_op_lhs
        };
        let orig_op_large = if orig_op_lhs == orig_op_small {
            orig_op_rhs
        } else {
            orig_op_lhs
        };
        // (:72-75) — the producer multiply
        let Some(producer_multiply_op) = rw
            .ctx
            .defining_op(orig_op_large)
            .filter(|&d| rw.ctx.op(d).name == MULTIPLY())
        else {
            return Ok(false);
        };
        // (:77-79) — one use
        if rw
            .ctx
            .value(rw.ctx.op(producer_multiply_op).results[0])
            .uses
            .len()
            != 1
        {
            return Ok(false);
        }
        // (:81-83) — no post op / clamp on the producer
        if rw.ctx.get_attr(producer_multiply_op, "post_op").is_some()
            || rw.ctx.get_attr(producer_multiply_op, "clamp").is_some()
        {
            return Ok(false);
        }
        let producer_operands = rw.ctx.op(producer_multiply_op).operands.clone();
        if producer_operands.len() < 2 {
            return Ok(false);
        }
        let (producer_lhs, producer_rhs) = (producer_operands[0], producer_operands[1]);
        // (:87-89) — the producer's own inputs differ in size
        if total_size(&bounded(producer_lhs)) == total_size(&bounded(producer_rhs)) {
            return Ok(false);
        }
        // (:91-92)
        let producer_small =
            if total_size(&bounded(producer_lhs)) > total_size(&bounded(producer_rhs)) {
                producer_rhs
            } else {
                producer_lhs
            };
        let producer_large = if producer_lhs == producer_small {
            producer_rhs
        } else {
            producer_lhs
        };
        // (:94-95) — smallest/middle
        let smallest_size_input =
            if total_size(&bounded(orig_op_small)) > total_size(&bounded(producer_small)) {
                producer_small
            } else {
                orig_op_small
            };
        let middle_size_input = if smallest_size_input == orig_op_small {
            producer_small
        } else {
            orig_op_small
        };
        // (:96-101) — the NUMPY broadcast gate
        let valid_broadcast_shape =
            broadcast_eltwise_shape(&bounded(middle_size_input), &bounded(smallest_size_input));
        let Some(new_multiply_out_shape) = valid_broadcast_shape else {
            return Ok(false);
        };
        // (:103-107) — the new small multiply must stay smaller
        let producer_output = rw.ctx.op(producer_multiply_op).results[0];
        if total_size(&new_multiply_out_shape) >= total_size(&bounded(producer_output)) {
            return Ok(false);
        }
        // (:109-122) — the FP16 fused-scale guard
        let middle_const_val = get_splat_const_value(rw.ctx, middle_size_input);
        let smallest_const_val = get_splat_const_value(rw.ctx, smallest_size_input);
        if let (Some(mv), Some(sv)) = (middle_const_val, smallest_const_val) {
            let fused_scale = (mv * sv).abs();
            if fused_scale > FP16_MAX {
                return Ok(false);
            }
        }
        // the origOp's attrs snapshot BEFORE the replacement
        let orig_loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
        let orig_out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let carried: Vec<(&'static str, Attribute)> = [
            "auto_broadcast",
            "post_op",
            "clamp",
            "output_padding",
            "input_padding",
        ]
        .iter()
        .filter_map(|k| rw.ctx.get_attr(op, k).cloned().map(|a| (*k, a)))
        .collect();
        // (:124-126) — multiply1: middle x smallest at NUMPY
        let multiply1_result = create_multiply(
            rw,
            op,
            &append_loc_str(&orig_loc, "new_multiply_1"),
            middle_size_input,
            smallest_size_input,
            &[(
                "auto_broadcast",
                Attribute::Opaque("#IE.auto_broadcast_type<NUMPY>".into()),
            )],
        )?;
        // (:128-131) — multiply2: producer-large x multiply1 carrying
        // the origOp's own broadcast/post-op/padding attrs
        let multiply2_result = create_multiply(
            rw,
            op,
            &append_loc_str(&orig_loc, "new_multiply_2"),
            producer_large,
            multiply1_result,
            &carried,
        )?;
        let _ = orig_out_ty;
        // (:133) — replaceAllUsesWith (the driver's local DCE erases
        // the now-dead origOp)
        let orig_output = rw.ctx.op(op).results[0];
        rw.ctx.replace_all_uses_with(orig_output, multiply2_result);
        Ok(true)
    }
}

/// IE::MultiplyOp::create + the createOrFold note (no folder — the
/// op materializes; the builder infers the NUMPY-broadcast result
/// type from the operands).
fn create_multiply(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    input1: ValueId,
    input2: ValueId,
    attrs: &[(&'static str, Attribute)],
) -> Result<ValueId, String> {
    // IE::MultiplyOp::inferReturnTypeComponents — the NUMPY broadcast
    // of the two operand shapes at the operand elem type
    let t1 = rw.ctx.value(input1).ty.clone();
    let t2 = rw.ctx.value(input2).ty.clone();
    let out_shape = broadcast_eltwise_shape(t1.shape.raw(), t2.shape.raw())
        .ok_or("ReassociateMultiply: the operands do not broadcast")?;
    let mut out_ty = t1.clone();
    out_ty.shape = Shape(out_shape);
    // a bounded operand keeps its bounds decoration (the broadcast
    // preserves the bounded dims)
    if let (Some(mut b1), Some(b2)) = (t1.bounds.clone(), t2.bounds.clone()) {
        for (i, b) in b1.iter_mut().enumerate() {
            let d2 = *b2.get(b2.len() - out_ty.shape.rank() + i).unwrap_or(&1);
            if *b == 1 {
                *b = d2;
            }
        }
        out_ty.bounds = Some(b1);
    }
    let multiply = rw.create_before(
        anchor,
        OpName::new("IE", "Multiply"),
        vec![input1, input2],
        vec![out_ty],
    );
    rw.ctx.op_mut(multiply).loc = Some(loc.to_string());
    for (k, v) in attrs {
        rw.ctx.set_attr(multiply, k, v.clone());
    }
    Ok(rw.ctx.op(multiply).results[0])
}

/// ReassociateMultiplyPass (:142-164).
pub struct ReassociateMultiplyPass;

impl Pass for ReassociateMultiplyPass {
    fn name(&self) -> &'static str {
        "IE.reassociate-multiply"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/reassociate_multiply.cpp:142-174 + pipelines.cpp:480"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(MultiplyRewriter));
            // (:163) — collectOpsAndApplyPatterns
            collect_ops_and_apply_patterns(module, body, set).map_err(|e| PassError {
                pass: self.name(),
                message: e,
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType};
    use crate::vpux::ir::{BlockId, OpBuilder};

    fn ty(shape: Vec<i64>, elem: ElemType) -> NdType {
        let rank = shape.len();
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(rank),
            elem,
            MemoryKind::DDR,
        )
    }

    fn func_body(ctx: &mut IrContext) -> BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    fn build_val(
        ctx: &mut IrContext,
        name: OpName,
        operands: Vec<ValueId>,
        t: NdType,
        body: BlockId,
    ) -> ValueId {
        let mut b = OpBuilder::new(ctx);
        let op = b.create(name, operands, vec![t], body);
        ctx.op(op).results[0]
    }

    fn splat_const(ctx: &mut IrContext, shape: Vec<i64>, val: f64, body: BlockId) -> ValueId {
        let t = ty(shape, ElemType::F16);
        let op = {
            let mut b = OpBuilder::new(ctx);
            b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![t.clone()],
                body,
            )
        };
        let one = crate::vpux::lit::mlir::f64_to_elem_bytes(val, ElemType::F16).unwrap();
        let total: usize = t.shape.raw().iter().product::<i64>().max(0) as usize;
        let bytes: Vec<u8> = one.repeat(total);
        let shared: std::sync::Arc<[u8]> = bytes.into();
        ctx.set_attr(op, "content", Attribute::Bytes(shared.clone()));
        ctx.set_attr(op, "content_bytes", Attribute::Bytes(shared));
        ctx.op(op).results[0]
    }

    fn multiply(ctx: &mut IrContext, i1: ValueId, i2: ValueId, out: NdType, body: BlockId) -> OpId {
        let mut b = OpBuilder::new(ctx);
        let op = b.create(MULTIPLY(), vec![i1, i2], vec![out], body);
        ctx.set_attr(
            op,
            "auto_broadcast",
            Attribute::Opaque("#IE.auto_broadcast_type<NUMPY>".into()),
        );
        op
    }

    /// @ReassociateMultiply — the full conversion: multiply1 takes the
    /// two SMALL inputs, multiply2 the producer's large input.
    #[test]
    fn test_reassociate() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let input0 = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 32, 1, 1], ElemType::F16),
            body,
        );
        let input1 = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 32, 1024, 96], ElemType::F16),
            body,
        );
        let cst = splat_const(&mut ctx, vec![1, 1, 1, 1], 2.0, body);
        let prod = multiply(
            &mut ctx,
            input0,
            input1,
            ty(vec![1, 32, 1024, 96], ElemType::F16),
            body,
        );
        let prod_v = ctx.op(prod).results[0];
        let orig = multiply(
            &mut ctx,
            prod_v,
            cst,
            ty(vec![1, 32, 1024, 96], ElemType::F16),
            body,
        );
        let out = ctx.op(orig).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ReassociateMultiplyPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let muls: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == MULTIPLY())
            .collect();
        assert_eq!(muls.len(), 2, "the chain reassociated: {ops:?}");
        // multiply1: input0 x cst at the SMALL shape
        let m1 = muls
            .iter()
            .copied()
            .find(|&m| ctx.value(ctx.op(m).results[0]).ty.shape.raw() == &[1, 32, 1, 1])
            .unwrap();
        assert_eq!(ctx.op(m1).operands, vec![input0, cst]);
        // multiply2: input1 x multiply1
        let m2 = muls
            .iter()
            .copied()
            .find(|&m| ctx.value(ctx.op(m).results[0]).ty.shape.raw() == &[1, 32, 1024, 96])
            .unwrap();
        assert_eq!(ctx.op(m2).operands, vec![input1, ctx.op(m1).results[0]]);
        // the return reads multiply2
        let ret = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name == OpName::new("func", "return"))
            .unwrap();
        assert_eq!(ctx.op(ret).operands, vec![ctx.op(m2).results[0]]);
        // the locs carry the reference's suffixes
        assert_eq!(
            ctx.op(m1).loc.as_deref(),
            Some("new_multiply_1"),
            "appendLoc on the empty loc form"
        );
    }

    /// @NotReassociateMultiplySameInputSize — equal-size outer inputs
    /// decline.
    #[test]
    fn test_decline_same_size() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let input0 = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 32, 1024, 96], ElemType::F16),
            body,
        );
        let input1 = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 32, 1024, 96], ElemType::F16),
            body,
        );
        let cst = splat_const(&mut ctx, vec![1, 1, 1, 1], 2.0, body);
        let prod = multiply(
            &mut ctx,
            input0,
            input1,
            ty(vec![1, 32, 1024, 96], ElemType::F16),
            body,
        );
        let prod_v = ctx.op(prod).results[0];
        let orig = multiply(
            &mut ctx,
            prod_v,
            cst,
            ty(vec![1, 32, 1024, 96], ElemType::F16),
            body,
        );
        let out = ctx.op(orig).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ReassociateMultiplyPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert_eq!(
            ctx.walk_block(body)
                .iter()
                .filter(|&&o| ctx.op(o).name == MULTIPLY())
                .count(),
            2,
            "the original chain stands"
        );
    }

    /// @NotReassociateMultiplyScaleExceedsFP16 — the two splat consts
    /// (300 x 300 > 65504) decline the reassociation.
    #[test]
    fn test_decline_fp16_scale() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let input0 = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 32, 1024, 96], ElemType::F16),
            body,
        );
        let cst_mid = splat_const(&mut ctx, vec![1, 32, 1, 1], 300.0, body);
        let cst_small = splat_const(&mut ctx, vec![1, 1, 1, 1], 300.0, body);
        let prod = multiply(
            &mut ctx,
            input0,
            cst_mid,
            ty(vec![1, 32, 1024, 96], ElemType::F16),
            body,
        );
        let prod_v = ctx.op(prod).results[0];
        let orig = multiply(
            &mut ctx,
            prod_v,
            cst_small,
            ty(vec![1, 32, 1024, 96], ElemType::F16),
            body,
        );
        let out = ctx.op(orig).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ReassociateMultiplyPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert_eq!(
            ctx.walk_block(body)
                .iter()
                .filter(|&&o| ctx.op(o).name == MULTIPLY())
                .count(),
            2,
            "the FP16-scale chain stands"
        );
    }

    /// @NotReassociateMultiplyWithPostOp — a post_op on the producer
    /// declines.
    #[test]
    fn test_decline_post_op() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let input0 = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 32, 1, 1], ElemType::F16),
            body,
        );
        let input1 = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 32, 1024, 96], ElemType::F16),
            body,
        );
        let cst = splat_const(&mut ctx, vec![1, 1, 1, 1], 2.0, body);
        let prod = multiply(
            &mut ctx,
            input0,
            input1,
            ty(vec![1, 32, 1024, 96], ElemType::F16),
            body,
        );
        ctx.set_attr(prod, "post_op", Attribute::Opaque("#IE.Relu<>".into()));
        let prod_v = ctx.op(prod).results[0];
        let orig = multiply(
            &mut ctx,
            prod_v,
            cst,
            ty(vec![1, 32, 1024, 96], ElemType::F16),
            body,
        );
        let out = ctx.op(orig).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ReassociateMultiplyPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert_eq!(
            ctx.walk_block(body)
                .iter()
                .filter(|&&o| ctx.op(o).name == MULTIPLY())
                .count(),
            2
        );
    }
}
