//! `IE::createAdaptShapesForScaleShiftPass` — dialect/IE/transforms/
//! passes/adapt_shapes_for_scale_shift.cpp (495 l), 1:1.
//!
//! The pipeline position: IE DefaultHW member 97 (the AdjustShape
//! block's tail — buildAdjustShapePipeline, the trace's pinned order;
//! right before IE.resolve-strided-slice).
//!
//! safeRunOnFunc (:435-495) runs TWO stages:
//! 1. `applyPatternsGreedily` over the transpose patterns —
//!    `TransposeEltwiseRewriter<{Multiply,Subtract,Add}>` (:324-433)
//!    and `MultiNonTrivialDimEltwiseRewriter<Multiply>` (:266-305) —
//!    TRANSLATED below (guards + rewrites).
//! 2. `applyPartialConversion` with `isLegalEltwise` (:150-186) as the
//!    dynamic-legality predicate over `BroadcastEltwiseRewriter<
//!    {Add,Multiply}>` (:38-139, the 2D/3D reshape+transpose form) —
//!    TRANSLATED (the illegal set collected, the pattern applied).
//!
//! THE QWEN FIRE (round 2, dump-first): the model-root attention-mask
//! Add (`__module.model/aten::add/Add_1`, Add(Convert[1,1,1,1152],
//! const[1,1,1,1152]) — the const's one non-one dim is W and matches
//! the activation's W) — `TransposeEltwiseRewriter<Add>` with
//! dimToMove=W: both inputs transposed (0,3,1,2) to [1,1152,1,1], the
//! Add retyped in place, the output transposed back (0,2,3,1). The
//! const-side transpose folds into the const (#const.Transpose — the
//! greedy driver's folder, verified on the reference probe
//! q2-asfss-after: +2 IE.Transpose, +1 const.Declare). Downstream this
//! is what makes member 118 convert the Add to ScaleShift and member
//! 141 to the DW GroupConvolution (the missing 29th) — the round-1
//! ledger's "IE.GroupConvolution −1" row.

use crate::vpux::dialect::ie::{take_op_loc, MULTIPLY, RESHAPE, TRANSPOSE};
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{ElemType, NdType, Shape};
use crate::vpux::ir::{Attribute, InsertPos, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers::apply_patterns_greedily;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const ADD: fn() -> OpName = || OpName::new("IE", "Add");
const SUBTRACT: fn() -> OpName = || OpName::new("IE", "Subtract");

/// VPU::NCEInvariant::VPU_DIMENSION_LIMIT (nce_invariant.hpp:41).
const VPU_DIMENSION_LIMIT: i64 = 8192;

/// scale_shift_utils.cpp:12-24 `isScaleShiftAdaptationSupported` — the
/// SECOND input's element type is F16 (the Add/Subtract/Divide/
/// Multiply cases; anything else is unsupported).
fn is_scale_shift_adaptation_supported(ctx: &IrContext, op: OpId) -> bool {
    let od = ctx.op(op);
    if od.operands.len() != 2 {
        return false;
    }
    matches!(ctx.value(od.operands[1]).ty.elem_type, ElemType::F16)
}

/// const_attributes.cpp:52-64 `IE::getConstParentOp` — the same walk
/// convert_to_scale_shift carries (FakeQuantize/Transpose/Negative/
/// Reshape/Broadcast/AffineReshape producers are transparent).
fn get_const_parent(ctx: &IrContext, v: ValueId) -> Option<OpId> {
    let mut parent = ctx.defining_op(v)?;
    loop {
        let name = ctx.op(parent).name.to_string();
        if matches!(
            name.as_str(),
            "IE.FakeQuantize"
                | "IE.Transpose"
                | "IE.Negative"
                | "IE.Reshape"
                | "IE.Broadcast"
                | "IE.AffineReshape"
        ) {
            parent = ctx.defining_op(ctx.op(parent).operands[0])?;
        } else {
            break;
        }
    }
    if ctx.op(parent).name == OpName::new("const", "Declare") {
        Some(parent)
    } else {
        None
    }
}

/// (:348-360) — the non-const operands.
fn get_act_inputs(ctx: &IrContext, op: OpId) -> Vec<ValueId> {
    ctx.op(op)
        .operands
        .iter()
        .copied()
        .filter(|&v| get_const_parent(ctx, v).is_none())
        .collect()
}

/// (:362-370) — the const-parented operands.
fn get_const_inputs(ctx: &IrContext, op: OpId) -> Vec<ValueId> {
    ctx.op(op)
        .operands
        .iter()
        .copied()
        .filter(|&v| get_const_parent(ctx, v).is_some())
        .collect()
}

/// (:404-430) `isPotentialScaleShift` — the rank-4 Add/Subtract/
/// Multiply whose const (or, for Multiply on >= NPU50XX, second) input
/// has exactly ONE non-one dim, it is H or W, and it matches the
/// activation's same dim.
fn is_potential_scale_shift(ctx: &IrContext, op: OpId) -> Option<(ValueId, ValueId)> {
    let od = ctx.op(op);
    if od.operands.len() != 2 {
        return None;
    }
    let act_inputs = get_act_inputs(ctx, op);
    let const_inputs = get_const_inputs(ctx, op);
    // config::getArch < NPU50XX on this target: the second input MUST
    // be const for every instantiation (Multiply included)
    if act_inputs.is_empty() || const_inputs.is_empty() {
        return None;
    }
    let act_input = act_inputs[0];
    let const_input = const_inputs[0];
    let act_shape = ctx.value(act_input).ty.shape.raw().to_vec();
    let const_shape = ctx.value(const_input).ty.shape.raw().to_vec();
    if act_shape.len() != 4 || const_shape.len() != 4 {
        return None;
    }
    // (:415-417) — the one-and-only non-C dim not one, H or W, matching
    let non_one: Vec<usize> = const_shape
        .iter()
        .enumerate()
        .filter(|&(_, &d)| d != 1)
        .map(|(i, _)| i)
        .collect();
    if non_one.len() != 1 || (non_one[0] != 2 && non_one[0] != 3) {
        return None;
    }
    if const_shape[non_one[0]] != act_shape[non_one[0]] {
        return None;
    }
    Some((act_input, const_input))
}

/// (:89-139 + :324-433) `TransposeEltwiseRewriter::matchAndRewrite` —
/// transpose both inputs so the const's non-one dim lands in C, retype
/// the eltwise in place, transpose the output back.
struct TransposeEltwiseRewriter {
    root: OpName,
}

impl TransposeEltwiseRewriter {
    /// `IE::TransposeOp::create(rewriter, loc, inputType.changeShape(
    /// newShape), input, nullptr, order)` — the EXPLICIT result type
    /// keeps the input's dims order (changeShape semantics; the
    /// inferred form is overridden, transpose.cpp's inferReturnType
    /// is bypassed by the explicit type argument).
    fn create_transpose_typed(
        rw: &mut PatternRewriter,
        anchor: OpId,
        input: ValueId,
        order: &[usize],
        loc: String,
        after: bool,
    ) -> ValueId {
        let in_ty = rw.ctx.value(input).ty.clone();
        let new_shape: Vec<i64> = order.iter().map(|&p| in_ty.shape.raw()[p]).collect();
        let mut ty = in_ty.clone();
        ty.shape = Shape(new_shape);
        let op = crate::vpux::ir::create_op_at(
            rw.ctx,
            TRANSPOSE(),
            vec![input],
            vec![ty],
            Some(loc),
            if after {
                InsertPos::After(anchor)
            } else {
                InsertPos::Before(anchor)
            },
        );
        rw.ctx.set_attr(
            op,
            "order",
            Attribute::IntArray(order.iter().map(|&p| p as i64).collect()),
        );
        rw.ctx.op(op).results[0]
    }
}

impl RewritePattern for TransposeEltwiseRewriter {
    fn name(&self) -> &'static str {
        "AdaptShapesForScaleShiftPass::TransposeEltwiseRewriter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/adapt_shapes_for_scale_shift.cpp:324-433"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(self.root.clone())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != self.root {
            return Ok(false);
        }
        // (:328-330) — the F16 second-input gate
        if !is_scale_shift_adaptation_supported(rw.ctx, op) {
            return Ok(false);
        }
        // (:332-334)
        let Some((act_input, const_input)) = is_potential_scale_shift(rw.ctx, op) else {
            return Ok(false);
        };
        // (:346-373) — the move: W → (0,3,1,2) in / (0,2,3,1) out;
        // H → (0,2,1,3) both ways
        let const_shape = rw.ctx.value(const_input).ty.shape.raw().to_vec();
        let dim_to_move = const_shape
            .iter()
            .enumerate()
            .find(|&(_, &d)| d != 1)
            .map(|(i, _)| i)
            .unwrap_or(3);
        let new_input_order: Vec<usize> = if dim_to_move == 3 {
            vec![0, 3, 1, 2]
        } else {
            vec![0, 2, 1, 3]
        };
        let act_input_transpose = Self::create_transpose_typed(
            rw,
            op,
            act_input,
            &new_input_order,
            take_op_loc(rw.ctx, op, "transpose_lhs"),
            false,
        );
        let const_input_transpose = Self::create_transpose_typed(
            rw,
            op,
            const_input,
            &new_input_order,
            take_op_loc(rw.ctx, op, "transpose_rhs"),
            false,
        );
        // (:374-381) — replaceUsesWithIf(owner == origOp): only THIS
        // op's operand slots rewire (set_operand keeps the use lists
        // live — the direct field write would corrupt the later
        // RAUW/users queries and DCE)
        let n_operands = rw.ctx.op(op).operands.len();
        for slot in 0..n_operands {
            if rw.ctx.op(op).operands[slot] == act_input {
                rw.ctx.set_operand(op, slot, act_input_transpose);
            }
            if rw.ctx.op(op).operands[slot] == const_input {
                rw.ctx.set_operand(op, slot, const_input_transpose);
            }
        }
        // (:383) — the eltwise result retyped to the transposed
        // activation shape (outputType.changeShape(newActInputShape))
        let result = rw.ctx.op(op).results[0];
        let new_act_shape: Vec<i64> = new_input_order
            .iter()
            .map(|&p| rw.ctx.value(act_input).ty.shape.raw()[p])
            .collect();
        let mut new_ty = rw.ctx.value(result).ty.clone();
        new_ty.shape = Shape(new_act_shape);
        rw.ctx.values[result.0 as usize].ty = new_ty;
        // (:385-392) — the output transpose back, inserted AFTER the
        // eltwise, at the ORIGINAL output type
        let new_output_order: Vec<usize> = if dim_to_move == 3 {
            vec![0, 2, 3, 1]
        } else {
            vec![0, 2, 1, 3]
        };
        let output_transpose = Self::create_transpose_typed(
            rw,
            op,
            result,
            &new_output_order,
            take_op_loc(rw.ctx, op, "transpose_out"),
            true,
        );
        // (:397) — replaceAllUsesExcept(result, outputTranspose,
        // outputTranspose)
        crate::vpux::dialect::ie::replace_all_uses_except(
            rw.ctx,
            result,
            output_transpose,
            rw.ctx.defining_op(output_transpose).unwrap(),
        );
        Ok(true)
    }
}

/// (:63-83 + :188-236) `isMultiNonTrivialDimEltwisePattern` — Multiply
/// only, the const input's non-one dims are exactly [H, W] with both
/// matching the activation.
fn is_multi_non_trivial_dim_eltwise_pattern(
    ctx: &IrContext,
    op: OpId,
) -> Option<(ValueId, ValueId)> {
    if ctx.op(op).name != MULTIPLY() {
        return None;
    }
    let act_inputs = get_act_inputs(ctx, op);
    if act_inputs.is_empty() {
        return None;
    }
    let const_inputs = get_const_inputs(ctx, op);
    let lhs = act_inputs[0];
    let rhs = match const_inputs.first() {
        Some(&c) => c,
        None => act_inputs.get(1).copied()?,
    };
    let lhs_shape = ctx.value(lhs).ty.shape.raw().to_vec();
    let rhs_shape = ctx.value(rhs).ty.shape.raw().to_vec();
    if lhs_shape.len() != 4 || rhs_shape.len() != 4 {
        return None;
    }
    let non_one: Vec<usize> = rhs_shape
        .iter()
        .enumerate()
        .filter(|&(_, &d)| d != 1)
        .map(|(i, _)| i)
        .collect();
    if non_one.len() != 2 || non_one[0] != 2 || non_one[1] != 3 {
        return None;
    }
    if rhs_shape[2] != lhs_shape[2] || rhs_shape[3] != lhs_shape[3] {
        return None;
    }
    Some((lhs, rhs))
}

/// (:241-305) `MultiNonTrivialDimEltwiseRewriter<Multiply>` — the
/// H*W-broadcast Multiply reshaped to [1,N,C,H*W]/[1,H*W,1,1], the
/// C-transposed eltwise, the output back.
struct MultiNonTrivialDimEltwiseRewriter;

impl RewritePattern for MultiNonTrivialDimEltwiseRewriter {
    fn name(&self) -> &'static str {
        "AdaptShapesForScaleShiftPass::MultiNonTrivialDimEltwiseRewriter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/adapt_shapes_for_scale_shift.cpp:241-305"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(MULTIPLY())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != MULTIPLY() {
            return Ok(false);
        }
        if !is_scale_shift_adaptation_supported(rw.ctx, op) {
            return Ok(false);
        }
        let Some((lhs, rhs)) = is_multi_non_trivial_dim_eltwise_pattern(rw.ctx, op) else {
            return Ok(false);
        };
        // (:263-268) — the 8192 dimension limit on both inputs
        let lhs_shape = rw.ctx.value(lhs).ty.shape.raw().to_vec();
        let rhs_shape = rw.ctx.value(rhs).ty.shape.raw().to_vec();
        if lhs_shape[2] * lhs_shape[3] > VPU_DIMENSION_LIMIT
            || rhs_shape[2] * rhs_shape[3] > VPU_DIMENSION_LIMIT
        {
            return Ok(false);
        }
        // (:270-287) — LHS NxCxHxW -> 1xNxCx(HxW) -> 1x(HxW)xNxC
        let lhs4d = vec![1, lhs_shape[0], lhs_shape[1], lhs_shape[2] * lhs_shape[3]];
        let reshaped_lhs =
            create_reshape(rw, op, lhs, &lhs4d, take_op_loc(rw.ctx, op, "reshape_lhs"));
        let transposed_lhs = TransposeEltwiseRewriter::create_transpose_typed(
            rw,
            op,
            reshaped_lhs,
            &[0, 3, 1, 2],
            take_op_loc(rw.ctx, op, "transpose_lhs"),
            false,
        );
        // (:289-294) — RHS 1x1xHxW -> 1x(HxW)x1x1
        let rhs4d = vec![1, rhs_shape[2] * rhs_shape[3], 1, 1];
        let reshaped_rhs =
            create_reshape(rw, op, rhs, &rhs4d, take_op_loc(rw.ctx, op, "reshape_rhs"));
        // (:296-300) — the new Multiply at the transposed shape
        let out_ty = rw.ctx.value(transposed_lhs).ty.clone();
        let new_op = rw.create_before(
            op,
            MULTIPLY(),
            vec![transposed_lhs, reshaped_rhs],
            vec![out_ty],
        );
        rw.ctx.op_mut(new_op).loc = rw.ctx.op(op).loc.clone();
        // (:302-309) — output 1x(HxW)xNxC -> 1xNxCx(HxW) -> NxCxHxW
        let transposed_out = TransposeEltwiseRewriter::create_transpose_typed(
            rw,
            op,
            rw.ctx.op(new_op).results[0],
            &[0, 2, 3, 1],
            take_op_loc(rw.ctx, op, "transpose_out"),
            true,
        );
        let orig_out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let reshaped_out = create_reshape(
            rw,
            op,
            transposed_out,
            orig_out_ty.shape.raw(),
            take_op_loc(rw.ctx, op, "reshape_out"),
        );
        rw.replace_op(op, &[reshaped_out]);
        Ok(true)
    }
}

/// (:150-186) `isLegalEltwise` — the partial-conversion legality
/// predicate (TRUE = leave alone). The 2D/3D Add/Multiply with a 1xM /
/// 1x1xM const-side weight shape and a non-pseudo-1d activation.
fn is_legal_eltwise(ctx: &IrContext, op: OpId) -> bool {
    if !is_scale_shift_adaptation_supported(ctx, op) {
        return true;
    }
    let od = ctx.op(op);
    if od.operands.len() != 2 {
        return true;
    }
    let lhs_shape = ctx.value(od.operands[0]).ty.shape.raw().to_vec();
    let rhs_shape = ctx.value(od.operands[1]).ty.shape.raw().to_vec();
    let is_2d = lhs_shape.len() == 2 && rhs_shape.len() == 2;
    let is_3d = lhs_shape.len() == 3 && rhs_shape.len() == 3;
    if !is_2d && !is_3d {
        return true;
    }
    if rhs_shape.iter().filter(|&&d| d > 1).count() != 1 {
        return true;
    }
    if lhs_shape.iter().filter(|&&d| d > 1).count() <= 1 {
        return true;
    }
    if is_3d && lhs_shape[0] != 1 && lhs_shape[1] != 1 {
        return true;
    }
    // (:183-186) — the width gate
    let lhs_w = *lhs_shape.last().unwrap();
    let rhs_w = *rhs_shape.last().unwrap();
    rhs_w == 1 || lhs_w != rhs_w
}

/// (:38-139) `BroadcastEltwiseRewriter` — the 2D/3D arm
/// (matchAndTranspose): reshape+transpose the activation to put the
/// broadcast axis in C, reshape the weight to [1,M,1,1], the eltwise at
/// the 4D form, transpose+reshape back.
struct BroadcastEltwiseRewriter {
    root: OpName,
}

impl RewritePattern for BroadcastEltwiseRewriter {
    fn name(&self) -> &'static str {
        "AdaptShapesForScaleShiftPass::BroadcastEltwiseRewriter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/adapt_shapes_for_scale_shift.cpp:38-139"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(self.root.clone())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != self.root {
            return Ok(false);
        }
        let output_shape = rw
            .ctx
            .value(rw.ctx.op(op).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        let broadcast_axis = match output_shape.len() {
            2 => Some(1i64),
            3 => Some(2i64),
            _ => None,
        };
        let Some(broadcast_axis) = broadcast_axis else {
            return Ok(false);
        };
        // (:55-75) — the lhs reshape: NxM -> 1x(newC)xMx1 (2D:
        // newChannelSize = lhs[0]; 3D: lhs[0] > 1 ? lhs[0] : lhs[1])
        let lhs = rw.ctx.op(op).operands[0];
        let rhs = rw.ctx.op(op).operands[1];
        let lhs_shape = rw.ctx.value(lhs).ty.shape.raw().to_vec();
        let new_channel_size = if broadcast_axis == 2 && lhs_shape[0] > 1 {
            lhs_shape[0]
        } else if broadcast_axis == 2 {
            lhs_shape[1]
        } else {
            lhs_shape[(broadcast_axis - 1) as usize]
        };
        let lhs4d = vec![1, new_channel_size, lhs_shape[broadcast_axis as usize], 1];
        let reshaped_lhs =
            create_reshape(rw, op, lhs, &lhs4d, take_op_loc(rw.ctx, op, "reshape_lhs"));
        // (:77-83) — 1xNxMx1 -> 1xMxNx1
        let transposed_lhs = TransposeEltwiseRewriter::create_transpose_typed(
            rw,
            op,
            reshaped_lhs,
            &[0, 2, 1, 3],
            take_op_loc(rw.ctx, op, "transpose_lhs"),
            false,
        );
        // (:85-93) — the rhs reshape: 1xM -> 1xMx1x1
        let rhs_shape = rw.ctx.value(rhs).ty.shape.raw().to_vec();
        let rhs4d = vec![1, rhs_shape[broadcast_axis as usize], 1, 1];
        let reshaped_rhs =
            create_reshape(rw, op, rhs, &rhs4d, take_op_loc(rw.ctx, op, "reshape_rhs"));
        // (:95-100) — the new eltwise at the transposed shape
        let out_ty = rw.ctx.value(transposed_lhs).ty.clone();
        let new_op = rw.create_before(
            op,
            self.root.clone(),
            vec![transposed_lhs, reshaped_rhs],
            vec![out_ty],
        );
        rw.ctx.op_mut(new_op).loc = rw.ctx.op(op).loc.clone();
        // (:102-124) — the output transpose + reshape back
        let transposed_out = TransposeEltwiseRewriter::create_transpose_typed(
            rw,
            op,
            rw.ctx.op(new_op).results[0],
            &[0, 2, 1, 3],
            take_op_loc(rw.ctx, op, "transpose_out"),
            true,
        );
        let reshaped_out = create_reshape(
            rw,
            op,
            transposed_out,
            &output_shape,
            take_op_loc(rw.ctx, op, "reshape_out"),
        );
        rw.replace_op(op, &[reshaped_out]);
        Ok(true)
    }
}

/// `IE::ReshapeOp::create(rewriter, loc, input.changeShape(target),
/// input, shape_attr)` — the explicit type keeps the input's order.
fn create_reshape(
    rw: &mut PatternRewriter,
    anchor: OpId,
    input: ValueId,
    target: &[i64],
    loc: String,
) -> ValueId {
    let mut ty = rw.ctx.value(input).ty.clone();
    ty.shape = Shape(target.to_vec());
    let op = rw.create_before(anchor, RESHAPE(), vec![input], vec![ty]);
    rw.ctx
        .set_attr(op, "shape_value", Attribute::IntArray(target.to_vec()));
    rw.ctx.op_mut(op).loc = Some(loc);
    rw.ctx.op(op).results[0]
}

/// The partial-conversion driver (:467-494): collect the ILLEGAL
/// Add/Multiply ops, apply the broadcast pattern to each. mlir's
/// applyPartialConversion fixes the illegal set; on this substrate the
/// equivalent is the explicit illegal-set walk (the pattern's own
/// 2D/3D guards re-check every candidate).
fn apply_partial_conversion(
    ctx: &mut IrContext,
    body: crate::vpux::ir::BlockId,
) -> Result<bool, String> {
    let illegal: Vec<OpId> = ctx
        .walk_block(body)
        .into_iter()
        .filter(|&op| {
            let name = ctx.op(op).name.clone();
            (name == ADD() || name == MULTIPLY()) && !is_legal_eltwise(ctx, op)
        })
        .collect();
    let mut changed = false;
    for op in illegal {
        let root = ctx.op(op).name.clone();
        let mut set = PatternSet::new();
        set.add(Box::new(BroadcastEltwiseRewriter { root }));
        if !crate::vpux::passes::drivers::apply_patterns(ctx, &set, &[op])? {
            return Err(format!(
                "AdaptShapesForScaleShift: applyPartialConversion could not legalize '{}' at {:?}",
                ctx.op(op).name,
                ctx.op(op).loc
            ));
        }
        changed = true;
    }
    Ok(changed)
}

pub struct AdaptShapesForScaleShiftPass;

impl Pass for AdaptShapesForScaleShiftPass {
    fn name(&self) -> &'static str {
        "IE.adapt-shapes-for-scale-shift"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/adapt_shapes_for_scale_shift.cpp:435-495"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            // (:437-448) — the greedy transpose stage
            let mut set = PatternSet::new();
            set.add(Box::new(TransposeEltwiseRewriter { root: MULTIPLY() }));
            set.add(Box::new(TransposeEltwiseRewriter { root: SUBTRACT() }));
            set.add(Box::new(TransposeEltwiseRewriter { root: ADD() }));
            set.add(Box::new(MultiNonTrivialDimEltwiseRewriter));
            apply_patterns_greedily(module, body, set, 10).map_err(|e| PassError {
                pass: self.name(),
                message: e,
            })?;
            // (:450-464) — the partial-conversion broadcast stage
            apply_partial_conversion(module, body).map_err(|e| PassError {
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
    use crate::vpux::ir::types::{DimsOrder, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{Attribute, BlockId, OpBuilder, ValueId};

    fn f16(shape: Vec<i64>) -> NdType {
        let rank = shape.len();
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(rank),
            ElemType::F16,
            MemoryKind::DDR,
        )
    }

    fn f32(shape: Vec<i64>) -> NdType {
        let rank = shape.len();
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(rank),
            ElemType::F32,
            MemoryKind::DDR,
        )
    }

    fn func_body(ctx: &mut IrContext) -> BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    fn build(
        ctx: &mut IrContext,
        name: OpName,
        operands: Vec<ValueId>,
        ty: NdType,
        block: BlockId,
    ) -> OpId {
        let mut b = OpBuilder::new(ctx);
        b.create(name, operands, vec![ty], block)
    }

    fn ret(ctx: &mut IrContext, block: BlockId, v: ValueId) {
        let mut b = OpBuilder::new(ctx);
        b.create(OpName::new("func", "return"), vec![v], vec![], block);
    }

    fn const_of(ctx: &mut IrContext, ty: NdType, block: BlockId) -> OpId {
        let bits = ty.elem_type.bit_width() as usize;
        let n: usize = ty.shape.raw().iter().product::<i64>() as usize;
        let mut b = OpBuilder::new(ctx);
        let op = b.create(OpName::new("const", "Declare"), vec![], vec![ty], block);
        ctx.set_attr(
            op,
            "content_bytes",
            Attribute::Bytes(vec![0u8; n * (bits / 8)].into()),
        );
        op
    }

    /// The qwen fire: Add(Convert[1,1,1,1152], const[1,1,1,1152]) — the
    /// const's one non-one dim is W matching the activation's W. Both
    /// inputs transpose to [1,1152,1,1], the Add retypes in place, the
    /// output transposes back. The const-side transpose folds into the
    /// const (#const.Transpose — the greedy driver's folder, the
    /// reference's q2-asfss-after +1 const.Declare); the act-side
    /// producer is a NON-identity f32->f16 Convert so it survives the
    /// folder (the real graph's form).
    #[test]
    fn test_transpose_eltwise_add_qwen_fire() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        // a DYNAMIC activation (a block arg through a Convert — the
        // real graph's form; a const would let the driver's folder eat
        // the whole chain)
        let arg = ctx.add_block_arg(body, f32(vec![1, 1, 1, 1152]));
        let act = build(
            &mut ctx,
            OpName::new("IE", "Convert"),
            vec![arg],
            f16(vec![1, 1, 1, 1152]),
            body,
        );
        let cst = const_of(&mut ctx, f16(vec![1, 1, 1, 1152]), body);
        let (act_v, cst_v) = (ctx.op(act).results[0], ctx.op(cst).results[0]);
        let add = build(
            &mut ctx,
            ADD(),
            vec![act_v, cst_v],
            f16(vec![1, 1, 1, 1152]),
            body,
        );
        ctx.op_mut(add).loc = Some("Add_1".into());
        let add_v = ctx.op(add).results[0];
        let user = build(
            &mut ctx,
            OpName::new("IE", "Equal"),
            vec![add_v],
            f16(vec![1, 1, 1, 1152]),
            body,
        );
        let user_v = ctx.op(user).results[0];
        ret(&mut ctx, body, user_v);
        let mut pass = AdaptShapesForScaleShiftPass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();
        // the Add is now [1,1152,1,1]
        assert_eq!(
            ctx.value(ctx.op(add).results[0]).ty.shape.raw(),
            &vec![1, 1152, 1, 1][..]
        );
        // the Equal consumes the output transpose's [1,1,1,1152] result
        let eq_in = ctx.op(user).operands[0];
        let _ = &user_v;
        let producer = ctx.defining_op(eq_in).unwrap();
        assert_eq!(ctx.op(producer).name, TRANSPOSE());
        assert_eq!(ctx.value(eq_in).ty.shape.raw(), &vec![1, 1, 1, 1152][..]);
        // the Add's act-side operand is the input transpose; the
        // const-side folded into a #const.Transpose const
        let (a0, a1) = (ctx.op(add).operands[0], ctx.op(add).operands[1]);
        assert_eq!(ctx.value(a0).ty.shape.raw(), &vec![1, 1152, 1, 1][..]);
        assert_eq!(
            ctx.defining_op(a0).unwrap(),
            producer_transpose(&ctx, add, 0)
        );
        assert_eq!(
            ctx.op(ctx.defining_op(a1).unwrap()).name,
            OpName::new("const", "Declare")
        );
        assert_eq!(ctx.value(a1).ty.shape.raw(), &vec![1, 1152, 1, 1][..]);
    }

    fn producer_transpose(ctx: &IrContext, add: OpId, slot: usize) -> OpId {
        let v = ctx.op(add).operands[slot];
        ctx.defining_op(v).unwrap()
    }

    /// The decline: the second input is not F16 — unsupported, no
    /// rewrite (the Add keeps its operands and shape).
    #[test]
    fn test_transpose_eltwise_declines_non_f16() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let src = const_of(&mut ctx, f32(vec![1, 1, 1, 8]), body);
        let src_v = ctx.op(src).results[0];
        let act = build(
            &mut ctx,
            OpName::new("IE", "Convert"),
            vec![src_v],
            f16(vec![1, 1, 1, 8]),
            body,
        );
        let cst = const_of(&mut ctx, f32(vec![1, 1, 1, 8]), body);
        let (act_v, cst_v) = (ctx.op(act).results[0], ctx.op(cst).results[0]);
        let add = build(
            &mut ctx,
            ADD(),
            vec![act_v, cst_v],
            f16(vec![1, 1, 1, 8]),
            body,
        );
        let before_shape = ctx.value(ctx.op(add).results[0]).ty.shape.raw().to_vec();
        let mut pass = AdaptShapesForScaleShiftPass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();
        // no transpose chain was built around the Add: its operands are
        // still the Convert/const producers (the driver's const folds
        // may have replaced VALUE ids — the producer KINDS are stable)
        assert_eq!(
            ctx.value(ctx.op(add).results[0]).ty.shape.raw(),
            &before_shape[..]
        );
        for &o in &ctx.op(add).operands {
            let p = ctx.defining_op(o).unwrap();
            let n = ctx.op(p).name.clone();
            assert!(
                n == OpName::new("IE", "Convert") || n == OpName::new("const", "Declare"),
                "unexpected producer {n} (a transpose chain was built)"
            );
        }
    }

    /// The decline: the const's non-one dim is C (not H/W) — the
    /// scaleshift-native form, already legal.
    #[test]
    fn test_transpose_eltwise_declines_c_dim() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let src = const_of(&mut ctx, f32(vec![1, 8, 4, 4]), body);
        let src_v = ctx.op(src).results[0];
        let act = build(
            &mut ctx,
            OpName::new("IE", "Convert"),
            vec![src_v],
            f16(vec![1, 8, 4, 4]),
            body,
        );
        let cst = const_of(&mut ctx, f16(vec![1, 8, 1, 1]), body);
        let (act_v, cst_v) = (ctx.op(act).results[0], ctx.op(cst).results[0]);
        let add = build(
            &mut ctx,
            ADD(),
            vec![act_v, cst_v],
            f16(vec![1, 8, 4, 4]),
            body,
        );
        let before_shape = ctx.value(ctx.op(add).results[0]).ty.shape.raw().to_vec();
        let mut pass = AdaptShapesForScaleShiftPass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();
        // no transpose chain was built around the Add: its operands are
        // still the Convert/const producers (the driver's const folds
        // may have replaced VALUE ids — the producer KINDS are stable)
        assert_eq!(
            ctx.value(ctx.op(add).results[0]).ty.shape.raw(),
            &before_shape[..]
        );
        for &o in &ctx.op(add).operands {
            let p = ctx.defining_op(o).unwrap();
            let n = ctx.op(p).name.clone();
            assert!(
                n == OpName::new("IE", "Convert") || n == OpName::new("const", "Declare"),
                "unexpected producer {n} (a transpose chain was built)"
            );
        }
    }
}
