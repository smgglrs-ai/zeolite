//! `IE::ShrinkMatmulGroupsPass` — 1:1 from
//! `dialect/IE/transforms/passes/shrink_matmul_groups.cpp` (Initial-
//! Transformations pipelines.cpp:186 — member 46 of the DefaultHW IE
//! chain, right after unroll-sdpa-pattern and before
//! batch-op-processing).
//!
//! THE MILE-12 HEADLINE (the Conv +644 owner, dump-first pinned
//! 2026-12-04): the reference's DecomposeAttention GQA products are the
//! [1, qBatch*qHeads, ...] forms (Broadcast→AffineReshape-broadcast K/V,
//! verified by the probe AFTER DecomposeAttention — probe-ds12-da-after,
//! matmuls `tensor<1x12x1x128xf32> x tensor<1x12x1152x128xf32>`), IDENTICAL
//! to ours; the (j.16) model "prepareAttentionInput produces the
//! [B, H_kv, S_q*ratio, D] forms" is REFUTED (the sixth dump-first
//! reversal). The reference's exit-dump forms
//! `tensor<1x2x6x128xf16> {transpose_b}` (the 56 surviving IE.MatMul)
//! are THIS pass's product: Case 1 shrinks the 12-group GQA matmul to a
//! 2-group one — LHS reshaped [1,12,1,128]→[1,2,6,128], RHS re-based on
//! the Broadcast INPUT (the raw Concat, killing the 5D dance), output
//! reshaped back. UseFullyConnected's rank-2 gate then declines the
//! rank-4 groups (they stay IE.MatMul at the exit) where OUR unshrunk
//! [1,12,...] forms 2D-ified and all converted FC→Conv (+644 Conv /
//! −56 MatMul / −28 GroupConv, plus the Broadcast/AR row).

use crate::vpux::dialect::ie;
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::{IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::{drivers, Pass, PassContext, PassError};

fn shape_of(ctx: &IrContext, v: ValueId) -> Vec<i64> {
    ctx.value(v).ty.shape.raw().to_vec()
}

/// check_shrink_matmul_groups.hpp `MatchedShrinkPattern`.
pub struct MatchedShrinkPattern {
    pub broadcast_op: OpId,
    pub inner_transpose_op: Option<OpId>,
    #[allow(dead_code)]
    pub reshape_op: OpId,
    pub outer_transpose_op: Option<OpId>,
}

/// checkMatMul (check_shrink_matmul_groups.cpp:17-67).
fn check_matmul(ctx: &IrContext, op: OpId) -> Result<bool, String> {
    let od = ctx.op(op);
    let (lhs, rhs) = (od.operands[0], od.operands[1]);
    let lhs_shape = shape_of(ctx, lhs);
    let rhs_shape = shape_of(ctx, rhs);
    if lhs_shape.len() != 4 || rhs_shape.len() != 4 {
        return Ok(false);
    }
    // :35-37 — isMatmulWithRHSTransposition (IE/utils/matmul.cpp:218-220):
    // !transposeA && transposeB
    if ie::matmul_transpose_a(ctx, op) || !ie::matmul_transpose_b(ctx, op) {
        return Ok(false);
    }
    // :39-41 — N, C and W must match (H is the axis that regroups)
    if lhs_shape[0] != rhs_shape[0] || lhs_shape[1] != rhs_shape[1] || lhs_shape[3] != rhs_shape[3]
    {
        return Ok(false);
    }
    // :67 — `lhsShape[H] <= MAX_LHS_H_FOR_SHRINK ||
    // isGroupedMatMulBeneficial(...)`: the H<=32 short-circuit covers the
    // generation sub-cases (standard decode H==1, speculative H<=32);
    // the large-H (prefill) arm is the grouped-matmul CMX cost model
    // (IE/utils/matmul.cpp:169-213 — translated in dialect/ie.rs, MILE-12)
    const MAX_LHS_H_FOR_SHRINK: i64 = 32;
    Ok(lhs_shape[2] <= MAX_LHS_H_FOR_SHRINK
        || ie::is_grouped_matmul_beneficial(ctx, op, &lhs_shape, &rhs_shape))
}

/// checkSwapLast2DimsTranspose (:69-92): the explicit order_value is a
/// pure last-2-dims swap (any rank >= 2).
fn check_swap_last2_dims_transpose(ctx: &IrContext, op: OpId) -> bool {
    // transposeOp.getOrderValue() — the ATTR form only (:74-77; a const
    // operand order returns nullopt and the check declines)
    let Some(order) = ctx
        .get_attr(op, "order")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
    else {
        return false;
    };
    let rank = order.len();
    if rank < 2 {
        return false;
    }
    // the printed form carries numResults == numDims; the substrate's
    // IntArray permutation is the same map
    (0..rank).all(|i| {
        let expected = if i == rank - 2 {
            rank - 1
        } else if i == rank - 1 {
            rank - 2
        } else {
            i
        };
        order[i] == expected as i64
    })
}

/// checkAffineReshape (:94-113): 5D→4D with the matmul H/W dims (the
/// last two) preserved.
fn check_affine_reshape(ctx: &IrContext, op: Option<OpId>) -> bool {
    let Some(op) = op else {
        return false;
    };
    if ctx.op(op).name != OpName::new("IE", "AffineReshape") {
        return false;
    }
    let input_shape = shape_of(ctx, ctx.op(op).operands[0]);
    let output_shape = shape_of(ctx, ctx.op(op).results[0]);
    if input_shape.len() != 5 || output_shape.len() != 4 {
        return false;
    }
    // :111-113 — "Matmul actually happens on 2D tensors, we should only
    // check the last 2 dims": Dims5D::Act::H (3) / W (4) vs Dims4D::Act::
    // H (2) / W (3)
    input_shape[3] == output_shape[2] && input_shape[4] == output_shape[3]
}

/// checkBroadCast (:115-140): 5D→5D broadcasting exactly the first
/// spatial dim (d2) from 1.
fn check_broadcast(ctx: &IrContext, op: Option<OpId>) -> bool {
    let Some(op) = op else {
        return false;
    };
    if ctx.op(op).name != OpName::new("IE", "Broadcast") {
        return false;
    }
    let input_shape = shape_of(ctx, ctx.op(op).operands[0]);
    let output_shape = shape_of(ctx, ctx.op(op).results[0]);
    if input_shape.len() != 5 || output_shape.len() != 5 {
        return false;
    }
    // getDiffInOutSizeDims (IE/utils/slice_utils.cpp:14-28): the dims
    // whose sizes differ
    let diff: Vec<usize> = (0..5)
        .filter(|&i| input_shape[i] != output_shape[i])
        .collect();
    if diff.len() != 1 {
        return false;
    }
    // :138-140 — Dims5D::Act::getSpatialDim(0) == d2, from 1
    diff[0] == 2 && input_shape[2] == 1
}

/// matchShrinkMatmulGroupsPattern (:142-176): walk from the matmul RHS —
/// optional outer Transpose (last-2 swap), the 5D→4D AffineReshape,
/// optional inner Transpose (last-2 swap, 5D), the Broadcast.
pub fn match_shrink_matmul_groups_pattern(
    ctx: &IrContext,
    op: OpId,
) -> Result<Option<MatchedShrinkPattern>, String> {
    if !check_matmul(ctx, op)? {
        return Ok(None);
    }
    let rhs = ctx.op(op).operands[1];

    // :150-158 — peel the optional outer Transpose
    let mut reshape_op: Option<OpId> = None;
    let mut outer_transpose_op: Option<OpId> = None;
    if let Some(def) = ctx.defining_op(rhs) {
        if ctx.op(def).name == OpName::new("IE", "Transpose") {
            if !check_swap_last2_dims_transpose(ctx, def) {
                return Ok(None);
            }
            outer_transpose_op = Some(def);
            reshape_op = ctx.defining_op(ctx.op(def).operands[0]);
        } else {
            reshape_op = Some(def);
        }
    }
    if !check_affine_reshape(ctx, reshape_op) {
        return Ok(None);
    }
    let reshape_op = reshape_op.unwrap();

    // :161-171 — from the AffineReshape input: peel the optional inner
    // Transpose, then the Broadcast
    let mut inner_transpose_op: Option<OpId> = None;
    let ar_input = ctx.op(reshape_op).operands[0];
    let mut broadcast_op = ctx.defining_op(ar_input);
    if !is_broadcast(ctx, broadcast_op) {
        if let Some(def) = ctx.defining_op(ar_input) {
            if ctx.op(def).name == OpName::new("IE", "Transpose") {
                inner_transpose_op = Some(def);
                if !check_swap_last2_dims_transpose(ctx, def) {
                    return Ok(None);
                }
                broadcast_op = ctx.defining_op(ctx.op(def).operands[0]);
            }
        }
    }
    if !check_broadcast(ctx, broadcast_op) {
        return Ok(None);
    }
    Ok(Some(MatchedShrinkPattern {
        broadcast_op: broadcast_op.unwrap(),
        inner_transpose_op,
        reshape_op,
        outer_transpose_op,
    }))
}

/// the getDefiningOp<IE::BroadcastOp> type filter (nullptr vs op).
fn is_broadcast(ctx: &IrContext, op: Option<OpId>) -> bool {
    match op {
        Some(o) => ctx.op(o).name == OpName::new("IE", "Broadcast"),
        None => false,
    }
}

/// ShrinkMatmulGroups (:170-237) — the OpRewritePattern over IE.MatMul.
struct ShrinkMatmulGroups;

impl RewritePattern for ShrinkMatmulGroups {
    fn name(&self) -> &'static str {
        "ShrinkMatmulGroups"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/shrink_matmul_groups.cpp:170-237"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(ie::MATMUL())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        let lhs = rw.ctx.op(op).operands[0];

        let Some(matched) = match_shrink_matmul_groups_pattern(rw.ctx, op)? else {
            return Ok(false);
        };

        // :193 — newGroupNum = the broadcast output's C (Dims5D::Act::C)
        let broadcast_output_shape = shape_of(rw.ctx, rw.ctx.op(matched.broadcast_op).results[0]);
        let new_group_num = broadcast_output_shape[1];

        // :195-204 — the LHS regroup: C <- newGroupNum, H <- H*C/
        // newGroupNum (VPUX_THROW_UNLESS C % newGroupNum == 0)
        let orig_lhs_shape = shape_of(rw.ctx, lhs);
        let mut lhs_target_shape = orig_lhs_shape.clone();
        lhs_target_shape[1] = new_group_num;
        lhs_target_shape[2] = orig_lhs_shape[2] * orig_lhs_shape[1] / new_group_num;
        if orig_lhs_shape[1] % new_group_num != 0 {
            return Err(format!(
                "Unexpected origLhsShape {orig_lhs_shape:?} and newGroupNum {new_group_num}"
            ));
        }
        let new_lhs = ie::create_reshape(rw, op, lhs, lhs_target_shape);
        set_created_loc(rw, new_lhs, op, "lhs_reshape");

        // :208-213 — the RHS base: drop the unit d2 from the 5D
        // broadcast input -> [N, newGroupNum, H, W]
        let broadcast_input_shape = shape_of(rw.ctx, rw.ctx.op(matched.broadcast_op).operands[0]);
        let rhs_base_shape = vec![
            broadcast_input_shape[0],
            new_group_num,
            broadcast_input_shape[3],
            broadcast_input_shape[4],
        ];
        let mut new_rhs = ie::create_reshape(
            rw,
            op,
            rw.ctx.op(matched.broadcast_op).operands[0],
            rhs_base_shape,
        );
        set_created_loc(rw, new_rhs, op, "rhs_reshape");

        // :215-222 — re-apply the inner 5D last-2 swap as a 4D NCWH
        // transpose
        if matched.inner_transpose_op.is_some() {
            new_rhs = ie::create_transpose(rw, op, new_rhs, vec![0, 1, 3, 2]);
            set_created_loc(rw, new_rhs, op, "rhs_inner_transpose");
        }

        // :224-228 — re-apply the outer transpose with its own order
        if let Some(outer) = matched.outer_transpose_op {
            let order = ie::transpose_order(rw.ctx, outer).unwrap_or_default();
            new_rhs = ie::create_transpose(rw, op, new_rhs, order);
            set_created_loc(rw, new_rhs, op, "rhs_transpose");
        }

        // :231-233 — cloneMatMulOp + the "new_group_mul" loc
        let new_matmul = ie::clone_matmul(rw, op, new_lhs, new_rhs, None, None);
        rw.ctx.op_mut(new_matmul).loc = Some(ie::take_op_loc(rw.ctx, op, "new_group_mul"));

        // :235-237 — the output reshape back to the original shape
        let output_shape = shape_of(rw.ctx, rw.ctx.op(op).results[0]);
        let out_reshape =
            ie::create_reshape(rw, op, rw.ctx.op(new_matmul).results[0], output_shape);
        set_created_loc(rw, out_reshape, op, "output_reshape");

        rw.replace_op(op, &[out_reshape]);
        Ok(true)
    }
}

/// appendLoc(origOp->getLoc(), suffix) on the just-created producer of
/// `value` (the builder-created ops above).
fn set_created_loc(rw: &mut PatternRewriter, value: ValueId, anchor: OpId, suffix: &str) {
    let def = rw
        .ctx
        .defining_op(value)
        .expect("the created value has a producer");
    rw.ctx.op_mut(def).loc = Some(ie::take_op_loc(rw.ctx, anchor, suffix));
}

/// ShrinkMatmulGroupsPass::safeRunOnFunc (:247-256) —
/// collectOpsAndApplyPatterns with the single pattern.
pub struct ShrinkMatmulGroupsPass;

impl Pass for ShrinkMatmulGroupsPass {
    fn name(&self) -> &'static str {
        "IE.shrink-matmul-groups"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/shrink_matmul_groups.cpp:247-256 (pipelines.cpp:186 — member 46)"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in crate::vpux::passes::ie::func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(ShrinkMatmulGroups));
            drivers::collect_ops_and_apply_patterns(module, body, set).map_err(|e| PassError {
                pass: "IE.shrink-matmul-groups",
                message: e,
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::Attribute;
    use crate::vpux::ir::OpBuilder;

    fn f32(shape: Vec<i64>) -> NdType {
        let rank = shape.len();
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(rank),
            ElemType::F32,
            MemoryKind::DDR,
        )
    }

    fn build_func(ctx: &mut IrContext) -> crate::vpux::ir::BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    fn broadcast(
        b: &mut OpBuilder,
        body: crate::vpux::ir::BlockId,
        input: ValueId,
        out: NdType,
    ) -> OpId {
        let bc = b.create(OpName::new("IE", "Broadcast"), vec![input], vec![out], body);
        b.ctx()
            .set_attr(bc, "mode", Attribute::Opaque("BIDIRECTIONAL".into()));
        bc
    }

    fn affine_reshape(
        b: &mut OpBuilder,
        body: crate::vpux::ir::BlockId,
        input: ValueId,
        out: NdType,
    ) -> OpId {
        let ar = b.create(
            OpName::new("IE", "AffineReshape"),
            vec![input],
            vec![out.clone()],
            body,
        );
        b.ctx().set_attr(
            ar,
            "dim_mapping",
            Attribute::StrArray(vec!["0".into(), "1,1".into(), "2".into(), "3".into()]),
        );
        b.ctx().set_attr(
            ar,
            "shape_value",
            Attribute::IntArray(out.shape.raw().to_vec()),
        );
        ar
    }

    fn matmul(
        b: &mut OpBuilder,
        body: crate::vpux::ir::BlockId,
        lhs: ValueId,
        rhs: ValueId,
        out: NdType,
    ) -> OpId {
        let mm = b.create(ie::MATMUL(), vec![lhs, rhs], vec![out], body);
        b.ctx().set_attr(mm, "transpose_a", Attribute::Bool(false));
        b.ctx().set_attr(mm, "transpose_b", Attribute::Bool(true));
        mm
    }

    fn op_live(ctx: &IrContext, op: OpId) -> bool {
        (op.0 as usize) < ctx.ops.len() && ctx.op(op).block.is_some()
    }

    /// The reference lit table's Case 1 (shrink_matmul_groups.mlir
    /// @ShrinkMatmulGroups): LHS [1,24,1,64], Broadcast [1,8,1,1024,64]
    /// -> [1,8,3,1024,64] -> AR [1,24,1024,64] -> MatMul{transpose_b}
    /// -> the 8-group form [1,8,3,64] x [1,8,1024,64] with the output
    /// reshaped back to [1,24,1,1024] (the DS-walk form: 12Q/2KV
    /// attention is the same pattern at [1,12,1,128]).
    #[test]
    fn case1_shrinks_to_broadcast_group_count() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let lhs = ctx.add_block_arg(body, f32(vec![1, 24, 1, 64]));
        let bc_in = ctx.add_block_arg(body, f32(vec![1, 8, 1, 1024, 64]));
        let (matmul, bc, ar) = {
            let mut b = OpBuilder::new(&mut ctx);
            let bc = broadcast(&mut b, body, bc_in, f32(vec![1, 8, 3, 1024, 64]));
            let bcv = b.ctx().op(bc).results[0];
            let ar = affine_reshape(&mut b, body, bcv, f32(vec![1, 24, 1024, 64]));
            let arv = b.ctx().op(ar).results[0];
            let matmul = matmul(&mut b, body, lhs, arv, f32(vec![1, 24, 1, 1024]));
            let mmv = b.ctx().op(matmul).results[0];
            let _ret = b.create(OpName::new("func", "return"), vec![mmv], vec![], body);
            (matmul, bc, ar)
        };

        let mut pass = ShrinkMatmulGroupsPass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();

        // the matmul was replaced by the shrunk 8-group form
        let ops: Vec<OpId> = ctx
            .walk_block(body)
            .into_iter()
            .filter(|&o| ctx.op(o).name == ie::MATMUL())
            .collect();
        assert_eq!(ops.len(), 1);
        let mm = ops[0];
        assert_eq!(shape_of(&ctx, ctx.op(mm).results[0]), vec![1, 8, 3, 1024]);
        assert!(ie::matmul_transpose_b(&ctx, mm));
        // lhs_reshape [1,8,3,64] reads the original LHS
        let l = ctx.op(mm).operands[0];
        let ldef = ctx.defining_op(l).unwrap();
        assert_eq!(ctx.op(ldef).name, ie::RESHAPE());
        assert_eq!(shape_of(&ctx, l), vec![1, 8, 3, 64]);
        assert_eq!(ctx.op(ldef).operands[0], lhs);
        // rhs_reshape [1,8,1024,64] reads the BROADCAST INPUT
        let r = ctx.op(mm).operands[1];
        let rdef = ctx.defining_op(r).unwrap();
        assert_eq!(ctx.op(rdef).name, ie::RESHAPE());
        assert_eq!(shape_of(&ctx, r), vec![1, 8, 1024, 64]);
        assert_eq!(ctx.op(rdef).operands[0], bc_in);
        // the output reshape restores [1,24,1,1024] and the 5D dance is
        // DCE'd (the single-use chain)
        let out_uses = &ctx.value(ctx.op(mm).results[0]).uses;
        assert_eq!(out_uses.len(), 1);
        let odef = out_uses[0].op;
        assert_eq!(ctx.op(odef).name, ie::RESHAPE());
        assert_eq!(
            shape_of(&ctx, ctx.op(odef).results[0]),
            vec![1, 24, 1, 1024]
        );
        assert!(!op_live(&ctx, bc));
        assert!(!op_live(&ctx, ar));
        assert!(!op_live(&ctx, matmul));
    }

    /// The lit table's @NotShrinkForUnbeneficialGroupMatMul decline arm:
    /// a MatMul whose RHS is NOT the Broadcast->AffineReshape chain does
    /// not shrink.
    #[test]
    fn non_broadcast_rhs_declines() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let lhs = ctx.add_block_arg(body, f32(vec![1, 12, 1, 128]));
        let rhs = ctx.add_block_arg(body, f32(vec![1, 12, 1152, 128]));
        let matmul = {
            let mut b = OpBuilder::new(&mut ctx);
            let matmul = matmul(&mut b, body, lhs, rhs, f32(vec![1, 12, 1, 1152]));
            let mmv = b.ctx().op(matmul).results[0];
            let _ret = b.create(OpName::new("func", "return"), vec![mmv], vec![], body);
            matmul
        };
        let mut pass = ShrinkMatmulGroupsPass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();
        assert!(op_live(&ctx, matmul));
        assert_eq!(ctx.op(matmul).operands, vec![lhs, rhs]);
    }

    /// The lit table's @ShrinkMatmulGroupsWithTranspose (Case 2): the
    /// outer Transpose (last-2 swap) between the AR and the MatMul is
    /// re-applied on the shrunk RHS.
    #[test]
    fn case2_outer_transpose_reapplied() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let lhs = ctx.add_block_arg(body, f32(vec![1, 24, 1, 1024]));
        let bc_in = ctx.add_block_arg(body, f32(vec![1, 8, 1, 1024, 64]));
        {
            let mut b = OpBuilder::new(&mut ctx);
            let bc = broadcast(&mut b, body, bc_in, f32(vec![1, 8, 3, 1024, 64]));
            let bcv = b.ctx().op(bc).results[0];
            let ar = affine_reshape(&mut b, body, bcv, f32(vec![1, 24, 1024, 64]));
            let arv = b.ctx().op(ar).results[0];
            let tr = b.create(
                ie::TRANSPOSE(),
                vec![arv],
                vec![f32(vec![1, 24, 64, 1024])],
                body,
            );
            b.ctx()
                .set_attr(tr, "order", Attribute::IntArray(vec![0, 1, 3, 2]));
            let trv = b.ctx().op(tr).results[0];
            let mm = matmul(&mut b, body, lhs, trv, f32(vec![1, 24, 1, 64]));
            let mmv = b.ctx().op(mm).results[0];
            let _ret = b.create(OpName::new("func", "return"), vec![mmv], vec![], body);
        }
        let mut pass = ShrinkMatmulGroupsPass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();

        let ops: Vec<OpId> = ctx
            .walk_block(body)
            .into_iter()
            .filter(|&o| ctx.op(o).name == ie::MATMUL())
            .collect();
        assert_eq!(ops.len(), 1);
        let mm = ops[0];
        assert_eq!(shape_of(&ctx, ctx.op(mm).results[0]), vec![1, 8, 3, 64]);
        // rhs: Transpose(Reshape(bc_in)) with the NCWH order [0,1,3,2]
        let r = ctx.op(mm).operands[1];
        assert_eq!(shape_of(&ctx, r), vec![1, 8, 64, 1024]);
        let rdef = ctx.defining_op(r).unwrap();
        assert_eq!(ctx.op(rdef).name, ie::TRANSPOSE());
        assert_eq!(
            ctx.get_attr(rdef, "order")
                .and_then(|a| a.as_int_array())
                .map(|a| a.to_vec()),
            Some(vec![0, 1, 3, 2])
        );
        let rr = ctx.op(rdef).operands[0];
        assert_eq!(shape_of(&ctx, rr), vec![1, 8, 1024, 64]);
        assert_eq!(ctx.op(ctx.defining_op(rr).unwrap()).operands[0], bc_in);
    }
}
