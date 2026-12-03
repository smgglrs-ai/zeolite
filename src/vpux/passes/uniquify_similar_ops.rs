//! IE.uniquify-similar-ops — 1:1 from
//! `dialect/IE/transforms/passes/uniquify_similar_ops.cpp` (171 lines).
//!
//! THE MILE-14 MP-POOL OWNER: the pass dedups the MemPermute population
//! that convert-to-mem-permute just created over the SAME operand —
//! duplicates with equal output types (or outputs reachable by a
//! TRIVIAL memory permutation, `tryToFindPermutationForPermuteCast`)
//! are replaced by a PermuteCast of the FIRST (block-order) MemPermute's
//! output. One pattern, `RemoveDuplicatingPermute` (:36-137); the
//! type-equal case still routes through the PermuteCast (with the
//! identity mem_perm the construction yields) — the canonicalizer
//! folds it afterwards.
//!
//! Pinned pipeline sites (MemPermutePositioning:14, the
//! ExpandAndOptimizeActivationChannels tail :113, and the
//! optimize-view-like-ops tail pipelines.cpp:27).

use crate::vpux::dialect::ie;
use crate::vpux::dialect::ie::{apply_perm, order_attr_str, take_op_loc};
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{Dim, DimsOrder, NdType, Shape};
use crate::vpux::ir::{Attribute, InsertPos, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers::apply_patterns_greedily;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

fn mem_permute() -> OpName {
    OpName::new("IE", "MemPermute")
}

/// utils/permute_utils.cpp:305-359 `tryToFindPermutationForPermuteCast` —
/// the mem-shape value-matching permutation between an input type and a
/// (dstOrder, outShape) pair, valid only when it is TRIVIAL
/// (`isTrivialPermute`: the non-shape-1 dims keep their relative
/// positions) and reproduces the output mem shape.
fn try_find_permutation_for_permute_cast(
    in_ty: &NdType,
    out_order: &DimsOrder,
    out_shape: &[i64],
) -> Option<Vec<i64>> {
    let in_mem_shape = in_ty.mem_shape();
    let out_mem_shape = out_order.to_memory_order(&Shape(out_shape.to_vec()));

    // hasSameLogicShape (:312-326) — multiset equality of the mem shapes
    let mut out_left = out_mem_shape.clone();
    let mut same = true;
    for &d in &in_mem_shape {
        if let Some(pos) = out_left.iter().position(|&o| o == d) {
            out_left.remove(pos);
        } else {
            same = false;
            break;
        }
    }
    if !same {
        return None;
    }

    // :331-342 — for each out mem dim, the first unused in position with
    // the same value
    let mut permutation: Vec<i64> = Vec::new();
    'outer: for &out_dim in &out_mem_shape {
        for (idx, &in_dim) in in_mem_shape.iter().enumerate() {
            if in_dim == out_dim && !permutation.contains(&(idx as i64)) {
                permutation.push(idx as i64);
                continue 'outer;
            }
        }
    }
    if permutation.len() != in_mem_shape.len() {
        return None;
    }

    // isTrivialPermute (utils/permute_utils.cpp:12-24) — the permuted
    // positions of the non-shape-1 dims must be non-decreasing
    let non_trivial: Vec<i64> = permutation
        .iter()
        .copied()
        .filter(|&p| in_mem_shape[p as usize] != 1)
        .collect();
    if !non_trivial.windows(2).all(|w| w[0] <= w[1]) {
        return None;
    }
    if apply_perm(&in_mem_shape, &permutation) != out_mem_shape {
        return None;
    }
    Some(permutation)
}

/// `RemoveDuplicatingPermute::isDuplicatedOperation` (:105-121) — equal
/// output types, or a valid PermuteCast permutation between them.
fn is_duplicated_operation(ctx: &IrContext, first: OpId, second: OpId) -> bool {
    let first_out = ctx.value(ctx.op(first).results[0]).ty.clone();
    let second_out = ctx.value(ctx.op(second).results[0]).ty.clone();
    if first_out == second_out {
        return true;
    }
    try_find_permutation_for_permute_cast(&first_out, &second_out.order, second_out.shape.raw())
        .is_some()
}

/// The block-order position of `op` (mlir `isBeforeInBlock`).
fn block_pos(ctx: &IrContext, op: OpId) -> usize {
    let block = ctx.op(op).block.expect("op in a block");
    ctx.block(block)
        .ops
        .iter()
        .position(|&o| o == op)
        .expect("op in its block")
}

/// `eliminateDuplicatedOperation` (:123-137) — replace the duplicate
/// with a PermuteCast of the first op's output (inserted AFTER the
/// first op, `rewriter.setInsertionPointAfter(firstOp)`).
fn eliminate_duplicated_operation(
    rw: &mut PatternRewriter,
    first: OpId,
    second: OpId,
) -> Result<(), String> {
    let first_out = rw.ctx.op(first).results[0];
    let in_ty = rw.ctx.value(first_out).ty.clone();
    let out_ty = rw.ctx.value(rw.ctx.op(second).results[0]).ty.clone();
    let perm = try_find_permutation_for_permute_cast(&in_ty, &out_ty.order, out_ty.shape.raw())
        .ok_or_else(|| {
            format!(
                "RemoveDuplicatingPermute: no valid PermuteCast for the checked duplicate \
                 (isDuplicatedOperation passed) at '{:?}'",
                rw.ctx.op(second).loc
            )
        })?;
    let loc = take_op_loc(rw.ctx, second, "permute_out");
    // IE::PermuteCastOp::create(loc, input, dstOrder, memPerm) — the
    // output type is (dstOrder, applyPerm(inMemShape, memPerm))
    let out_mem = apply_perm(&in_ty.mem_shape(), &perm);
    let new_ty = NdType::new(
        out_ty.order.to_logical_order(&out_mem),
        out_ty.order,
        in_ty.elem_type,
        in_ty.mem_kind,
    );
    let mem_perm = DimsOrder::from_permutation(&perm.iter().map(|&p| Dim(p)).collect::<Vec<_>>())?;
    let op = crate::vpux::ir::create_op_at(
        rw.ctx,
        ie::PERMUTE_CAST(),
        vec![first_out],
        vec![new_ty],
        Some(loc),
        InsertPos::After(first),
    );
    rw.ctx.set_attr(
        op,
        "dst_order",
        Attribute::Opaque(order_attr_str(&out_ty.order)),
    );
    rw.ctx
        .set_attr(op, "mem_perm", Attribute::Opaque(order_attr_str(&mem_perm)));
    let pc_out = rw.ctx.op(op).results[0];
    let second_results = rw.ctx.op(second).results.clone();
    for r in second_results {
        rw.ctx.replace_all_uses_with(r, pc_out);
    }
    rw.erase_op(second);
    Ok(())
}

/// `RemoveDuplicatingPermute` (:69-102 + the MemPermute overrides).
struct RemoveDuplicatingPermute;

impl RewritePattern for RemoveDuplicatingPermute {
    fn name(&self) -> &'static str {
        "RemoveDuplicatingPermute"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/uniquify_similar_ops.cpp:36-137"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(mem_permute())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != mem_permute() {
            return Ok(false);
        }
        let operand0 = rw.ctx.op(op).operands[0];
        let users: Vec<OpId> = rw.ctx.value(operand0).uses.iter().map(|u| u.op).collect();
        // :75-82 — the earliest-in-block duplicate of the ORIGINAL op
        // becomes the surviving first user
        let mut first_user = op;
        for &u in &users {
            if rw.ctx.op(u).name == mem_permute()
                && block_pos(rw.ctx, u) < block_pos(rw.ctx, first_user)
                && is_duplicated_operation(rw.ctx, op, u)
            {
                first_user = u;
            }
        }
        // :89-101 — every other MemPermute user of the same operand that
        // duplicates the first user is removed
        let mut users_to_remove: Vec<OpId> = Vec::new();
        for &u in &users {
            if u == first_user {
                continue;
            }
            if rw.ctx.op(u).name == mem_permute() && is_duplicated_operation(rw.ctx, first_user, u)
            {
                users_to_remove.push(u);
            }
        }
        if users_to_remove.is_empty() {
            return Ok(false);
        }
        for u in users_to_remove {
            eliminate_duplicated_operation(rw, first_user, u)?;
        }
        Ok(true)
    }
}

pub struct UniquifySimilarOpsPass;

impl Pass for UniquifySimilarOpsPass {
    fn name(&self) -> &'static str {
        "IE.uniquify-similar-ops"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/uniquify_similar_ops.cpp:151-165 (safeRunOnFunc)"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(RemoveDuplicatingPermute));
            apply_patterns_greedily(module, body, set, 10).map_err(|e| PassError {
                pass: "IE.uniquify-similar-ops",
                message: e,
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{ElemType, MemoryKind};
    use crate::vpux::ir::{BlockId, OpBuilder};

    fn f16(shape: Vec<i64>) -> NdType {
        let rank = shape.len();
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(rank),
            ElemType::F16,
            MemoryKind::DDR,
        )
    }

    fn build_func(ctx: &mut IrContext) -> BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    fn run_pass(ctx: &mut IrContext) {
        UniquifySimilarOpsPass
            .run(ctx, &PassContext::default())
            .unwrap();
    }

    fn op_names(ctx: &IrContext, body: BlockId) -> Vec<String> {
        ctx.walk_block(body)
            .into_iter()
            .map(|o| ctx.op(o).name.to_string())
            .collect()
    }

    /// The dedup fire: two MemPermutes over the same operand with equal
    /// output types — the second becomes a PermuteCast (identity
    /// mem_perm by construction) of the first's output, which the
    /// greedy driver's fold immediately folds away (the reference's
    /// applyPatternsAndFoldGreedily does the same) — the net effect is
    /// the plain dedup.
    #[test]
    fn dedups_equal_type_mem_permutes() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let src = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(vec![1, 32, 8, 8])],
                body,
            );
            let srcv = b.ctx().op(src).results[0];
            let mp1 = b.create(
                mem_permute(),
                vec![srcv],
                vec![f16(vec![1, 8, 8, 32])],
                body,
            );
            let mp1v = b.ctx().op(mp1).results[0];
            let mp2 = b.create(
                mem_permute(),
                vec![srcv],
                vec![f16(vec![1, 8, 8, 32])],
                body,
            );
            let mp2v = b.ctx().op(mp2).results[0];
            let add = b.create(
                OpName::new("IE", "Add"),
                vec![mp1v, mp2v],
                vec![f16(vec![1, 8, 8, 32])],
                body,
            );
            let av = b.ctx().op(add).results[0];
            b.create(OpName::new("func", "return"), vec![av], vec![], body);
        }
        run_pass(&mut ctx);
        let names = op_names(&ctx, body);
        assert_eq!(names.iter().filter(|n| *n == "IE.MemPermute").count(), 1);
        assert_eq!(names.iter().filter(|n| *n == "IE.PermuteCast").count(), 0);
    }

    /// The rebase fire: outputs differing by a TRIVIAL memory
    /// permutation (the shape-1 dim moves) — the second MemPermute
    /// becomes a REAL PermuteCast that survives the driver's fold.
    #[test]
    fn rebases_trivially_permuted_mem_permutes() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let src = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(vec![1, 32, 64, 1])],
                body,
            );
            let srcv = b.ctx().op(src).results[0];
            let mp1 = b.create(
                mem_permute(),
                vec![srcv],
                vec![f16(vec![1, 64, 32, 1])],
                body,
            );
            let mp1v = b.ctx().op(mp1).results[0];
            let mp2 = b.create(
                mem_permute(),
                vec![srcv],
                vec![f16(vec![64, 32, 1, 1])],
                body,
            );
            let mp2v = b.ctx().op(mp2).results[0];
            let add = b.create(
                OpName::new("IE", "Add"),
                vec![mp1v, mp2v],
                vec![f16(vec![1, 64, 32, 1])],
                body,
            );
            let av = b.ctx().op(add).results[0];
            b.create(OpName::new("func", "return"), vec![av], vec![], body);
        }
        run_pass(&mut ctx);
        let names = op_names(&ctx, body);
        assert_eq!(names.iter().filter(|n| *n == "IE.MemPermute").count(), 1);
        assert_eq!(names.iter().filter(|n| *n == "IE.PermuteCast").count(), 1);
    }

    /// The decline: outputs with different non-trivially-permuted mem
    /// shapes are NOT duplicates (tryToFindPermutationForPermuteCast
    /// fails on a real transpose).
    #[test]
    fn declines_non_permutable_mem_permutes() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let src = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(vec![1, 32, 64, 1])],
                body,
            );
            let srcv = b.ctx().op(src).results[0];
            let mp1 = b.create(
                mem_permute(),
                vec![srcv],
                vec![f16(vec![1, 64, 32, 1])],
                body,
            );
            let mp1v = b.ctx().op(mp1).results[0];
            let mp2 = b.create(
                mem_permute(),
                vec![srcv],
                vec![f16(vec![1, 1, 32, 64])],
                body,
            );
            let mp2v = b.ctx().op(mp2).results[0];
            let add = b.create(
                OpName::new("IE", "Add"),
                vec![mp1v, mp2v],
                vec![f16(vec![1, 64, 32, 1])],
                body,
            );
            let av = b.ctx().op(add).results[0];
            b.create(OpName::new("func", "return"), vec![av], vec![], body);
        }
        run_pass(&mut ctx);
        let names = op_names(&ctx, body);
        assert_eq!(names.iter().filter(|n| *n == "IE.MemPermute").count(), 2);
        assert_eq!(names.iter().filter(|n| *n == "IE.PermuteCast").count(), 0);
    }
}
