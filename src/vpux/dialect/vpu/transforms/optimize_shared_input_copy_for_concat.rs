//! VPU.OptimizeSharedInputCopyForConcat — dialect/VPU/transforms/passes/
//! optimize_shared_input_copy_for_concat.cpp (360 l), 1:1.
//!
//! One greedy pattern, `SharedCopyInputRewriter` (:87-321) over
//! `VPU::ConcatOp`: the Concat-rooted shared-input-copy elimination.
//! A Concat (`origOp`) with at least one `Copy(CMX→DDR)` input whose
//! users include ≥2 Concats matching `meetConcatPattern` — every user
//! of the inner Concat a single-use Slice whose single user is a
//! `Copy(DDR→CMX)` — has each inner branch rewritten so the DDR detour
//! disappears: per (slice × overlapped input) a new Slice of the inner
//! input + a new Copy into the user copy's memory space, re-concatted
//! at the shifted offsets, the old copy replaced by the new concat,
//! the inner Concat and its Slices erased (the subgraph comment
//! :131-143).
//!
//! MILE-26 LLM-graph state: the pass is an IDENTITY — the reference's
//! own ORDER=AFTER dump (ds26-osc-after.ir, 1.05 GB) censuses equal to
//! the member-63 entry (docs/data/census/ds25-osc-entry.txt, 44274
//! ops) on EVERY row. The pattern declines everywhere: no Concat on
//! this graph has the Copy(CMX→DDR) input + ≥2 Concat-user shape (the
//! 246 surviving Concats are tiling-reassembly roots whose users are
//! compute ops, not Concats; the 21757 Copies hang off NCE
//! operands/results, not Concat→Concat nestings). The translation
//! below is the full 1:1 form anyway — the decline is the pattern's
//! own match conditions, not a predicate shortcut.
//!
//! Recorded judgments:
//! - `getConcatDistributedType` (:64-81) — the distributed-typed Copy
//!   arm of `createNewBranchInput`. No `VPU::DistributedTensorType`
//!   exists at 1 tile (MultiClusterStrategyAssignment is a 1-tile
//!   no-op — the same judgment as AdjustMemorySpace's multiclustered
//!   branch); the arm is unreachable and a distributed-typed copy
//!   output errors LOUDLY rather than standing in.
//! - the driver: `applyPatternsGreedily` with
//!   `getDefaultGreedyRewriteConfig` — the substrate's single-round
//!   walk (the walk_utils driver class, the OptimizeConcatPass
//!   convention). Re-visiting is moot here: the rewritten Concats'
//!   inputs are Copy(DDR→CMX) results, which can never satisfy the
//!   pattern's Copy(CMX→DDR) input requirement — the fixpoint is
//!   reached in one round.
//! - the reference erases ONLY the inner Concat and its Slice users
//!   (:200-203); `origOp` and the CMX→DDR copies survive even if the
//!   rewrite leaves them dead (no DCE in this pass — the census pins
//!   that). The translation matches: no local DCE tail.

use crate::vpux::dialect::ie::get_concat_axes;
use crate::vpux::ir::types::{MemoryKind, NdType};
use crate::vpux::ir::{create_op_at, Attribute, InsertPos, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPU.OptimizeSharedInputCopyForConcat";

/// nce_invariant.hpp:41 — `VPU::NCEInvariant::VPU_DIMENSION_LIMIT`
/// (the same pinned constant as ensure_nce_ops_size_requirements.rs).
const VPU_DIMENSION_LIMIT: i64 = 8192;

fn concat_offset_rows(ctx: &IrContext, op: OpId, rank: usize) -> Option<Vec<Vec<i64>>> {
    let flat = ctx.get_attr(op, "static_offsets")?.as_int_array()?.to_vec();
    if flat.len() % rank != 0 {
        return None;
    }
    Some(flat.chunks(rank).map(|r| r.to_vec()).collect())
}

/// :37-39 `checkMemoryKind`.
fn mem_kind_is(ctx: &IrContext, v: ValueId, kind: MemoryKind) -> bool {
    ctx.value_type(v).mem_kind == kind
}

/// :41-47 `isCopyCMX2DDR`.
fn is_copy_cmx2_ddr(ctx: &IrContext, op: Option<OpId>) -> bool {
    let Some(op) = op else { return false };
    if ctx.op(op).name != OpName::new("VPU", "Copy") {
        return false;
    }
    mem_kind_is(ctx, ctx.op(op).operands[0], MemoryKind::CMX_NN)
        && mem_kind_is(ctx, ctx.op(op).results[0], MemoryKind::DDR)
}

/// :49-55 `isCopyDDR2CMX`.
fn is_copy_ddr2_cmx(ctx: &IrContext, op: Option<OpId>) -> bool {
    let Some(op) = op else { return false };
    if ctx.op(op).name != OpName::new("VPU", "Copy") {
        return false;
    }
    mem_kind_is(ctx, ctx.op(op).operands[0], MemoryKind::DDR)
        && mem_kind_is(ctx, ctx.op(op).results[0], MemoryKind::CMX_NN)
}

fn value_users(ctx: &IrContext, v: ValueId) -> Vec<OpId> {
    let mut ops: Vec<OpId> = ctx.value(v).uses.iter().map(|u| u.op).collect();
    // LEVER 3: sort by the creation ordinal, not the slot id — the
    // id-order determinism shim must survive arena slot recycling
    ops.sort_by_key(|o| ctx.op_serial(*o));
    ops.dedup();
    ops
}

fn op_has_one_use(ctx: &IrContext, op: OpId) -> bool {
    ctx.op(op)
        .results
        .iter()
        .all(|&r| ctx.value(r).uses.len() == 1)
}

/// :57-62 `getOffsetsFromConcat` — the per-input offset row.
fn offsets_from_concat(ctx: &IrContext, input_idx: usize, concat: OpId) -> Option<Vec<i64>> {
    let rank = ctx.value_type(ctx.op(concat).results[0]).shape.raw().len();
    concat_offset_rows(ctx, concat, rank)?
        .get(input_idx)
        .cloned()
}

/// :208-258 `meetConcatPattern`.
fn meet_concat_pattern(ctx: &IrContext, concat: OpId) -> bool {
    // :209-212 — only static-offset concats
    let rank = ctx.value_type(ctx.op(concat).results[0]).shape.raw().len();
    if concat_offset_rows(ctx, concat, rank).is_none() {
        return false;
    }
    // :213-218 — multi-axis concats decline (strided DMA accuracy)
    let concat_axes = get_concat_axes(ctx, concat);
    if concat_axes.len() != 1 {
        return false;
    }
    for user in value_users(ctx, ctx.op(concat).results[0]) {
        // :221-222 — every user single-use
        if !op_has_one_use(ctx, user) {
            return false;
        }
        // :224-228 — every user a single-use VPU.Slice
        if ctx.op(user).name != OpName::new("VPU", "Slice") || !op_has_one_use(ctx, user) {
            return false;
        }
        // :229-233 — the slice's (single) user a Copy(DDR→CMX)
        let slice_result = ctx.op(user).results[0];
        let users = value_users(ctx, slice_result);
        let user_op = users.first().copied();
        if !is_copy_ddr2_cmx(ctx, user_op) {
            return false;
        }
        // :235-240 — the copy output within VPU_DIMENSION_LIMIT
        let out_ty = ctx.value_type(ctx.op(user_op.unwrap()).results[0]).clone();
        if out_ty.shape.raw().iter().any(|&d| d > VPU_DIMENSION_LIMIT) {
            return false;
        }
        // :242-254 — the distributed-output SEGMENTED/OVERLAPPED
        // tiling-axis decline: no DistributedTensorType exists at 1
        // tile (MultiClusterStrategyAssignment no-op) — unreachable.
    }
    true
}

/// One slice-user branch's collected rewrite (the `UserProcessingData`
/// fields the rewrite consumes, :29-34).
struct UserData {
    #[allow(dead_code)] // mirrors the reference struct; the slice is
    // consumed inside createNewBranchInput before collection
    slice: OpId,
    copy_op: OpId,
    new_inputs: Vec<ValueId>,
    new_concat_offsets: Vec<Vec<i64>>,
    new_def_ops: Vec<OpId>,
}

/// :260-321 `createNewBranchInput` — the overlap computation + the new
/// Slice/Copy pair for one (slice × concat-input) pair.
#[allow(clippy::too_many_arguments)]
fn create_new_branch_input(
    ctx: &mut IrContext,
    concat_input: ValueId,
    concat_input_idx: usize,
    concat: OpId,
    slice_user: OpId,
    user_copy: OpId,
    anchor: &mut OpId,
) -> Option<(ValueId, Vec<i64>)> {
    let concat_offset = offsets_from_concat(ctx, concat_input_idx, concat)?;
    let concat_size = ctx.value_type(concat_input).shape.raw().to_vec();
    let slice_offset = ctx
        .get_attr(slice_user, "static_offsets")
        .and_then(|a| a.as_int_array().map(|a| a.to_vec()))?;
    let slice_size = ctx
        .get_attr(slice_user, "static_sizes")
        .and_then(|a| a.as_int_array().map(|a| a.to_vec()))?;

    // :272-284 — the overlap of the concat input's placement with the
    // slice window; every dim must intersect
    let mut overlapped_offset = vec![0i64; concat_size.len()];
    let mut overlapped_size = vec![0i64; concat_size.len()];
    for i in 0..slice_offset.len() {
        overlapped_offset[i] = concat_offset[i].max(slice_offset[i]);
        let concat_end = concat_offset[i] + concat_size[i];
        let slice_end = slice_offset[i] + slice_size[i];
        let overlapped_end = slice_end.min(concat_end);
        overlapped_size[i] = overlapped_end - overlapped_offset[i];
    }
    if !overlapped_size.iter().all(|&s| s > 0) {
        return None;
    }

    // :289-296 — the input-relative slice offset + the shifted concat
    // offset
    let mut new_slice_offset = vec![0i64; overlapped_size.len()];
    let mut new_concat_offset = vec![0i64; concat_offset.len()];
    for i in 0..concat_offset.len() {
        new_slice_offset[i] = overlapped_offset[i] - concat_offset[i];
        new_concat_offset[i] = (concat_offset[i] - slice_offset[i]).max(0);
    }

    // :298-299 — the new Slice right after the concat (the insertion
    // point advances per create, chaining slice/copy pairs)
    let in_ty = ctx.value_type(concat_input).clone();
    let slice_loc = crate::vpux::dialect::ie::take_op_loc(ctx, slice_user, "osc-slice");
    let new_slice = create_op_at(
        ctx,
        OpName::new("VPU", "Slice"),
        vec![concat_input],
        vec![in_ty],
        Some(slice_loc),
        InsertPos::After(*anchor),
    );
    ctx.set_attr(
        new_slice,
        "static_offsets",
        Attribute::IntArray(new_slice_offset),
    );
    ctx.set_attr(
        new_slice,
        "static_sizes",
        Attribute::IntArray(overlapped_size),
    );
    *anchor = new_slice;

    // :303-309 — the copy output within VPU_DIMENSION_LIMIT
    let copy_out_ty = ctx.value_type(ctx.op(user_copy).results[0]).clone();
    if copy_out_ty
        .shape
        .raw()
        .iter()
        .any(|&d| d > VPU_DIMENSION_LIMIT)
    {
        return None;
    }

    // :311-320 — the new Copy into the user copy's memory space (the
    // non-distributed arm; the DistributedTensorType arm is the 1-tile
    // unreachable, see the module docs — the substrate carries no
    // distributed types to reach it)
    let slice_ty = ctx.value_type(ctx.op(new_slice).results[0]).clone();
    let new_ty = NdType::new(
        crate::vpux::ir::types::Shape(slice_ty.shape.0.clone()),
        slice_ty.order,
        slice_ty.elem_type,
        copy_out_ty.mem_kind,
    );
    let copy_loc = crate::vpux::dialect::ie::take_op_loc(ctx, user_copy, "osc-copy");
    let new_copy = create_op_at(
        ctx,
        OpName::new("VPU", "Copy"),
        vec![ctx.op(new_slice).results[0]],
        vec![new_ty],
        Some(copy_loc),
        InsertPos::After(*anchor),
    );
    *anchor = new_copy;
    Some((ctx.op(new_copy).results[0], new_concat_offset))
}

/// :106-206 `SharedCopyInputRewriter::matchAndRewrite` — one origOp.
fn rewrite_one_concat(ctx: &mut IrContext, orig: OpId) -> Result<bool, String> {
    // :108-113 — at least one Copy(CMX→DDR) input
    let inputs = ctx.op(orig).operands.clone();
    if !inputs
        .iter()
        .any(|&i| is_copy_cmx2_ddr(ctx, ctx.defining_op(i)))
    {
        return Ok(false);
    }

    // :115-126 — the ≥2 Concat users meeting the pattern
    let concats_with_shared_copy_input: Vec<OpId> = value_users(ctx, ctx.op(orig).results[0])
        .into_iter()
        .filter(|&u| ctx.op(u).name == OpName::new("VPU", "Concat") && meet_concat_pattern(ctx, u))
        .collect();
    if concats_with_shared_copy_input.len() < 2 {
        return Ok(false);
    }

    // :145-204 — propagate through each inner concat
    for concat in concats_with_shared_copy_input {
        let concat_result = ctx.op(concat).results[0];
        let users = value_users(ctx, concat_result);
        let mut user_data_list: Vec<UserData> = Vec::with_capacity(users.len());
        for &user in &users {
            // meetConcatPattern verified: user is a single-use Slice
            // whose single user is the DDR→CMX copy
            let slice = user;
            let copy_op = value_users(ctx, ctx.op(slice).results[0])[0];
            let mut ud = UserData {
                slice,
                copy_op,
                new_inputs: vec![],
                new_concat_offsets: vec![],
                new_def_ops: vec![],
            };
            let concat_inputs = ctx.op(concat).operands.clone();
            for (idx, &input) in concat_inputs.iter().enumerate() {
                let mut anchor = concat;
                if let Some((new_input, new_offset)) =
                    create_new_branch_input(ctx, input, idx, concat, slice, copy_op, &mut anchor)
                {
                    ud.new_def_ops.push(ctx.defining_op(new_input).unwrap());
                    ud.new_inputs.push(new_input);
                    ud.new_concat_offsets.push(new_offset);
                }
            }
            // :173 — VPUX_THROW_WHEN(newInputs.empty())
            if ud.new_inputs.is_empty() {
                return Err(format!(
                    "new slice input is empty (the reference throws — slice {:?} of concat {:?})",
                    ctx.op(slice).loc,
                    ctx.op(concat).loc
                ));
            }
            user_data_list.push(ud);
        }

        // :188-193 — the new Concats after the last new def op (the
        // isBeforeInBlock insert-point walk :176-185 — the anchor chain
        // already lands every def before the old slices, so the last
        // def op IS the latest)
        let mut anchor = concat;
        for ud in &user_data_list {
            for &d in &ud.new_def_ops {
                if anchor != d {
                    anchor = d;
                }
            }
        }
        for ud in &user_data_list {
            let out_ty = ctx.value_type(ctx.op(ud.copy_op).results[0]).clone();
            let flat_offsets: Vec<i64> = ud.new_concat_offsets.concat();
            let loc = crate::vpux::dialect::ie::take_op_loc(ctx, ud.copy_op, "osc-concat");
            let new_concat = create_op_at(
                ctx,
                OpName::new("VPU", "Concat"),
                ud.new_inputs.clone(),
                vec![out_ty],
                Some(loc),
                InsertPos::After(anchor),
            );
            ctx.set_attr(
                new_concat,
                "static_offsets",
                Attribute::IntArray(flat_offsets),
            );
            anchor = new_concat;
            // :196-198 — replaceOp(copy, newConcat)
            let old_result = ctx.op(ud.copy_op).results[0];
            let new_result = ctx.op(new_concat).results[0];
            ctx.replace_all_uses_with(old_result, new_result);
            ctx.erase_op(ud.copy_op);
        }
        // :200-203 — erase the inner concat's (slice) users, then the
        // concat itself
        for user in value_users(ctx, concat_result) {
            ctx.erase_op(user);
        }
        ctx.erase_op(concat);
    }
    Ok(true)
}

/// `OptimizeSharedInputCopyForConcatPass` (:327-350) — the greedy
/// application over the function bodies.
pub struct OptimizeSharedInputCopyForConcatPass;

impl Pass for OptimizeSharedInputCopyForConcatPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPU/transforms/passes/optimize_shared_input_copy_for_concat.cpp:87-350"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(ctx) {
            let roots: Vec<OpId> = ctx
                .walk_block(body)
                .into_iter()
                .filter(|&o| {
                    ctx.op(o).block.is_some() && ctx.op(o).name == OpName::new("VPU", "Concat")
                })
                .collect();
            for op in roots {
                if ctx.op(op).block.is_none() {
                    continue; // erased by an earlier iteration
                }
                rewrite_one_concat(ctx, op).map_err(|e| PassError {
                    pass: PASS,
                    message: e,
                })?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, Shape};
    use crate::vpux::ir::OpBuilder;

    fn ty(shape: Vec<i64>, kind: MemoryKind) -> NdType {
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(4),
            ElemType::F16,
            kind,
        )
    }

    fn wire(ctx: &mut IrContext, user: OpId, v: ValueId, slot: usize) {
        let mut ops = ctx.op(user).operands.clone();
        while ops.len() <= slot {
            ops.push(v);
        }
        ops[slot] = v;
        ctx.op_mut(user).operands = ops;
        ctx.values[v.0 as usize].uses.push(crate::vpux::ir::Use {
            op: user,
            operand: slot,
        });
    }

    /// THE REFERENCE FIRING FORM (:131-143): Copy(CMX→DDR) → Concat →
    /// {Concat0, Concat1} → Slice → Copy(DDR→CMX). Both inner branches
    /// rewrite to Slice+Copy+Concat chains in CMX; the inner Concats
    /// and their Slices die.
    #[test]
    fn shared_input_copy_rewrites() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (body, ret) = {
            let mut b = OpBuilder::new(&mut ctx);
            let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            let ret = b.create(OpName::new("func", "return"), vec![], vec![], body);
            (body, ret)
        };
        // the shared source, in CMX
        let src = {
            let mut b = OpBuilder::new(&mut ctx);
            let src = b.create(
                OpName::new("VPU", "fake_src"),
                vec![],
                vec![ty(vec![1, 8, 1, 1], MemoryKind::CMX_NN)],
                body,
            );
            b.ctx().op(src).results[0]
        };
        // Copy(CMX→DDR)
        let (cpy, orig) = {
            let mut b = OpBuilder::new(&mut ctx);
            let cpy = b.create(
                OpName::new("VPU", "Copy"),
                vec![src],
                vec![ty(vec![1, 8, 1, 1], MemoryKind::DDR)],
                body,
            );
            let cpy_v = b.ctx().op(cpy).results[0];
            let orig = b.create(
                OpName::new("VPU", "Concat"),
                vec![cpy_v],
                vec![ty(vec![1, 8, 1, 1], MemoryKind::DDR)],
                body,
            );
            b.ctx().set_attr(
                orig,
                "static_offsets",
                Attribute::IntArray(vec![0, 0, 0, 0]),
            );
            (cpy, orig)
        };
        let _ = cpy;
        // two inner Concats, each slicing the orig into [1,4] windows
        let mut branch_copies = vec![];
        {
            let mut b = OpBuilder::new(&mut ctx);
            let orig_v = b.ctx().op(orig).results[0];
            for k in 0..2i64 {
                let c = b.create(
                    OpName::new("VPU", "Concat"),
                    vec![orig_v],
                    vec![ty(vec![1, 8, 1, 1], MemoryKind::DDR)],
                    body,
                );
                b.ctx()
                    .set_attr(c, "static_offsets", Attribute::IntArray(vec![0, 0, 0, 0]));
                let c_v = b.ctx().op(c).results[0];
                let s = b.create(
                    OpName::new("VPU", "Slice"),
                    vec![c_v],
                    vec![ty(vec![1, 4, 1, 1], MemoryKind::DDR)],
                    body,
                );
                b.ctx().set_attr(
                    s,
                    "static_offsets",
                    Attribute::IntArray(vec![0, 4 * k, 0, 0]),
                );
                b.ctx()
                    .set_attr(s, "static_sizes", Attribute::IntArray(vec![1, 4, 1, 1]));
                let s_v = b.ctx().op(s).results[0];
                let cc = b.create(
                    OpName::new("VPU", "Copy"),
                    vec![s_v],
                    vec![ty(vec![1, 4, 1, 1], MemoryKind::CMX_NN)],
                    body,
                );
                branch_copies.push(b.ctx().op(cc).results[0]);
            }
        }
        for v in branch_copies {
            wire(&mut ctx, ret, v, 0);
        }

        let mut pass = OptimizeSharedInputCopyForConcatPass;
        let pc = PassContext::default();
        pass.run(&mut ctx, &pc).expect("the pass runs");

        // the inner Concats are gone; the orig Concat + the CMX→DDR
        // copy survive (the reference erases only the inner chain)
        let names: Vec<OpName> = ctx
            .walk_block(body)
            .into_iter()
            .filter(|&o| ctx.op(o).block.is_some())
            .map(|o| ctx.op(o).name.clone())
            .collect();
        let concats = names.iter().filter(|n| n.op == "Concat").count();
        // orig survives; each inner branch now carries a NEW concat
        assert_eq!(concats, 3, "orig + 2 rewritten branch concats");
        let slices = names.iter().filter(|n| n.op == "Slice").count();
        assert_eq!(slices, 2, "the old slices die, 2 new slices live");
        // the return now reads the new concat results (CMX-typed)
        let ret_operand = ctx.op(ret).operands[0];
        assert_eq!(
            ctx.value_type(ret_operand).mem_kind,
            MemoryKind::CMX_NN,
            "the return reads the CMX-side concat"
        );
    }

    /// THE LLM-GRAPH DECLINE: a Concat with a Copy(CMX→DDR) input but
    /// compute-op users (no Concat users) — the pattern declines, the
    /// graph unchanged.
    #[test]
    fn declines_without_concat_users() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (body, ret) = {
            let mut b = OpBuilder::new(&mut ctx);
            let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            let ret = b.create(OpName::new("func", "return"), vec![], vec![], body);
            (body, ret)
        };
        let (elt, orig) = {
            let mut b = OpBuilder::new(&mut ctx);
            let src = b.create(
                OpName::new("VPU", "fake_src"),
                vec![],
                vec![ty(vec![1, 8, 1, 1], MemoryKind::CMX_NN)],
                body,
            );
            let src_v = b.ctx().op(src).results[0];
            let cpy = b.create(
                OpName::new("VPU", "Copy"),
                vec![src_v],
                vec![ty(vec![1, 8, 1, 1], MemoryKind::DDR)],
                body,
            );
            let cpy_v = b.ctx().op(cpy).results[0];
            let orig = b.create(
                OpName::new("VPU", "Concat"),
                vec![cpy_v],
                vec![ty(vec![1, 8, 1, 1], MemoryKind::DDR)],
                body,
            );
            b.ctx().set_attr(
                orig,
                "static_offsets",
                Attribute::IntArray(vec![0, 0, 0, 0]),
            );
            let orig_v = b.ctx().op(orig).results[0];
            let elt = b.create(
                OpName::new("VPU", "Multiply"),
                vec![orig_v, orig_v],
                vec![ty(vec![1, 8, 1, 1], MemoryKind::DDR)],
                body,
            );
            (elt, orig)
        };
        let _ = orig;
        let elt_v = ctx.op(elt).results[0];
        wire(&mut ctx, ret, elt_v, 0);

        let before: Vec<OpName> = ctx
            .walk_block(body)
            .into_iter()
            .map(|o| ctx.op(o).name.clone())
            .collect();
        let mut pass = OptimizeSharedInputCopyForConcatPass;
        let pc = PassContext::default();
        pass.run(&mut ctx, &pc).expect("the pass runs");
        let after: Vec<OpName> = ctx
            .walk_block(body)
            .into_iter()
            .map(|o| ctx.op(o).name.clone())
            .collect();
        assert_eq!(before, after, "identity — no Concat users to propagate");
    }
}
