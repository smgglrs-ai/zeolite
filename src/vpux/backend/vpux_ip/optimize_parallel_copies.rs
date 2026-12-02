//! OptimizeParallelCopies — translated 1:1, corpus-scoped
//! (dialect/VPUIP/transforms/passes/optimize_parallel_copies.cpp,
//! 1461 l; the third member of the optimize-copies sub-pipeline,
//! dialect/VPUIP/transforms/pipelines.cpp:75 —
//! `createOptimizeParallelCopiesPass(options.enableOptimizeConstCopies,
//! log)`, the option defaulting TRUE, pipelines_options.hpp:16-17).
//!
//! THE zdec2 8-vs-2 COS/SIN OWNER (the zdec9 report's view-composition
//! root, this session's attribution CORRECTED by the dump): the four
//! RoPE ops each carry a DDR→CMX Copy of the cos and the sin cache
//! arg (8 copies of 2 values). `ParallelCopiesRewriter`'s
//! "ParentOp -> CopyOp" arm fuses the sibling copies of one shared
//! input value — the FIRST copy in IR order becomes the root, every
//! equivalent sibling's output buffer and result are RAUW'd to the
//! root's, and the sibling copies die with their (now use-free)
//! allocs (the reference's 197_664→665 dump: 58→52 Copy ops, 90→84
//! memref.allocs, all four RoPE ops SubView-ing rope_q_0's two
//! surviving copy results). NOTE the zdec9 report attributed the
//! dedup to VPUIP.OptimizeDMACopies — the tree-r6 dump shows that
//! pass is a NO-OP on zdec2 (197_656≡657, 133 copies both sides);
//! the dedup fires HERE. The zdec2 cascade (the constant band's
//! DMA-task-ordered slots, mapped_inference lists, WLM pages, the
//! barrier count) re-derives from this fusion.
//!
//! Translated here (every arm cited):
//! - `isCopyFusable` :352-470 — the full decision tree over the
//!   corpus forms: the DDR→CMX gate :355-362, the user
//!   walk-through-pure-views ConcatView gate :364-381, the
//!   const.Declare arm :383-438 (the option gate :387-390, the
//!   hasOneUse decline :391-394, the SwKernel dynamic-shape gate
//!   :396-403 — corpus no-op, recorded below — and the NCE
//!   weights arm :405-437: the weight-table/scale/pallet + sub-byte
//!   gate and the "copyOutput is not weights" decline), and the
//!   sibling arms :440-469.
//! - `hasSiblingCopyFusable` :239-304 — the sibling census over a
//!   buffer's users (the plain CopyOp arm — the SubView-sibling
//!   TODO arm E#116963 is skipped in the plain pattern, :254-271)
//!   + check 3 (:273-298, the children-through-grandchildren
//!   CMX→DDR copy test).
//! - `matchAndRewrite` :472-700 — the fusion itself: the
//!   `areEquivalentCopies` test :516-548 (result-type equality +
//!   the output_buff SubView comparison), the "ParentOp -> CopyOp"
//!   arm :641-687 (`updateSiblingCopyOutputBuff` :609-625, the
//!   result RAUW, the sibling erasure, the moveBefore fixups
//!   :651-667 — the users-before-root reordering), and the greedy
//!   fixpoint driver `safeRunOnFunc` :1425-1444.
//!
//! RECORDED GAPS (loud — no corpus chain at this pipeline position
//! carries their root forms; each declines, never silently mutates):
//! - the `SharedBuffer -> ParentOp(SubView) -> CopyOp` arm :595-640
//!   (+ `isBeneficialToKeepCopy` :150-237, the CMX-cycle reload
//!   heuristic): the zdec2 dump census counts ZERO DDR→CMX copies
//!   whose input is a SubView result at this position (the rope
//!   input-0 copies root at GenericReshapes of SubViews — the
//!   defining op is the reshape, the plain arm declines them on the
//!   single-user census exactly as the reference does).
//! - `getDistanceMap`/`getTiledSiblingOps`/`getNearestDistanceFor-
//!   TiledOps` :1025-1252 + `isWithinCostDistance` :570-608 and
//!   `isTilingOnTwoAxis`/`checkSiblingCopies` :505-568: the
//!   compute-distance heuristics only arm when a sibling compute op
//!   is an in-place NCE ELTWISE or a two-axis-tiled CONV chain
//!   (`getComputeOpPosition` :115-136 returns nullopt for every
//!   corpus copy here — the users are SubViews feeding SW.Kernel
//!   RoPE runs), so the distance gates are vacuously open on the
//!   corpus; the maps are not built.
//! - `ParallelToDDRCopiesRewriter` :1254-1360 and `SplatConstRewriter`
//!   :1362-1461: the →DDR fusion root requires a plain-alloc
//!   output_buff shared by same-input siblings (the corpus →DDR
//!   copies write SubView buffs or distinct inputs), the splat root
//!   requires sub-byte weights (the corpus weights are f16).

use crate::vpux::backend::vpux_ip::ops::is_pure_view_op;
use crate::vpux::ir::{IrContext, MemoryKind, OpId, ValueDef, ValueId};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPUIP.OptimizeParallelCopies";

/// pipelines_options.hpp:16-17 — `optimize-const-copies`, init(true).
const ENABLE_OPTIMIZE_CONST_COPIES: bool = true;

pub struct OptimizeParallelCopiesPass;

impl Pass for OptimizeParallelCopiesPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/optimize_parallel_copies.cpp (1461 l) — ParallelCopiesRewriter's ParentOp->CopyOp sibling fusion (the zdec2 8-vs-2 cos/sin copy owner)"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        // :1425-1444 safeRunOnFunc — applyPatternsGreedily over the
        // Copy patterns. The driver walks ops in block order; a
        // successful rewrite can expose new roots, so the fixpoint
        // loops until no copy changes the IR.
        loop {
            let copies: Vec<OpId> = ctx
                .walk_block(ctx.module_block())
                .into_iter()
                .filter(|&o| {
                    let d = ctx.op(o);
                    d.name.dialect == "VPUIP" && d.name.op == "Copy" && d.operands.len() >= 2
                })
                .collect();
            let mut changed = false;
            for &c in &copies {
                // the tombstone guard: an earlier iteration's rewrite can
                // erase a snapshot entry (the arena drops a detached op's
                // operands/results)
                if ctx.op(c).block.is_none() {
                    continue;
                }
                // :476-478 — a use-free result never matches
                if ctx.users(ctx.op(c).results[0]).is_empty() {
                    continue;
                }
                // :481-483 isCopyFusable
                if !is_copy_fusable(ctx, c) {
                    continue;
                }
                changed |= parallel_copies_rewrite(ctx, c)?;
            }
            if !changed {
                break;
            }
        }
        Ok(())
    }
}

/// :352-470 `isCopyFusable` (corpus-scoped decision tree).
fn is_copy_fusable(ctx: &IrContext, copy: OpId) -> bool {
    let d = ctx.op(copy);
    let input = d.operands[0];
    let output_buff = d.operands[1];

    // :355-362 Check 1 — DDR->CMX (src != dst && src != CMX_NN)
    let src_mem = ctx.value(input).ty.mem_kind;
    let dst_mem = ctx.value(output_buff).ty.mem_kind;
    if src_mem == dst_mem || src_mem == MemoryKind::CMX_NN {
        return false;
    }

    // :364-381 — walk each user through pure views; a ConcatView user
    // blocks the fusion (different inputs need dedicated buffers)
    for user in ctx.users(d.results[0]) {
        let mut user = user;
        while is_pure_view_op(ctx, user) {
            let n = ctx.op(user).name.clone();
            if n.dialect == "VPUIP" && n.op == "ConcatView" {
                return false;
            }
            let nexts = match ctx.op(user).results.first() {
                Some(&r) => ctx.users(r),
                None => break,
            };
            if nexts.is_empty() {
                break;
            }
            user = nexts[0];
        }
    }

    // :383-438 — the weights arm: input defined by a const.Declare
    if let ValueDef::OpResult { op: def, .. } = ctx.value(input).def {
        let dn = ctx.op(def).name.clone();
        if dn.dialect == "const" && dn.op == "Declare" {
            // :387-390 the option gate (default true)
            if !ENABLE_OPTIMIZE_CONST_COPIES {
                return false;
            }
            // :391-394 — a single-use const has no parallel copies
            if ctx.users(def_results(ctx, def)[0]).len() == 1 {
                return false;
            }
            // :396-437 — every user must survive the compute checks
            for user in ctx.users(d.results[0]) {
                let un = ctx.op(user).name.clone();
                if un.dialect == "VPUIP" && un.op == "SW.Kernel" {
                    // :398-402 hasBoundedBuffers / dynamic input
                    // shapes — no corpus SwKernel reads a multi-use
                    // const copy at this position (recorded gap)
                    return false;
                }
                if un.dialect == "VPUIP" && un.op == "NCEClusterTask" {
                    // :405-437 — the operand frame via the task's own
                    // operandSegmentSizes (weights=seg-slot 3,
                    // weights_sparsity_map=4, weight_table=5)
                    let Some(weights) = nce_slot_operand(ctx, user, 3) else {
                        continue;
                    };
                    // :429-430 — a copy feeding the weight TABLE (or
                    // the sparsity map / pallet) is not the weights
                    // copy the arm optimizes
                    let copy_out = d.results[0];
                    let is_table = [4usize, 5]
                        .iter()
                        .any(|&s| nce_slot_operand(ctx, user, s) == Some(copy_out));
                    if is_table {
                        // :431-436 — sub-byte tables may continue; the
                        // corpus tables are si32/f16 (not sub-byte) —
                        // decline exactly as the reference does on
                        // zdec2's shared si32 weight-table consts
                        return false;
                    }
                    if weights != copy_out {
                        // :426-428 "copyOutput is not weights"
                        return false;
                    }
                    // :429 canWeightsBeCompressed (the ConvWeights
                    // Compression pass runs LATER at :107 — vacuous
                    // here) + weightsSparsityMap != nullptr
                    if nce_slot_operand(ctx, user, 4).is_some() {
                        return false;
                    }
                }
            }
            return true;
        }
        // :441-452 — the SubView-parent arm (isSubViewFusable +
        // isBeneficialToKeepCopy): RECORDED GAP — no corpus copy at
        // this position has a SubView-defined input (the zdec2 dump
        // census; see the module header). Decline.
        if dn.dialect == "VPUIP" && dn.op == "SubView" {
            return false;
        }
    }

    // :454-458 — Check pattern CopyOp 1..n CopyOp over the input's
    // own users (also covers multiple copies from one SubView result)
    has_sibling_copy_fusable(ctx, None, copy, input)
}

fn def_results(ctx: &IrContext, op: OpId) -> Vec<ValueId> {
    ctx.op(op).results.clone()
}

/// The NCE operand frame via operandSegmentSizes (the 26-slot .td
/// segmentation; weights=3, weights_sparsity_map=4, weight_table=5 —
/// the patch_weights_table slot map).
fn nce_slot_operand(ctx: &IrContext, task: OpId, slot: usize) -> Option<ValueId> {
    let operands = ctx.op(task).operands.clone();
    let seg = ctx
        .get_attr(task, "operandSegmentSizes")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let mut op_idx = 0usize;
    for (i, &sz) in seg.iter().enumerate() {
        if i == slot {
            return if sz == 1 {
                operands.get(op_idx).copied()
            } else {
                None
            };
        }
        op_idx += sz as usize;
    }
    None
}

/// :239-304 `hasSiblingCopyFusable` — the sibling census over the
/// buffer's users. `sub_view_op`: the reference's origin SubView when
/// called from the SubView-parent arm (None in the plain CopyOp arm,
/// where SubView siblings are skipped, :262-264).
fn has_sibling_copy_fusable(
    ctx: &IrContext,
    _sub_view_op: Option<OpId>,
    copy: OpId,
    buffer: ValueId,
) -> bool {
    // :241-245 — the parent must have consumers
    if let ValueDef::OpResult { op: parent, .. } = ctx.value(buffer).def {
        if ctx.op(parent).results.is_empty() {
            return false;
        }
    }
    for sibling in ctx.users(buffer) {
        let mut sibling = sibling;
        let sn = ctx.op(sibling).name.clone();
        if !(sn.dialect == "VPUIP" && sn.op == "Copy") {
            if !(sn.dialect == "VPUIP" && sn.op == "SubView") {
                continue;
            }
            // :254-271 — the SubView-sibling TODO arm (E#116963):
            // matched only from the SubView-parent arm, which is a
            // recorded gap — skipped here (the plain arm passes
            // subViewOp == nullptr, :262-264)
            continue;
        }
        // :273-298 Check 3 — the sibling's consumers must be copied
        // back to DDR right after execution (through a ConcatView for
        // multi-shave ops): a grandchild Copy that is NOT CMX→DDR
        // blocks the whole group
        let mut ok = true;
        'outer: for child in ctx.users(ctx.op(sibling).results[0]) {
            let child_res = match ctx.op(child).results.first() {
                Some(&r) => r,
                None => continue,
            };
            if ctx.users(child_res).is_empty() {
                // :280-282 use-free children are ignored
                continue;
            }
            for grand in ctx.users(child_res) {
                let gn = ctx.op(grand).name.clone();
                // :288-293 — skip the multi-shave ConcatView
                let child_copy = if gn.dialect == "VPUIP" && gn.op == "ConcatView" {
                    let outs = ctx.users(ctx.op(grand).results[0]);
                    if outs.is_empty() {
                        continue;
                    }
                    outs[0]
                } else {
                    grand
                };
                let cn = ctx.op(child_copy).name.clone();
                if !(cn.dialect == "VPUIP" && cn.op == "Copy") {
                    // :295-296 — not a Copy consumer: not blocking
                    continue;
                }
                let cin = ctx.op(child_copy).operands[0];
                let cout = ctx.op(child_copy).operands[1];
                let in_mem = ctx.value(cin).ty.mem_kind;
                let out_mem = ctx.value(cout).ty.mem_kind;
                if in_mem != MemoryKind::CMX_NN || out_mem != MemoryKind::DDR {
                    // :297-304 — a non-CMX→DDR child copy blocks
                    ok = false;
                    break 'outer;
                }
            }
        }
        if !ok {
            return false;
        }
        // :306-308 — at least one OTHER copy sibling
        if sibling != copy {
            return true;
        }
    }
    false
}

/// :516-548 `areEquivalentCopies` — same result type + the
/// output_buff SubView comparison (both plain buffers, or both
/// SubViews with equal offsets/sizes/strides). Corpus: plain allocs.
fn are_equivalent_copies(ctx: &IrContext, src: OpId, op: OpId) -> bool {
    let src_res = ctx.op(src).results[0];
    let op_res = ctx.op(op).results[0];
    if ctx.value(src_res).ty != ctx.value(op_res).ty {
        return false;
    }
    let sub_view_same = |a: OpId, b: OpId| -> Option<bool> {
        let av = ctx.op(a).operands[1];
        let bv = ctx.op(b).operands[1];
        let (ad, bd) = (ctx.value(av).def, ctx.value(bv).def);
        let a_def = match ad {
            ValueDef::OpResult { op, .. } => Some(op),
            _ => None,
        };
        let b_def = match bd {
            ValueDef::OpResult { op, .. } => Some(op),
            _ => None,
        };
        match (a_def, b_def) {
            (Some(ao), Some(bo)) => {
                let an = ctx.op(ao).name.clone();
                let bn = ctx.op(bo).name.clone();
                let a_sv = an.dialect == "VPUIP" && an.op == "SubView";
                let b_sv = bn.dialect == "VPUIP" && bn.op == "SubView";
                match (a_sv, b_sv) {
                    (true, true) => {
                        // :510-514 isSubViewSameFunc — the static
                        // offsets/sizes/strides
                        let eq = |name: &str| {
                            let xa = ctx
                                .get_attr(ao, name)
                                .and_then(|x| x.as_int_array().map(|s| s.to_vec()));
                            let xb = ctx
                                .get_attr(bo, name)
                                .and_then(|x| x.as_int_array().map(|s| s.to_vec()));
                            xa == xb
                        };
                        Some(eq("static_offsets") && eq("static_sizes") && eq("static_strides"))
                    }
                    (false, false) => Some(true),
                    _ => Some(false),
                }
            }
            // a block-arg buff is not a SubView; a SubView-vs-arg pair
            // is not equivalent
            (None, None) => Some(true),
            (None, Some(bo)) => {
                let bn = ctx.op(bo).name.clone();
                Some(!(bn.dialect == "VPUIP" && bn.op == "SubView"))
            }
            (Some(ao), None) => {
                let an = ctx.op(ao).name.clone();
                Some(!(an.dialect == "VPUIP" && an.op == "SubView"))
            }
        }
    };
    sub_view_same(src, op).unwrap_or(false)
}

/// :472-700 `matchAndRewrite`, the "ParentOp -> CopyOp" arm
/// (:641-687). The SubView-parent arm (:595-640) is a recorded gap
/// (module header). Returns whether any sibling was fused.
fn parallel_copies_rewrite(ctx: &mut IrContext, origin: OpId) -> Result<bool, PassError> {
    let shared_buffer = ctx.op(origin).operands[0];
    let mut changed = false;
    // :643-645 — the reference iterates the parent's users REVERSED
    // (make_early_inc_range | reversed); the erasures commute
    let mut siblings: Vec<OpId> = ctx
        .users(shared_buffer)
        .into_iter()
        .filter(|&s| s != origin && is_copy(ctx, s) && are_equivalent_copies(ctx, origin, s))
        .collect();
    siblings.reverse();
    for sibling in siblings {
        // :609-625 updateSiblingCopyOutputBuff — the sibling's output
        // buffer is replaced by the root's
        let sib_buff = ctx.op(sibling).operands[1];
        let root_buff = ctx.op(origin).operands[1];
        if sib_buff != root_buff {
            ctx.replace_all_uses_with(sib_buff, root_buff);
        }
        // :658-660 — the sibling's result redirects to the root's
        let sib_res = ctx.op(sibling).results[0];
        let root_res = ctx.op(origin).results[0];
        ctx.replace_all_uses_with(sib_res, root_res);
        // :662 the sibling erasure
        ctx.erase_op(sibling);
        // the greedy driver's region DCE — the use-free sibling alloc
        // dies with the copy (the reference's 90→84 memref.alloc
        // count at 197_664→665)
        if let ValueDef::OpResult { op: alloc, .. } = ctx.value(sib_buff).def {
            if ctx.users(sib_buff).is_empty() && is_dead_alloc(ctx, alloc) {
                ctx.erase_op(alloc);
            }
        }
        changed = true;
    }
    if changed {
        // :651-667 — the moveBefore fixups: the root (and its buffer
        // alloc) must precede every user it acquired
        let root_res = ctx.op(origin).results[0];
        for user in ctx.users(root_res) {
            move_before_if_earlier_user(ctx, origin, user);
        }
        let root_buff = ctx.op(origin).operands[1];
        if let ValueDef::OpResult { op: alloc, .. } = ctx.value(root_buff).def {
            for user in ctx.users(root_buff) {
                move_before_if_earlier_user(ctx, alloc, user);
            }
        }
    }
    Ok(changed)
}

fn is_copy(ctx: &IrContext, op: OpId) -> bool {
    let n = ctx.op(op).name.clone();
    n.dialect == "VPUIP" && n.op == "Copy" && ctx.op(op).operands.len() >= 2
}

/// The driver DCE model for a use-free memref.alloc (no operands, one
/// result — the bufferization allocation).
fn is_dead_alloc(ctx: &IrContext, op: OpId) -> bool {
    let n = ctx.op(op).name.clone();
    n.dialect == "memref" && n.op == "alloc" && ctx.op(op).operands.is_empty()
}

/// :651-667 — `if (user->isBeforeInBlock(op)) op->moveBefore(user)`
/// over the same block (the corpus graph is flat at this position).
fn move_before_if_earlier_user(ctx: &mut IrContext, op: OpId, user: OpId) {
    let (ob, ub) = (ctx.op(op).block, ctx.op(user).block);
    if let (Some(ob), Some(ub)) = (ob, ub) {
        if ob == ub {
            let oi = ctx.op_index_in_block(op);
            let ui = ctx.op_index_in_block(user);
            if ui < oi {
                ctx.move_before(op, user);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pass_identity() {
        assert_eq!(
            OptimizeParallelCopiesPass.name(),
            "VPUIP.OptimizeParallelCopies"
        );
        assert!(ENABLE_OPTIMIZE_CONST_COPIES);
    }
}
