//! OptimizeCopies — translated 1:1, corpus-scoped
//! (dialect/VPUIP/transforms/passes/optimize_copies.cpp, 4034 l; the
//! first member of the optimize-copies sub-pipeline,
//! dialect/VPUIP/transforms/pipelines.cpp:72). This module carries the
//! two patterns the corpus result chains exercise:
//!
//! - `CopyOpSequence` (:401-578): a Copy whose input is another
//!   Copy's result (the parent's output buffer an allocation) folds to
//!   ONE Copy(grandparent input → this Copy's output buffer) — the
//!   non-distributed `reduce()` (:532-538:
//!   `replaceOpWithNewOp<CopyOp>(copyOp, parentCopyOp.getInput(),
//!   copyOp.getOutputBuff())` + the dead parent's erasure). On the m4
//!   result chain this collapses the scratch-copy ladder the view
//!   moves leave behind (Copy(CMX-cast-chain → DDR scratch) +
//!   Copy(scratch → the net output) → ONE Copy(CMX → the net output)
//!   — the golden's single result DMA).
//! - `RemoveUnusedCopyOp` (:341-399): a Copy whose result has no uses
//!   and whose output buffer is a private allocation dies with its
//!   alloc.
//!
//! The remaining twelve patterns (CMXToCMXCopy, DDRToDDRCopy,
//! ConcatViewWithCopy, the distributed fuse family,
//! FuseCopyThroughReshape, SubViewWithCopy,
//! CopyOpSequenceWithSubview, GatherDMAWithSubview) are LOUD gaps —
//! no corpus chain carries their root forms (the wave-6 corpus
//! census; each cites its match root below).

use crate::vpux::ir::{IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPUIP.OptimizeCopies";

pub struct OptimizeCopiesPass;

impl Pass for OptimizeCopiesPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/optimize_copies.cpp:341-399 (RemoveUnusedCopyOp) + :401-578 (CopyOpSequence, the non-distributed reduce arm :532-538)"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        // the greedy fixpoint (applyPatternsAndFoldGreedily)
        loop {
            let mut changed = false;
            let copies: Vec<OpId> = ctx
                .walk_block(ctx.module_block())
                .into_iter()
                .filter(|&o| ctx.op(o).name == OpName::new("VPUIP", "Copy"))
                .collect();
            for &c in &copies {
                changed |= remove_unused_copy_op(ctx, c);
            }
            for &c in &copies {
                changed |= copy_op_sequence(ctx, c)?;
            }
            if !changed {
                break;
            }
        }
        Ok(())
    }
}

/// `isBufAllocOp` (utils/analysis.cpp:52-69).
fn is_buf_alloc_or_decl(ctx: &IrContext, v: ValueId) -> bool {
    match ctx.defining_op(v) {
        Some(op) => {
            let n = &ctx.op(op).name;
            (n.dialect == "memref" && n.op == "alloc")
                || (n.dialect == "VPURT" && n.op == "DeclareBuffer")
        }
        None => false,
    }
}

/// `RemoveUnusedCopyOp` (:341-399): a use-free Copy over a private
/// allocation dies with its alloc.
fn remove_unused_copy_op(ctx: &mut IrContext, copy: OpId) -> bool {
    let result = ctx.op(copy).results[0];
    if !ctx.users(result).is_empty() {
        return false;
    }
    let out_buff = ctx.op(copy).operands[1];
    let alloc = ctx.defining_op(out_buff);
    ctx.erase_op(copy);
    // the alloc dies when its remaining results are use-free
    if let Some(a) = alloc {
        if ctx.op(a).name == OpName::new("memref", "alloc")
            && ctx.op(a).results.iter().all(|&r| ctx.users(r).is_empty())
        {
            ctx.erase_op(a);
        }
    }
    true
}

/// `CopyOpSequence` (:401-578) on one Copy.
fn copy_op_sequence(ctx: &mut IrContext, copy: OpId) -> Result<bool, PassError> {
    // :413-416 — the input must be an op result (not a block arg)
    let input = ctx.op(copy).operands[0];
    let Some(parent_copy) = ctx.defining_op(input) else {
        return Ok(false);
    };
    // :425-431 — the parent must be a Copy
    if ctx.op(parent_copy).name != OpName::new("VPUIP", "Copy") {
        return Ok(false);
    }
    // :433-441 — the parent's output buffer must be an allocation (a
    // block-arg output does not fold — the net-result buffer is not
    // private)
    let parent_out_buff = ctx.op(parent_copy).operands[1];
    if !is_buf_alloc_or_decl(ctx, parent_out_buff) {
        return Ok(false);
    }
    // :443-455 — no intermediate SubView users of the parent's result
    // (accuracy loss, TODO E#35612)
    for u in ctx.users(ctx.op(parent_copy).results[0]) {
        if ctx.op(u).name == OpName::new("VPUIP", "SubView") {
            return Ok(false);
        }
    }
    // :470-473 + :494-497 — the non-distributed gate: this Copy is not
    // CMX2CMX (the corpus result chains are CMX→DDR / DDR→DDR /
    // DDR→CMX) and the parent-input/output types are equal
    let parent_in_ty = ctx.value(ctx.op(parent_copy).operands[0]).ty.clone();
    let copy_out_ty = ctx.value(ctx.op(copy).operands[1]).ty.clone();
    let same_kind = parent_in_ty.mem_kind == copy_out_ty.mem_kind;
    let cmx2cmx = parent_in_ty.mem_kind == crate::vpux::ir::types::MemoryKind::CMX_NN
        && copy_out_ty.mem_kind == crate::vpux::ir::types::MemoryKind::CMX_NN;
    if same_kind && cmx2cmx && parent_in_ty != copy_out_ty {
        // the CMX2CMX compat path — not the corpus form
        return Ok(false);
    }
    // reduce() :532-538 — replaceOpWithNewOp<CopyOp>(copyOp,
    // parentCopyOp.getInput(), copyOp.getOutputBuff())
    let out_buff = ctx.op(copy).operands[1];
    let out_ty = ctx.value(out_buff).ty.clone();
    let new_copy = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("VPUIP", "Copy"),
        vec![ctx.op(parent_copy).operands[0], out_buff],
        vec![out_ty],
        ctx.op(copy).loc.clone(),
        crate::vpux::ir::InsertPos::Before(copy),
    );
    let old_result = ctx.op(copy).results[0];
    ctx.replace_all_uses_with(old_result, ctx.op(new_copy).results[0]);
    ctx.erase_op(copy);
    // the parent dies when use-free (:535-538)
    if ctx.users(ctx.op(parent_copy).results[0]).is_empty() {
        let parent_alloc = ctx.defining_op(parent_out_buff);
        ctx.erase_op(parent_copy);
        if let Some(a) = parent_alloc {
            if ctx.op(a).name == OpName::new("memref", "alloc")
                && ctx.op(a).results.iter().all(|&r| ctx.users(r).is_empty())
            {
                ctx.erase_op(a);
            }
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_a_named_pass() {
        assert_eq!(OptimizeCopiesPass.name(), PASS);
    }
}
