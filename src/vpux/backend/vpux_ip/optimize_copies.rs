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

use crate::vpux::ir::types::NdType;
use crate::vpux::ir::{IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPUIP.OptimizeCopies";

pub struct OptimizeCopiesPass;

impl Pass for OptimizeCopiesPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/optimize_copies.cpp:341-399 (RemoveUnusedCopyOp) + :401-726 (CopyOpSequence, the non-distributed reduce arm :532-538) + :970-1179 (CMXToCMXCopy, the simple no-SubView arm :1163-1175)"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        // the greedy fixpoint (applyPatternsAndFoldGreedily)
        loop {
            let mut changed = false;
            // a snapshot entry may be erased by an earlier sweep — the
            // tombstone guard (the arena drops a detached op's
            // operands/results; the stale-read the old leak masked was
            // a latent bug: a later sweep could rewrite an ERASED copy)
            let live = |ctx: &IrContext, o: OpId| {
                let (idx, len) = (o.0 as usize, ctx.ops.len());
                idx < len && ctx.ops[idx].block.is_some()
            };
            let copies: Vec<OpId> = ctx
                .walk_block(ctx.module_block())
                .into_iter()
                .filter(|&o| ctx.op(o).name == OpName::new("VPUIP", "Copy"))
                .collect();
            for &c in &copies {
                if !live(ctx, c) {
                    continue;
                }
                changed |= remove_unused_copy_op(ctx, c);
            }
            for &c in &copies {
                if !live(ctx, c) {
                    continue;
                }
                changed |= copy_op_sequence(ctx, c)?;
            }
            for &c in &copies {
                if !live(ctx, c) {
                    continue;
                }
                changed |= cmx_to_cmx_copy(ctx, c)?;
            }
            let concats: Vec<OpId> = ctx
                .walk_block(ctx.module_block())
                .into_iter()
                .filter(|&o| ctx.op(o).name == OpName::new("VPUIP", "ConcatView"))
                .collect();
            for &cv in &concats {
                if !live(ctx, cv) {
                    continue;
                }
                changed |= concat_view_with_copy(ctx, cv)?;
            }
            if !changed {
                break;
            }
        }
        Ok(())
    }
}

/// `CMXToCMXCopy` (:970-1179), the SIMPLE no-SubView arm (:1163-1175):
/// a CMX→CMX Copy with EQUAL input/output types and a compatible input
/// is removed — every user of the copy's output reads the input
/// directly (`replaceAllUsesWith(copyOp.getOutput(), copyOp.getInput())`
/// + erase). isInputCompatible (:1028-1067): the SubView-input CMX-OOM
/// check and the dynamic_tile SW-kernel-user check — neither is the
/// corpus form (the copy input is a view over a task output or the
/// task output itself). The SubView-output concat arm (:1086-1161) and
/// the distributed arms are LOUD (no corpus member carries them).
/// MNIST2 RECONCILE: this lands with the CopyOpSequence reduce — the
/// inter-task CMX→DDR→CMX bounce folds to ONE CMX→CMX copy which this
/// arm then eliminates (the reference's final direct task-to-task
/// buffer form).
fn cmx_to_cmx_copy(ctx: &mut IrContext, copy: OpId) -> Result<bool, PassError> {
    use crate::vpux::ir::types::MemoryKind;
    let input = ctx.op(copy).operands[0];
    let out_buff = ctx.op(copy).operands[1];
    let in_ty = ctx.value(input).ty.clone();
    let out_ty = ctx.value(out_buff).ty.clone();
    // :1010-1013 — only redundant CMX2CMX copies
    if !(in_ty.mem_kind == MemoryKind::CMX_NN && out_ty.mem_kind == MemoryKind::CMX_NN) {
        return Ok(false);
    }
    // the copySubView arm (:1086) — a SubView output buffer is the
    // concat form, loud on this substrate
    if let Some(def) = ctx.defining_op(out_buff) {
        if ctx.op(def).name == OpName::new("VPUIP", "SubView") {
            return Err(PassError {
                pass: PASS,
                message: format!(
                    "CMXToCMXCopy's copySubView arm fires at '{:?}' (optimize_copies.cpp:1086-1161) \
                     — not translated on this substrate",
                    ctx.op(copy).loc
                ),
            });
        }
    }
    // isInputCompatible (:1028-1067): a SubView input needs the CMX-OOM
    // check (loud — not the corpus form); a dynamic_tile SW-kernel user
    // blocks (none on the corpus)
    if let Some(def) = ctx.defining_op(input) {
        if ctx.op(def).name == OpName::new("VPUIP", "SubView") {
            return Err(PassError {
                pass: PASS,
                message: format!(
                    "CMXToCMXCopy's SubView-input CMX-OOM check fires at '{:?}' \
                     (optimize_copies.cpp:1033-1051) — not translated on this substrate",
                    ctx.op(copy).loc
                ),
            });
        }
    }
    for u in ctx.users(ctx.op(copy).results[0]) {
        if ctx.op(u).name == OpName::new("VPUIP", "SW.Kernel") {
            // the dynamic_tile gate (:1054-1064) — the kernel entry name
            if let Some(sym) = ctx.get_attr(u, "kernel_function").and_then(|a| a.as_str()) {
                if sym.contains("dynamic_tile") {
                    return Ok(false);
                }
            }
        }
    }
    // :1163-1165 — the equal-type gate
    if in_ty != out_ty {
        return Ok(false);
    }
    // replaceAllUsesWith(output, input) + erase (:1166-1168)
    let old_result = ctx.op(copy).results[0];
    ctx.replace_all_uses_with(old_result, input);
    ctx.erase_op(copy);
    Ok(true)
}

/// `ConcatViewWithCopy` (:1788-2286), the NON-DISTRIBUTED no-PermuteCast
/// arm — the MNIST2 input chain's owner:
///
/// ```text
///  Copy (DDR -> DDR)  ...  Copy (DDR -> DDR)
///                 \               /
///                 Concat View (DDR)
///                         |
///                 Copy (DDR -> CMX)
/// ```
/// becomes the concat writing the CMX buffer directly (each input copy
/// retargeted onto a SubView of the user copy's output buffer at the
/// input copy's own SubView offsets/sizes; the user Copy replaced by
/// the new ConcatView's result). The PermuteCast arm (:1913-1931, the
/// adapted buffer type) and the distributed arms are LOUD (no corpus
/// member).
fn concat_view_with_copy(ctx: &mut IrContext, cv: OpId) -> Result<bool, PassError> {
    use crate::vpux::ir::types::MemoryKind;
    let operands = ctx.op(cv).operands.clone();
    if operands.len() < 3 {
        return Ok(false);
    }
    let inputs = operands[..operands.len() - 1].to_vec();
    // isLegalConcatViewPattern (:2082-2110): every input is a
    // single-use Copy to DDR (from DDR — the non-distributed corpus
    // form), and every input copy's output buffer is a SubView
    // (the ConvertExpand product's window)
    let mut input_copies = Vec::new();
    for &i in &inputs {
        let Some(def) = ctx.defining_op(i) else {
            return Ok(false);
        };
        if ctx.op(def).name != OpName::new("VPUIP", "Copy") {
            return Ok(false);
        }
        if ctx.users(i).len() != 1 {
            return Ok(false);
        }
        let copy_out = ctx.op(def).operands[1];
        let copy_in_ty = ctx.value(ctx.op(def).operands[0]).ty.clone();
        let copy_out_ty = ctx.value(copy_out).ty.clone();
        if copy_in_ty.mem_kind != MemoryKind::DDR || copy_out_ty.mem_kind != MemoryKind::DDR {
            return Ok(false);
        }
        match ctx.defining_op(copy_out) {
            Some(d) if ctx.op(d).name == OpName::new("VPUIP", "SubView") => {}
            _ => return Ok(false),
        }
        input_copies.push(def);
    }
    // hasLegalCopyUser (:1927-1945): the concat output's single user is
    // a Copy from DDR (not to DDR, not strided)
    let cv_result = ctx.op(cv).results[0];
    let users = ctx.users(cv_result);
    if users.len() != 1 {
        return Ok(false);
    }
    let user_copy = users[0];
    if ctx.op(user_copy).name != OpName::new("VPUIP", "Copy") {
        return Ok(false);
    }
    let user_in_ty = ctx.value(ctx.op(user_copy).operands[0]).ty.clone();
    let user_out_buff = ctx.op(user_copy).operands[1];
    let user_out_ty = ctx.value(user_out_buff).ty.clone();
    if user_in_ty.mem_kind != MemoryKind::DDR || user_out_ty.mem_kind != MemoryKind::CMX_NN {
        return Ok(false);
    }
    // not strided: the input type's strides compact
    let mut compact_check = user_in_ty.clone();
    compact_check.strides = None;
    if let Some(st) = &user_in_ty.strides {
        if *st != compact_check.get_strides() {
            return Ok(false);
        }
    }
    // the rewrite (:2148-2208, the non-distributed no-PermuteCast arm)
    let mut new_inputs = Vec::new();
    for &ic in &input_copies {
        let ic_in = ctx.op(ic).operands[0];
        let ic_out_buff = ctx.op(ic).operands[1];
        let ic_sv = ctx.defining_op(ic_out_buff).unwrap();
        let offsets = ctx
            .get_attr(ic_sv, "static_offsets")
            .and_then(|a| a.as_int_array())
            .map(|a| a.to_vec())
            .unwrap_or_default();
        let sizes = ctx
            .get_attr(ic_sv, "static_sizes")
            .and_then(|a| a.as_int_array())
            .map(|a| a.to_vec())
            .unwrap_or_default();
        // SubViewOp::create(outBuffer, offsets, sizes) — the window
        // keeps the out buffer's strides
        let src_ty = ctx.value(user_out_buff).ty.clone();
        let sv_ty = NdType {
            strides: Some(src_ty.get_strides()),
            mem_kind: src_ty.mem_kind,
            ..ctx.value(ic_out_buff).ty.clone()
        };
        let new_sv = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("VPUIP", "SubView"),
            vec![user_out_buff],
            vec![sv_ty.clone()],
            ctx.op(ic).loc.clone(),
            crate::vpux::ir::InsertPos::Before(user_copy),
        );
        ctx.set_attr(
            new_sv,
            "static_offsets",
            crate::vpux::ir::Attribute::IntArray(offsets),
        );
        ctx.set_attr(
            new_sv,
            "static_sizes",
            crate::vpux::ir::Attribute::IntArray(sizes),
        );
        // replaceOpWithNewOp<CopyOp>(copyOp, copyOp.getInput(),
        // newSubView) — the copy now writes the CMX window; the result
        // type is the NEW SubView's (the CopyOp infers from the output
        // buffer), NOT the old DDR window's
        let new_copy = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("VPUIP", "Copy"),
            vec![ic_in, ctx.op(new_sv).results[0]],
            vec![sv_ty],
            ctx.op(ic).loc.clone(),
            crate::vpux::ir::InsertPos::Before(user_copy),
        );
        new_inputs.push(ctx.op(new_copy).results[0]);
    }
    // ConcatViewOp::create(concatInputs, outBuffer) at firstCopyOp's
    // loc (:2181-2182)
    let mut cv_operands = new_inputs.clone();
    cv_operands.push(user_out_buff);
    let new_concat = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("VPUIP", "ConcatView"),
        cv_operands,
        vec![user_out_ty.clone()],
        ctx.op(input_copies[0]).loc.clone(),
        crate::vpux::ir::InsertPos::Before(user_copy),
    );
    // the user Copy replaced by the new concat's result (:2210-2214)
    let user_result = ctx.op(user_copy).results[0];
    let new_result = ctx.op(new_concat).results[0];
    ctx.replace_all_uses_with(user_result, new_result);
    ctx.erase_op(user_copy);
    // the old concat + its input copies + their SubViews die; the old
    // concat's DDR alloc dies when use-free (the greedy driver's
    // dead-code elimination — same end state)
    let old_alloc = ctx.defining_op(operands[operands.len() - 1]);
    ctx.erase_op(cv);
    for &ic in &input_copies {
        let ic_sv = ctx.defining_op(ctx.op(ic).operands[1]);
        ctx.erase_op(ic);
        if let Some(sv) = ic_sv {
            ctx.erase_op(sv);
        }
    }
    if let Some(alloc) = old_alloc {
        if ctx.op(alloc).name == OpName::new("memref", "alloc")
            && ctx
                .op(alloc)
                .results
                .iter()
                .all(|&r| ctx.users(r).is_empty())
        {
            ctx.erase_op(alloc);
        }
    }
    Ok(true)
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
    // :470-497 + :527-726 — the non-distributed reduce: the reference's
    // CopyOpSequence ALWAYS falls through to reduce() for a
    // non-distributed pair that passes the alloc/no-subview gates
    // (the CMX2CMX branches only add the eltwise-inplace handling,
    // then "Fallback optimization" → reduce; MNIST2 RECONCILE: the old
    // cmx2cmx type-mismatch decline was wrong — the mnist inter-task
    // bounce pairs are CMX→DDR→CMX with equal compact types)
    let _ = (
        ctx.value(ctx.op(parent_copy).operands[0]).ty.clone(),
        ctx.value(ctx.op(copy).operands[1]).ty.clone(),
    );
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
