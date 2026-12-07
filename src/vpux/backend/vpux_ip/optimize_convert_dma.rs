//! VPUIP.OptimizeConvertDMAOp — dialect/VPUIP/transforms/passes/
//! optimize_convert_dma.cpp, translated (the stage28-mnist2 session).
//!
//! `ConvertDMAViewLikeCopy` (:76-166): a single-use ConvertDMA whose
//! user chain is pure view ops (each single-use, one operand) ending
//! in a Copy — the Copy is fused INTO the ConvertDMA: the view chain
//! is re-created over the ConvertDMA's INPUT (BackInferUtils::
//! inferOutputType) and a new ConvertDMA(view-chain result → the
//! Copy's output buffer) replaces the Copy, the old views + the old
//! ConvertDMA erased (loc = appendLoc(convertLoc, "fused_dma")).
//!
//! THE MNIST-12 FORM (the input chain's last owner): after
//! ConcatViewWithCopy the head chain is
//! `ConvertDMA(PermuteCast(f32 DDR) → DDR alloc)` →
//! `Copy(ConvertDMA result → the CMX SubView of the conv input buffer)`
//! — an EMPTY view chain (the pattern's viewLikeOps is empty; the
//! gates at :126-151 are vacuous) — the fused product is
//! `ConvertDMA(PermuteCast → the CMX SubView)`, the reference's own
//! final form (the golden's first DMA task).
//!
//! The non-empty view-chain arm (createNewViewLikeOps' back-inference)
//! and `CopyConvertDMA` (:169+, the Copy-rooted twin) are LOUD on this
//! substrate — no corpus member carries them.

use crate::vpux::ir::{IrContext, OpId, OpName};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPUIP.OptimizeConvertDMAOp";

pub struct OptimizeConvertDMAOpPass;

impl Pass for OptimizeConvertDMAOpPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/optimize_convert_dma.cpp:76-166 (ConvertDMAViewLikeCopy) + :169-232 (CopyConvertDMA) + :236-467 (ConvertDMASubViewCopy, the declined-by-structure arm)"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        loop {
            // the three registered patterns (:485-487) applied to a
            // shared fixpoint — ViewLikeCopy first (the walk order the
            // greedy driver seeds), then the Copy-rooted twin
            if let Some(convert) = self.find_view_like_copy(ctx)? {
                self.apply_view_like_copy(ctx, convert);
                continue;
            }
            if let Some(copy) = self.find_copy_convert_dma(ctx) {
                self.apply_copy_convert_dma(ctx, copy);
                continue;
            }
            break;
        }
        Ok(())
    }
}

impl OptimizeConvertDMAOpPass {
    /// ConvertDMAViewLikeCopy's match (the corpus form — the EMPTY
    /// view chain; the non-empty arm is the loud error below).
    fn find_view_like_copy(&self, ctx: &IrContext) -> Result<Option<OpId>, PassError> {
        for &o in &ctx.walk_block(ctx.module_block()) {
            if ctx.op(o).name != OpName::new("VPUIP", "ConvertDMA") {
                continue;
            }
            // :101-103 — the ConvertDMA has ONE use
            if ctx.users(ctx.op(o).results[0]).len() != 1 {
                continue;
            }
            // the user-chain walk (:105-110): pure view ops while
            // single-use one-operand — the corpus form is the
            // EMPTY chain (the user is the Copy directly)
            let user = ctx.users(ctx.op(o).results[0])[0];
            let mut cur = user;
            let mut view_chain = Vec::new();
            loop {
                let n = &ctx.op(cur).name;
                let pure_view = n.dialect == "VPUIP"
                    && matches!(
                        n.op.as_str(),
                        "SubView" | "PermuteCast" | "GenericReshape" | "ShapeCast" | "QuantizeCast"
                    );
                if !pure_view
                    || ctx.users(ctx.op(cur).results[0]).len() != 1
                    || ctx.op(cur).operands.len() != 1
                {
                    break;
                }
                view_chain.push(cur);
                cur = ctx.users(ctx.op(cur).results[0])[0];
            }
            if !view_chain.is_empty() {
                return Err(PassError {
                    pass: PASS,
                    message: format!(
                        "ConvertDMAViewLikeCopy's non-empty view-chain arm fires at '{:?}' \\
                         (optimize_convert_dma.cpp:126-151, createNewViewLikeOps' back-inference) \\
                         — not translated on this substrate",
                        ctx.op(o).loc
                    ),
                });
            }
            if ctx.op(cur).name != OpName::new("VPUIP", "Copy") {
                continue;
            }
            return Ok(Some(o));
        }
        Ok(None)
    }

    /// ConvertDMAViewLikeCopy's rewrite (:152-166).
    fn apply_view_like_copy(&self, ctx: &mut IrContext, convert: OpId) {
        let user_copy = ctx.users(ctx.op(convert).results[0])[0];
        let convert_input = ctx.op(convert).operands[0];
        let old_out_buff = ctx.op(convert).operands[1];
        let output_buffer = ctx.op(user_copy).operands[1];
        let loc = ctx.op(convert).loc.clone().unwrap_or_default();
        // ConvertDMAOp::create(input, outputBuff) at
        // appendLoc(convertLoc, "fused_dma") (:155-157)
        let new_convert = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("VPUIP", "ConvertDMA"),
            vec![convert_input, output_buffer],
            vec![ctx.value(output_buffer).ty.clone()],
            Some(format!("{loc}.fused_dma")),
            crate::vpux::ir::InsertPos::After(user_copy),
        );
        // replaceOp(userCopyOp, newConvertOp.getOutput()) (:158)
        let user_result = ctx.op(user_copy).results[0];
        let new_result = ctx.op(new_convert).results[0];
        ctx.replace_all_uses_with(user_result, new_result);
        ctx.erase_op(user_copy);
        ctx.erase_op(convert);
        // the old ConvertDMA's DDR output alloc dies when use-free
        // (the greedy driver's dead-code elimination — same end
        // state)
        if let Some(alloc) = ctx.defining_op(old_out_buff) {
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
    }

    /// CopyConvertDMA's match (:185-227): a single-result single-use
    /// Copy whose ONLY user is a ConvertDMA (no view chain — the user
    /// IS the ConvertDMA, getConvertDMAOp's direct dyn_cast :30-35).
    fn find_copy_convert_dma(&self, ctx: &IrContext) -> Option<OpId> {
        for &o in &ctx.walk_block(ctx.module_block()) {
            if ctx.op(o).name != OpName::new("VPUIP", "Copy") {
                continue;
            }
            // :194-197 — one result
            if ctx.op(o).results.len() != 1 {
                continue;
            }
            // :199-202 — hasOneUse
            if ctx.users(ctx.op(o).results[0]).len() != 1 {
                continue;
            }
            // :204-205 — the single user
            let copy_output = ctx.users(ctx.op(o).results[0])[0];
            // :208-212 — the user must BE the ConvertDMA
            if ctx.op(copy_output).name != OpName::new("VPUIP", "ConvertDMA") {
                continue;
            }
            // (the distributed-compat gate :214-226 — no distributed
            // buffers on this substrate, the arm cannot fire)
            return Some(o);
        }
        None
    }

    /// CopyConvertDMA's rewrite (:229-233): the ConvertDMA re-reads
    /// the Copy's INPUT directly; the old ConvertDMA is replaced; the
    /// Copy dies when use-free.
    fn apply_copy_convert_dma(&self, ctx: &mut IrContext, copy: OpId) {
        let copy_output = ctx.users(ctx.op(copy).results[0])[0];
        let new_convert_input = ctx.op(copy).operands[0];
        let output_buff = ctx.op(copy_output).operands[1];
        // replaceOpWithNewOp keeps the REPLACED op's loc (no appendLoc
        // in CopyConvertDMA — unlike ViewLikeCopy's .fused_dma)
        let loc = ctx.op(copy_output).loc.clone();
        // replaceOpWithNewConvertDMAOp(rewriter, input, outputBuff,
        // convertDMAOp) — inserted AFTER the old ConvertDMA
        // (:228-231, rewriter.setInsertionPointAfter)
        let new_convert = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("VPUIP", "ConvertDMA"),
            vec![new_convert_input, output_buff],
            vec![ctx.value(output_buff).ty.clone()],
            loc,
            crate::vpux::ir::InsertPos::After(copy_output),
        );
        let old_result = ctx.op(copy_output).results[0];
        let new_result = ctx.op(new_convert).results[0];
        ctx.replace_all_uses_with(old_result, new_result);
        ctx.erase_op(copy_output);
        // if (copyOp->use_empty()) eraseOp (:231-233)
        if ctx
            .op(copy)
            .results
            .iter()
            .all(|&r| ctx.users(r).is_empty())
        {
            let old_out_buff = ctx.op(copy).operands[1];
            ctx.erase_op(copy);
            // the Copy's output alloc dies when use-free (the greedy
            // driver's dead-code elimination — same end state)
            if let Some(alloc) = ctx.defining_op(old_out_buff) {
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
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, NdType, Shape};
    use crate::vpux::ir::{InsertPos, MemoryKind, OpName};
    use crate::vpux::passes::PassContext;

    fn mk(shape: &[i64], mem: MemoryKind) -> NdType {
        NdType {
            bounds: None,
            order_explicit: false,
            shape: Shape(shape.to_vec()),
            order: DimsOrder::from_num_dims(shape.len()),
            elem_type: ElemType::F16,
            mem_kind: mem,
            strides: None,
            quant: None,
        }
    }

    fn alloc(ctx: &mut IrContext, ty: NdType) -> OpId {
        let blk = ctx.module_block();
        crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("memref", "alloc"),
            vec![],
            vec![ty],
            None,
            InsertPos::BlockEnd(blk),
        )
    }

    #[test]
    fn is_a_named_pass() {
        assert_eq!(OptimizeConvertDMAOpPass.name(), PASS);
    }

    /// CopyConvertDMA (:169-232): a single-use Copy whose only user is
    /// a ConvertDMA fuses into ConvertDMA(copy.input → convert.output)
    /// — the LLM's second -112 Copy class (the (j.41) +112 exec
    /// divergence owner).
    #[test]
    fn copy_convert_dma_fuses() {
        let mut ctx = IrContext::default();
        let a = alloc(&mut ctx, mk(&[4, 8], MemoryKind::DDR));
        let b = alloc(&mut ctx, mk(&[4, 8], MemoryKind::DDR));
        let c = alloc(&mut ctx, mk(&[4, 8], MemoryKind::CMX_NN));
        let (ar, br, cr) = (
            ctx.op(a).results[0],
            ctx.op(b).results[0],
            ctx.op(c).results[0],
        );
        let blk = ctx.module_block();
        let copy = crate::vpux::ir::create_op_at(
            &mut ctx,
            OpName::new("VPUIP", "Copy"),
            vec![ar, br],
            vec![mk(&[4, 8], MemoryKind::DDR)],
            None,
            InsertPos::BlockEnd(blk),
        );
        let blk = ctx.module_block();
        let copy_res = ctx.op(copy).results[0];
        let convert = crate::vpux::ir::create_op_at(
            &mut ctx,
            OpName::new("VPUIP", "ConvertDMA"),
            vec![copy_res, cr],
            vec![mk(&[4, 8], MemoryKind::CMX_NN)],
            None,
            InsertPos::BlockEnd(blk),
        );
        let mut pass = OptimizeConvertDMAOpPass;
        pass.run(&mut ctx, &PassContext::default()).expect("pass");
        let mut copies = 0;
        let mut converts = 0;
        for &o in &ctx.walk_block(ctx.module_block()) {
            let n = &ctx.op(o).name;
            if *n == OpName::new("VPUIP", "Copy") {
                copies += 1;
            }
            if *n == OpName::new("VPUIP", "ConvertDMA") {
                converts += 1;
                // the fused product reads the Copy's INPUT and the
                // ConvertDMA's output buffer
                assert_eq!(ctx.op(o).operands[0], ar);
                assert_eq!(ctx.op(o).operands[1], cr);
            }
        }
        assert_eq!(copies, 0, "the Copy is erased");
        assert_eq!(converts, 1, "one fused ConvertDMA remains");
        assert!(
            ctx.op(convert).block.is_none(),
            "the old ConvertDMA is erased"
        );
    }

    /// The decline: a Copy whose single user is NOT a ConvertDMA
    /// stays untouched.
    #[test]
    fn copy_convert_dma_declines_non_convert_user() {
        let mut ctx = IrContext::default();
        let a = alloc(&mut ctx, mk(&[4, 8], MemoryKind::DDR));
        let b = alloc(&mut ctx, mk(&[4, 8], MemoryKind::CMX_NN));
        let (ar, br) = (ctx.op(a).results[0], ctx.op(b).results[0]);
        let blk = ctx.module_block();
        let copy = crate::vpux::ir::create_op_at(
            &mut ctx,
            OpName::new("VPUIP", "Copy"),
            vec![ar, br],
            vec![mk(&[4, 8], MemoryKind::CMX_NN)],
            None,
            InsertPos::BlockEnd(blk),
        );
        let blk = ctx.module_block();
        let copy_res = ctx.op(copy).results[0];
        let _user = crate::vpux::ir::create_op_at(
            &mut ctx,
            OpName::new("VPUIP", "NNDMA"),
            vec![copy_res, br],
            vec![mk(&[4, 8], MemoryKind::CMX_NN)],
            None,
            InsertPos::BlockEnd(blk),
        );
        let mut pass = OptimizeConvertDMAOpPass;
        pass.run(&mut ctx, &PassContext::default()).expect("pass");
        let copies = ctx
            .walk_block(ctx.module_block())
            .iter()
            .filter(|&&o| ctx.op(o).name == OpName::new("VPUIP", "Copy"))
            .count();
        assert_eq!(copies, 1, "the Copy is untouched");
    }
}
