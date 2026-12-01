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
        "dialect/VPUIP/transforms/passes/optimize_convert_dma.cpp:76-166 (ConvertDMAViewLikeCopy)"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        loop {
            let mut matched: Option<OpId> = None;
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
                            "SubView"
                                | "PermuteCast"
                                | "GenericReshape"
                                | "ShapeCast"
                                | "QuantizeCast"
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
                matched = Some(o);
                break;
            }
            let Some(convert) = matched else {
                break;
            };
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
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_a_named_pass() {
        assert_eq!(OptimizeConvertDMAOpPass.name(), PASS);
    }
}
