//! FuseDDRCopiesIntoConcats — translated 1:1
//! (dialect/VPUIP/transforms/passes/fuse_ddr_copies_into_concats.cpp,
//! 176 l; the optimize-copies sub-pipeline member at pipelines.cpp:77,
//! tail slot BT16).
//!
//! THE PATTERN (FuseCopies :90-151, a greedy OpRewritePattern over
//! VPUIP.ConcatViewOp): a concat input produced by a DDR2DDR Copy
//! whose input is itself a Copy (the diagram's "distributedOp",
//! CMX2DDR — the name is legacy, no distributed typing required on
//! this substrate) writing a memref.alloc — the pair fuses into ONE
//! copy reading the inner copy's INPUT directly into the outer
//! copy's buffer:
//!
//!   NCE    memrefAlloc            NCE    copyOpAlloc
//!      \      /                       \      /
//!   distributedOp(CMX2DDR) copyOpAlloc  newCopy(CMX2DDR) anotherBranch
//!         |                /    =>
//!       copyOp(DDR2DDR) anotherBranch                  origConcatOp
//!              \          /
//!              origConcatOp
//!
//! The dead inner copy + its alloc die when their results go unused.
//! Corpus judgment: the (j.28) wave-6 census carries the
//! ConcatView-rooted no-op on every corpus entry (no DDR2DDR-copy
//! concat inputs — the byte gates arbitrate); the LLM arbiter is the
//! reference's own member-boundary dump (ds31-fdc-sections.ir, the
//! two-section OptimizeConcatViewCopies|FuseDDRCopiesIntoConcats
//! AFTER probe).

use crate::vpux::ir::types::MemoryKind;
use crate::vpux::ir::{InsertPos, IrContext, OpName};
use crate::vpux::passes::{Pass, PassContext};

const PASS: &str = "VPUIP.FuseDDRCopiesIntoConcats";

pub struct FuseDDRCopiesIntoConcatsPass;

impl Pass for FuseDDRCopiesIntoConcatsPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/fuse_ddr_copies_into_concats.cpp:27-63 (isInputEligibleForConversion) + :90-151 (FuseCopies) + :167-174 (safeRunOnFunc)"
    }
    fn run(
        &mut self,
        ctx: &mut IrContext,
        _pc: &PassContext,
    ) -> Result<(), crate::vpux::passes::PassError> {
        // safeRunOnFunc :167-174 — applyPatternsGreedily over the one
        // FuseCopies pattern. The pattern's rewrites never make a
        // concat input newly-eligible for the SAME concat (the new
        // copy reads the inner copy's input, not a Copy result), but
        // a newCopy feeding ANOTHER concat can re-fire — the outer
        // fixpoint loop is the greedy driver's iteration semantics.
        loop {
            let mut changed = false;
            let concats: Vec<crate::vpux::ir::OpId> = ctx
                .walk_block(ctx.module_block())
                .into_iter()
                .filter(|&o| ctx.op(o).name == OpName::new("VPUIP", "ConcatView"))
                .collect();
            for concat in concats {
                // matchAndRewrite :100-108 — collect the eligible
                // inputs; none -> the pattern declines
                let inputs = ctx.op(concat).operands.clone();
                let eligible: Vec<crate::vpux::ir::ValueId> = inputs
                    .into_iter()
                    .filter(|&in_v| is_input_eligible_for_conversion(ctx, in_v))
                    .collect();
                if eligible.is_empty() {
                    continue;
                }
                changed = true;
                // :110 — rewriter.setInsertionPoint(origConcatOp): the
                // new copies insert BEFORE the concat
                for input in eligible {
                    // :112-125 — copyOp = input.getDefiningOp<CopyOp>();
                    // distributedOp = copyOp.getInput().getDefiningOp<CopyOp>()
                    // (the eligibility checked both; the null re-checks are
                    // the pattern's own defensive arms)
                    let copy_op = ctx
                        .defining_op(input)
                        .expect("isInputEligibleForConversion checked a Copy");
                    let inner = ctx
                        .defining_op(ctx.op(copy_op).operands[0])
                        .expect("isInputEligibleForConversion checked an inner Copy");
                    let copy_op_alloc = ctx.op(copy_op).operands[1];
                    // VPUIP::CopyOp::create(rewriter, copyOp->getLoc(),
                    // distributedOp.getInput(), copyOpAlloc) — the result
                    // type is the alloc's
                    let alloc_ty = ctx.value_type(copy_op_alloc).clone();
                    let new_copy = crate::vpux::ir::create_op_at(
                        ctx,
                        OpName::new("VPUIP", "Copy"),
                        vec![ctx.op(inner).operands[0], copy_op_alloc],
                        vec![alloc_ty],
                        ctx.op(copy_op).loc.clone(),
                        InsertPos::Before(concat),
                    );
                    // copyOp.replaceAllUsesWith(newCopy) + eraseOp
                    ctx.replace_all_uses_with(
                        ctx.op(copy_op).results[0],
                        ctx.op(new_copy).results[0],
                    );
                    ctx.erase_op(copy_op);
                    // :127-129 — the inner copy dies when its result
                    // goes unused
                    if ctx.users(ctx.op(inner).results[0]).is_empty() {
                        ctx.erase_op(inner);
                    }
                    // :130-132 — the inner alloc dies when its memref
                    // goes unused
                    let inner_alloc = ctx
                        .defining_op(ctx.op(inner).operands[1])
                        .expect("isInputEligibleForConversion checked an alloc");
                    if ctx.users(ctx.op(inner_alloc).results[0]).is_empty() {
                        ctx.erase_op(inner_alloc);
                    }
                }
            }
            if !changed {
                break;
            }
        }
        Ok(())
    }
}

/// `isInputEligibleForConversion` (:27-63).
fn is_input_eligible_for_conversion(ctx: &IrContext, input: crate::vpux::ir::ValueId) -> bool {
    // :31-34 — a block argument is not eligible (the substrate's
    // defining_op returns None for block args)
    let Some(copy_op) = ctx.defining_op(input) else {
        return false;
    };
    // :35-38 — the producer must be a VPUIP.CopyOp
    if ctx.op(copy_op).name != OpName::new("VPUIP", "Copy") {
        return false;
    }
    // :39-42 — isCopyToDDR && isCopyFromDDR (utils.cpp:2100-2107 —
    // the RESULT and the INPUT types' memory kind)
    if ctx.value_type(ctx.op(copy_op).results[0]).mem_kind != MemoryKind::DDR
        || ctx.value_type(ctx.op(copy_op).operands[0]).mem_kind != MemoryKind::DDR
    {
        return false;
    }
    // :43-46 — the copy's input must not be a block argument
    let copy_in = ctx.op(copy_op).operands[0];
    let Some(inner) = ctx.defining_op(copy_in) else {
        return false;
    };
    // :47-50 — the input copy producer must be a VPUIP.Copy
    if ctx.op(inner).name != OpName::new("VPUIP", "Copy") {
        return false;
    }
    // :51-54 — hasDistributedOperand (utils.cpp:1857-1867): no
    // distributed buffer types on the substrate — vacuously false
    // :55-58 — the inner copy's output_buff must not be a block
    // argument
    let inner_buff = ctx.op(inner).operands[1];
    let Some(inner_alloc) = ctx.defining_op(inner_buff) else {
        return false;
    };
    // :59-62 — the output buff must be a memref.alloc
    if ctx.op(inner_alloc).name != OpName::new("memref", "alloc") {
        return false;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, NdType, Shape};
    use crate::vpux::ir::Attribute;

    fn ty(shape: &[i64], mem: MemoryKind) -> NdType {
        NdType {
            bounds: None,
            order_explicit: false,
            shape: Shape(shape.to_vec()),
            order: DimsOrder::from_num_dims(4),
            elem_type: ElemType::F16,
            mem_kind: mem,
            strides: None,
            quant: None,
        }
    }

    fn alloc(ctx: &mut IrContext, t: NdType) -> crate::vpux::ir::OpId {
        crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("memref", "alloc"),
            vec![],
            vec![t],
            None,
            InsertPos::BlockEnd(ctx.module_block()),
        )
    }

    fn copy(
        ctx: &mut IrContext,
        input: crate::vpux::ir::ValueId,
        buff: crate::vpux::ir::ValueId,
        out_ty: NdType,
    ) -> crate::vpux::ir::OpId {
        crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("VPUIP", "Copy"),
            vec![input, buff],
            vec![out_ty],
            None,
            InsertPos::BlockEnd(ctx.module_block()),
        )
    }

    /// The diagram's chain: inner Copy (CMX2DDR, alloc buff) ->
    /// outer Copy (DDR2DDR, alloc buff) -> ConcatView. The fusion
    /// leaves ONE copy reading the inner copy's input into the outer
    /// copy's buffer.
    #[test]
    fn ddr2ddr_pair_fuses_into_one_copy() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let inner_in = alloc(&mut ctx, ty(&[1, 16, 1, 1], MemoryKind::CMX_NN));
        let inner_buff = alloc(&mut ctx, ty(&[1, 16, 1, 1], MemoryKind::DDR));
        let inner_in_v = ctx.op(inner_in).results[0];
        let inner_buff_v = ctx.op(inner_buff).results[0];
        let inner = copy(
            &mut ctx,
            inner_in_v,
            inner_buff_v,
            ty(&[1, 16, 1, 1], MemoryKind::DDR),
        );
        let outer_buff = alloc(&mut ctx, ty(&[1, 16, 1, 1], MemoryKind::DDR));
        let inner_v = ctx.op(inner).results[0];
        let outer_buff_v = ctx.op(outer_buff).results[0];
        let outer = copy(
            &mut ctx,
            inner_v,
            outer_buff_v,
            ty(&[1, 16, 1, 1], MemoryKind::DDR),
        );
        let outer_v = ctx.op(outer).results[0];
        let concat = crate::vpux::ir::create_op_at(
            &mut ctx,
            OpName::new("VPUIP", "ConcatView"),
            vec![outer_v],
            vec![ty(&[1, 16, 1, 1], MemoryKind::DDR)],
            None,
            InsertPos::BlockEnd(mb),
        );
        ctx.set_attr(
            concat,
            "static_offsets",
            Attribute::IntArray(vec![0, 0, 0, 0]),
        );
        FuseDDRCopiesIntoConcatsPass
            .run(&mut ctx, &PassContext::default())
            .expect("the pass runs");
        // one copy remains, reading the inner copy's input into the
        // outer copy's buffer; the inner copy + both dead allocs die
        let copies: Vec<_> = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .filter(|o| ctx.op(*o).name == OpName::new("VPUIP", "Copy"))
            .collect();
        assert_eq!(copies.len(), 1, "exactly one fused copy");
        assert_eq!(ctx.op(copies[0]).operands[0], ctx.op(inner_in).results[0]);
        assert_eq!(ctx.op(copies[0]).operands[1], ctx.op(outer_buff).results[0]);
        assert!(ctx.op(inner).block.is_none());
        assert!(ctx.op(inner_buff).block.is_none());
        // the concat survives, reading the fused copy
        assert_eq!(ctx.op(concat).operands[0], ctx.op(copies[0]).results[0]);
    }

    /// A CMX2DDR copy feeding the concat directly (no DDR2DDR pair)
    /// is NOT eligible — the pattern declines.
    #[test]
    fn cmx_direct_concat_input_is_not_eligible() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let src = alloc(&mut ctx, ty(&[1, 16, 1, 1], MemoryKind::CMX_NN));
        let buff = alloc(&mut ctx, ty(&[1, 16, 1, 1], MemoryKind::DDR));
        let src_v = ctx.op(src).results[0];
        let buff_v = ctx.op(buff).results[0];
        let c = copy(&mut ctx, src_v, buff_v, ty(&[1, 16, 1, 1], MemoryKind::DDR));
        let c_v = ctx.op(c).results[0];
        let concat = crate::vpux::ir::create_op_at(
            &mut ctx,
            OpName::new("VPUIP", "ConcatView"),
            vec![c_v],
            vec![ty(&[1, 16, 1, 1], MemoryKind::DDR)],
            None,
            InsertPos::BlockEnd(mb),
        );
        ctx.set_attr(
            concat,
            "static_offsets",
            Attribute::IntArray(vec![0, 0, 0, 0]),
        );
        FuseDDRCopiesIntoConcatsPass
            .run(&mut ctx, &PassContext::default())
            .expect("the pass runs");
        assert!(ctx.op(c).block.is_some(), "the CMX2DDR copy must survive");
    }
}
