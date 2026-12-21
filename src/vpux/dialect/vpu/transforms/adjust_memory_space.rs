//! VPU.AdjustMemorySpace — dialect/VPU/transforms/passes/
//! adjust_memory_space.cpp (185 l), 1:1.
//!
//! A partial conversion whose target marks every op dynamically legal
//! iff it is not an `VPU::NCEOpInterface` op, or all its tensor
//! operands/results already reside in CMX; the single pattern
//! `CopiesForNCEOp` (an OpInterfaceRewritePattern over NCEOpInterface)
//! runs `insertCmxCopies` (:40-103): every DDR input gets ONE
//! `VPU.Copy` into `CMX_NN` (deduplicated per value), every non-CMX
//! result is retyped in place to CMX with a `VPU.Copy` back to the
//! original memory space inserted after it
//! (`replaceAllUsesExcept` the copy itself).
//!
//! Pinned position: NPU40XX/dialect/VPU/transforms/pipelines.cpp:161 —
//! the first member after the incremental/tiling block. On the CURRENT
//! corpus (no NCE ops — ConvertIEToVPUNCE is ledger stage 2) the walk
//! finds nothing; the pass becomes corpus-relevant the moment stage 2
//! lands (the 40XX reference lit test shows the exact form: Copy into
//! `!VPU.DistributedTensor<..., @CMX_NN, ...>` before each NCE op,
//! Copy back to DDR after).
//!
//! Recorded judgments:
//! - `memSpaceCMX` is `IndexedSymbolAttr(CMX_NN, 0)` — cluster-indexed
//!   CMX — unless the op sits under an `scf.forall` (multiclustered),
//!   in which case plain `CMX_NN`. This substrate's NdType models the
//!   memory KIND only; the cluster index is not representable, and the
//!   multiclustered branch is unreachable in this compile (no SCF —
//!   enableScfComputeOpsOutlining/enableSCFTiling both false).
//! - `copyIntoMemSpace` uses `createOrFold<VPU::CopyOp>` — the fold
//!   (a copy whose input and output types are equal folds to its
//!   input) never applies here because a copy is only created when the
//!   memory spaces differ.

use crate::vpux::dialect::vpu::transforms::pipelines::NCE_INTERFACE_OPS;
use crate::vpux::ir::types::{MemoryKind, NdType};
use crate::vpux::ir::{InsertPos, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};
use std::collections::HashMap;

fn is_nce_op(name: &OpName) -> bool {
    name.dialect == "VPU" && NCE_INTERFACE_OPS.contains(&name.op.as_str())
}

/// `changeMemSpace` — the same type with the memory kind replaced.
fn with_mem_kind(ty: &NdType, kind: MemoryKind) -> NdType {
    // NDTypeInterface::changeMemSpace — the element type is preserved
    // VERBATIM incl. the quant decoration (the weights' !quant.quantile
    // type must ride the +21757 CMX Copies or the DPU serializer
    // cannot derive the palletization LUT — the golden's wt_plt_cfg=3
    // + pallet[8] words; MILE-44)
    NdType {
        bounds: None,
        order_explicit: false,
        mem_kind: kind,
        ..ty.clone()
    }
}

/// adjust_memory_space.cpp:40-78 `insertCmxCopies` — the input side:
/// one deduplicated CMX copy per distinct DDR operand, the op rewired
/// to read it.
fn insert_input_copies(ctx: &mut IrContext, op: OpId) {
    let mut copied: HashMap<ValueId, ValueId> = HashMap::new();
    let operand_count = ctx.op(op).operands.len();
    for i in 0..operand_count {
        let orig = ctx.op(op).operands[i];
        if ctx.value_type(orig).mem_kind == MemoryKind::CMX_NN {
            continue;
        }
        let cmx_val = match copied.get(&orig) {
            // "Make sure that you copy each piece of data into CMX only
            // once" — the DenseMap lookup
            Some(&v) => v,
            None => {
                let orig_ty = ctx.value_type(orig).clone();
                let loc = crate::vpux::dialect::ie::take_op_loc(ctx, op, &format!("input-{i}-CMX"));
                let copy = crate::vpux::ir::create_op_at(
                    ctx,
                    OpName::new("VPU", "Copy"),
                    vec![orig],
                    vec![with_mem_kind(&orig_ty, MemoryKind::CMX_NN)],
                    Some(loc),
                    InsertPos::Before(op),
                );
                let v = ctx.op(copy).results[0];
                copied.insert(orig, v);
                v
            }
        };
        crate::vpux::dialect::ie::set_operand(ctx, op, i, cmx_val);
    }
}

/// adjust_memory_space.cpp:80-103 `insertCmxCopies` — the output side:
/// the result is retyped to CMX in place, a Copy back to the ORIGINAL
/// memory space is inserted after the op, and every use except the copy
/// itself is rewritten to it.
fn insert_output_copies(ctx: &mut IrContext, op: OpId) {
    let results: Vec<ValueId> = ctx.op(op).results.clone();
    for orig_output in results {
        let orig_ty = ctx.value_type(orig_output).clone();
        if orig_ty.mem_kind == MemoryKind::CMX_NN {
            continue;
        }
        // modifyOpInPlace: origOutput.setType(changeMemSpace(CMX))
        ctx.values[orig_output.0 as usize].ty = with_mem_kind(&orig_ty, MemoryKind::CMX_NN);
        let loc = crate::vpux::dialect::ie::take_op_loc(ctx, op, "output-DDR");
        let copy = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("VPU", "Copy"),
            vec![orig_output],
            vec![orig_ty],
            Some(loc),
            InsertPos::After(op),
        );
        let copied = ctx.op(copy).results[0];
        // replaceAllUsesExcept(copiedOutput, copiedOutput.getDefiningOp())
        crate::vpux::dialect::ie::replace_all_uses_except(ctx, orig_output, copied, copy);
    }
}

/// The pass. `safeRunOnFunc` runs `applyPartialConversion` with the
/// NCE-only legality and the single `CopiesForNCEOp` pattern — which
/// unconditionally legalizes every illegal op it touches, so the
/// observable behavior is exactly: walk the function ops in program
/// order; for each NCE op that is not yet all-CMX, run
/// `insertCmxCopies`. (The conversion driver's snapshot walk never
/// revisits the inserted copies — they are legal by construction.)
pub struct AdjustMemorySpacePass;

impl AdjustMemorySpacePass {
    pub fn run_over(ctx: &mut IrContext) -> Result<(), PassError> {
        for body in func_bodies(ctx) {
            // the driver's one-shot pre-order snapshot
            let ops = ctx.walk_block(body);
            for op in ops {
                let name = ctx.op(op).name.clone();
                if !is_nce_op(&name) {
                    // isLegalOp: non-NCE ops are always legal
                    continue;
                }
                // the NCE legality: all operands and results in CMX
                let all_cmx = ctx
                    .op(op)
                    .operands
                    .iter()
                    .all(|&v| ctx.value_type(v).mem_kind == MemoryKind::CMX_NN)
                    && ctx
                        .op(op)
                        .results
                        .iter()
                        .all(|&r| ctx.value_type(r).mem_kind == MemoryKind::CMX_NN);
                if all_cmx {
                    continue;
                }
                insert_input_copies(ctx, op);
                insert_output_copies(ctx, op);
            }
        }
        Ok(())
    }
}

impl Pass for AdjustMemorySpacePass {
    fn name(&self) -> &'static str {
        "VPU.AdjustMemorySpace"
    }
    fn reference(&self) -> &'static str {
        "dialect/VPU/transforms/passes/adjust_memory_space.cpp:104-183"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        Self::run_over(ctx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::Shape;
    use crate::vpux::ir::types::{DimsOrder, ElemType};
    use crate::vpux::ir::OpBuilder;

    fn ty(shape: Vec<i64>, kind: MemoryKind) -> NdType {
        let rank = shape.len();
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(rank),
            ElemType::F16,
            kind,
        )
    }

    fn one_func_with_nce(nce_name: &str) -> (IrContext, crate::vpux::ir::BlockId, OpId) {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (_f, body) = {
            let mut b = OpBuilder::new(&mut ctx);
            b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb)
        };
        let op = {
            let mut b = OpBuilder::new(&mut ctx);
            let i1 = b.create(
                OpName::new("VPU", "Placeholder"),
                vec![],
                vec![ty(vec![1, 16, 8, 8], MemoryKind::DDR)],
                body,
            );
            let v1 = b.ctx().op(i1).results[0];
            let i2 = b.create(
                OpName::new("VPU", "Placeholder"),
                vec![],
                vec![ty(vec![16, 8, 3, 3], MemoryKind::DDR)],
                body,
            );
            let v2 = b.ctx().op(i2).results[0];
            let nce = b.create(
                OpName::new("VPU", nce_name),
                vec![v1, v2],
                vec![ty(vec![1, 16, 8, 8], MemoryKind::DDR)],
                body,
            );
            let out = b.ctx().op(nce).results[0];
            b.create(OpName::new("func", "return"), vec![out], vec![], body);
            nce
        };
        (ctx, body, op)
    }

    #[test]
    fn nce_op_gets_cmx_copies_on_both_sides() {
        let (mut ctx, body, nce) = one_func_with_nce("NCE.Convolution");
        AdjustMemorySpacePass::run_over(&mut ctx).unwrap();
        let ops: Vec<OpName> = ctx
            .block(body)
            .ops
            .iter()
            .map(|&o| ctx.op(o).name.clone())
            .collect();
        // Placeholder, Placeholder, Copy(in1), Copy(in2), NCE, Copy(out), return
        assert_eq!(
            ops.iter().map(|n| n.to_string()).collect::<Vec<_>>(),
            vec![
                "VPU.Placeholder",
                "VPU.Placeholder",
                "VPU.Copy",
                "VPU.Copy",
                "VPU.NCE.Convolution",
                "VPU.Copy",
                "func.return",
            ]
        );
        // the NCE operands are now the CMX copies
        let nce_op = ctx.op(nce);
        assert!(nce_op
            .operands
            .iter()
            .all(|&v| { ctx.value_type(v).mem_kind == MemoryKind::CMX_NN }));
        // the NCE result is retyped CMX in place...
        assert_eq!(
            ctx.value_type(nce_op.results[0]).mem_kind,
            MemoryKind::CMX_NN
        );
        // ...and the return reads the DDR copy, not the CMX result
        let ret = *ctx.block(body).ops.last().unwrap();
        let ret_operand = ctx.op(ret).operands[0];
        let ret_def = ctx.defining_op(ret_operand).unwrap();
        assert_eq!(ctx.op(ret_def).name, OpName::new("VPU", "Copy"));
        assert_eq!(ctx.value_type(ret_operand).mem_kind, MemoryKind::DDR);
        // the DDR copy's own operand is the CMX-typed NCE result
        assert_eq!(ctx.op(ret_def).operands, vec![nce_op.results[0]]);
    }

    #[test]
    fn shared_input_is_copied_once() {
        let (mut ctx, _body, _nce) = one_func_with_nce("NCE.Convolution");
        // make the second operand the same value as the first
        let body = _body;
        let first_input = ctx.op(_nce).operands[0];
        crate::vpux::dialect::ie::set_operand(&mut ctx, _nce, 1, first_input);
        AdjustMemorySpacePass::run_over(&mut ctx).unwrap();
        let copies = ctx
            .walk_block(body)
            .iter()
            .filter(|&&o| ctx.op(o).name == OpName::new("VPU", "Copy"))
            .count();
        // ONE input copy (deduplicated) + one output copy
        assert_eq!(copies, 2);
        assert_eq!(ctx.op(_nce).operands[0], ctx.op(_nce).operands[1]);
    }

    #[test]
    fn non_nce_ops_are_untouched() {
        let (mut ctx, body, _nce) = one_func_with_nce("NCE.Convolution");
        // rename the NCE op to a non-NCE name and re-run
        let nce = _nce;
        ctx.op_mut(nce).name = OpName::new("VPU", "MatMul");
        let before: Vec<OpName> = ctx
            .block(body)
            .ops
            .iter()
            .map(|&o| ctx.op(o).name.clone())
            .collect();
        AdjustMemorySpacePass::run_over(&mut ctx).unwrap();
        let after: Vec<OpName> = ctx
            .block(body)
            .ops
            .iter()
            .map(|&o| ctx.op(o).name.clone())
            .collect();
        assert_eq!(before, after);
    }
}
