//! VPU.MoveConvertAroundViewLikeOps — dialect/VPU/transforms/passes/
//! move_convert_around_viewlike_ops.cpp, translated (the stage28-mnist2
//! session).
//!
//! The three patterns (:30-338):
//! - **MoveConvertAfterOperation<PermuteCast/ShapeCast>** (:30-74,
//!   TRANSLATED): a view-like op whose operand is a SINGLE-USE
//!   DMA-supported Convert (isConvertSupportedOnDMA: f32->f16/bf16 only,
//!   NPU40XX/utils.hpp:18-32) — the Convert is moved AFTER the view so
//!   the later Copy/ConvertDMA fusion (OptimizeConvertDMAOp) can write
//!   the strided view directly. THE MNIST-12 FORM: the UseUserPrecision
//!   head Convert(f32->f16) sits under the input PermuteCast; the swap
//!   produces PermuteCast(f32)->Convert(f32->f16) — the reference's own
//!   pre-bufferize chain (the refdump at MoveConvertAroundViewLikeOps).
//! - MoveConvertBeforeAffineReshape (:83-129): a Convert whose INPUT is
//!   an AffineReshape with a non-4D output and a 4D input — declined on
//!   the corpus (no such chain exists; checked loudly).
//! - MergeConvertBeforeSliceBranches (:164-338): an AffineReshape with
//!   >= 8 Slice users — declined on the corpus (checked loudly).

use crate::vpux::ir::{IrContext, OpId, OpName};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPU.MoveConvertAroundViewLikeOps";

pub struct MoveConvertAroundViewLikeOpsPass;

/// isConvertSupportedOnDMA (NPU40XX/utils.hpp:18-32): F32 -> BF16/F16.
fn is_dma_supported_convert(ctx: &IrContext, cvt: OpId) -> bool {
    let in_ty = ctx.value_type(ctx.op(cvt).operands[0]).elem_type;
    let out_ty = ctx.value_type(ctx.op(cvt).results[0]).elem_type;
    in_ty == crate::vpux::ir::types::ElemType::F32
        && matches!(
            out_ty,
            crate::vpux::ir::types::ElemType::BF16 | crate::vpux::ir::types::ElemType::F16
        )
}

impl Pass for MoveConvertAroundViewLikeOpsPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPU/transforms/passes/move_convert_around_viewlike_ops.cpp:30-170"
    }
    fn run(&mut self, module: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        loop {
            // pattern 1: the view-like op reading the single-use
            // DMA-supported Convert (the walk order is the reference's
            // own program order; one rewrite per iteration keeps the
            // operand rewiring simple)
            let mut matched: Option<(OpId, OpId)> = None; // (view, convert)
            for &o in &module.walk_block(module.module_block()) {
                let od = module.op(o);
                if od.name.dialect != "VPU"
                    || !matches!(od.name.op.as_str(), "PermuteCast" | "ShapeCast")
                {
                    // pattern 2/3 decline checks (the loud corpus gates)
                    if od.name == OpName::new("VPU", "Convert") {
                        // MoveConvertBeforeAffineReshape: Convert whose
                        // input is an AffineReshape (non-4D out, 4D in)
                        if let Some(def) = module.defining_op(od.operands[0]) {
                            if module.op(def).name == OpName::new("VPU", "AffineReshape") {
                                let out_rank =
                                    module.value_type(module.op(def).results[0]).shape.rank();
                                let in_rank =
                                    module.value_type(module.op(def).operands[0]).shape.rank();
                                if out_rank != 4 && in_rank == 4 {
                                    return Err(PassError {
                                        pass: PASS,
                                        message: format!(
                                            "MoveConvertBeforeAffineReshape fires at '{:?}' \
                                             (move_convert_around_viewlike_ops.cpp:83-129) — \
                                             not translated on this substrate",
                                            module.op(o).loc
                                        ),
                                    });
                                }
                            }
                        }
                    }
                    continue;
                }
                let Some(&input) = od.operands.first() else {
                    continue;
                };
                let Some(def) = module.defining_op(input) else {
                    continue;
                };
                if module.op(def).name != OpName::new("VPU", "Convert") {
                    continue; // "Did not find input to be ConvertOp"
                }
                if module.value(input).uses.len() != 1 {
                    continue; // "ConvertOp has more than 1 users"
                }
                if !is_dma_supported_convert(module, def) {
                    continue; // "ConvertOp not supported on DMA"
                }
                matched = Some((o, def));
                break;
            }
            let Some((view, cvt)) = matched else {
                break;
            };
            // rewriter.clone(*originOp) with the Convert's INPUT as the
            // operand; the clone's result type is the view's result type
            // with the Convert INPUT's element type (:59-63)
            let cvt_input = module.op(cvt).operands[0];
            let view_result_ty = module.value_type(module.op(view).results[0]).clone();
            let in_elem = module.value_type(cvt_input).elem_type;
            let mut new_view_ty = view_result_ty.clone();
            new_view_ty.elem_type = in_elem;
            let new_view = crate::vpux::ir::create_op_at(
                module,
                module.op(view).name.clone(),
                vec![cvt_input],
                vec![new_view_ty],
                module.op(view).loc.clone(),
                crate::vpux::ir::InsertPos::Before(view),
            );
            let view_attrs = module.op(view).attrs.clone();
            for (k, v) in &view_attrs {
                module.set_attr(new_view, k, v.clone());
            }
            let new_view_res = module.op(new_view).results[0];
            // replaceOpWithNewOp<VPU::ConvertOp>(originOp, result,
            // dstElemTypeAttr) (:65-67) — the new Convert sits at the
            // view's position with the view's ORIGINAL result type
            let new_cvt = crate::vpux::ir::create_op_at(
                module,
                OpName::new("VPU", "Convert"),
                vec![new_view_res],
                vec![view_result_ty],
                module.op(view).loc.clone(),
                crate::vpux::ir::InsertPos::Before(view),
            );
            if let Some(a) = module.get_attr(cvt, "dst_elem_type") {
                module.set_attr(new_cvt, "dst_elem_type", a.clone());
            }
            let old_result = module.op(view).results[0];
            let new_result = module.op(new_cvt).results[0];
            module.replace_all_uses_with(old_result, new_result);
            module.erase_op(view);
            // the ORIGINAL Convert lost its only use in the swap — the
            // reference's region-simplification (Normal) erases it;
            // equivalent end state
            if module.value(module.op(cvt).results[0]).uses.is_empty() {
                module.erase_op(cvt);
            }
        }
        // MergeConvertBeforeSliceBranches (:164-338): >= 8 Slice users
        // of one AffineReshape — the loud corpus gate
        for &o in &module.walk_block(module.module_block()) {
            if module.op(o).name == OpName::new("VPU", "AffineReshape") {
                let slices = module
                    .value(module.op(o).results[0])
                    .uses
                    .iter()
                    .filter(|u| module.op(u.op).name == OpName::new("VPU", "Slice"))
                    .count();
                if slices >= 8 {
                    return Err(PassError {
                        pass: PASS,
                        message: format!(
                            "MergeConvertBeforeSliceBranches fires on an AffineReshape with \
                             {slices} Slice users (move_convert_around_viewlike_ops.cpp:164-338) \
                             — not translated on this substrate"
                        ),
                    });
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};

    #[test]
    fn swaps_the_convert_after_the_permute_cast() {
        // arg f32 -> Convert(f32->f16) -> PermuteCast(->NHWC f16)
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let mut b = crate::vpux::ir::OpBuilder::new(&mut ctx);
        let (func, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        let blk = ctx.region(ctx.op(func).regions[0]).blocks[0];
        let f32_ty = NdType::new(
            Shape::new(vec![1, 4]),
            DimsOrder::from_num_dims(2),
            ElemType::F32,
            MemoryKind::DDR,
        );
        let f16_ty = NdType::new(
            Shape::new(vec![1, 4]),
            DimsOrder::from_num_dims(2),
            ElemType::F16,
            MemoryKind::DDR,
        );
        let arg = ctx.add_block_arg(body, f32_ty.clone());
        let cvt = crate::vpux::ir::create_op_at(
            &mut ctx,
            OpName::new("VPU", "Convert"),
            vec![arg],
            vec![f16_ty.clone()],
            None,
            crate::vpux::ir::InsertPos::BlockEnd(blk),
        );
        ctx.set_attr(
            cvt,
            "dst_elem_type",
            crate::vpux::ir::Attribute::Str("f16".into()),
        );
        let cvt_res = ctx.op(cvt).results[0];
        let view = crate::vpux::ir::create_op_at(
            &mut ctx,
            OpName::new("VPU", "PermuteCast"),
            vec![cvt_res],
            vec![f16_ty.clone()],
            Some("pc".into()),
            crate::vpux::ir::InsertPos::BlockEnd(blk),
        );
        ctx.set_attr(
            view,
            "dst_order",
            crate::vpux::ir::Attribute::Opaque("NHWC".into()),
        );
        let old = ctx.op(view).results[0];
        let _ = old;
        MoveConvertAroundViewLikeOpsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        // the view now reads the ARG (f32) and the Convert reads the view
        let ops: Vec<OpId> = ctx.block(body).ops.clone();
        assert_eq!(ctx.op(ops[0]).name, OpName::new("VPU", "PermuteCast"));
        assert_eq!(ctx.op(ops[0]).operands[0], arg);
        assert_eq!(
            ctx.value_type(ctx.op(ops[0]).results[0]).elem_type,
            ElemType::F32
        );
        assert_eq!(ctx.op(ops[1]).name, OpName::new("VPU", "Convert"));
        assert_eq!(ctx.op(ops[1]).operands[0], ctx.op(ops[0]).results[0]);
        assert_eq!(
            ctx.value_type(ctx.op(ops[1]).results[0]).elem_type,
            ElemType::F16
        );
        // the old convert is erased (2 ops in the block)
        assert_eq!(ops.len(), 2);
    }

    #[test]
    fn declines_a_multi_use_convert() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let mut b = crate::vpux::ir::OpBuilder::new(&mut ctx);
        let (func, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        let blk = ctx.region(ctx.op(func).regions[0]).blocks[0];
        let f32_ty = NdType::new(
            Shape::new(vec![1, 4]),
            DimsOrder::from_num_dims(2),
            ElemType::F32,
            MemoryKind::DDR,
        );
        let f16_ty = NdType::new(
            Shape::new(vec![1, 4]),
            DimsOrder::from_num_dims(2),
            ElemType::F16,
            MemoryKind::DDR,
        );
        let arg = ctx.add_block_arg(body, f32_ty.clone());
        let blk = ctx.region(ctx.op(func).regions[0]).blocks[0];
        let cvt = crate::vpux::ir::create_op_at(
            &mut ctx,
            OpName::new("VPU", "Convert"),
            vec![arg],
            vec![f16_ty.clone()],
            None,
            crate::vpux::ir::InsertPos::BlockEnd(blk),
        );
        let cvt_res0 = ctx.op(cvt).results[0];
        let _v1 = crate::vpux::ir::create_op_at(
            &mut ctx,
            OpName::new("VPU", "PermuteCast"),
            vec![cvt_res0],
            vec![f16_ty.clone()],
            None,
            crate::vpux::ir::InsertPos::BlockEnd(blk),
        );
        let _v2 = crate::vpux::ir::create_op_at(
            &mut ctx,
            OpName::new("VPU", "ShapeCast"),
            vec![cvt_res0],
            vec![f16_ty],
            None,
            crate::vpux::ir::InsertPos::BlockEnd(blk),
        );
        let before = ctx.block(blk).ops.clone();
        MoveConvertAroundViewLikeOpsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert_eq!(ctx.block(blk).ops, before);
    }
}
