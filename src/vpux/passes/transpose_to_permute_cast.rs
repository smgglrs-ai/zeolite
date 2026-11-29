//! IE.transpose-to-permute-cast —
//! dialect/IE/transforms/passes/transpose_to_permute_cast.cpp (120 l),
//! 1:1. A partial conversion making `IE::TransposeOp` illegal: every
//! Transpose becomes `PermuteCast(deduceInverseOrder) -> Reorder(the
//! transpose's own output order)` — the data movement is expressed as a
//! metadata cast plus an explicit reorder.
//!
//! `deduceInverseOrder` is
//! dialect/IE/utils/transpose_op_utils.cpp:23-56.
//!
//! Pinned position: buildAdjustLayoutPipeline member 7
//! (IE/transforms/pipelines.cpp:221), immediately before adjust-layouts.

use crate::vpux::dialect::ie;
use crate::vpux::ir::types::{Dim, DimsOrder, NdType};
use crate::vpux::ir::{InsertPos, IrContext, OpId, OpName};
use crate::vpux::passes::conversion::{
    ConversionDriver, ConversionPattern, ConversionTarget, TypeConverter,
};
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

/// transpose_op_utils.cpp:23-56 `deduceInverseOrder` — the DimsOrder the
/// transposed tensor carries, derived from the transpose's order map and
/// the input's order.
///
/// The reference reads the order off `getOrderValueAttr()` (an
/// AffineMapAttr); on this substrate the transpose's `order` IntArray IS
/// that permutation (out dim i = in dim perm[i]), and
/// `DimsOrder::fromAffineMap(map)` == `DimsOrder::from_permutation(perm)`.
pub fn deduce_inverse_order(ctx: &IrContext, op: OpId) -> Result<DimsOrder, String> {
    let order_perm = ie::transpose_get_order(ctx, op)?;
    // DimsOrder::fromAffineMap(orderAttr)
    let order = DimsOrder::from_permutation(
        &order_perm
            .iter()
            .map(|&p| Dim::unchecked(p))
            .collect::<Vec<_>>(),
    )?;
    // :34-35 — the input's CURRENT order
    let input = ctx.op(op).operands[0];
    let input_order = ctx.value(input).ty.order;
    // :38-53 — targetPermutation[permInd] = Dim(order.dimPos(Dim(permInd)))
    let mut target_permutation = order.to_permutation();
    for perm in input_order.to_permutation() {
        let perm_ind = perm.ind() as usize;
        // :50 — targetPermutation[permInd] = Dim(order.dimPos(Dim(permInd)))
        // (the VALUE is the position of the dim in the transpose's order)
        let pos = order.dim_pos(Dim::unchecked(perm_ind as i64))? as i64;
        target_permutation[perm_ind] = Dim::unchecked(pos);
    }
    DimsOrder::from_permutation(&target_permutation)
}

struct TransposeOpConverter;

impl ConversionPattern for TransposeOpConverter {
    fn name(&self) -> &'static str {
        "TransposeToPermuteCast::TransposeOpConverter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/transpose_to_permute_cast.cpp:55-86"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(ie::TRANSPOSE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut ConversionDriver) -> Result<bool, String> {
        let transpose_in = rw.ctx.op(op).operands[0];
        let target_dims_order = deduce_inverse_order(rw.ctx, op)?;
        // :71-73 — dstOrder = deduceInverseOrder; memPerm = the minor
        // identity map (on this substrate: the rank-canonical order)
        let orig_out_order = rw.ctx.value(rw.ctx.op(op).results[0]).ty.order;
        let num_dims = orig_out_order.num_dims();
        let mem_perm = DimsOrder::from_num_dims(num_dims);
        let loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
        let permute_cast = ie::create_permute_cast(
            rw.ctx,
            InsertPos::Before(op),
            &loc,
            transpose_in,
            target_dims_order,
            mem_perm,
        )?;
        // :74-75 — replaceOpWithNewOp<IE::ReorderOp>(permuteCast.out,
        // origOutOrder.toAffineMap())
        let cast_out = rw.ctx.op(permute_cast).results[0];
        let reorder = ie::create_reorder(
            rw.ctx,
            InsertPos::Before(op),
            &loc,
            cast_out,
            orig_out_order,
        );
        let reorder_out = rw.ctx.op(reorder).results[0];
        rw.replace_op(op, &[reorder_out]);
        Ok(true)
    }
}

pub struct TransposeToPermuteCastPass;

impl Pass for TransposeToPermuteCastPass {
    fn name(&self) -> &'static str {
        "IE.transpose-to-permute-cast"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/transpose_to_permute_cast.cpp:88-106"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            // :92-96 — TransposeOp illegal (a dynamic-legality entry that
            // always fails, matching addIllegalOp's effect on unknown
            // conversion), Reorder/PermuteCast legal
            let mut target = ConversionTarget::new();
            target.add_dynamic_op(ie::TRANSPOSE(), Box::new(|_, _, _| false));
            target.add_legal_op(ie::REORDER());
            target.add_legal_op(ie::PERMUTE_CAST());
            let mut driver = ConversionDriver::new(
                module,
                vec![TypeConverter::new(0, Box::new(|ty: &NdType| ty.clone()))],
            );
            driver
                .apply_partial_conversion(body, &target, vec![Box::new(TransposeOpConverter)])
                .map_err(|e| PassError {
                    pass: "IE.transpose-to-permute-cast",
                    message: e,
                })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{ElemType, MemoryKind, Shape};
    use crate::vpux::ir::{Attribute, OpBuilder, ValueId};

    fn f16(shape: Vec<i64>, order: DimsOrder) -> NdType {
        NdType::new(Shape(shape), order, ElemType::F16, MemoryKind::DDR)
    }

    fn build_func(ctx: &mut IrContext) -> crate::vpux::ir::BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    /// The transpose_op_utils.cpp:10-22 worked example: a
    /// 1x16x32x64 NCHW input transposed (d0,d3,d1,d2) — order [0,3,1,2]
    /// — has output [1,64,16,32] and deduced order NHWC.
    #[test]
    fn deduce_inverse_order_worked_example() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg = ctx.add_block_arg(body, f16(vec![1, 16, 32, 64], DimsOrder::NCHW));
        let mut b = OpBuilder::new(&mut ctx);
        let tr = b.create(
            OpName::new("IE", "Transpose"),
            vec![arg],
            vec![f16(vec![1, 64, 16, 32], DimsOrder::NCHW)],
            body,
        );
        b.ctx()
            .set_attr(tr, "order", Attribute::IntArray(vec![0, 3, 1, 2]));
        assert_eq!(deduce_inverse_order(&ctx, tr).unwrap(), DimsOrder::NHWC);
    }

    #[test]
    fn every_transpose_becomes_permute_cast_plus_reorder() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg = ctx.add_block_arg(body, f16(vec![1, 16, 32, 64], DimsOrder::NCHW));
        {
            let mut b = OpBuilder::new(&mut ctx);
            let tr = b.create(
                OpName::new("IE", "Transpose"),
                vec![arg],
                vec![f16(vec![1, 64, 16, 32], DimsOrder::NCHW)],
                body,
            );
            b.ctx()
                .set_attr(tr, "order", Attribute::IntArray(vec![0, 3, 1, 2]));
            let tv = b.ctx().op(tr).results[0];
            b.create(OpName::new("func", "return"), vec![tv], vec![], body);
        }
        TransposeToPermuteCastPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        assert_eq!(names, vec!["IE.PermuteCast", "IE.Reorder", "func.return",]);
        // the cast carries the deduced NHWC order, the reorder restores
        // the transpose's original NCHW output order
        assert_eq!(
            ctx.value(ctx.op(ops[0]).results[0]).ty.order,
            DimsOrder::NHWC
        );
        assert_eq!(
            ctx.value(ctx.op(ops[1]).results[0]).ty.order,
            DimsOrder::NCHW
        );
        assert_eq!(ctx.op(ops[1]).operands, vec![ctx.op(ops[0]).results[0]]);
        let ret_input: ValueId = ctx.op(ops[2]).operands[0];
        assert_eq!(ret_input, ctx.op(ops[1]).results[0]);
    }
}
