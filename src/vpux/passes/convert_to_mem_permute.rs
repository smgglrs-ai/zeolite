//! IE.convert-to-mem-permute — convert_to_mem_permute.cpp (140 l): the
//! partial conversion making IE.ReorderOp and IE.TransposeOp ILLEGAL and
//! rewriting every one into an IE.MemPermuteOp (:113-136). Runs at the
//! head of buildMemPermutePositioningPipeline (IE/transforms/
//! pipelines.cpp:310), called from
//! buildOptimizeMemPermuteAndActivationChannelsExpandPipeline (:265) —
//! the NPU40XX DefaultHW position right after AdjustLayout
//! (NPU40XX/pipelines.cpp:263-264).
//!
//! This is the pass that eliminates the leftover reorders the
//! optimize-reorders family leaves on the corpus (the NHCW→NCHW
//! matmul-feeding pair-reorders and the residual-Add reorder_outs) —
//! the wave-5 blocker's actual reference resolution.

use crate::vpux::dialect::ie;
use crate::vpux::ir::types::NdType;
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName};
use crate::vpux::passes::conversion::{ConversionDriver, ConversionPattern, ConversionTarget};
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

/// createMemPermuteOp — the shared builder (MemPermuteOp::create: same
/// input, the dst_order + mem_perm attrs, the same result type — the op
/// is a pure reinterpretation of the reorder/transpose semantics).
fn create_mem_permute(
    rw: &mut ConversionDriver,
    op: OpId,
    input: crate::vpux::ir::ValueId,
    dst_order_str: String,
    mem_perm_str: String,
) -> Result<OpId, String> {
    let out_ty: NdType = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
    let loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
    let new = rw.create_before(
        op,
        OpName::new("IE", "MemPermute"),
        vec![input],
        vec![out_ty],
    );
    rw.ctx.op_mut(new).loc = Some(loc);
    rw.ctx
        .set_attr(new, "dst_order", Attribute::Opaque(dst_order_str));
    rw.ctx
        .set_attr(new, "mem_perm", Attribute::Opaque(mem_perm_str));
    Ok(new)
}

/// convert_to_mem_permute.cpp:88-99 `ReorderOpConverter`.
struct ReorderOpConverter;

impl ConversionPattern for ReorderOpConverter {
    fn name(&self) -> &'static str {
        "ConvertToMemPermutePass::ReorderOpConverter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_to_mem_permute.cpp:42-99"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(ie::REORDER())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut ConversionDriver) -> Result<bool, String> {
        if rw.ctx.op(op).name != ie::REORDER() {
            return Ok(false);
        }
        let input = rw.remapped_operands(op)?[0];
        let in_order = rw.ctx.value(input).ty.order;
        let out_order = rw.ctx.value(rw.ctx.op(op).results[0]).ty.order;
        // getPermutationFromOrders(inOrder, outOrder)
        let mem_perm = ie::get_permutation_from_orders(&in_order, &out_order);
        let new = create_mem_permute(
            rw,
            op,
            input,
            ie::order_attr_str(&out_order),
            format!(
                "[{}]",
                mem_perm
                    .iter()
                    .map(|p| p.to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        )?;
        let res = rw.ctx.op(new).results[0];
        rw.replace_op(op, &[res]);
        Ok(true)
    }
}

/// convert_to_mem_permute.cpp:101-119 `TransposeOpConverter`.
struct TransposeOpConverter;

impl ConversionPattern for TransposeOpConverter {
    fn name(&self) -> &'static str {
        "ConvertToMemPermutePass::TransposeOpConverter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_to_mem_permute.cpp:52-66, 101-119"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(ie::TRANSPOSE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut ConversionDriver) -> Result<bool, String> {
        if rw.ctx.op(op).name != ie::TRANSPOSE() {
            return Ok(false);
        }
        // VPUX_THROW_UNLESS(order_value present) — the attr-form order
        let order = ie::transpose_get_order(rw.ctx, op)?;
        let input = rw.remapped_operands(op)?[0];
        let output_order = rw.ctx.value(rw.ctx.op(op).results[0]).ty.order;
        let input_order = rw.ctx.value(input).ty.order;
        // memPerm = inPerm.compose(order)
        let mem_perm = ie::get_permutation_from_orders(&input_order, &order_to(&order));
        let new = create_mem_permute(
            rw,
            op,
            input,
            ie::order_attr_str(&output_order),
            format!(
                "[{}]",
                mem_perm
                    .iter()
                    .map(|p| p.to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        )?;
        let res = rw.ctx.op(new).results[0];
        rw.replace_op(op, &[res]);
        Ok(true)
    }
}

/// The Transpose `order_value` AffineMap read as the permutation whose
/// memory positions carry the input dims (inPerm.compose(order) — the
/// composed map on this substrate is the dim permutation array).
fn order_to(order: &[i64]) -> crate::vpux::ir::types::DimsOrder {
    let dims: Vec<crate::vpux::ir::types::Dim> = order
        .iter()
        .map(|&n| crate::vpux::ir::types::Dim(n))
        .collect();
    crate::vpux::ir::types::DimsOrder::from_permutation(&dims)
        .unwrap_or_else(|_| crate::vpux::ir::types::DimsOrder::from_num_dims(order.len()))
}

pub struct ConvertToMemPermutePass;

impl Pass for ConvertToMemPermutePass {
    fn name(&self) -> &'static str {
        "IE.convert-to-mem-permute"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_to_mem_permute.cpp:122-136 (safeRunOnFunc)"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            // :122-130 — the conversion target
            let mut target = ConversionTarget::new();
            // addIllegalOp<TransposeOp/ReorderOp> — the always-false
            // dynamic-op entry (the substrate's illegal-op form)
            target.add_dynamic_op(ie::TRANSPOSE(), Box::new(|_, _, _| false));
            target.add_dynamic_op(ie::REORDER(), Box::new(|_, _, _| false));
            target.add_legal_op(OpName::new("IE", "MemPermute"));
            let patterns: Vec<Box<dyn ConversionPattern>> =
                vec![Box::new(TransposeOpConverter), Box::new(ReorderOpConverter)];
            let mut driver = ConversionDriver::new(
                module,
                vec![crate::vpux::passes::conversion::TypeConverter::new(
                    0,
                    Box::new(|ty: &NdType| ty.clone()),
                )],
            );
            driver
                .apply_partial_conversion(body, &target, patterns)
                .map_err(|e| PassError {
                    pass: "IE.convert-to-mem-permute",
                    message: e,
                })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, Shape};
    use crate::vpux::ir::{OpBuilder, ValueId};

    fn f16(shape: Vec<i64>, order: DimsOrder) -> NdType {
        NdType::new(Shape(shape), order, ElemType::F16, MemoryKind::DDR)
    }

    /// :88-99 — every Reorder becomes a MemPermute carrying the
    /// composed mem_perm.
    #[test]
    fn reorder_becomes_mem_permute() {
        let mut ctx = IrContext::default();
        let body = {
            let mb = ctx.module_block();
            let mut b = OpBuilder::new(&mut ctx);
            let (f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            let _ = f;
            body
        };
        let arg: ValueId = {
            let mut b = OpBuilder::new(&mut ctx);
            let arg = b
                .ctx()
                .add_block_arg(body, f16(vec![1, 16, 8, 8], DimsOrder::NCHW));
            let r = b.create(
                ie::REORDER(),
                vec![arg],
                vec![f16(vec![1, 16, 8, 8], DimsOrder::NHWC)],
                body,
            );
            b.ctx().op_mut(r).loc = Some("r".into());
            let rv = b.ctx().op(r).results[0];
            b.create(OpName::new("func", "return"), vec![rv], vec![], body);
            arg
        };
        ConvertToMemPermutePass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        assert_eq!(names, vec!["IE.MemPermute", "func.return"]);
        let mp = ops[0];
        assert_eq!(ctx.op(mp).operands, vec![arg]);
        assert_eq!(
            ctx.get_attr(mp, "dst_order"),
            Some(&Attribute::Opaque("NHWC".to_string()))
        );
        // getPermutationFromOrders(NCHW, NHWC) = [0, 2, 3, 1]
        assert_eq!(
            ctx.get_attr(mp, "mem_perm"),
            Some(&Attribute::Opaque("[0, 2, 3, 1]".to_string()))
        );
    }
}
