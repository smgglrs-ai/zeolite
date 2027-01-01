//! IE.adjust-mem-permute-around-op (member 240, MemPermutePositioning:16)
//! — `dialect/IE/transforms/passes/adjust_mem_permute_around_op.cpp`.
//!
//! THE SDPA MARSHALLING OWNER (the LFM prefill r17 bisect, zeolite #1):
//! the reference runs this pass at member 240 to convert the
//! move-permute-post-eltwise ShapeCast sandwich around the SDPA
//! mask_add into the keys-as-C eltwise+softmax form the DHW tiling
//! pins (lfm_pf_sdpa_eltwise/softmax [1,1152,32,16]). Probe-verified
//! on the reference compiler (r17-pf-240-adjmp.ir): the pass's AFTER
//! state presents `ShapeCast ×2 → IE.Add [1,1152,32,16] →
//! IE.SoftMax{axisInd=1}` where member 237's AFTER (and our walk's
//! frozen state) carry `IE.Add [1,32,16,1152] → ShapeCast →
//! PermuteCast → IE.SoftMax{axisInd=3}` — AdjustForSoftmax's rewrite
//! diagram verbatim.
//!
//! THE SCOPED GAPS — the reference's safeRunOnFunc (:1649-1677) also
//! registers AdjustForEltwise (:281-403, the interface-rooted
//! least-nontrivial-permute search), AdjustForTile (:513-571),
//! AdjustForConvert (:573-633), AdjustForConcat (:757-967),
//! AdjustConcatLayoutForMultiUser (:969-1194, arch/cluster-gated),
//! FusePermuteCastAroundEltwise (:1349-1387, Add + NPU50XX Multiply),
//! AdjustForDynamicDequantize (:1504+), AdjustForNCEEltwise (:1196+),
//! AdjustForNCEIdentityPool (:408+, AvgPool) and the MemPermute
//! canonicalization patterns. NOT translated in this round: only
//! AdjustForSoftmax has prefill-dump-proven fires (the SDPA band);
//! the rest stay loud — any band they own surfaces as a walk census
//! delta or a downstream stop, the same fail-closed discipline the
//! other scoped gaps carry.

use crate::vpux::dialect::ie;
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::DimsOrder;
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::propagate_mem_permute_through_softmax::{
    mem_permute_dst_order, mem_permute_mem_perm,
};
use crate::vpux::passes::{Pass, PassContext, PassError};

/// The mem_perm attr's print form ("[d0, d1, …]" over the permutation)
/// — the same string the sibling marshalling passes carry.
fn perm_attr_string(order: &DimsOrder) -> String {
    format!(
        "[{}]",
        order
            .to_permutation()
            .iter()
            .map(|d| d.0.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// The ops carrying the IE_EltwiseOp trait (ops_interfaces.td:347 —
/// "single output element depends only on single input element"), the
/// td-swept table over IE/ops/*.td.
const ELTWISE_OP_TRAIT_CARRIERS: &[&str] = &[
    "Abs",
    "Acosh",
    "Acos",
    "Add",
    "And",
    "Asinh",
    "Asin",
    "Atanh",
    "Atan",
    "BitwiseAnd",
    "BitwiseLeftShift",
    "BitwiseNot",
    "BitwiseOr",
    "BitwiseRightShift",
    "BitwiseXor",
    "Ceiling",
    "Clamp",
    "Convert",
    "Cosh",
    "Cos",
    "Dequantize",
    "Divide",
    "DynamicDequantize",
    "DynamicFakeQuantize",
    "Elu",
    "Equal",
    "ErfInv",
    "Erf",
    "Exp",
    "FakeConvert",
    "FakeQuantize",
    "FloorMod",
    "Floor",
    "Gelu",
    "GreaterEqual",
    "Greater",
    "HSigmoid",
    "HSwish",
    "IsFinite",
    "IsInf",
    "LeakyRelu",
    "LessEqual",
    "Less",
    "Log",
    "LogicalNot",
    "LogicalOr",
    "LogicalXor",
    "Maximum",
    "Minimum",
    "Mish",
    "Mod",
    "Multiply",
    "Negative",
    "NotEqual",
    "Power",
    "PRelu",
    "Quantize",
    "ReLU",
    "Round",
    "ScaleShift",
    "Select",
    "Selu",
    "Sigmoid",
    "Sign",
    "Sinh",
    "Sin",
    "SoftPlus",
    "SoftSign",
    "Sqrt",
    "SquaredDifference",
    "Subtract",
    "Swish",
    "Tanh",
    "Tan",
];

/// `eltwiseOp->hasTrait<IE::EltwiseOp>()` (:674).
fn has_eltwise_op_trait(name: &OpName) -> bool {
    name.dialect == "IE" && ELTWISE_OP_TRAIT_CARRIERS.contains(&name.op.as_str())
}

/// IE::broadcastEltwiseShape (the NUMPY elementwise broadcast the
/// eltwise return-type inference carries; identical shapes are the
/// dump-proven band form, the 1-or-equal dims the general NUMPY arm).
fn broadcast_eltwise_shape(a: &[i64], b: &[i64]) -> Option<Vec<i64>> {
    if a.len() != b.len() {
        return None;
    }
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            if x == y {
                Some(x)
            } else if x == 1 {
                Some(y)
            } else if y == 1 {
                Some(x)
            } else {
                None
            }
        })
        .collect()
}

/// The value's single user, or None — mlir's `hasOneUse` on the
/// defining op's result.
fn single_user(ctx: &IrContext, value: ValueId) -> Option<OpId> {
    let users = ctx.users(value);
    if users.len() != 1 {
        return None;
    }
    Some(users[0])
}

// ---------------------------------------------------------------------------
// AdjustForSoftmax (:639-735)
// ---------------------------------------------------------------------------

/// AdjustForSoftmax (:639-735): moves the PermuteCast after the
/// SoftMax when the softmax's producer chain is an eltwise (through an
/// optional single-use ShapeCast), giving the eltwise+softmax vertical
/// fusion form:
///
/// ```text
///    src1   src2              src1           src2
///      \    /                   \             /
///     Eltwise                 (ShapeCast) (ShapeCast)
///        |                        \       /
///    (ShapeCast)                   Eltwise
///        |                            |
///    PermuteCast        =>        SoftmaxOp
///        |                            |
///     SoftmaxOp                   PermuteCast
///        |                            |
///    AffineReshape               AffineReshape
/// ```
struct AdjustForSoftmax;

impl RewritePattern for AdjustForSoftmax {
    fn name(&self) -> &'static str {
        "AdjustForSoftmax"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/adjust_mem_permute_around_op.cpp:639-735"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(ie::SOFTMAX())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != ie::SOFTMAX() {
            return Ok(false);
        }
        // :653-656 — the operand's producer: a single-use PermuteCast
        let sm_input = rw.ctx.op(op).operands[0];
        let Some(pc) = rw.ctx.defining_op(sm_input) else {
            return Ok(false);
        };
        if rw.ctx.op(pc).name != ie::PERMUTE_CAST() {
            return Ok(false);
        }
        if single_user(rw.ctx, sm_input).is_none() {
            return Ok(false);
        }
        // :658-663 — the memshape must be consistent through the
        // permute (the pure view class)
        let pc_in = rw.ctx.op(pc).operands[0];
        if rw.ctx.value(pc_in).ty.mem_shape() != rw.ctx.value(sm_input).ty.mem_shape() {
            return Ok(false);
        }
        // :665-673 — the eltwise (through an optional single-use
        // ShapeCast)
        let Some(mut eltwise) = rw.ctx.defining_op(pc_in) else {
            return Ok(false);
        };
        let mut has_shape_cast_between = false;
        if rw.ctx.op(eltwise).name == OpName::new("IE", "ShapeCast")
            && single_user(rw.ctx, pc_in).is_some()
        {
            let sc_in = rw.ctx.op(eltwise).operands[0];
            eltwise = rw
                .ctx
                .defining_op(sc_in)
                .ok_or("ShapeCast without producer")?;
            has_shape_cast_between = true;
        }
        // :674-677 — the EltwiseOp trait + single use
        if !has_eltwise_op_trait(&rw.ctx.op(eltwise).name) {
            return Ok(false);
        }
        let eltwise_out = rw.ctx.op(eltwise).results[0];
        if single_user(rw.ctx, eltwise_out).is_none() {
            return Ok(false);
        }
        // :685-694 — the axis must be optimal in the softmax's own
        // order (the innermost memory dim) so the move keeps it
        // innermost after the swap
        let axis = ie::softmax_axis(rw.ctx, op);
        let sm_out = rw.ctx.op(op).results[0];
        let orig_perm = rw.ctx.value(sm_out).ty.order.to_permutation();
        let Some(orig_last) = orig_perm.last() else {
            return Ok(false);
        };
        if axis != orig_last.0 {
            return Ok(false);
        }
        // :697-703 — the new softmax axis: the eltwise's order,
        // innermost memory dim
        let eltwise_perm = rw.ctx.value(eltwise_out).ty.order.to_permutation();
        let Some(optimal_last) = eltwise_perm.last() else {
            return Ok(false);
        };
        let optimal_axis = optimal_last.0;

        // :705-715 — relocate the between ShapeCast to the eltwise's
        // inputs (one ShapeCast per operand, the eltwise re-typed)
        if has_shape_cast_between {
            let sc_op = single_user(rw.ctx, eltwise_out)
                .ok_or("AdjustForSoftmax: the eltwise user is not the ShapeCast")?;
            if rw.ctx.op(sc_op).name != OpName::new("IE", "ShapeCast") {
                return Err(format!(
                    "AdjustForSoftmax: unexpected op between eltwise and softmax at {:?}",
                    rw.ctx.op(op).loc
                ));
            }
            let sc_shape = rw
                .ctx
                .get_attr(sc_op, "shape")
                .and_then(|a| a.as_int_array())
                .map(|v| v.to_vec())
                .ok_or("AdjustForSoftmax: the ShapeCast carries no shape attr")?;
            let sc_loc = rw.ctx.op(sc_op).loc.clone().unwrap_or_default();
            let operands = rw.ctx.op(eltwise).operands.clone();
            for (i, input) in operands.iter().enumerate() {
                // ShapeCastOp::create — the output keeps the INPUT's
                // order (shape_cast.cpp:36-42)
                let in_ty = rw.ctx.value(*input).ty.clone();
                let mut out_ty = in_ty.clone();
                out_ty.shape = crate::vpux::ir::types::Shape(sc_shape.clone());
                let sc = rw.create_before(
                    eltwise,
                    OpName::new("IE", "ShapeCast"),
                    vec![*input],
                    vec![out_ty],
                );
                rw.ctx.op_mut(sc).loc = Some(sc_loc.clone());
                rw.ctx
                    .set_attr(sc, "shape", Attribute::IntArray(sc_shape.clone()));
                let sc_val = rw.ctx.op(sc).results[0];
                ie::set_operand(rw.ctx, eltwise, i, sc_val);
            }
            // vpux::inferReturnTypes — the NUMPY broadcast of the new
            // operand shapes in their (common) order
            let first_ty = rw.ctx.value(rw.ctx.op(eltwise).operands[0]).ty.clone();
            let second_ty = rw.ctx.value(rw.ctx.op(eltwise).operands[1]).ty.clone();
            let bc = broadcast_eltwise_shape(first_ty.shape.raw(), second_ty.shape.raw())
                .ok_or_else(|| {
                    format!(
                        "AdjustForSoftmax: incompatible eltwise shapes {:?} vs {:?} at {:?}",
                        first_ty.shape.raw(),
                        second_ty.shape.raw(),
                        rw.ctx.op(op).loc
                    )
                })?;
            let mut out_ty = first_ty;
            out_ty.shape = crate::vpux::ir::types::Shape(bc);
            rw.ctx.values[eltwise_out.0 as usize].ty = out_ty;
        }

        // :717-720 — the new SoftMax on the eltwise's output (the old
        // softmax's attrs ride: dst_elem_type + mask awareness; the
        // pad_size stays null as the reference's create leaves it)
        let new_sm_ty = rw.ctx.value(eltwise_out).ty.clone();
        let sm_loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
        let new_sm = crate::vpux::ir::create_op_at(
            rw.ctx,
            ie::SOFTMAX(),
            vec![eltwise_out],
            vec![new_sm_ty],
            Some(sm_loc),
            crate::vpux::ir::InsertPos::After(eltwise),
        );
        rw.ctx.set_attr(
            new_sm,
            "axis",
            Attribute::Int {
                value: optimal_axis,
                width: 64,
            },
        );
        for attr in ["dst_elem_type", "mask_aware", "maskAware"] {
            if let Some(a) = rw.ctx.get_attr(op, attr).cloned() {
                rw.ctx.set_attr(new_sm, attr, a);
            }
        }
        let new_sm_val = rw.ctx.op(new_sm).results[0];

        // :721-722 — the new PermuteCast after the softmax, carrying
        // the old PermuteCast's dst_order + mem_perm
        let dst_order = mem_permute_dst_order(rw.ctx, pc).ok_or("PermuteCast without dst_order")?;
        let mem_perm = mem_permute_mem_perm(rw.ctx, pc).ok_or("PermuteCast without mem_perm")?;
        let pc_loc = rw.ctx.op(pc).loc.clone().unwrap_or_default();
        let new_pc = {
            let in_ty = rw.ctx.value(new_sm_val).ty.clone();
            let out_mem: Vec<i64> = (0..in_ty.mem_shape().len())
                .map(|i| in_ty.mem_shape()[mem_perm.dim_at(i).map(|d| d.0 as usize).unwrap_or(i)])
                .collect();
            let out_shape = dst_order.to_logical_order(&out_mem);
            let mut out_ty = in_ty;
            out_ty.shape = out_shape;
            out_ty.order = dst_order;
            let new = crate::vpux::ir::create_op_at(
                rw.ctx,
                ie::PERMUTE_CAST(),
                vec![new_sm_val],
                vec![out_ty],
                Some(pc_loc),
                crate::vpux::ir::InsertPos::After(new_sm),
            );
            rw.ctx.set_attr(
                new,
                "dst_order",
                Attribute::Opaque(ie::order_attr_str(&dst_order)),
            );
            rw.ctx.set_attr(
                new,
                "mem_perm",
                Attribute::Opaque(perm_attr_string(&mem_perm)),
            );
            new
        };
        let new_pc_val = rw.ctx.op(new_pc).results[0];

        // :724 — replaceOp(origOp, newPermuteCast); the dead
        // between-chain (the old PermuteCast + ShapeCast) falls to the
        // driver's dead-op sweep, mlir's greedy driver equivalent
        rw.replace_op(op, &[new_pc_val]);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// The pass
// ---------------------------------------------------------------------------

pub struct AdjustMemPermuteAroundOpPass;

impl Pass for AdjustMemPermuteAroundOpPass {
    fn name(&self) -> &'static str {
        "IE.adjust-mem-permute-around-op"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/adjust_mem_permute_around_op.cpp:1649-1677"
    }
    fn run(&mut self, module: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            // :1653-1672 — the registered pattern set; this round
            // carries AdjustForSoftmax (the dump-proven SDPA band
            // owner), the other families stay the loud scoped gaps the
            // module doc records
            let mut set = PatternSet::new();
            set.add(Box::new(AdjustForSoftmax));
            // :1673-1676 — applyPatternsGreedily with maxIterations x10
            drivers::apply_patterns_greedily_fold_interleaved(module, body, set, 10).map_err(
                |e| PassError {
                    pass: "IE.adjust-mem-permute-around-op",
                    message: e,
                },
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::OpBuilder;

    fn f16(shape: Vec<i64>, order: DimsOrder) -> NdType {
        NdType::new(Shape(shape), order, ElemType::F16, MemoryKind::DDR)
    }

    fn build_func(ctx: &mut IrContext) -> crate::vpux::ir::BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    fn mk(
        b: &mut OpBuilder,
        body: crate::vpux::ir::BlockId,
        name: &str,
        inputs: Vec<ValueId>,
        out_ty: NdType,
        loc: &str,
    ) -> OpId {
        let op = b.create(OpName::new("IE", name), inputs, vec![out_ty], body);
        b.ctx().op_mut(op).loc = Some(loc.into());
        op
    }

    fn set(b: &mut OpBuilder, op: OpId, key: &str, attr: Attribute) {
        b.ctx().set_attr(op, key, attr);
    }

    /// The mask_add sandwich at member 240's input (the CSE'd
    /// move-permute-post-eltwise product): Add → ShapeCast →
    /// PermuteCast → SoftMax{axis=3}.
    fn build_sandwich(
        ctx: &mut IrContext,
        pc_out_ty: NdType,
        softmax_axis: i64,
    ) -> (crate::vpux::ir::BlockId, OpId) {
        let body = build_func(ctx);
        let a1 = ctx.add_block_arg(body, f16(vec![1, 32, 16, 1152], DimsOrder::NHWC));
        let a2 = ctx.add_block_arg(body, f16(vec![1, 32, 16, 1152], DimsOrder::NHWC));
        let mut b = OpBuilder::new(ctx);
        let add = mk(
            &mut b,
            body,
            "Add",
            vec![a1, a2],
            f16(vec![1, 32, 16, 1152], DimsOrder::NHWC),
            "mask_add.as_add",
        );
        let add_val = b.ctx().op(add).results[0];
        // the between ShapeCast: [1,32,16,1152] NHWC -> [1,1152,32,16]
        // NHWC (the forward view)
        let sc = mk(
            &mut b,
            body,
            "ShapeCast",
            vec![add_val],
            f16(vec![1, 1152, 32, 16], DimsOrder::NHWC),
            "mask_add.as_add",
        );
        set(
            &mut b,
            sc,
            "shape",
            Attribute::IntArray(vec![1, 1152, 32, 16]),
        );
        let sc_val = b.ctx().op(sc).results[0];
        // the view PermuteCast: [1,1152,32,16] NHWC -> [1,32,16,1152]
        // NCHW, mem_perm identity
        let pc = mk(
            &mut b,
            body,
            "PermuteCast",
            vec![sc_val],
            pc_out_ty.clone(),
            "mask_add.as_add",
        );
        set(&mut b, pc, "dst_order", Attribute::Opaque("NCHW".into()));
        set(
            &mut b,
            pc,
            "mem_perm",
            Attribute::Opaque("[0, 1, 2, 3]".into()),
        );
        let pc_val = b.ctx().op(pc).results[0];
        let sm = mk(
            &mut b,
            body,
            "SoftMax",
            vec![pc_val],
            pc_out_ty.clone(),
            "attention_full.softmax",
        );
        set(
            &mut b,
            sm,
            "axis",
            Attribute::Int {
                value: softmax_axis,
                width: 64,
            },
        );
        let sm_val = b.ctx().op(sm).results[0];
        b.create(OpName::new("func", "return"), vec![sm_val], vec![], body);
        (body, sm)
    }

    /// :639-735 — the sandwich converts to the keys-as-C form: the
    /// between ShapeCast propagates to the Add's inputs, the Add
    /// re-types [1,1152,32,16] NHWC, the SoftMax moves onto the Add
    /// with axisInd=1, the PermuteCast lands after the softmax.
    #[test]
    fn adjust_for_softmax_converts_the_sandwich() {
        let mut ctx = IrContext::default();
        let (body, _sm) = build_sandwich(&mut ctx, f16(vec![1, 32, 16, 1152], DimsOrder::NCHW), 3);
        AdjustMemPermuteAroundOpPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let find = |n: &str| -> Vec<OpId> {
            ops.iter()
                .copied()
                .filter(|&o| ctx.op(o).name.op == n)
                .collect()
        };
        // the Add: re-typed [1,1152,32,16] NHWC, both operands
        // ShapeCast-wrapped into the same form
        let adds = find("Add");
        assert_eq!(adds.len(), 1);
        let add_out = ctx.op(adds[0]).results[0];
        assert_eq!(
            ctx.value(add_out).ty.shape.raw().to_vec(),
            vec![1, 1152, 32, 16]
        );
        assert_eq!(ctx.value(add_out).ty.order, DimsOrder::NHWC);
        for &o in &ctx.op(adds[0]).operands.clone() {
            let def = ctx.defining_op(o).expect("shaped operand");
            assert_eq!(ctx.op(def).name.op, "ShapeCast");
            assert_eq!(ctx.value(o).ty.shape.raw().to_vec(), vec![1, 1152, 32, 16]);
            assert_eq!(ctx.value(o).ty.order, DimsOrder::NHWC);
        }
        // the SoftMax: on the Add's result, axisInd=1, the same
        // [1,1152,32,16] NHWC form
        let sms = find("SoftMax");
        assert_eq!(sms.len(), 1);
        assert_eq!(ctx.op(sms[0]).operands[0], add_out);
        let axis = ctx
            .get_attr(sms[0], "axis")
            .and_then(|a| a.as_int())
            .unwrap();
        assert_eq!(axis, 1);
        assert_eq!(
            ctx.value(ctx.op(sms[0]).results[0]).ty.shape.raw().to_vec(),
            vec![1, 1152, 32, 16]
        );
        // the PermuteCast: after the softmax, [1,32,16,1152] NCHW
        let pcs = find("PermuteCast");
        assert_eq!(pcs.len(), 1);
        assert_eq!(ctx.op(pcs[0]).operands[0], ctx.op(sms[0]).results[0]);
        assert_eq!(
            ctx.value(ctx.op(pcs[0]).results[0]).ty.shape.raw().to_vec(),
            vec![1, 32, 16, 1152]
        );
        assert_eq!(
            ctx.value(ctx.op(pcs[0]).results[0]).ty.order,
            DimsOrder::NCHW
        );
        // the return reads the new PermuteCast; the dead old chain is
        // swept (one ShapeCast pair on the inputs only — the old
        // between-chain's two ops are gone)
        assert_eq!(find("ShapeCast").len(), 2);
        let ret = *ops
            .iter()
            .find(|&&o| ctx.op(o).name.op == "return")
            .unwrap();
        assert_eq!(ctx.op(ret).operands[0], ctx.op(pcs[0]).results[0]);
    }

    /// :653-656 — a softmax whose producer is not a single-use
    /// PermuteCast declines (here: the producer is a plain arg).
    #[test]
    fn declines_without_permute_cast_producer() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg = ctx.add_block_arg(body, f16(vec![1, 32, 16, 1152], DimsOrder::NCHW));
        let mut b = OpBuilder::new(&mut ctx);
        let sm = mk(
            &mut b,
            body,
            "SoftMax",
            vec![arg],
            f16(vec![1, 32, 16, 1152], DimsOrder::NCHW),
            "sm0",
        );
        set(
            &mut b,
            sm,
            "axis",
            Attribute::Int {
                value: 3,
                width: 64,
            },
        );
        let sm_val = b.ctx().op(sm).results[0];
        b.create(OpName::new("func", "return"), vec![sm_val], vec![], body);
        AdjustMemPermuteAroundOpPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        assert_eq!(
            ops.iter()
                .filter(|&&o| ctx.op(o).name.op == "ShapeCast")
                .count(),
            0
        );
    }

    /// :658-663 — a memshape-inconsistent PermuteCast (a real data
    /// movement, not the pure view) declines.
    #[test]
    fn declines_on_memshape_inconsistent_permute_cast() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let a1 = ctx.add_block_arg(body, f16(vec![1, 32, 16, 1152], DimsOrder::NHWC));
        let a2 = ctx.add_block_arg(body, f16(vec![1, 32, 16, 1152], DimsOrder::NHWC));
        let mut b = OpBuilder::new(&mut ctx);
        let add = mk(
            &mut b,
            body,
            "Add",
            vec![a1, a2],
            f16(vec![1, 32, 16, 1152], DimsOrder::NHWC),
            "mask_add.as_add",
        );
        let add_val = b.ctx().op(add).results[0];
        // a NON-view PermuteCast: mem_perm [0, 3, 1, 2] moves data —
        // the memshapes differ through it
        let pc = mk(
            &mut b,
            body,
            "PermuteCast",
            vec![add_val],
            f16(vec![1, 1152, 32, 16], DimsOrder::NCHW),
            "pc0",
        );
        set(&mut b, pc, "dst_order", Attribute::Opaque("NCHW".into()));
        set(
            &mut b,
            pc,
            "mem_perm",
            Attribute::Opaque("[0, 3, 1, 2]".into()),
        );
        let pc_val = b.ctx().op(pc).results[0];
        let sm = mk(
            &mut b,
            body,
            "SoftMax",
            vec![pc_val],
            f16(vec![1, 1152, 32, 16], DimsOrder::NCHW),
            "sm0",
        );
        set(
            &mut b,
            sm,
            "axis",
            Attribute::Int {
                value: 1,
                width: 64,
            },
        );
        let sm_val = b.ctx().op(sm).results[0];
        b.create(OpName::new("func", "return"), vec![sm_val], vec![], body);
        AdjustMemPermuteAroundOpPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        // untouched: the Add keeps its arg operands, no ShapeCasts
        assert_eq!(
            ops.iter()
                .filter(|&&o| ctx.op(o).name.op == "ShapeCast")
                .count(),
            0
        );
        assert_eq!(
            ctx.op(*ops.iter().find(|&&o| ctx.op(o).name.op == "Add").unwrap())
                .operands
                .len(),
            2
        );
    }

    /// :685-694 — a softmax whose axis is not the innermost dim of its
    /// own order declines (the move would regress the axis).
    #[test]
    fn declines_on_non_optimal_axis() {
        let mut ctx = IrContext::default();
        let (_body, _sm) = build_sandwich(
            &mut ctx,
            f16(vec![1, 32, 16, 1152], DimsOrder::NCHW),
            2, // axis=2 over NCHW: W is not innermost
        );
        let before = ctx.walk_block(_body).len();
        AdjustMemPermuteAroundOpPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let after = ctx.walk_block(_body).len();
        assert_eq!(before, after, "the non-optimal-axis form must not rewrite");
    }
}
