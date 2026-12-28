//! IE.optimize-reduce-ops-with-mem-permute —
//! optimize_reduce_ops_with_mem_permute.cpp (190 l):
//! `InsertMemPermuteBeforeAndAfterReduceOp` — if a SW reduce's axis is
//! NOT on the innermost memory dimension, the SW.Kernel is inefficient,
//! so the pass wraps the reduce in a MemPermute pair that moves the axis
//! to the innermost mem dim and restores the original order after
//! (optimize_reduce_ops_with_mem_permute.cpp:37-60). MemPermutePositioning
//! member 4 (IE/transforms/pipelines.cpp:313), called from
//! buildOptimizeMemPermuteAndActivationChannelsExpandPipeline (:265) —
//! the NPU40XX DefaultHW position right after
//! propagate-mem-permute-through-softmax.
//!
//! THE MILE-19 CLOSER — this member owns the last IE-exit PermuteCast.
//! The pazp fix-chain's ReduceSum (axes=[1] keep_dims over the
//! default-ordered [1,1536,1,1] AR) is SW (the NCE arm declines at
//! REDUCE_SUPPORTED false) with its channel axis at mem pos 1 of 4, so
//! the pattern fires: MemPermute(AR -> NHWC) before the reduce,
//! MemPermute(reduce -> default) after. The input MemPermute is later
//! CSE-merged with the conv's own AR->NHWC cast (the shared PC_11590)
//! and the output one becomes the reduce->default PC_11592 — the exact
//! exit-dump tail (probe-ds19-adjlay-before/-after + probe-ds19-mpe-
//! before pin the reference's chain at every boundary; the BEFORE-state
//! at member 207 is the MemPermute pair this pass creates).

use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{Dim, DimsOrder, NdType};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers::collect_ops_and_apply_patterns;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::propagate_mem_permute_through_softmax::mem_permute_result_type;
use crate::vpux::passes::{Pass, PassContext, PassError};

fn convert_name() -> OpName {
    OpName::new("IE", "Convert")
}

fn mem_permute_name() -> OpName {
    OpName::new("IE", "MemPermute")
}

/// nce_reduce_utils.cpp:13-27 `isNCEReduceSupported` — the ReduceMean/
/// ReduceSum arm: axes must be the single channel dimension (C = 1).
fn is_nce_reduce_supported(axes: &[i64]) -> bool {
    axes.len() == 1 && axes[0] == 1
}

/// config::isReduceOpSupportedOnNCE (config_option_utils.cpp:61-63) —
/// reads the REDUCE_SUPPORTED constraint, whose backing option
/// `enableIsReduceSupported` defaults FALSE
/// (dialect/VPU/transforms/passes.hpp:296-299); only NPU50XX/60XX
/// overwrite it (both to false — NPU50XX/dialect_pipeline_strategy.cpp:93,
/// NPU60XX:74), and SetTargetIndependentPassOptions
/// (set_target_independent_pass_options.cpp:50) is the sole writer. The
/// NPU40XX DefaultHW pipeline compiles with it FALSE — the config-dialect
/// substrate records the constant (the same citation
/// layout_info.rs::nce::is_supported carries for the layout walk).
fn is_reduce_op_supported_on_nce() -> bool {
    false
}

/// IE::arch37xx::ChannelAxisReductionWithDPUParentChecker::
/// isChannelAxisReductionWithDPUParent
/// (NPU37XX/dialect/IE/impl/channel_axis_reduction_with_dpu_parent_checker.cpp:13-16)
/// — the constant-false body. NPU40XX reuses the arch37xx checker (the
/// IE strategy factory wires it; no NPU40XX-specific checker exists), so
/// the DPU-parent preservation gate never blocks on this pipeline.
fn is_channel_axis_reduction_with_dpu_parent() -> bool {
    false
}

/// utils/permute_utils.cpp:145-153 `applyPermutation(srcOrder, dstOrder)`:
/// result[i] = srcOrder.dimAt(dstOrder.toPermutation()[i]).
fn apply_permutation(src: &DimsOrder, dst: &DimsOrder) -> Result<DimsOrder, String> {
    let mut result = Vec::new();
    for &p in dst.to_permutation().iter() {
        result.push(src.dim_at(p.0 as usize)?);
    }
    DimsOrder::from_permutation(&result)
}

/// `calculateOptimalOrderMapForReduce` (:78-90): the order that moves the
/// reduce axis's memory position to the innermost slot — permVec is every
/// other mem position in order, then the axis's; the permutation map read
/// as a DimsOrder and applied to the original order.
fn calculate_optimal_order_map_for_reduce(
    orig_order: &DimsOrder,
    reduce_axis: i64,
) -> Result<DimsOrder, String> {
    let size = orig_order.num_dims();
    let mem_dim_ind = orig_order.to_mem_dim(Dim(reduce_axis))?.0;
    let mut perm_vec: Vec<Dim> = Vec::new();
    for i in 0..size {
        if i as i64 != mem_dim_ind {
            perm_vec.push(Dim(i as i64));
        }
    }
    perm_vec.push(Dim(mem_dim_ind));
    let perm_order = DimsOrder::from_permutation(&perm_vec)?;
    apply_permutation(orig_order, &perm_order)
}

/// `mlir::inversePermutation` over the mem-perm permutation array.
fn inverse_permutation(perm: &[i64]) -> Vec<i64> {
    let mut inv = vec![0i64; perm.len()];
    for (i, &p) in perm.iter().enumerate() {
        inv[p as usize] = i as i64;
    }
    inv
}

fn perm_attr_str(perm: &[i64]) -> String {
    format!(
        "[{}]",
        perm.iter()
            .map(|p| p.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    )
}

fn axes_value_of(ctx: &IrContext, op: OpId) -> Vec<i64> {
    ctx.get_attr(op, "axes_value")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default()
}

fn result_of(ctx: &IrContext, op: OpId) -> ValueId {
    ctx.op(op).results[0]
}

/// `inferReduceSumOutputType` semantics over the remapped axis
/// (IE/utils/reduce_infer.cpp `inferReduceReturnTypeComponents`,
/// keep_dims form): the reduced dim collapses to 1, the others pass
/// through; `changeDimsOrder(newReduceOp, optimalDstOrder)` then stamps
/// the optimal order on the result.
fn new_reduce_out_ty(in_ty: &NdType, axis: i64, optimal: &DimsOrder) -> Result<NdType, String> {
    let mut shape = in_ty.shape.raw().to_vec();
    let ax = axis as usize;
    if ax >= shape.len() {
        return Err(format!("reduce axis {axis} out of range for {shape:?}"));
    }
    shape[ax] = 1;
    Ok(NdType::new(
        crate::vpux::ir::types::Shape(shape),
        *optimal,
        in_ty.elem_type,
        in_ty.mem_kind,
    ))
}

/// createOrFold<IE::MemPermuteOp>(loc, input, dstOrderMap, permMap) —
/// the attr form the wave-6 MemPermute readers parse back (dst_order the
/// canonical name / permutation print, mem_perm the permutation array).
fn create_mem_permute(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    input: ValueId,
    dst_order: &DimsOrder,
    mem_perm: &[i64],
) -> Result<OpId, String> {
    let in_ty = rw.ctx.value(input).ty.clone();
    let mem_perm_order =
        DimsOrder::from_permutation(&mem_perm.iter().map(|&n| Dim(n)).collect::<Vec<_>>())?;
    let out_ty = mem_permute_result_type(&in_ty, dst_order, &mem_perm_order);
    let op = rw.create_before(anchor, mem_permute_name(), vec![input], vec![out_ty]);
    rw.ctx.op_mut(op).loc = Some(loc.to_string());
    rw.ctx.set_attr(
        op,
        "dst_order",
        Attribute::Opaque(crate::vpux::dialect::ie::order_attr_str(dst_order)),
    );
    rw.ctx
        .set_attr(op, "mem_perm", Attribute::Opaque(perm_attr_str(mem_perm)));
    Ok(op)
}

/// `InsertMemPermuteBeforeAndAfterReduceOp<ConcreteOp>`
/// (optimize_reduce_ops_with_mem_permute.cpp:46-157) — the four
/// registrations at :165-168 (ReduceSum/ReduceMean/ReduceMin/ReduceMax);
/// the substrate carries one pattern instance per op name.
struct InsertMemPermuteBeforeAndAfterReduceOp {
    op_name: OpName,
}

impl RewritePattern for InsertMemPermuteBeforeAndAfterReduceOp {
    fn name(&self) -> &'static str {
        "OptimizeReduceOpsWithMemPermutePass::InsertMemPermuteBeforeAndAfterReduceOp"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/optimize_reduce_ops_with_mem_permute.cpp:46-157"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(self.op_name.clone())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != self.op_name {
            return Ok(false);
        }
        // the read-only gate + plan section — one immutable context
        // borrow, every output owned
        let (
            input,
            in_order,
            optimal,
            mem_perm,
            out_mem_perm,
            optimal_axis,
            orig_loc,
            keep_dims_attr,
            input_convert,
            output_convert,
            reduce_single_use,
        ) = {
            let ctx = &*rw.ctx;
            // :100-102 — the NCE-declined reduce (REDUCE_SUPPORTED false
            // on the NPU40XX DefaultHW pipeline; isNCEReduceSupported
            // itself accepts axes=[C])
            let axes = axes_value_of(ctx, op);
            if is_reduce_op_supported_on_nce() && is_nce_reduce_supported(&axes) {
                return Ok(false);
            }
            // :108-111 — the arch37xx DPU-parent checker (constant false)
            if is_channel_axis_reduction_with_dpu_parent() {
                return Ok(false);
            }
            // :112-114 — only single-axis reduces
            if axes.len() != 1 {
                return Ok(false);
            }
            let reduce_axis = axes[0];

            // :116-119 — isReduceAxisOnInnerMostMemDim
            let input = ctx.op(op).operands[0];
            let in_ty = ctx.value(input).ty.clone();
            let in_order = in_ty.order;
            let rank = in_ty.shape.rank();
            if in_order.to_mem_dim(Dim(reduce_axis))?.0 as usize == rank - 1 {
                return Ok(false);
            }

            // :121-128 — at most one non-MemPermute user
            let out = ctx.op(op).results[0];
            let users = ctx.users(out);
            let non_mem_permute_users: Vec<OpId> = users
                .iter()
                .copied()
                .filter(|&u| ctx.op(u).name != mem_permute_name())
                .collect();
            if non_mem_permute_users.len() > 1 {
                return Ok(false);
            }

            // :130-133 — the optimal order + the input mem-perm
            let optimal = calculate_optimal_order_map_for_reduce(&in_order, reduce_axis)?;
            let mem_perm =
                crate::vpux::dialect::ie::get_permutation_from_orders(&in_order, &optimal);
            // :168-172 — the output map restores the ORIGINAL input
            // order (inversePermutation of the input map)
            let out_mem_perm = inverse_permutation(&mem_perm);
            // :159-163 — the remapped axis: the dim at the innermost mem
            // position of the optimal order
            let optimal_axis = optimal
                .to_dim(crate::vpux::ir::types::MemDim(
                    optimal.num_dims() as i64 - 1,
                ))?
                .0;

            // :135-157 — the input-Convert arm facts: a single-use
            // widening Convert moves the MemPermute before it
            let input_convert = ctx
                .defining_op(input)
                .filter(|&c| ctx.op(c).name == convert_name())
                .filter(|&c| ctx.users(result_of(ctx, c)).len() == 1)
                .filter(|&c| {
                    let conv_in = ctx.op(c).operands[0];
                    ctx.value(conv_in).ty.elem_type.bit_width()
                        < ctx.value(result_of(ctx, c)).ty.elem_type.bit_width()
                })
                .map(|c| {
                    (
                        c,
                        ctx.op(c).operands[0],
                        ctx.value(result_of(ctx, c)).ty.elem_type,
                        ctx.op(c).loc.clone().unwrap_or_default(),
                    )
                });

            // :174-181 — the output-Convert arm facts: the sole
            // non-MemPermute user being a single-use narrowing Convert
            let output_convert = if non_mem_permute_users.len() == 1 {
                let u = non_mem_permute_users[0];
                let is_convert = ctx.op(u).name == convert_name();
                let single_use = ctx.users(result_of(ctx, u)).len() == 1;
                let narrows = ctx.value(result_of(ctx, u)).ty.elem_type.bit_width()
                    < ctx.value(out).ty.elem_type.bit_width();
                if is_convert && single_use && narrows {
                    Some((
                        u,
                        ctx.value(result_of(ctx, u)).ty.elem_type,
                        ctx.op(u).loc.clone().unwrap_or_default(),
                    ))
                } else {
                    None
                }
            } else {
                None
            };

            (
                input,
                in_order,
                optimal,
                mem_perm,
                out_mem_perm,
                optimal_axis,
                ctx.op(op).loc.clone().unwrap_or_default(),
                ctx.get_attr(op, "keep_dims").cloned(),
                input_convert,
                output_convert,
                users.len() == 1,
            )
        };

        if keep_dims_attr.is_none() {
            // changeDimsOrder stamps the input-ranked order on the
            // result — the !keepDims form would mis-rank it; no corpus
            // reduce reaches this arm (the pazp chain is keep_dims),
            // recorded loud gap
            return Err("OptimizeReduceOpsWithMemPermute: the !keep_dims arm \
                 (changeDimsOrder over a rank-reduced result) is not \
                 translated — no corpus reduce carries it"
                .into());
        }

        // :135-157 — the input MemPermute (+ the Convert-bypass arm)
        let permute_input: ValueId;
        let mut bypassed_input_convert: Option<OpId> = None;
        if let Some((c, conv_in, dst_elem, conv_loc)) = input_convert {
            // MemPermute(FP16) -> Convert(FP16->FP32) -> Reduce
            let mp = create_mem_permute(
                rw,
                op,
                &format!("{orig_loc}.input_reorder"),
                conv_in,
                &optimal,
                &mem_perm,
            )?;
            let mp_out = result_of(rw.ctx, mp);
            let new_convert = crate::vpux::dialect::ie::create_or_fold_convert(
                rw.ctx,
                crate::vpux::ir::InsertPos::Before(op),
                &conv_loc,
                mp_out,
                dst_elem,
            );
            permute_input = new_convert;
            bypassed_input_convert = Some(c);
        } else {
            let mp = create_mem_permute(
                rw,
                op,
                &format!("{orig_loc}.input_reorder"),
                input,
                &optimal,
                &mem_perm,
            )?;
            permute_input = result_of(rw.ctx, mp);
        }

        // :159-166 — the new reduce over the remapped axis, the result
        // re-typed to the optimal order (changeDimsOrder)
        let mp_in_ty = rw.ctx.value(permute_input).ty.clone();
        let out_ty = new_reduce_out_ty(&mp_in_ty, optimal_axis, &optimal)?;
        let new_reduce =
            rw.create_before(op, self.op_name.clone(), vec![permute_input], vec![out_ty]);
        rw.ctx.op_mut(new_reduce).loc = Some(orig_loc.clone());
        rw.ctx.set_attr(
            new_reduce,
            "axes_value",
            Attribute::IntArray(vec![optimal_axis]),
        );
        if let Some(kd) = keep_dims_attr {
            rw.ctx.set_attr(new_reduce, "keep_dims", kd);
        }
        let new_reduce_out = result_of(rw.ctx, new_reduce);

        // :174-199 — the output MemPermute (+ the Convert arm)
        if let (Some((c, dst_elem, conv_loc)), true) = (output_convert, reduce_single_use) {
            // Reduce(FP32) -> Convert(FP32->FP16) -> MemPermute(FP16)
            let new_convert = crate::vpux::dialect::ie::create_or_fold_convert(
                rw.ctx,
                crate::vpux::ir::InsertPos::Before(op),
                &conv_loc,
                new_reduce_out,
                dst_elem,
            );
            let mp = create_mem_permute(
                rw,
                op,
                &format!("{orig_loc}.output_reorder"),
                new_convert,
                &in_order,
                &out_mem_perm,
            )?;
            let mp_out = result_of(rw.ctx, mp);
            rw.replace_op(c, &[mp_out]);
            rw.erase_op(op);
        } else {
            let mp = create_mem_permute(
                rw,
                op,
                &format!("{orig_loc}.output_reorder"),
                new_reduce_out,
                &in_order,
                &out_mem_perm,
            )?;
            let mp_out = result_of(rw.ctx, mp);
            rw.replace_op(op, &[mp_out]);
        }

        // :186-188 — clean up the bypassed input Convert
        if let Some(c) = bypassed_input_convert {
            rw.erase_op(c);
        }
        Ok(true)
    }
}

/// `OptimizeReduceOpsWithMemPermutePass::safeRunOnFunc` (:163-177 +
/// the :180-184 factory): collectOpsAndApplyPatterns over the four
/// reduce registrations.
pub struct OptimizeReduceOpsWithMemPermutePass;

impl Pass for OptimizeReduceOpsWithMemPermutePass {
    fn name(&self) -> &'static str {
        "IE.optimize-reduce-ops-with-mem-permute"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/optimize_reduce_ops_with_mem_permute.cpp:163-184 (safeRunOnFunc)"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            for name in [
                ("IE", "ReduceSum"),
                ("IE", "ReduceMean"),
                ("IE", "ReduceMin"),
                ("IE", "ReduceMax"),
            ] {
                set.add(Box::new(InsertMemPermuteBeforeAndAfterReduceOp {
                    op_name: OpName::new(name.0, name.1),
                }));
            }
            collect_ops_and_apply_patterns(module, body, set).map_err(|e| PassError {
                pass: "IE.optimize-reduce-ops-with-mem-permute",
                message: e,
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::ElemType;
    use crate::vpux::ir::types::{MemoryKind, Shape};
    use crate::vpux::ir::{OpBuilder, ValueId};

    fn f16(shape: Vec<i64>, order: DimsOrder) -> NdType {
        NdType::new(Shape(shape), order, ElemType::F16, MemoryKind::DDR)
    }

    fn reduce_sum_chain(order: DimsOrder) -> (IrContext, crate::vpux::ir::BlockId, ValueId) {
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
            let arg = b.ctx().add_block_arg(body, f16(vec![1, 16, 4, 4], order));
            // the reduce the pattern targets: axes [1] (C) at mem pos 1
            let out = f16(vec![1, 1, 4, 4], order);
            let reduce = b.create(
                OpName::new("IE", "ReduceSum"),
                vec![arg],
                vec![out.clone()],
                body,
            );
            b.ctx().op_mut(reduce).loc = Some("r".into());
            b.ctx()
                .set_attr(reduce, "axes_value", Attribute::IntArray(vec![1]));
            b.ctx().set_attr(reduce, "keep_dims", Attribute::Unit);
            let rv = b.ctx().op(reduce).results[0];
            let m = b.create(
                OpName::new("IE", "Multiply"),
                vec![rv, rv],
                vec![out.clone()],
                body,
            );
            let mv = b.ctx().op(m).results[0];
            b.create(OpName::new("func", "return"), vec![mv], vec![], body);
            arg
        };
        (ctx, body, arg)
    }

    /// :46-157 — the default-ordered reduce gets the MemPermute pair:
    /// MP(->NHWC) -> ReduceSum(NHWC, axes remapped) -> MP(->NCHW).
    #[test]
    fn reduce_sum_gets_mem_permute_pair() {
        let (mut ctx, body, arg) = reduce_sum_chain(DimsOrder::from_num_dims(4));
        OptimizeReduceOpsWithMemPermutePass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        assert_eq!(
            names,
            vec![
                "IE.MemPermute",
                "IE.ReduceSum",
                "IE.MemPermute",
                "IE.Multiply",
                "func.return",
            ]
        );
        let mp_in = ops[0];
        let reduce = ops[1];
        let mp_out = ops[2];
        // the input MP: AR-order input, NHWC result, mem_perm [0, 2, 3, 1]
        assert_eq!(ctx.op(mp_in).operands, vec![arg]);
        assert_eq!(
            ctx.value(ctx.op(mp_in).results[0]).ty.order,
            DimsOrder::from_permutation(&[Dim(0), Dim(2), Dim(3), Dim(1)]).unwrap()
        );
        assert_eq!(
            ctx.get_attr(mp_in, "mem_perm"),
            Some(&Attribute::Opaque("[0, 2, 3, 1]".to_string()))
        );
        // the new reduce: NHWC-typed, axes remapped to the dim at the
        // innermost mem position (C = dim 1 under NHWC)
        assert_eq!(
            ctx.get_attr(reduce, "axes_value"),
            Some(&Attribute::IntArray(vec![1]))
        );
        assert_eq!(
            ctx.value(ctx.op(reduce).results[0]).ty.order,
            DimsOrder::from_permutation(&[Dim(0), Dim(2), Dim(3), Dim(1)]).unwrap()
        );
        // the output MP: back to the original order, the inverse map
        assert_eq!(
            ctx.value(ctx.op(mp_out).results[0]).ty.order,
            DimsOrder::from_num_dims(4)
        );
        assert_eq!(
            ctx.get_attr(mp_out, "mem_perm"),
            Some(&Attribute::Opaque("[0, 3, 1, 2]".to_string()))
        );
        // the Multiply consumes the output MP
        let mult = ops[3];
        assert_eq!(ctx.op(mult).operands[0], ctx.op(mp_out).results[0]);
    }

    /// :116-119 — an already-innermost axis (W on the default order)
    /// declines.
    #[test]
    fn innermost_axis_declines() {
        let mut ctx = IrContext::default();
        let body = {
            let mb = ctx.module_block();
            let mut b = OpBuilder::new(&mut ctx);
            let (f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            let _ = f;
            body
        };
        let mut b = OpBuilder::new(&mut ctx);
        let arg = b
            .ctx()
            .add_block_arg(body, f16(vec![1, 16, 4, 4], DimsOrder::from_num_dims(4)));
        let reduce = b.create(
            OpName::new("IE", "ReduceSum"),
            vec![arg],
            vec![f16(vec![1, 16, 4, 1], DimsOrder::from_num_dims(4))],
            body,
        );
        b.ctx()
            .set_attr(reduce, "axes_value", Attribute::IntArray(vec![3]));
        b.ctx().set_attr(reduce, "keep_dims", Attribute::Unit);
        let rv = b.ctx().op(reduce).results[0];
        b.create(OpName::new("func", "return"), vec![rv], vec![], body);
        OptimizeReduceOpsWithMemPermutePass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        assert_eq!(names, vec!["IE.ReduceSum", "func.return"]);
    }

    /// :121-128 — two non-MemPermute users decline.
    #[test]
    fn two_users_declines() {
        let mut ctx = IrContext::default();
        let body = {
            let mb = ctx.module_block();
            let mut b = OpBuilder::new(&mut ctx);
            let (f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            let _ = f;
            body
        };
        let mut b = OpBuilder::new(&mut ctx);
        let arg = b
            .ctx()
            .add_block_arg(body, f16(vec![1, 16, 4, 4], DimsOrder::from_num_dims(4)));
        let reduce = b.create(
            OpName::new("IE", "ReduceSum"),
            vec![arg],
            vec![f16(vec![1, 1, 4, 4], DimsOrder::from_num_dims(4))],
            body,
        );
        b.ctx()
            .set_attr(reduce, "axes_value", Attribute::IntArray(vec![1]));
        b.ctx().set_attr(reduce, "keep_dims", Attribute::Unit);
        let rv = b.ctx().op(reduce).results[0];
        for _ in 0..2 {
            let m = b.create(
                OpName::new("IE", "Multiply"),
                vec![rv, rv],
                vec![f16(vec![1, 1, 4, 4], DimsOrder::from_num_dims(4))],
                body,
            );
            let mv = b.ctx().op(m).results[0];
            b.create(OpName::new("func", "return"), vec![mv], vec![], body);
        }
        OptimizeReduceOpsWithMemPermutePass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        assert_eq!(
            names,
            vec![
                "IE.ReduceSum",
                "IE.Multiply",
                "func.return",
                "IE.Multiply",
                "func.return"
            ]
        );
    }
}
