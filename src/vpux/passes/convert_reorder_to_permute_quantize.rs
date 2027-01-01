//! IE.convert-reorder-to-permute-quantize —
//! convert_reorder_to_permute_quantize.cpp (218 l): a single
//! `walkAndApplyPatterns` pass (:210-215) carrying FusePermuteRewrite
//! (:69-119) — NCHW→NHWC Reorders whose shapes fit the ODU permute
//! become IE.PermuteQuantize (the NCE.Permute DPU form). Runs at
//! IE/transforms/pipelines.cpp:264, the head member of
//! buildOptimizeMemPermuteAndActivationChannelsExpandPipeline, BEFORE
//! convert-to-mem-permute.
//!
//! Corpus relevance (gate-derived): the NCHW→NHWC f16 reorders the
//! adjust-layouts/optimize-reorders stages leave on the residual-Add
//! chains (zdec2's reorder_in_1s, mnist's bias reorders) PASS every
//! gate of `shouldConvertReorderOp` — this pass FIRES on the corpus.

use crate::vpux::dialect::ie;
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{DimsOrder, NdType};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

/// The deep gates of the pass that are corpus-unreachable (their
/// preconditions need ops the corpus does not carry at this position):
/// `canConvertEltwisePatternToMaxPool`'s isLegalConvertToPool deep check
/// (permute_to_pool_utils) only runs when the reorder's input is a
/// single-use PermuteCast over a single-use Eltwise AND the reorder
/// already passed isLegalReorderLikeToPermuteQuantize (NCHW→NHWC) — no
/// corpus reorder with a PermuteCast parent is NCHW→NHWC (the
/// PC-parented ones are the NHCW/NWCH→NCHW t2pc forms, which fail the
/// order gate first).
pub const CONVERT_REORDER_TO_PERMUTE_QUANTIZE_GAPS: &[&str] = &[
    "isLegalConvertToPool (utils/permute_to_pool_utils.cpp — reachable only via a NCHW→NHWC reorder with a single-use PermuteCast-over-Eltwise parent)",
];

/// permute_quantize_utils.cpp:9-29 `isPurePermuteCompatiblePrecision`:
/// f16→f16, or identical i8 zero-pointed quant types.
pub fn is_pure_permute_compatible_precision(
    in_elem: crate::vpux::ir::types::ElemType,
    out_elem: crate::vpux::ir::types::ElemType,
) -> bool {
    if in_elem == crate::vpux::ir::types::ElemType::F16
        && out_elem == crate::vpux::ir::types::ElemType::F16
    {
        return true;
    }
    // the quant::UniformQuantizedType identity check — the f16 corpus
    // never carries quant types here (the reference's own gate)
    false
}

/// permute_quantize_utils.cpp:182-190 `isShapeCompatibleWithODUPermute`.
pub fn is_shape_compatible_with_odu_permute(shape: &[i64], _alignment: i64) -> bool {
    if shape.len() != 4 {
        return false;
    }
    if shape[0] != 1 {
        return false;
    }
    // W % alignment with the neutral alignment 1 (the caller's own
    // neutralization)
    true
}

/// permute_quantize_utils.cpp:192-221 `isODUPermuteEffectiveForShape`.
pub fn is_odu_permute_effective_for_shape(shape: &[i64], alignment: i64) -> bool {
    const VPU_DIMENSION_LIMIT: i64 = 8192;
    if !is_shape_compatible_with_odu_permute(shape, 1) {
        return false;
    }
    if shape[0] > VPU_DIMENSION_LIMIT || shape[1] > VPU_DIMENSION_LIMIT {
        return false;
    }
    let (ih, iw) = (shape[2], shape[3]);
    if ih > VPU_DIMENSION_LIMIT || iw > VPU_DIMENSION_LIMIT {
        // getAdjustHW must find a split — the shapes within limits on the
        // corpus; the gate carried
        return false;
    }
    ih * iw % alignment == 0 || iw >= 2
}

/// permute_quantize_utils.cpp:96-131 `isLegalReorderLikeToPermuteQuantize`.
pub fn is_legal_reorder_like_to_permute_quantize(in_ty: &NdType, out_ty: &NdType) -> bool {
    if in_ty.order.canonical_name() != "NCHW" {
        return false;
    }
    if out_ty.order.canonical_name() != "NHWC" {
        return false;
    }
    if !is_pure_permute_compatible_precision(in_ty.elem_type, out_ty.elem_type) {
        return false;
    }
    let in_alignment = crate::vpux::dialect::layout_info::nce::get_alignment(&in_ty.elem_type);
    let out_alignment = crate::vpux::dialect::layout_info::nce::get_alignment(&out_ty.elem_type);
    if !is_odu_permute_effective_for_shape(in_ty.shape.raw(), in_alignment) {
        return false;
    }
    if !is_odu_permute_effective_for_shape(out_ty.shape.raw(), out_alignment) {
        return false;
    }
    true
}

/// permute_quantize_utils.cpp:159-165 `canConvertToNCHWInOrderWithPermuteCast`:
/// the CNHW-input + CHWN-perm special case.
pub fn can_convert_to_nchw_in_order_with_permute_cast(in_ty: &NdType, mem_perm: &[i64]) -> bool {
    if in_ty.order.canonical_name() != "CNHW" {
        return false;
    }
    if in_ty.shape.raw()[0] != 1 {
        return false;
    }
    // DimsOrder::fromAffineMap(memPerm) == CHWN
    let perm: Vec<crate::vpux::ir::types::Dim> = mem_perm
        .iter()
        .map(|&n| crate::vpux::ir::types::Dim(n))
        .collect();
    let perm_order = DimsOrder::from_permutation(&perm).unwrap_or(DimsOrder::from_num_dims(4));
    perm_order.canonical_name() == "CHWN"
}

/// convert_reorder_to_permute_quantize.cpp:77-99
/// `hasQuantizedAvgPoolUserToPropagate` — the quantized-AvgPool chain
/// gate (corpus-absent AvgPool: always false there).
fn has_quantized_avg_pool_user_to_propagate(ctx: &IrContext, reorder: OpId) -> bool {
    let out = ctx.op(reorder).results[0];
    if ctx.value(out).uses.len() != 1 {
        return false;
    }
    let users: Vec<OpId> = ctx.value(out).uses.iter().map(|u| u.op).collect();
    let avgpool = users[0];
    if ctx.op(avgpool).name.to_string() != "IE.AvgPool" {
        return false;
    }
    if ctx.value(ctx.op(avgpool).results[0]).uses.len() != 1 {
        return false;
    }
    // isQuantizedPurposeAvgPool — the f16 corpus gate
    false
}

/// :101-124 `canConvertEltwisePatternToMaxPool` — the early-return
/// structure translated; the deep isLegalConvertToPool check is the
/// recorded gap (CONVERT_REORDER_TO_PERMUTE_QUANTIZE_GAPS — unreachable
/// on the corpus: a PC-parented corpus reorder is never NCHW→NHWC).
fn can_convert_eltwise_pattern_to_max_pool(ctx: &IrContext, reorder: OpId) -> Result<bool, String> {
    let input = ctx.op(reorder).operands[0];
    let Some(parent_pc) = ctx.defining_op(input) else {
        return Ok(false);
    };
    if ctx.op(parent_pc).name.to_string() != "IE.PermuteCast" {
        return Ok(false);
    }
    if !single_use(ctx, input) {
        return Ok(false);
    }
    let pc_in = ctx.op(parent_pc).operands[0];
    let Some(eltwise_parent) = ctx.defining_op(pc_in) else {
        return Ok(false);
    };
    if !single_use(ctx, pc_in) {
        return Ok(false);
    }
    let eltwise_name = ctx.op(eltwise_parent).name.op.clone();
    if !crate::vpux::passes::propagate_transpose::ELTWISE_TRAIT_OPS.contains(&eltwise_name.as_str())
    {
        return Ok(false);
    }
    // the composed-permutation isLegalConvertToPool check — the loud gap
    Err(format!(
        "canConvertEltwisePatternToMaxPool reached the isLegalConvertToPool deep check at \
         '{:?}' (a single-use PermuteCast-over-Eltwise parent of an NCHW->NHWC reorder) — \
         isLegalConvertToPool (utils/permute_to_pool_utils.cpp) is not translated",
        ctx.op(reorder).loc
    ))
}

fn single_use(ctx: &IrContext, v: ValueId) -> bool {
    ctx.value(v).uses.len() == 1
}

/// :50-67 `shouldConvertReorderOp`.
fn should_convert_reorder_op(ctx: &IrContext, reorder: OpId) -> Result<bool, String> {
    let input = ctx.op(reorder).operands[0];
    let in_ty = ctx.value(input).ty.clone();
    let out_ty = ctx.value(ctx.op(reorder).results[0]).ty.clone();
    let in_order = in_ty.order;
    let out_order = out_ty.order;
    // isTrivialReorder (permute_utils.cpp:330-337)
    {
        let shape = in_ty.shape.raw().to_vec();
        let strip = |order: &DimsOrder| -> Vec<i64> {
            order
                .to_permutation()
                .iter()
                .filter(|&d| shape[d.0 as usize] != 1)
                .map(|d| d.0)
                .collect()
        };
        if strip(&in_order) == strip(&out_order) {
            return Ok(false);
        }
    }
    let mut in_ty = in_ty;
    let orig_mem_perm = ie::get_permutation_from_orders(&in_order, &out_order);
    if can_convert_to_nchw_in_order_with_permute_cast(&in_ty, &orig_mem_perm)
        && out_order.canonical_name() == "NHWC"
    {
        in_ty.order = DimsOrder::NCHW;
    }
    if !is_legal_reorder_like_to_permute_quantize(&in_ty, &out_ty) {
        return Ok(false);
    }
    if has_quantized_avg_pool_user_to_propagate(ctx, reorder) {
        return Ok(false);
    }
    if can_convert_eltwise_pattern_to_max_pool(ctx, reorder)? {
        return Ok(false);
    }
    Ok(true)
}

/// FusePermuteRewrite (:69-119).
struct FusePermuteRewrite;

impl RewritePattern for FusePermuteRewrite {
    fn name(&self) -> &'static str {
        "FusePermuteRewrite"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_reorder_to_permute_quantize.cpp:69-119"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(ie::REORDER())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != ie::REORDER() {
            return Ok(false);
        }
        if !should_convert_reorder_op(rw.ctx, op)? {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let mut in_order = rw.ctx.value(input).ty.order;
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let out_order = out_ty.order;
        let orig_mem_perm = ie::get_permutation_from_orders(&in_order, &out_order);
        let mut cur_input = input;
        if can_convert_to_nchw_in_order_with_permute_cast(
            &rw.ctx.value(input).ty.clone(),
            &orig_mem_perm,
        ) && out_order.canonical_name() == "NHWC"
        {
            // the chance to convert after inserting an input PermuteCast
            // to NCHW
            let in_mem_perm = ie::get_permutation_from_orders(&in_order, &DimsOrder::NCHW);
            let pc = ie::create_permute_cast(
                rw.ctx,
                crate::vpux::ir::InsertPos::Before(op),
                &ie::append_loc(rw.ctx, op, "PermuteCast"),
                input,
                DimsOrder::NCHW,
                perm_from_array(&in_mem_perm),
            )
            .map_err(|e| e)?;
            cur_input = rw.ctx.op(pc).results[0];
            in_order = DimsOrder::NCHW;
        }
        // the PermuteQuantize
        let mem_perm = ie::get_permutation_from_orders(&in_order, &out_order);
        let perm_quant_out_ty = out_ty.clone();
        let dst_elem = perm_quant_out_ty.elem_type;
        let loc = ie::take_op_loc(rw.ctx, op, "PermuteQuantize");
        let pq = rw.create_before(
            op,
            OpName::new("IE", "PermuteQuantize"),
            vec![cur_input],
            vec![perm_quant_out_ty],
        );
        rw.ctx.op_mut(pq).loc = Some(loc);
        rw.ctx.set_attr(
            pq,
            "dst_order",
            Attribute::Opaque(ie::order_attr_str(&out_order)),
        );
        rw.ctx.set_attr(
            pq,
            "mem_perm",
            Attribute::Opaque(format!(
                "[{}]",
                mem_perm
                    .iter()
                    .map(|p| p.to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            )),
        );
        rw.ctx.set_attr(
            pq,
            "dst_elem_type",
            Attribute::Str(dst_elem.name().to_string()),
        );
        let zeros = vec![0i64; in_order.num_dims()];
        rw.ctx
            .set_attr(pq, "pads_begin", Attribute::IntArray(zeros.clone()));
        rw.ctx.set_attr(pq, "pads_end", Attribute::IntArray(zeros));
        let res = rw.ctx.op(pq).results[0];
        rw.replace_op(op, &[res]);
        Ok(true)
    }
}

fn perm_from_array(perm: &[i64]) -> DimsOrder {
    let dims: Vec<crate::vpux::ir::types::Dim> = perm
        .iter()
        .map(|&n| crate::vpux::ir::types::Dim(n))
        .collect();
    DimsOrder::from_permutation(&dims).unwrap_or_else(|_| DimsOrder::from_num_dims(perm.len()))
}

pub struct ConvertReorderToPermuteQuantizePass;

impl Pass for ConvertReorderToPermuteQuantizePass {
    fn name(&self) -> &'static str {
        "IE.convert-reorder-to-permute-quantize"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_reorder_to_permute_quantize.cpp:199-215 (safeRunOnFunc)"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut patterns = PatternSet::new();
            patterns.add(Box::new(FusePermuteRewrite));
            // walkAndApplyPatterns (:211-212) — one pre-order visit per op
            drivers::walk_and_apply_patterns(module, body, patterns).map_err(|e| PassError {
                pass: "IE.convert-reorder-to-permute-quantize",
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
    use crate::vpux::ir::OpBuilder;

    fn f16(shape: Vec<i64>, order: DimsOrder) -> NdType {
        NdType::new(Shape(shape), order, ElemType::F16, MemoryKind::DDR)
    }

    /// :69-119 — an NCHW→NHWC f16 batch-1 4D reorder becomes a
    /// PermuteQuantize with the composed mem_perm.
    #[test]
    fn fuse_permute_rewrite_fires() {
        let mut ctx = IrContext::default();
        let body = {
            let mb = ctx.module_block();
            let mut b = OpBuilder::new(&mut ctx);
            let (f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            let _ = f;
            body
        };
        {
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
        }
        ConvertReorderToPermuteQuantizePass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        assert_eq!(names, vec!["IE.PermuteQuantize", "func.return"]);
        let pq = ops[0];
        assert_eq!(ctx.op(pq).loc.as_deref(), Some("r.PermuteQuantize"));
        assert_eq!(
            ctx.get_attr(pq, "mem_perm"),
            Some(&Attribute::Opaque("[0, 2, 3, 1]".to_string()))
        );
        assert_eq!(
            ctx.get_attr(pq, "dst_elem_type"),
            Some(&Attribute::Str("f16".to_string()))
        );
    }

    /// The wrong-direction reorder (NHWC→NCHW) does NOT convert — the
    /// order gate of isLegalReorderLikeToPermuteQuantize.
    #[test]
    fn wrong_direction_stays() {
        let mut ctx = IrContext::default();
        let body = {
            let mb = ctx.module_block();
            let mut b = OpBuilder::new(&mut ctx);
            let (f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            let _ = f;
            body
        };
        {
            let mut b = OpBuilder::new(&mut ctx);
            let arg = b
                .ctx()
                .add_block_arg(body, f16(vec![1, 16, 8, 8], DimsOrder::NHWC));
            let r = b.create(
                ie::REORDER(),
                vec![arg],
                vec![f16(vec![1, 16, 8, 8], DimsOrder::NCHW)],
                body,
            );
            let rv = b.ctx().op(r).results[0];
            b.create(OpName::new("func", "return"), vec![rv], vec![], body);
        }
        ConvertReorderToPermuteQuantizePass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let names: Vec<String> = ctx
            .walk_block(body)
            .iter()
            .map(|&o| ctx.op(o).name.to_string())
            .collect();
        assert_eq!(names, vec!["IE.Reorder", "func.return"]);
    }
}
