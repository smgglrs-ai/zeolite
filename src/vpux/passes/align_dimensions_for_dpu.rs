//! `IE::createAlignDimensionsForDPUPass` — dialect/IE/transforms/passes/
//! align_dimensions_for_dpu.cpp (311 l). The DialectConversion pass: a
//! dynamic-legality target over IE.PermuteQuantizeOp (and
//! IE.LogSoftmaxOp) with the W-padding rewriter.
//!
//! - `isLegalPermuteQuantize` (:243-283) — the legality: the DPU-runnable
//!   gates (the orders, isODUPermuteEffectiveForShape over both shapes,
//!   NCEPermuteOp::isSupported with the alignment checks OFF — the pass
//!   SETS the alignment itself), then `outPadsEnd[W] == 0` (the output
//!   width must be channel-aligned). An illegal PQ is padded:
//! - `PermuteQuantizeRewriter` (:88-160) — `Expand("expand_in")` to the
//!   extended input, the cloned PQ over the padded output type, then
//!   `Slice("slice_out")` back to the original shape. The clone keeps
//!   the original loc (opCreator :68-84).
//! - `LogSoftmaxRewriter` (:163-225) — the same pad/slice algebra over
//!   the LogSoftmax axis — the recorded scoped gap (no IE.LogSoftmax on
//!   the LFM prefill graph; the pass's only other root).

use crate::vpux::dialect::ie;
use crate::vpux::ir::types::NdType;
use crate::vpux::ir::OpName;
use crate::vpux::ir::{Attribute, IrContext, OpId};
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

/// The recorded scoped gap — the LogSoftmax half of the conversion
/// target (no IE.LogSoftmax exists on the LFM prefill graph; the
/// legality arm and the axis-padding rewriter are untranslated).
pub const ALIGN_DIMENSIONS_FOR_DPU_GAPS: &[&str] = &[
    "LogSoftmaxRewriter (align_dimensions_for_dpu.cpp:163-225 — no IE.LogSoftmax on the LFM prefill graph)",
];

/// VPU::NCEInvariant::VPU_DIMENSION_LIMIT.
const VPU_DIMENSION_LIMIT: i64 = 8192;

/// :243-283 `isLegalPermuteQuantize` — true when the pass may keep the
/// PQ as-is.
fn is_legal_permute_quantize(ctx: &IrContext, op: OpId) -> bool {
    let in_ty = ctx.value(ctx.op(op).operands[0]).ty.clone();
    let out_ty = ctx.value(ctx.op(op).results[0]).ty.clone();
    // Check that such IE.PermuteQuantize can be executed on DPU.
    if in_ty.order.canonical_name() != "NCHW" || out_ty.order.canonical_name() != "NHWC" {
        return true;
    }
    let in_alignment = crate::vpux::dialect::layout_info::nce::get_alignment(&in_ty.elem_type);
    if !crate::vpux::passes::convert_reorder_to_permute_quantize::is_odu_permute_effective_for_shape(
        in_ty.shape.raw(),
        in_alignment,
    ) {
        return true;
    }
    let out_alignment = crate::vpux::dialect::layout_info::nce::get_alignment(&out_ty.elem_type);
    if !crate::vpux::passes::convert_reorder_to_permute_quantize::is_odu_permute_effective_for_shape(
        out_ty.shape.raw(),
        out_alignment,
    ) {
        return true;
    }
    // NCEPermuteOp::isSupported(checkLayout=false, checkChannelAlignment=false)
    // — the pads/output-type/precision gates (the layout/alignment are
    // this pass's own work). The superdense half of the gate needs a
    // sparse output type — the substrate carries none.
    {
        let pads_ok = |name: &str| {
            ctx.get_attr(op, name)
                .and_then(|a| a.as_int_array())
                .map(|v| v.len() == 4 && v.iter().all(|&p| p == 0))
                .unwrap_or(false)
        };
        if !pads_ok("pads_begin") || !pads_ok("pads_end") {
            return true;
        }
        if !crate::vpux::passes::convert_reorder_to_permute_quantize::is_pure_permute_compatible_precision(
            in_ty.elem_type,
            out_ty.elem_type,
        ) {
            return true;
        }
    }
    // The final legality: the output width must be aligned.
    let out_shape = out_ty.shape.raw().to_vec();
    let extended_w = (out_shape[3] + out_alignment - 1) / out_alignment * out_alignment;
    extended_w == out_shape[3]
}

/// :48-56 `calcOutPadsEnd` — the W pad up to the alignment.
fn calc_out_pads_end(out_ty: &NdType, alignment: i64) -> Vec<i64> {
    let shape = out_ty.shape.raw().to_vec();
    let mut pads = vec![0i64; shape.len()];
    pads[3] = (shape[3] + alignment - 1) / alignment * alignment - shape[3];
    pads
}

/// :58-66 `calcInPadsEnd` — the input W the extended output implies
/// (kernel 1x1, stride 1, no pads).
fn calc_in_pads_end(in_shape: &[i64], out_shape: &[i64], out_pads: &[i64]) -> Vec<i64> {
    let output_width = out_shape[3] + out_pads[3];
    let mut pads = vec![0i64; in_shape.len()];
    pads[3] = output_width - in_shape[3];
    pads
}

/// :88-160 `PermuteQuantizeRewriter` — the W-padding rewrite.
fn rewrite_permute_quantize(ctx: &mut IrContext, op: OpId) -> Result<bool, String> {
    let in_ty = ctx.value(ctx.op(op).operands[0]).ty.clone();
    let out_ty = ctx.value(ctx.op(op).results[0]).ty.clone();
    let alignment = crate::vpux::dialect::layout_info::nce::get_alignment(&out_ty.elem_type);
    let in_shape = in_ty.shape.raw().to_vec();
    let out_shape = out_ty.shape.raw().to_vec();
    let out_pads_end = calc_out_pads_end(&out_ty, alignment);
    let in_pads_end = calc_in_pads_end(&in_shape, &out_shape, &out_pads_end);
    if in_pads_end[3] == 0 && out_pads_end[3] == 0 {
        return Ok(false);
    }
    let orig_loc = ctx.op(op).loc.clone().unwrap_or_default();
    // Expand the input (createOrFold — a zero-pad expand folds away).
    let mut padded_input = ctx.op(op).operands[0];
    if in_pads_end[3] != 0 {
        let mut padded_in_shape = in_shape.clone();
        padded_in_shape[3] += in_pads_end[3];
        let mut padded_in_ty = in_ty.clone();
        padded_in_ty.shape = crate::vpux::ir::types::Shape(padded_in_shape);
        let expand = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("IE", "Expand"),
            vec![padded_input],
            vec![padded_in_ty],
            Some(format!("{orig_loc}.expand_in")),
            crate::vpux::ir::InsertPos::Before(op),
        );
        let zeros = vec![0i64; in_shape.len()];
        ctx.set_attr(expand, "pads_begin", Attribute::IntArray(zeros));
        ctx.set_attr(expand, "pads_end", Attribute::IntArray(in_pads_end.clone()));
        padded_input = ctx.op(expand).results[0];
    }
    // Clone the PQ with the padded output type (opCreator keeps the
    // original loc).
    let mut padded_out_shape = out_shape.clone();
    padded_out_shape[3] += out_pads_end[3];
    let mut padded_out_ty = out_ty.clone();
    padded_out_ty.shape = crate::vpux::ir::types::Shape(padded_out_shape);
    let new_op = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("IE", "PermuteQuantize"),
        vec![padded_input],
        vec![padded_out_ty],
        ctx.op(op).loc.clone(),
        crate::vpux::ir::InsertPos::Before(op),
    );
    for (k, v) in ctx.op(op).attrs.clone() {
        ctx.set_attr(new_op, &k, v);
    }
    let new_result = ctx.op(new_op).results[0];
    // Slice the meaningful part back.
    if out_pads_end[3] == 0 {
        ctx.replace_all_uses_with(ctx.op(op).results[0], new_result);
        ctx.erase_op(op);
    } else {
        let zeros = vec![0i64; out_shape.len()];
        let slice = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("IE", "Slice"),
            vec![new_result],
            vec![out_ty.clone()],
            Some(format!("{orig_loc}.slice_out")),
            crate::vpux::ir::InsertPos::After(new_op),
        );
        ctx.set_attr(slice, "static_offsets", Attribute::IntArray(zeros));
        ctx.set_attr(slice, "static_sizes", Attribute::IntArray(out_shape));
        let slice_out = ctx.op(slice).results[0];
        ctx.replace_all_uses_with(ctx.op(op).results[0], slice_out);
        ctx.erase_op(op);
    }
    Ok(true)
}

/// :285-309 `AlignDimensionsForDPUPass::safeRunOnFunc` — the
/// conversion-target sweep over the two dynamic-legality roots. The
/// LogSoftmax root is the recorded gap (no IE.LogSoftmax on the LFM
/// prefill graph — its legality arm is the same pad algebra over the
/// softmax axis).
pub struct AlignDimensionsForDPUPass;

impl Pass for AlignDimensionsForDPUPass {
    fn name(&self) -> &'static str {
        "IE.align-dimensions-for-dpu"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/align_dimensions_for_dpu.cpp:285-309"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            // The conversion processes each illegal PQ once — the padded
            // clone is legal (its W is aligned), so the sweep terminates.
            let mut ops: Vec<OpId> = Vec::new();
            for op in module.walk_block(body) {
                if module.op(op).name == OpName::new("IE", "PermuteQuantize") {
                    ops.push(op);
                }
            }
            let mut changed = false;
            for op in ops {
                if module.op(op).name != OpName::new("IE", "PermuteQuantize") {
                    continue; // an earlier rewrite erased it
                }
                if is_legal_permute_quantize(module, op) {
                    continue;
                }
                rewrite_permute_quantize(module, op).map_err(|e| PassError {
                    pass: self.name(),
                    message: e,
                })?;
                changed = true;
            }
            if changed {
                crate::vpux::passes::drivers::run_local_dce(module, body);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, Shape};
    use crate::vpux::ir::{BlockId, OpBuilder, ValueId};

    fn f16(shape: Vec<i64>, order: DimsOrder) -> NdType {
        NdType::new(Shape(shape), order, ElemType::F16, MemoryKind::DDR)
    }

    fn body_of(ctx: &mut IrContext) -> BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    /// The LFM prefill lm_head form: a [1,2048,4,4] NCHW->NHWC PQ with
    /// zero pads — ILLEGAL (W=4 unaligned), rewritten to
    /// Expand(W:4->16) + PQ'@[1,2048,4,16] + Slice back.
    #[test]
    fn unaligned_w_permute_quantize_gets_padded() {
        let mut ctx = IrContext::default();
        let body = body_of(&mut ctx);
        let pq: OpId = {
            let mut b = OpBuilder::new(&mut ctx);
            let x = b.create(
                OpName::new("IE", "ShapeCast"),
                vec![],
                vec![f16(vec![1, 2048, 4, 4], DimsOrder::NCHW)],
                body,
            );
            let xv = b.ctx().op(x).results[0];
            let pq = b.create(
                OpName::new("IE", "PermuteQuantize"),
                vec![xv],
                vec![f16(vec![1, 2048, 4, 4], DimsOrder::NHWC)],
                body,
            );
            ctx.set_attr(pq, "dst_order", Attribute::Opaque("NHWC".into()));
            ctx.set_attr(pq, "mem_perm", Attribute::Opaque("[0, 2, 3, 1]".into()));
            ctx.set_attr(pq, "dst_elem_type", Attribute::Str("f16".into()));
            ctx.set_attr(pq, "pads_begin", Attribute::IntArray(vec![0, 0, 0, 0]));
            ctx.set_attr(pq, "pads_end", Attribute::IntArray(vec![0, 0, 0, 0]));
            pq
        };
        assert!(!is_legal_permute_quantize(&ctx, pq));
        rewrite_permute_quantize(&mut ctx, pq).unwrap();
        // the band: Expand -> PQ' -> Slice
        let mut saw_expand = false;
        let mut saw_slice = false;
        for op in ctx.walk_block(body) {
            match ctx.op(op).name.op.as_str() {
                "Expand" => {
                    saw_expand = true;
                    let pads_end = ctx
                        .get_attr(op, "pads_end")
                        .and_then(|a| a.as_int_array())
                        .unwrap();
                    assert_eq!(pads_end, vec![0, 0, 0, 12]);
                    let ty = ctx.value(ctx.op(op).results[0]).ty.shape.raw().to_vec();
                    assert_eq!(ty, vec![1, 2048, 4, 16]);
                }
                "Slice" => {
                    saw_slice = true;
                    let sizes = ctx
                        .get_attr(op, "static_sizes")
                        .and_then(|a| a.as_int_array())
                        .unwrap();
                    assert_eq!(sizes, vec![1, 2048, 4, 4]);
                }
                _ => {}
            }
        }
        assert!(saw_expand && saw_slice);
    }

    /// The [1,2048,1,16] form — LEGAL (W=16 aligned), left as-is.
    #[test]
    fn aligned_w_permute_quantize_stays() {
        let mut ctx = IrContext::default();
        let body = body_of(&mut ctx);
        let pq = {
            let mut b = OpBuilder::new(&mut ctx);
            let x = b.create(
                OpName::new("IE", "ShapeCast"),
                vec![],
                vec![f16(vec![1, 2048, 1, 16], DimsOrder::NCHW)],
                body,
            );
            let xv = b.ctx().op(x).results[0];
            let pq = b.create(
                OpName::new("IE", "PermuteQuantize"),
                vec![xv],
                vec![f16(vec![1, 2048, 1, 16], DimsOrder::NHWC)],
                body,
            );
            ctx.set_attr(pq, "dst_order", Attribute::Opaque("NHWC".into()));
            ctx.set_attr(pq, "mem_perm", Attribute::Opaque("[0, 2, 3, 1]".into()));
            ctx.set_attr(pq, "dst_elem_type", Attribute::Str("f16".into()));
            ctx.set_attr(pq, "pads_begin", Attribute::IntArray(vec![0, 0, 0, 0]));
            ctx.set_attr(pq, "pads_end", Attribute::IntArray(vec![0, 0, 0, 0]));
            pq
        };
        assert!(is_legal_permute_quantize(&ctx, pq));
        assert!(!rewrite_permute_quantize(&mut ctx, pq).unwrap());
    }
}
