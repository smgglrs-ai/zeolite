//! `IE::createConvertNegativePadToSlicePass` — dialect/IE/transforms/
//! passes/convert_negative_pad_to_slice.cpp (151 l), 1:1.
//!
//! The pipeline position: the 16th member of
//! `buildAdjustForVPUPipeline` (dialect/IE/transforms/pipelines.cpp:395)
//! — after ConvertUpsamplingToStridedConcat, before
//! ConvertNonConstantPadToSliceAndConcat.
//!
//! safeRunOnFunc (:39-140) walks the IE.Pad population: the negative
//! pad components become an IE.Slice over the input (:72-96 — the
//! begin-side offset `-pads_begin`, the size deltas on both ends), the
//! non-negative components stay on a NEW IE.Pad over the slice
//! (:125-137); all-negative pads replace the Pad with the bare Slice
//! (:127). The declines: dynamic tensors (:47-49), missing pad ATTRS
//! (:51-59 — the operand form is not this pass's business), no
//! negative component (:99-101), an out-of-range offset or an
//! over-sliced size (:104-115).
//!
//! The substrate form: a greedy pattern rooted at IE.Pad — the
//! re-created Pad carries only non-negative pads, so the fixpoint
//! declines on re-visit (the reference's single walk reaches the same
//! state). The Pad attrs ride the .td storage keys (pads_begin_attr /
//! pads_end_attr / pad_value_attr / mode / output_padding /
//! input_padding — data_movement.td:424-440).

use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName};
use crate::vpux::passes::drivers::apply_patterns_greedily;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const PAD: fn() -> OpName = || OpName::new("IE", "Pad");
const SLICE: fn() -> OpName = || OpName::new("IE", "Slice");

/// extractPads (IE/utils/pad_extract.cpp:20-26) — the ATTR arm: a
/// missing attr is a decline (the reference's mlir::failure).
fn extract_pads(ctx: &IrContext, op: OpId, key: &str) -> Option<Vec<i64>> {
    ctx.get_attr(op, key)
        .and_then(|a| a.as_int_array().map(|v| v.to_vec()))
}

/// IE::hasDynamicTensors (IE/utils/dynamic_shape_utils.cpp) on the
/// static-substrate form: any dynamic dim on any operand/result.
fn has_dynamic_tensors(ctx: &IrContext, op: OpId) -> bool {
    let od = ctx.op(op);
    od.operands
        .iter()
        .chain(od.results.iter())
        .any(|&v| ctx.value(v).ty.shape.is_dynamic())
}

struct ConvertNegativePadToSlice;

impl RewritePattern for ConvertNegativePadToSlice {
    fn name(&self) -> &'static str {
        "ConvertNegativePadToSlicePass::ConvertNegativePadToSlice"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_negative_pad_to_slice.cpp:39-140"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(PAD())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != PAD() {
            return Ok(false);
        }
        if rw.ctx.op(op).operands.is_empty() {
            return Ok(false);
        }
        // (:47-49) — skip dynamic tensors
        if has_dynamic_tensors(rw.ctx, op) {
            return Ok(false);
        }
        // the owned operand/result snapshot (the rewriter mutates below)
        let input = rw.ctx.op(op).operands[0];
        let pad_out = rw.ctx.op(op).results[0];
        let orig_loc = rw.ctx.op(op).loc.clone();
        // (:51-59) — extractPads over the ATTR form; a missing attr
        // declines (the operand-carried pads are not this pass's arm)
        let Some(pads_begin_value) = extract_pads(rw.ctx, op, "pads_begin_attr") else {
            return Ok(false);
        };
        let Some(pads_end_value) = extract_pads(rw.ctx, op, "pads_end_attr") else {
            return Ok(false);
        };
        let input_shape = rw.ctx.value(input).ty.shape.raw().to_vec();
        // (:67-69) — VPUX_THROW_UNLESS: the pads rank must match the
        // input rank (loud — the verifier upstream guarantees it)
        if pads_begin_value.len() != input_shape.len() || pads_end_value.len() != input_shape.len()
        {
            return Err(format!(
                "ConvertNegativePadToSlice: IE.PadOp shape size {} mismatch with input size {}",
                pads_begin_value.len(),
                input_shape.len()
            ));
        }
        // (:71-96) — separate negative (slice) and non-negative (keep
        // in pad) values
        let mut slice_offsets = vec![0i64; input_shape.len()];
        let mut slice_sizes = input_shape.clone();
        let mut new_pads_begin = vec![0i64; input_shape.len()];
        let mut new_pads_end = vec![0i64; input_shape.len()];
        let mut has_negative_pad = false;
        let mut has_positive_pad = false;
        for i in 0..input_shape.len() {
            if pads_begin_value[i] < 0 {
                slice_offsets[i] = -pads_begin_value[i];
                slice_sizes[i] -= slice_offsets[i];
                has_negative_pad = true;
            } else if pads_begin_value[i] > 0 {
                new_pads_begin[i] = pads_begin_value[i];
                has_positive_pad = true;
            }
            if pads_end_value[i] < 0 {
                slice_sizes[i] += pads_end_value[i];
                has_negative_pad = true;
            } else if pads_end_value[i] > 0 {
                new_pads_end[i] = pads_end_value[i];
                has_positive_pad = true;
            }
        }
        // (:98-101) — no negative padding, nothing to do
        if !has_negative_pad {
            return Ok(false);
        }
        // (:103-115) — validate the slice parameters (declines)
        for i in 0..input_shape.len() {
            if slice_offsets[i] >= input_shape[i] {
                return Ok(false);
            }
            if slice_sizes[i] <= 0 {
                return Ok(false);
            }
        }
        // (:117-123) — the Slice (IE::SliceOp::create's offsets/sizes
        // array attrs + the inferred result type)
        let in_ty = rw.ctx.value(input).ty.clone();
        let mut out_shape = in_ty.shape.raw().to_vec();
        for (i, &s) in slice_sizes.iter().enumerate() {
            out_shape[i] = s;
        }
        let rank = out_shape.len();
        let out_ty = crate::vpux::ir::types::NdType::new(
            crate::vpux::ir::types::Shape(out_shape),
            crate::vpux::ir::types::DimsOrder::from_num_dims(rank),
            in_ty.elem_type.clone(),
            in_ty.mem_kind,
        );
        let slice = rw.create_before(op, SLICE(), vec![input], vec![out_ty]);
        rw.ctx.op_mut(slice).loc = Some(crate::vpux::dialect::ie::take_op_loc(rw.ctx, op, "slice"));
        rw.ctx
            .set_attr(slice, "static_offsets", Attribute::IntArray(slice_offsets));
        rw.ctx
            .set_attr(slice, "static_sizes", Attribute::IntArray(slice_sizes));
        let slice_result = rw.ctx.op(slice).results[0];

        if !has_positive_pad {
            // (:125-127) — all pads were negative: the Pad IS the Slice
            rw.replace_op(op, &[slice_result]);
            return Ok(true);
        }
        // (:129-137) — the mixed case: a new Pad over the slice with
        // the non-negative pads only, the original mode/pad value and
        // padding attrs carried (the create's nullptr output_shape /
        // output_bounds drop); the result type is the original Pad's
        // output (IE::PadOp::create's inferred slice+pads shape)
        let out_ty = rw.ctx.value(pad_out).ty.clone();
        let new_pad = rw.create_before(op, PAD(), vec![slice_result], vec![out_ty]);
        rw.ctx.op_mut(new_pad).loc = orig_loc;
        for key in ["mode", "pad_value_attr", "output_padding", "input_padding"] {
            if let Some(a) = rw.ctx.get_attr(op, key).cloned() {
                rw.ctx.set_attr(new_pad, key, a);
            }
        }
        rw.ctx.set_attr(
            new_pad,
            "pads_begin_attr",
            Attribute::IntArray(new_pads_begin),
        );
        rw.ctx
            .set_attr(new_pad, "pads_end_attr", Attribute::IntArray(new_pads_end));
        let new_pad_result = rw.ctx.op(new_pad).results[0];
        rw.replace_op(op, &[new_pad_result]);
        Ok(true)
    }
}

pub struct ConvertNegativePadToSlicePass;

impl Pass for ConvertNegativePadToSlicePass {
    fn name(&self) -> &'static str {
        "IE.convert-negative-pad-to-slice"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_negative_pad_to_slice.cpp:39-151 + pipelines.cpp:395"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(ConvertNegativePadToSlice));
            apply_patterns_greedily(module, body, set, 10).map_err(|e| PassError {
                pass: self.name(),
                message: e,
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{BlockId, OpBuilder, ValueId};

    fn ty(shape: Vec<i64>, elem: ElemType) -> NdType {
        let rank = shape.len();
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(rank),
            elem,
            MemoryKind::DDR,
        )
    }

    fn func_body(ctx: &mut IrContext) -> BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    fn build(
        ctx: &mut IrContext,
        name: OpName,
        operands: Vec<ValueId>,
        t: NdType,
        block: BlockId,
    ) -> OpId {
        let mut b = OpBuilder::new(ctx);
        b.create(name, operands, vec![t], block)
    }

    fn arg(ctx: &mut IrContext, t: NdType, body: BlockId) -> ValueId {
        let src = build(ctx, OpName::new("IE", "FakeQuantize"), vec![], t, body);
        ctx.op(src).results[0]
    }

    /// Terminate the fixture with a func.return over `value` — the
    /// driver's local DCE would otherwise eat the whole unused tail
    /// (wouldBeTriviallyDead; terminators are exempt, as in the
    /// reference).
    fn ret(ctx: &mut IrContext, value: ValueId, body: BlockId) -> OpId {
        let mut b = OpBuilder::new(ctx);
        b.create(OpName::new("func", "return"), vec![value], vec![], body)
    }

    fn pad(
        ctx: &mut IrContext,
        in_v: ValueId,
        _in_t: NdType,
        out_t: NdType,
        pb: Vec<i64>,
        pe: Vec<i64>,
        body: BlockId,
    ) -> OpId {
        let pad_op = build(ctx, PAD(), vec![in_v], out_t, body);
        ctx.set_attr(
            pad_op,
            "mode",
            Attribute::Opaque("#IE.pad_mode<CONSTANT>".into()),
        );
        ctx.set_attr(
            pad_op,
            "pad_value_attr",
            Attribute::Opaque("0.000000e+00 : f64".into()),
        );
        ctx.set_attr(pad_op, "pads_begin_attr", Attribute::IntArray(pb));
        ctx.set_attr(pad_op, "pads_end_attr", Attribute::IntArray(pe));
        pad_op
    }

    /// The all-negative case (the ConvertNegativePadBeginToSlice lit
    /// form): the Pad is replaced by the bare Slice.
    #[test]
    fn test_all_negative_becomes_slice() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let in_v = arg(&mut ctx, ty(vec![1, 2048, 1024], ElemType::F16), body);
        let pad_op = pad(
            &mut ctx,
            in_v,
            ty(vec![1, 2048, 1024], ElemType::F16),
            ty(vec![1, 2048, 3], ElemType::F16),
            vec![0, 0, -1021],
            vec![0, 0, 0],
            body,
        );
        let pad_result = ctx.op(pad_op).results[0];
        let user = build(
            &mut ctx,
            OpName::new("IE", "AffineReshape"),
            vec![pad_result],
            ty(vec![1, 2048, 3], ElemType::F16),
            body,
        );
        let user_res = ctx.op(user).results[0];
        ret(&mut ctx, user_res, body);
        let mut pass = ConvertNegativePadToSlicePass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();
        let ops = ctx.walk_block(body);
        let slice = ops
            .iter()
            .find(|&&o| ctx.op(o).name == SLICE())
            .expect("slice exists");
        assert_eq!(
            ctx.get_attr(*slice, "static_offsets")
                .and_then(|a| a.as_int_array()),
            Some(&[0i64, 0, 1021][..])
        );
        assert_eq!(
            ctx.get_attr(*slice, "static_sizes")
                .and_then(|a| a.as_int_array()),
            Some(&[1i64, 2048, 3][..])
        );
        assert_eq!(ctx.op(user).operands[0], ctx.op(*slice).results[0]);
        assert!(ops.iter().all(|&o| ctx.op(o).name != PAD()));
    }

    /// The mixed case (ConvertMixedPadToSliceAndPad): Slice first, the
    /// new Pad over it second, both before the (erased) original's
    /// position.
    #[test]
    fn test_mixed_slice_and_pad() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let in_v = arg(&mut ctx, ty(vec![1, 8, 16, 16], ElemType::F16), body);
        let pad_op = pad(
            &mut ctx,
            in_v,
            ty(vec![1, 8, 16, 16], ElemType::F16),
            ty(vec![1, 8, 14, 18], ElemType::F16),
            vec![0, 0, -2, 2],
            vec![0, 0, 0, 0],
            body,
        );
        let pad_result = ctx.op(pad_op).results[0];
        let user = build(
            &mut ctx,
            OpName::new("IE", "AffineReshape"),
            vec![pad_result],
            ty(vec![1, 8, 14, 18], ElemType::F16),
            body,
        );
        let user_res = ctx.op(user).results[0];
        ret(&mut ctx, user_res, body);
        let mut pass = ConvertNegativePadToSlicePass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();
        let ops = ctx.walk_block(body);
        let new_pad = ops
            .iter()
            .find(|&&o| ctx.op(o).name == PAD())
            .expect("the new pad exists");
        let slice = ops
            .iter()
            .find(|&&o| ctx.op(o).name == SLICE())
            .expect("the slice exists");
        assert_eq!(
            ctx.get_attr(*new_pad, "pads_begin_attr")
                .and_then(|a| a.as_int_array()),
            Some(&[0i64, 0, 0, 2][..])
        );
        assert_eq!(
            ctx.get_attr(*new_pad, "pads_end_attr")
                .and_then(|a| a.as_int_array()),
            Some(&[0i64, 0, 0, 0][..])
        );
        // the new Pad consumes the Slice; the user consumes the new Pad
        assert_eq!(ctx.op(*new_pad).operands[0], ctx.op(*slice).results[0]);
        assert_eq!(ctx.op(user).operands[0], ctx.op(*new_pad).results[0]);
        // order: slice before pad (mlir's builder-at-op insertion)
        let (si, pi) = (
            ops.iter().position(|&o| o == *slice).unwrap(),
            ops.iter().position(|&o| o == *new_pad).unwrap(),
        );
        assert!(si < pi, "slice before pad");
    }

    /// The declines: positive-only pads stay untouched; the
    /// over-sliced case (offset == input dim) declines too.
    #[test]
    fn test_declines() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let in_v = arg(&mut ctx, ty(vec![1, 8, 16, 16], ElemType::F16), body);
        let positive = pad(
            &mut ctx,
            in_v,
            ty(vec![1, 8, 16, 16], ElemType::F16),
            ty(vec![4, 8, 16, 16], ElemType::F16),
            vec![1, 0, 0, 0],
            vec![2, 0, 0, 0],
            body,
        );
        let positive_res = ctx.op(positive).results[0];
        ret(&mut ctx, positive_res, body);
        let mut pass = ConvertNegativePadToSlicePass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();
        // the positive-only Pad survives untouched
        assert!(ctx
            .walk_block(body)
            .iter()
            .any(|&o| o == positive && ctx.op(o).name == PAD()));
        assert!(ctx
            .walk_block(body)
            .iter()
            .all(|&o| ctx.op(o).name != SLICE()));

        // offset == input dim (16): the validation declines
        let mut ctx2 = IrContext::default();
        let body2 = func_body(&mut ctx2);
        let in_v2 = arg(&mut ctx2, ty(vec![1, 8, 16, 16], ElemType::F16), body2);
        let invalid = pad(
            &mut ctx2,
            in_v2,
            ty(vec![1, 8, 16, 16], ElemType::F16),
            ty(vec![1, 8, 1, 16], ElemType::F16),
            vec![0, 0, -16, 0],
            vec![0, 0, 0, 0],
            body2,
        );
        let invalid_res = ctx2.op(invalid).results[0];
        ret(&mut ctx2, invalid_res, body2);
        let mut pass = ConvertNegativePadToSlicePass;
        pass.run(&mut ctx2, &PassContext::default()).unwrap();
        // the over-sliced Pad declines and survives
        assert!(ctx2
            .walk_block(body2)
            .iter()
            .any(|&o| o == invalid && ctx2.op(o).name == PAD()));
    }
}
