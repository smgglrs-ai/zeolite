//! `IE::createSwapPadLayerPass` — dialect/IE/transforms/passes/
//! swap_pad.cpp (132 l), 1:1.
//!
//! STATUS (pass-coverage round 4, unit-block A): COMPLETE —
//! registered (mod.rs), wired at the pinned buildConvertToEfficientOps
//! slot (pipelines.cpp:492, between the post-swap canonicalizer and
//! IE.fuse-scale), lit-arbitrated VERBATIM (1/1 Pass), and the wave4
//! translated pin flipped 150 -> 151 (with the pass-3 commit). The
//! pass id is the td name (`swap-pad-layer` — passes.td:3581); the
//! old gap marker's "IE.swap-pad" spelling retires with the flip.
//!
//! THE PATTERN (SwapWithTranspose, :154-223) — a Transpose whose
//! single-use input is a non-REFLECT Pad swaps the two, re-indexing
//! the pad windows into the transposed frame:
//!
//! ```text
//! in --> Pad --> Transpose --> out      in --> Transpose --> Pad --> out
//! ```
//!
//! The gates, in the reference's own order:
//!  - the transpose's input has ONE use (:170-173);
//!  - the input's producer is an IE.Pad (:175-178);
//!  - the pad mode is not REFLECT (:179-181);
//!  - the pads read from the Pad's ATTRS (IE::extractPads,
//!    IE/utils/pad_extract.cpp:12-19 — the ArrayAttr overload; a
//!    null attr declines);
//!  - the permutation and pad sizes match (:204-205 — VPUX_THROW_
//!    UNLESS).
//!
//! The re-index (:207-213): `beginTransposed[p.index()] =
//! padsBeginValue[p.value().ind()]` over the order's permutation —
//! the pad dim moves WITH its data dim. Traced on the lit form
//! (#NWCH = [0, 3, 1, 2], pads [0, 3, 3, 0]): the transposed windows
//! are [0, 0, 3, 3].
//!
//! The products: the new Transpose over the PAD's input at the
//! "transpose_in" loc (takeOpLoc), then replaceOpWithNewOp<IE::PadOp>
//! over the TRANSPOSE carrying the pad's own mode/pad-value/padding
//! attrs and the re-indexed windows. The old Pad's only use dies with
//! the replaced Transpose, so the driver's local DCE erases it.
//!
//! The driver: collectOpsAndApplyPatterns (walk_utils.cpp:65-68) —
//! the substrate's drivers::collect_ops_and_apply_patterns.

use crate::vpux::dialect::ie::take_op_loc;
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::Shape;
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName};
use crate::vpux::passes::drivers::collect_ops_and_apply_patterns;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const TRANSPOSE: fn() -> OpName = || OpName::new("IE", "Transpose");
const PAD: fn() -> OpName = || OpName::new("IE", "Pad");

/// SwapWithTranspose (:154-223).
struct SwapWithTranspose;

impl RewritePattern for SwapWithTranspose {
    fn name(&self) -> &'static str {
        "SwapPadLayer::SwapWithTranspose"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/swap_pad.cpp:154-223"
    }
    fn benefit(&self) -> u32 {
        1
    }
    fn root_op(&self) -> Option<OpName> {
        Some(TRANSPOSE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != TRANSPOSE() {
            return Ok(false);
        }
        let od = rw.ctx.op(op);
        let operands = od.operands.clone();
        if operands.is_empty() {
            return Ok(false);
        }
        let transpose_input = operands[0];
        // (:170-173) — the single-use input
        if rw.ctx.value(transpose_input).uses.len() != 1 {
            return Ok(false);
        }
        // (:175-178) — the producer is a Pad
        let Some(pad_layer) = rw
            .ctx
            .defining_op(transpose_input)
            .filter(|&d| rw.ctx.op(d).name == PAD())
        else {
            return Ok(false);
        };
        // (:179-181) — not REFLECT
        if matches!(
            rw.ctx.get_attr(pad_layer, "mode"),
            Some(Attribute::Opaque(t)) if t.contains("REFLECT")
        ) {
            return Ok(false);
        }
        // (:183-184) — the order carried by the new Transpose (read
        // BEFORE the products: the reference creates the Transpose
        // ahead of extractPads and leaves it dangling on the decline —
        // the driver's DCE erases it there; we decline before creating)
        let order: Vec<i64> = rw
            .ctx
            .get_attr(op, "order")
            .and_then(|a| a.as_int_array().map(|v| v.to_vec()))
            .ok_or("SwapPadLayer: the Transpose order is missing")?;
        // (:191-199) — extractPads over the pad's ATTRS
        let pads_begin = rw
            .ctx
            .get_attr(pad_layer, "pads_begin_attr")
            .and_then(|a| a.as_int_array().map(|v| v.to_vec()));
        let Some(pads_begin_value) = pads_begin else {
            return Ok(false);
        };
        let pads_end = rw
            .ctx
            .get_attr(pad_layer, "pads_end_attr")
            .and_then(|a| a.as_int_array().map(|v| v.to_vec()));
        let Some(pads_end_value) = pads_end else {
            return Ok(false);
        };
        // (:204-205) — VPUX_THROW_UNLESS: the permutation/pad sizes
        // match
        if order.len() != pads_begin_value.len() || pads_begin_value.len() != pads_end_value.len() {
            return Err(format!(
                "Permutation size {} and pads {} don't match",
                order.len(),
                pads_begin_value.len()
            ));
        }
        // (:207-213) — the re-indexed pad windows
        let mut begin_transposed = vec![0i64; order.len()];
        let mut end_transposed = vec![0i64; order.len()];
        for (index, &value) in order.iter().enumerate() {
            begin_transposed[index] = pads_begin_value.get(value as usize).copied().unwrap_or(0);
            end_transposed[index] = pads_end_value.get(value as usize).copied().unwrap_or(0);
        }
        // (:183-184) — the new Transpose over the PAD's input at the
        // "transpose_in" loc, carrying the SAME order
        let pad_input = rw.ctx.op(pad_layer).operands[0];
        let pad_input_shape = rw.ctx.value(pad_input).ty.shape.raw().to_vec();
        let mut transposed_ty = rw.ctx.value(pad_input).ty.clone();
        let transposed_shape: Vec<i64> = order
            .iter()
            .map(|&d| pad_input_shape.get(d as usize).copied().unwrap_or(1))
            .collect();
        transposed_ty.shape = Shape(transposed_shape);
        let new_transpose = rw.create_before(op, TRANSPOSE(), vec![pad_input], vec![transposed_ty]);
        rw.ctx.op_mut(new_transpose).loc = Some(take_op_loc(rw.ctx, op, "transpose_in"));
        rw.ctx
            .set_attr(new_transpose, "order", Attribute::IntArray(order.clone()));
        let new_transpose_result = rw.ctx.op(new_transpose).results[0];
        // (:215-220) — replaceOpWithNewOp<IE::PadOp> over the
        // TRANSPOSE: the same mode/pad-value/padding attrs, the
        // re-indexed windows
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let new_pad = rw.create_before(op, PAD(), vec![new_transpose_result], vec![out_ty]);
        rw.ctx.op_mut(new_pad).loc = rw.ctx.op(op).loc.clone();
        for (k, v) in [
            ("pads_begin_attr", Attribute::IntArray(begin_transposed)),
            ("pads_end_attr", Attribute::IntArray(end_transposed)),
        ] {
            rw.ctx.set_attr(new_pad, k, v);
        }
        for key in [
            "pad_value_attr",
            "mode",
            "output_padding",
            "input_padding",
            "output_shape",
            "output_bounds",
        ] {
            if let Some(a) = rw.ctx.get_attr(pad_layer, key).cloned() {
                rw.ctx.set_attr(new_pad, key, a);
            }
        }
        let new_pad_result = rw.ctx.op(new_pad).results[0];
        rw.replace_op(op, &[new_pad_result]);
        Ok(true)
    }
}

/// SwapPadLayer (:229-250).
pub struct SwapPadLayerPass;

impl Pass for SwapPadLayerPass {
    fn name(&self) -> &'static str {
        "IE.swap-pad-layer"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/swap_pad.cpp:229-256 + pipelines.cpp:492"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(SwapWithTranspose));
            // (:249) — collectOpsAndApplyPatterns
            collect_ops_and_apply_patterns(module, body, set).map_err(|e| PassError {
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
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType};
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

    fn build_val(
        ctx: &mut IrContext,
        name: OpName,
        operands: Vec<ValueId>,
        t: NdType,
        body: BlockId,
    ) -> ValueId {
        let mut b = OpBuilder::new(ctx);
        let op = b.create(name, operands, vec![t], body);
        ctx.op(op).results[0]
    }

    /// @SwapTransposeWithPerTensorQuant — the lit form: the pad
    /// windows re-index into the transposed frame, the pad's attrs
    /// carried.
    #[test]
    fn test_swap() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let input = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 64, 128, 8], ElemType::F16),
            body,
        );
        let pad = {
            let mut b = OpBuilder::new(&mut ctx);
            let pad = b.create(
                PAD(),
                vec![input],
                vec![ty(vec![1, 70, 134, 8], ElemType::F16)],
                body,
            );
            ctx.set_attr(
                pad,
                "mode",
                Attribute::Opaque("#IE.pad_mode<CONSTANT>".into()),
            );
            ctx.set_attr(
                pad,
                "pad_value_attr",
                Attribute::Opaque("0.000000e+00 : f64".into()),
            );
            ctx.set_attr(
                pad,
                "pads_begin_attr",
                Attribute::IntArray(vec![0, 3, 3, 0]),
            );
            ctx.set_attr(pad, "pads_end_attr", Attribute::IntArray(vec![0, 3, 3, 0]));
            pad
        };
        let pad_out = ctx.op(pad).results[0];
        let transpose = {
            let mut b = OpBuilder::new(&mut ctx);
            let t = b.create(
                TRANSPOSE(),
                vec![pad_out],
                vec![ty(vec![1, 8, 70, 134], ElemType::F16)],
                body,
            );
            ctx.set_attr(t, "order", Attribute::IntArray(vec![0, 3, 1, 2]));
            t
        };
        let out = ctx.op(transpose).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        SwapPadLayerPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        // one Transpose, one Pad — the swapped pair
        let transposes: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == TRANSPOSE())
            .collect();
        let pads: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == PAD())
            .collect();
        assert_eq!((transposes.len(), pads.len()), (1, 1));
        // the Transpose reads the PAD's input, at the transposed shape
        assert_eq!(ctx.op(transposes[0]).operands, vec![input]);
        assert_eq!(
            ctx.value(ctx.op(transposes[0]).results[0]).ty.shape.raw(),
            &[1, 8, 64, 128]
        );
        // the Pad reads the Transpose, with the re-indexed windows
        assert_eq!(
            ctx.op(pads[0]).operands,
            vec![ctx.op(transposes[0]).results[0]]
        );
        assert_eq!(
            ctx.get_attr(pads[0], "pads_begin_attr"),
            Some(&Attribute::IntArray(vec![0, 0, 3, 3]))
        );
        assert_eq!(
            ctx.get_attr(pads[0], "pads_end_attr"),
            Some(&Attribute::IntArray(vec![0, 0, 3, 3]))
        );
        assert_eq!(
            ctx.get_attr(pads[0], "mode"),
            Some(&Attribute::Opaque("#IE.pad_mode<CONSTANT>".into()))
        );
        // the return reads the new Pad
        let ret = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name == OpName::new("func", "return"))
            .unwrap();
        assert_eq!(ctx.op(ret).operands, vec![ctx.op(pads[0]).results[0]]);
    }

    /// A REFLECT pad declines.
    #[test]
    fn test_decline_reflect() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let input = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 64, 128, 8], ElemType::F16),
            body,
        );
        let pad = {
            let mut b = OpBuilder::new(&mut ctx);
            let pad = b.create(
                PAD(),
                vec![input],
                vec![ty(vec![1, 70, 134, 8], ElemType::F16)],
                body,
            );
            ctx.set_attr(
                pad,
                "mode",
                Attribute::Opaque("#IE.pad_mode<REFLECT>".into()),
            );
            ctx.set_attr(
                pad,
                "pads_begin_attr",
                Attribute::IntArray(vec![0, 3, 3, 0]),
            );
            ctx.set_attr(pad, "pads_end_attr", Attribute::IntArray(vec![0, 3, 3, 0]));
            pad
        };
        let pad_out = ctx.op(pad).results[0];
        let transpose = {
            let mut b = OpBuilder::new(&mut ctx);
            let t = b.create(
                TRANSPOSE(),
                vec![pad_out],
                vec![ty(vec![1, 8, 70, 134], ElemType::F16)],
                body,
            );
            ctx.set_attr(t, "order", Attribute::IntArray(vec![0, 3, 1, 2]));
            t
        };
        let out = ctx.op(transpose).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        SwapPadLayerPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert!(ctx.walk_block(body).iter().any(|&o| o == transpose));
    }

    /// A Pad with OPERAND pads (no pads_*_attr) declines — extractPads
    /// reads the attrs.
    #[test]
    fn test_decline_operand_pads() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let input = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 64, 128, 8], ElemType::F16),
            body,
        );
        let pads_const = build_val(
            &mut ctx,
            OpName::new("const", "Declare"),
            vec![],
            ty(vec![4], ElemType::I64),
            body,
        );
        let pad = {
            let mut b = OpBuilder::new(&mut ctx);
            let pad = b.create(
                PAD(),
                vec![input, pads_const, pads_const],
                vec![ty(vec![1, 70, 134, 8], ElemType::F16)],
                body,
            );
            ctx.set_attr(
                pad,
                "mode",
                Attribute::Opaque("#IE.pad_mode<CONSTANT>".into()),
            );
            ctx.set_attr(
                pad,
                "operandSegmentSizes",
                Attribute::IntArray(vec![1, 1, 1, 0]),
            );
            pad
        };
        let pad_out = ctx.op(pad).results[0];
        let transpose = {
            let mut b = OpBuilder::new(&mut ctx);
            let t = b.create(
                TRANSPOSE(),
                vec![pad_out],
                vec![ty(vec![1, 8, 70, 134], ElemType::F16)],
                body,
            );
            ctx.set_attr(t, "order", Attribute::IntArray(vec![0, 3, 1, 2]));
            t
        };
        let out = ctx.op(transpose).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        SwapPadLayerPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert!(ctx.walk_block(body).iter().any(|&o| o == transpose));
    }
}
