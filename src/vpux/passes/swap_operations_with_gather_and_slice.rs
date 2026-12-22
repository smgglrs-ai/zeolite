//! IE.swap-operations-with-gather-and-slice —
//! `dialect/IE/transforms/passes/swap_operations_with_gather_and_slice.cpp`
//! (1575 l). Pipeline position: the OperationConversion member
//! (NPU40XX/dialect/IE/transforms/pipelines.cpp — between
//! move-multiply-divide-post-op and merge-fully-connected).
//!
//! safeRunOnFunc (:1537-1560) applies fifteen patterns greedily
//! (getDefaultGreedyRewriteConfig). Two Convert/Gather movers are
//! translated here:
//! - `MoveConvertAfterGather` (:177-244, root IE.Gather) — hoists a
//!   one-use Convert ABOVE the Gather reading it when the convert
//!   grows the tensor and the gather shrinks it;
//! - `MoveConvertBeforeGather` (:246-352, root IE.Convert) — sinks the
//!   Convert BELOW the Gather (optionally through the AffineReshape
//!   feeding the Gather) when the convert shrinks the element width
//!   and the gather does not grow the element count; the moved convert
//!   carries the ".pre_gather" loc suffix (:322).
//!
//! THE DEEPSEEK CARRIER (dump-pinned, ~/.cache/zeolite/refdump/ds-ie/
//! ds51-probe1-BEFORE_AFTER.ir): the attention-mask chain
//! Convert(si64->f16) -> AffineReshape[1152,1] -> Gather(f16) ->
//! AffineReshape -> Convert(f16->i8) hits MoveConvertBeforeGather —
//! the f16->i8 convert sinks below the Gather at
//! Reshape_12.pre_gather, the Gather and the trailing reshape retype
//! i8. This is the ONLY firing on the gated graphs (see the recorded
//! no-fire classes below).
//!
//! Scoped out with citations (the pass's remaining thirteen patterns;
//! no reach on any gated graph — the corpus byte gates and the qwen
//! full-blob gate are green with this pass ABSENT, which proves the
//! reference's own runs of these patterns changed nothing there, and
//! the DeepSeek IE-exit census differs from the reference's in exactly
//! the one IE.Convert this mover accounts for):
//! - `MoveTwoInputsEltwiseOpAfterGather<Multiply/Subtract/
//!   DynamicDequantize>` (:38-175) — needs the Gather's data producer
//!   to be the eltwise itself; both gated Gathers read const/AR
//!   producers;
//! - `MoveSliceBeforeEltwise<Multiply/Add>` (:383-528),
//!   `MoveSliceBeforeActivation<Swish/Gelu>` (:530-607),
//!   `MoveSliceBeforeFakeQuantize` (:608-698),
//!   `PropagateSliceThroughFullyConnected` (:699-1181),
//!   `MoveSliceBeforeRMS` (:1182-1255),
//!   `MoveSliceBeforeAffineReshape` (:1256-1372), `SwapSlices`
//!   (:1373-1471), `MergeHorizontalSlices` (:1472-1524) — the
//!   Slice-rooted hoists; on the gated graphs every Slice reads a
//!   const/AR chain feeding a Convolution (the unroll products), never
//!   the eltwise/activation/FQ/FC/RMS root these patterns require.

use crate::vpux::dialect::ie::append_loc_str;
use crate::vpux::ir::rewriter::{PatternRewriter, RewritePattern};
use crate::vpux::ir::types::ElemType;
use crate::vpux::ir::{IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const CONVERT: fn() -> OpName = || OpName::new("IE", "Convert");
const GATHER: fn() -> OpName = || OpName::new("IE", "Gather");
const AFFINE_RESHAPE: fn() -> OpName = || OpName::new("IE", "AffineReshape");

/// The ConvertOp's dstElemType attr as the substrate ElemType.
fn dst_elem_type(ctx: &IrContext, op: OpId) -> ElemType {
    match ctx.get_attr(op, "dst_elem_type") {
        Some(crate::vpux::ir::Attribute::Str(s)) => {
            ElemType::from_name(s).unwrap_or_else(|| panic!("IE.Convert dst_elem_type '{s}'"))
        }
        _ => panic!("IE.Convert without dst_elem_type"),
    }
}

/// The tensor's total alloc size in bytes (NDTypeInterface::
/// getTotalAllocSize — the contiguous shape*elem form).
fn alloc_bytes(ctx: &IrContext, v: ValueId) -> Option<f64> {
    let ty = &ctx.value(v).ty;
    if ty.shape.is_dynamic() {
        return None;
    }
    let elems = ty.shape.total_size().ok()? as f64;
    Some(elems * (ty.elem_type.bit_width() as f64) / 8.0)
}

/// The shape's total element count (Shape::totalSize), None when
/// dynamic.
fn total_size_of(ctx: &IrContext, v: ValueId) -> Option<i64> {
    let ty = &ctx.value(v).ty;
    if ty.shape.is_dynamic() {
        return None;
    }
    ty.shape.total_size().ok()
}

/// Re-create `gather` reading `new_input` at `loc` (the ref's
/// `IE::GatherOp::create` with the original indices/axis/batch/rank
/// attrs; the result type is the gather's own output type with the
/// element swapped — the re-created op's input differs from the
/// original only in the element type).
fn create_gather(
    ctx: &mut IrContext,
    anchor: OpId,
    loc: &str,
    new_input: ValueId,
    gather: OpId,
    new_elem: ElemType,
) -> OpId {
    let old = ctx.op(gather);
    let indices = old.operands[1];
    let mut out_ty = ctx.value(old.results[0]).ty.clone();
    out_ty.elem_type = new_elem;
    let new_gather = crate::vpux::ir::create_op_at(
        ctx,
        GATHER(),
        vec![new_input, indices],
        vec![out_ty],
        Some(loc.to_string()),
        crate::vpux::ir::InsertPos::Before(anchor),
    );
    for key in ["axis_value", "batch_dims", "indices_rank"] {
        if let Some(a) = ctx.get_attr(gather, key).cloned() {
            ctx.set_attr(new_gather, key, a);
        }
    }
    new_gather
}

// ---------------------------------------------------------------------------
// MoveConvertAfterGather (:177-244)
// ---------------------------------------------------------------------------

struct MoveConvertAfterGather;

impl MoveConvertAfterGather {
    /// isBeneficialToConvert (:187-223) — definite win when the convert
    /// grows the tensor and the gather shrinks it, or the pre-gather
    /// data volume exceeds the post-gather one tenfold.
    fn is_beneficial(ctx: &IrContext, convert: OpId, gather: OpId) -> bool {
        let c_in = ctx.op(convert).operands[0];
        let c_out = ctx.op(convert).results[0];
        let g_in = ctx.op(gather).operands[0];
        let g_out = ctx.op(gather).results[0];
        let (Some(c_in_b), Some(c_out_b), Some(g_in_b), Some(g_out_b)) = (
            alloc_bytes(ctx, c_in),
            alloc_bytes(ctx, c_out),
            alloc_bytes(ctx, g_in),
            alloc_bytes(ctx, g_out),
        ) else {
            return false;
        };
        let convert_io_ratio = c_in_b / c_out_b;
        let gather_io_ratio = g_in_b / g_out_b;
        let convert_increase_gather_reduces = convert_io_ratio < 1.0 && gather_io_ratio > 1.0;
        if convert_increase_gather_reduces {
            return true;
        }
        // The heuristic win (:212-222) — 10x pre-gather volume.
        const GATHER_IN_OUT_RATIO: f64 = 10.0;
        let (Some(gather_in_size), Some(gather_out_size)) =
            (total_size_of(ctx, g_in), total_size_of(ctx, g_out))
        else {
            return false;
        };
        let in_bits = ctx.value(c_in).ty.elem_type.bit_width() as i64;
        let out_bits = ctx.value(c_out).ty.elem_type.bit_width() as i64;
        gather_in_size * in_bits + gather_out_size * out_bits
            > GATHER_IN_OUT_RATIO as i64 * (gather_out_size * in_bits + gather_out_size * out_bits)
    }
}

impl RewritePattern for MoveConvertAfterGather {
    fn name(&self) -> &'static str {
        "MoveConvertAfterGather"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/swap_operations_with_gather_and_slice.cpp:177-244"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(GATHER())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        let input = rw.ctx.op(op).operands[0];
        let Some(convert) = rw.ctx.defining_op(input) else {
            return Ok(false);
        };
        if rw.ctx.op(convert).name != CONVERT() {
            return Ok(false);
        }
        let convert_one_use = rw.ctx.value(rw.ctx.op(convert).results[0]).uses.len() == 1;
        if !convert_one_use {
            return Ok(false);
        }
        if !Self::is_beneficial(rw.ctx, convert, op) {
            return Ok(false);
        }
        let convert_loc = rw.ctx.op(convert).loc.clone().unwrap_or_default();
        let convert_input = rw.ctx.op(convert).operands[0];
        let dst = dst_elem_type(rw.ctx, convert);
        let gather_loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
        // IE::GatherOp::create then IE::ConvertOp::create at the
        // gather's insertion point (the new pair lands before it).
        let new_gather = create_gather(rw.ctx, op, &gather_loc, convert_input, op, dst);
        let gather_res = rw.ctx.op(new_gather).results[0];
        let mut out_ty = rw.ctx.value(gather_res).ty.clone();
        out_ty.elem_type = dst;
        let new_convert = crate::vpux::ir::create_op_at(
            rw.ctx,
            CONVERT(),
            vec![gather_res],
            vec![out_ty],
            Some(convert_loc),
            crate::vpux::ir::InsertPos::Before(op),
        );
        rw.ctx.set_attr(
            new_convert,
            "dst_elem_type",
            crate::vpux::ir::Attribute::Str(dst.name().to_string()),
        );
        let new_res = rw.ctx.op(new_convert).results[0];
        // rewriter.replaceOp(gatherOp, newConvert.getOutput())
        let gather_out = rw.ctx.op(op).results[0];
        rw.ctx.replace_all_uses_with(gather_out, new_res);
        rw.erase_op(op);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// MoveConvertBeforeGather (:246-352)
// ---------------------------------------------------------------------------

struct MoveConvertBeforeGather;

impl RewritePattern for MoveConvertBeforeGather {
    fn name(&self) -> &'static str {
        "MoveConvertBeforeGather"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/swap_operations_with_gather_and_slice.cpp:246-352"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(CONVERT())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        // Match: GatherOp -> [AffineReshapeOp ->] ConvertOp (:288-299).
        let input = rw.ctx.op(op).operands[0];
        let input_def = rw.ctx.defining_op(input);
        let (reshape_op, gather_op) = match input_def {
            Some(d) if rw.ctx.op(d).name == AFFINE_RESHAPE() => {
                let one_use = rw.ctx.value(input).uses.len() == 1;
                if !one_use {
                    return Ok(false);
                }
                let ar_input = rw.ctx.op(d).operands[0];
                let gather = rw.ctx.defining_op(ar_input);
                (Some(d), gather)
            }
            Some(d) => (None, Some(d)),
            None => (None, None),
        };
        let Some(gather) = gather_op else {
            return Ok(false);
        };
        if rw.ctx.op(gather).name != GATHER() {
            return Ok(false);
        }
        if rw.ctx.value(rw.ctx.op(gather).results[0]).uses.len() != 1 {
            return Ok(false);
        }
        // Condition 1 (:303-308): the convert must reduce the element
        // byte size.
        let in_bits = rw.ctx.value(input).ty.elem_type.bit_width();
        let out_bits = rw
            .ctx
            .value(rw.ctx.op(op).results[0])
            .ty
            .elem_type
            .bit_width();
        if out_bits >= in_bits {
            return Ok(false);
        }
        // Condition 2 (:310-317): the gather must not increase the
        // element count.
        let gather_input = rw.ctx.op(gather).operands[0];
        let (Some(gather_in_elems), Some(convert_in_elems)) = (
            total_size_of(rw.ctx, gather_input),
            total_size_of(rw.ctx, input),
        ) else {
            return Ok(false);
        };
        if gather_in_elems > convert_in_elems {
            return Ok(false);
        }
        let dst = dst_elem_type(rw.ctx, op);
        // Hoist Convert before Gather (:320-332).
        let convert_loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
        let new_convert_loc = append_loc_str(&convert_loc, "pre_gather");
        let mut out_ty = rw.ctx.value(gather_input).ty.clone();
        out_ty.elem_type = dst;
        let new_convert = crate::vpux::ir::create_op_at(
            rw.ctx,
            CONVERT(),
            vec![gather_input],
            vec![out_ty],
            Some(new_convert_loc),
            crate::vpux::ir::InsertPos::Before(op),
        );
        rw.ctx.set_attr(
            new_convert,
            "dst_elem_type",
            crate::vpux::ir::Attribute::Str(dst.name().to_string()),
        );
        let new_convert_res = rw.ctx.op(new_convert).results[0];
        // Re-create Gather on the converted input (:329-332).
        let gather_loc = rw.ctx.op(gather).loc.clone().unwrap_or_default();
        let new_gather = create_gather(rw.ctx, op, &gather_loc, new_convert_res, gather, dst);
        let mut result = rw.ctx.op(new_gather).results[0];
        // The optional trailing AffineReshape re-creation (:334-337).
        if let Some(reshape) = reshape_op {
            let reshape_loc = rw.ctx.op(reshape).loc.clone().unwrap_or_default();
            let dim_mapping = rw
                .ctx
                .get_attr(reshape, "dim_mapping")
                .cloned()
                .expect("AffineReshape dim_mapping");
            let shape_value = match rw.ctx.get_attr(reshape, "shape_value") {
                Some(crate::vpux::ir::Attribute::IntArray(v)) => v.clone(),
                _ => panic!("AffineReshape without shape_value"),
            };
            let mut out_ty = rw.ctx.value(rw.ctx.op(reshape).results[0]).ty.clone();
            out_ty.elem_type = dst;
            let new_reshape = crate::vpux::ir::create_op_at(
                rw.ctx,
                AFFINE_RESHAPE(),
                vec![result],
                vec![out_ty],
                Some(reshape_loc),
                crate::vpux::ir::InsertPos::Before(op),
            );
            rw.ctx.set_attr(new_reshape, "dim_mapping", dim_mapping);
            rw.ctx.set_attr(
                new_reshape,
                "shape_value",
                crate::vpux::ir::Attribute::IntArray(shape_value),
            );
            result = rw.ctx.op(new_reshape).results[0];
        }
        // rewriter.replaceOp(convertOp, result) + the erases
        // (:339-345).
        let old_res = rw.ctx.op(op).results[0];
        rw.ctx.replace_all_uses_with(old_res, result);
        rw.erase_op(op);
        if let Some(reshape) = reshape_op {
            rw.erase_op(reshape);
        }
        rw.erase_op(gather);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// The pass
// ---------------------------------------------------------------------------

pub struct SwapOperationsWithGatherAndSlicePass;

impl Pass for SwapOperationsWithGatherAndSlicePass {
    fn name(&self) -> &'static str {
        "IE.swap-operations-with-gather-and-slice"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/swap_operations_with_gather_and_slice.cpp:1537-1560 (safeRunOnFunc)"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = crate::vpux::ir::rewriter::PatternSet::new();
            set.add(Box::new(MoveConvertAfterGather));
            set.add(Box::new(MoveConvertBeforeGather));
            drivers::apply_patterns_greedily(module, body, set, 10).map_err(|e| PassError {
                pass: "IE.swap-operations-with-gather-and-slice",
                message: e,
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{Attribute, OpBuilder, ValueId};

    fn ty(shape: Vec<i64>, elem: ElemType) -> NdType {
        let rank = shape.len();
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(rank),
            elem,
            MemoryKind::DDR,
        )
    }

    fn build_func(ctx: &mut IrContext) -> crate::vpux::ir::BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    fn convert(
        b: &mut OpBuilder,
        input: ValueId,
        out_ty: NdType,
        dst: ElemType,
        loc: &str,
        body: crate::vpux::ir::BlockId,
    ) -> OpId {
        let op = b.create(CONVERT(), vec![input], vec![out_ty], body);
        b.ctx()
            .set_attr(op, "dst_elem_type", Attribute::Str(dst.name().into()));
        b.ctx().op_mut(op).loc = Some(loc.into());
        op
    }

    fn gather(
        b: &mut OpBuilder,
        data: ValueId,
        out_ty: NdType,
        loc: &str,
        body: crate::vpux::ir::BlockId,
    ) -> OpId {
        let idx = b.create(
            OpName::new("const", "Declare"),
            vec![],
            vec![ty(vec![1, 1, 4], ElemType::I32)],
            body,
        );
        let idxv = b.ctx().op(idx).results[0];
        let g = b.create(GATHER(), vec![data, idxv], vec![out_ty], body);
        b.ctx().set_attr(
            g,
            "axis_value",
            Attribute::Int {
                value: 0,
                width: 64,
            },
        );
        b.ctx().set_attr(
            g,
            "batch_dims",
            Attribute::Int {
                value: 0,
                width: 64,
            },
        );
        b.ctx().set_attr(
            g,
            "indices_rank",
            Attribute::Int {
                value: 3,
                width: 64,
            },
        );
        b.ctx().op_mut(g).loc = Some(loc.into());
        g
    }

    /// THE DEEPSEEK FORM (the member entering swap-operations-with-
    /// gather-and-slice): Convert(si64->f16) -> AR[4,1] -> Gather(f16)
    /// -> AR -> Convert(f16->i8) — the f16->i8 convert sinks below the
    /// Gather (".pre_gather" loc), the Gather and trailing AR retype
    /// i8, the head convert stays.
    #[test]
    fn deepseek_mask_chain_sinks_the_bridge_convert() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let (head, ar1, g, ar2, bridge) = {
            let arg = ctx.add_block_arg(body, ty(vec![1, 4], ElemType::I64));
            let mut b = OpBuilder::new(&mut ctx);
            let head = convert(
                &mut b,
                arg,
                ty(vec![1, 4], ElemType::F16),
                ElemType::F16,
                "to/Convert",
                body,
            );
            let hv = b.ctx().op(head).results[0];
            let ar1 = b.create(
                AFFINE_RESHAPE(),
                vec![hv],
                vec![ty(vec![4, 1], ElemType::F16)],
                body,
            );
            b.ctx().set_attr(
                ar1,
                "dim_mapping",
                crate::vpux::dialect::ie::ar_dim_mapping_attr(&[vec![0, 1]]),
            );
            b.ctx()
                .set_attr(ar1, "shape_value", Attribute::IntArray(vec![4, 1]));
            b.ctx().op_mut(ar1).loc = Some("index/Reshape".into());
            let a1v = b.ctx().op(ar1).results[0];
            let g = gather(
                &mut b,
                a1v,
                ty(vec![1, 1, 4], ElemType::F16),
                "index/Gather",
                body,
            );
            let gv = b.ctx().op(g).results[0];
            let ar2 = b.create(
                AFFINE_RESHAPE(),
                vec![gv],
                vec![ty(vec![1, 4], ElemType::F16)],
                body,
            );
            b.ctx().set_attr(
                ar2,
                "dim_mapping",
                crate::vpux::dialect::ie::ar_dim_mapping_attr(&[vec![0, 1, 2]]),
            );
            b.ctx()
                .set_attr(ar2, "shape_value", Attribute::IntArray(vec![1, 4]));
            b.ctx().op_mut(ar2).loc = Some("index/Reshape_12".into());
            let a2v = b.ctx().op(ar2).results[0];
            let bridge = convert(
                &mut b,
                a2v,
                ty(vec![1, 4], ElemType::I8),
                ElemType::I8,
                "index/Reshape_12.converted_to_i8",
                body,
            );
            (head, ar1, g, ar2, bridge)
        };
        {
            let mut b = OpBuilder::new(&mut ctx);
            let bv = b.ctx().op(bridge).results[0];
            let and = b.create(
                OpName::new("IE", "BitwiseAnd"),
                vec![bv, bv],
                vec![ty(vec![1, 4], ElemType::I8)],
                body,
            );
            b.ctx()
                .set_attr(and, "auto_broadcast", Attribute::Str("NUMPY".into()));
            let av = b.ctx().op(and).results[0];
            b.create(OpName::new("func", "return"), vec![av], vec![], body);
        }
        SwapOperationsWithGatherAndSlicePass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        // the head convert survives untouched
        assert!(ctx.op(head).block.is_some());
        // the bridge convert moved below the AR1 (pre-gather), reading
        // AR1's f16 output, at the .pre_gather loc
        assert!(!ctx.op(bridge).block.is_some());
        let converts: Vec<OpId> = ctx
            .walk_block(body)
            .into_iter()
            .filter(|&o| ctx.op(o).name == CONVERT())
            .collect();
        assert_eq!(converts.len(), 2);
        let moved = converts
            .into_iter()
            .find(|&o| {
                ctx.op(o).loc.as_deref() == Some("index/Reshape_12.converted_to_i8.pre_gather")
            })
            .expect("the moved .pre_gather convert");
        assert_eq!(dst_elem_type(&ctx, moved), ElemType::I8);
        assert_eq!(ctx.op(moved).operands[0], ctx.op(ar1).results[0]);
        // the old gather/AR2 died; the new gather + AR2' are i8
        assert!(!ctx.op(g).block.is_some());
        assert!(!ctx.op(ar2).block.is_some());
        let gathers: Vec<OpId> = ctx
            .walk_block(body)
            .into_iter()
            .filter(|&o| ctx.op(o).name == GATHER())
            .collect();
        assert_eq!(gathers.len(), 1);
        assert_eq!(ctx.op(gathers[0]).operands[0], ctx.op(moved).results[0]);
        assert_eq!(
            ctx.value(ctx.op(gathers[0]).results[0]).ty.elem_type,
            ElemType::I8
        );
        let ars: Vec<OpId> = ctx
            .walk_block(body)
            .into_iter()
            .filter(|&o| ctx.op(o).name == AFFINE_RESHAPE())
            .collect();
        assert_eq!(ars.len(), 2);
        let tail_ar = ars.into_iter().find(|&o| o != ar1).unwrap();
        assert_eq!(ctx.op(tail_ar).operands[0], ctx.op(gathers[0]).results[0]);
        assert_eq!(
            ctx.value(ctx.op(tail_ar).results[0]).ty.elem_type,
            ElemType::I8
        );
        assert_eq!(ctx.op(tail_ar).loc.as_deref(), Some("index/Reshape_12"));
        // the BitwiseAnd reads the new tail AR
        let and = ctx
            .walk_block(body)
            .into_iter()
            .find(|&o| ctx.op(o).name.op == "BitwiseAnd")
            .unwrap();
        assert_eq!(ctx.op(and).operands[0], ctx.op(tail_ar).results[0]);
    }

    /// The no-AR form: Convert -> Gather -> Convert sinks directly.
    #[test]
    fn direct_convert_above_gather_sinks() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let (arg, _head, g, bridge) = {
            let arg = ctx.add_block_arg(body, ty(vec![1, 4], ElemType::I64));
            let mut b = OpBuilder::new(&mut ctx);
            let head = convert(
                &mut b,
                arg,
                ty(vec![1, 4], ElemType::F16),
                ElemType::F16,
                "head",
                body,
            );
            let hv = b.ctx().op(head).results[0];
            let g = gather(&mut b, hv, ty(vec![1, 1, 4], ElemType::F16), "g", body);
            let gv = b.ctx().op(g).results[0];
            let bridge = convert(
                &mut b,
                gv,
                ty(vec![1, 1, 4], ElemType::I8),
                ElemType::I8,
                "bridge",
                body,
            );
            (arg, head, g, bridge)
        };
        {
            let mut b = OpBuilder::new(&mut ctx);
            let bv = b.ctx().op(bridge).results[0];
            b.create(OpName::new("func", "return"), vec![bv], vec![], body);
        }
        SwapOperationsWithGatherAndSlicePass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert!(!ctx.op(g).block.is_some());
        assert!(!ctx.op(bridge).block.is_some());
        let gathers: Vec<OpId> = ctx
            .walk_block(body)
            .into_iter()
            .filter(|&o| ctx.op(o).name == GATHER())
            .collect();
        assert_eq!(gathers.len(), 1);
        let moved_input_def = ctx.defining_op(ctx.op(gathers[0]).operands[0]).unwrap();
        assert_eq!(ctx.op(moved_input_def).name, CONVERT());
        assert_eq!(dst_elem_type(&ctx, moved_input_def), ElemType::I8);
        assert_eq!(
            ctx.op(moved_input_def).loc.as_deref(),
            Some("bridge.pre_gather")
        );
        // the head + moved pair is ADJACENT here (no reshape between
        // them, unlike the DeepSeek carrier), so the driver's shared
        // fold table (the FuseConverts chain fold) collapses them into
        // the single si64->i8 convert at the moved op's loc.
        assert_eq!(dst_elem_type(&ctx, moved_input_def), ElemType::I8);
        assert_eq!(ctx.op(moved_input_def).operands[0], arg);
        let converts: Vec<OpId> = ctx
            .walk_block(body)
            .into_iter()
            .filter(|&o| ctx.op(o).name == CONVERT())
            .collect();
        assert_eq!(converts.len(), 1);
    }

    /// The declining form: a convert that GROWS the element width does
    /// not sink (Condition 1), and a beneficial-after-gather shape does
    /// not oscillate (the ratio gates of MoveConvertAfterGather).
    #[test]
    fn widening_convert_declines() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let (_head, g) = {
            let arg = ctx.add_block_arg(body, ty(vec![1, 4], ElemType::I8));
            let mut b = OpBuilder::new(&mut ctx);
            let head = convert(
                &mut b,
                arg,
                ty(vec![1, 4], ElemType::I8),
                ElemType::I8,
                "head",
                body,
            );
            let hv = b.ctx().op(head).results[0];
            let g = gather(&mut b, hv, ty(vec![1, 1, 4], ElemType::I8), "g", body);
            let gv = b.ctx().op(g).results[0];
            // f16->f32 grows the element: MoveConvertBeforeGather's
            // Condition 1 declines.
            let widen = convert(
                &mut b,
                gv,
                ty(vec![1, 1, 4], ElemType::F32),
                ElemType::F32,
                "widen",
                body,
            );
            let wv = b.ctx().op(widen).results[0];
            b.create(OpName::new("func", "return"), vec![wv], vec![], body);
            (head, g)
        };
        SwapOperationsWithGatherAndSlicePass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert!(ctx.op(g).block.is_some(), "the gather must not move");
        let ret = ctx
            .walk_block(body)
            .into_iter()
            .find(|&o| ctx.op(o).name == OpName::new("func", "return"))
            .unwrap();
        let chain_is_unchanged = ctx
            .defining_op(ctx.op(ret).operands[0])
            .map(|o| ctx.op(o).loc.as_deref() == Some("widen"))
            .unwrap_or(false);
        assert!(chain_is_unchanged);
    }
}
