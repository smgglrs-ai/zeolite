//! `IE::createConvertNonConstantPadToSliceAndConcatPass` —
//! dialect/IE/transforms/passes/
//! convert_non_constant_pad_to_slice_and_concat.cpp (211 l), 1:1.
//!
//! The pipeline position: the 17th member of
//! `buildAdjustForVPUPipeline` (dialect/IE/transforms/pipelines.cpp:396)
//! — right after ConvertNegativePadToSlice (the CONSTANT-mode pads the
//! negative-pad pass leaves are ConvertPadToConcat's; the EDGE/REFLECT
//! ones are this pass's).
//!
//! shouldConvertPadOp (:27-48): dynamic tensors decline; the
//! SEPtrs-enabled decline (:38-44) is interface-gated — IE::PadOp does
//! not implement IE::SEOpInterface (data_movement.td:415-452 carries
//! no SE trait), so the dyn_cast is null and the gate never fires on
//! this op class (recorded judgment; the module config read is not
//! modeled because the arm is unreachable for Pad); only
//! IE::PadMode::EDGE and IE::PadMode::REFLECT proceed (:47).
//!
//! NonConstantPadConverter (:153-185): per axis from the LAST dim to
//! the first, the pad unwraps into size-1 IE.Slices and one IE.Concat
//! on the axis — EDGE (:88-117) repeats the boundary rows (begin at
//! offset 0, end at offset size-1), REFLECT (:119-151) mirrors them
//! (begin at offsets padBegin..1, end at size-1-idx for idx 1..padEnd).
//! The driver is walkAndApplyPatterns (:200 — a single walk); the
//! substrate's greedy driver reaches the same state (the products
//! carry no IE.Pad to re-fire on).

use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers::apply_patterns_greedily;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const PAD: fn() -> OpName = || OpName::new("IE", "Pad");
const SLICE: fn() -> OpName = || OpName::new("IE", "Slice");
const CONCAT: fn() -> OpName = || OpName::new("IE", "Concat");

const EDGE: &str = "#IE.pad_mode<EDGE>";
const REFLECT: &str = "#IE.pad_mode<REFLECT>";

fn is_dynamic(ctx: &IrContext, op: OpId) -> bool {
    let od = ctx.op(op);
    od.operands
        .iter()
        .chain(od.results.iter())
        .any(|&v| ctx.value(v).ty.shape.is_dynamic())
}

/// The size-1 slice on `pad_axis` at `offset` (:95-102 / :127-133).
/// Created ops land immediately before the Pad (the rewriter's
/// insertion point — mlir's `setInsertionPoint(padOp)`).
fn slice_data(
    rw: &mut PatternRewriter,
    anchor: OpId,
    input: ValueId,
    input_shape: &[i64],
    pad_axis: usize,
    offset: i64,
    loc: String,
) -> Result<ValueId, String> {
    let mut offsets = vec![0i64; input_shape.len()];
    let mut sizes = input_shape.to_vec();
    offsets[pad_axis] = offset;
    sizes[pad_axis] = 1;
    let in_ty = rw.ctx.value(input).ty.clone();
    let mut out_shape = input_shape.to_vec();
    out_shape[pad_axis] = 1;
    let out_ty = crate::vpux::ir::types::NdType::new(
        crate::vpux::ir::types::Shape(out_shape),
        crate::vpux::ir::types::DimsOrder::from_num_dims(in_ty.shape.rank()),
        in_ty.elem_type.clone(),
        in_ty.mem_kind,
    );
    let slice = rw.create_before(anchor, SLICE(), vec![input], vec![out_ty]);
    rw.ctx.op_mut(slice).loc = Some(loc);
    rw.ctx
        .set_attr(slice, "static_offsets", Attribute::IntArray(offsets));
    rw.ctx
        .set_attr(slice, "static_sizes", Attribute::IntArray(sizes));
    Ok(rw.ctx.op(slice).results[0])
}

/// The axis Concat (:116 / :150) — per_axis + the grown result type
/// (the INPUT's axis size + both pads; the first subslice's axis dim
/// is 1).
fn concat_axis(
    rw: &mut PatternRewriter,
    anchor: OpId,
    input: ValueId,
    subslices: Vec<ValueId>,
    pad_axis: usize,
    pad_begin: i64,
    pad_end: i64,
    loc: String,
) -> Result<ValueId, String> {
    let in_ty = rw.ctx.value(input).ty.clone();
    let mut out_shape = in_ty.shape.raw().to_vec();
    out_shape[pad_axis] += pad_begin + pad_end;
    let out_ty = crate::vpux::ir::types::NdType::new(
        crate::vpux::ir::types::Shape(out_shape),
        crate::vpux::ir::types::DimsOrder::from_num_dims(in_ty.shape.rank()),
        in_ty.elem_type.clone(),
        in_ty.mem_kind,
    );
    let concat = rw.create_before(anchor, CONCAT(), subslices, vec![out_ty]);
    rw.ctx.op_mut(concat).loc = Some(loc);
    rw.ctx.set_attr(
        concat,
        "per_axis",
        Attribute::Int {
            value: pad_axis as i64,
            width: 64,
        },
    );
    Ok(rw.ctx.op(concat).results[0])
}

/// convertPerAxisForEdgePad (:88-117).
fn convert_per_axis_for_edge_pad(
    rw: &mut PatternRewriter,
    anchor: OpId,
    input: ValueId,
    pad_begin: i64,
    pad_end: i64,
    pad_axis: usize,
    loc: &str,
) -> Result<ValueId, String> {
    if pad_end == 0 && pad_begin == 0 {
        return Ok(input);
    }
    let input_shape = rw.ctx.value(input).ty.shape.raw().to_vec();
    let mut sub_slices = Vec::new();
    for i in 0..pad_begin {
        sub_slices.push(slice_data(
            rw,
            anchor,
            input,
            &input_shape,
            pad_axis,
            0,
            crate::vpux::dialect::ie::append_loc_str(loc, &format!("slice_0_edge_forward_{i}")),
        )?);
    }
    sub_slices.push(input);
    for i in 0..pad_end {
        sub_slices.push(slice_data(
            rw,
            anchor,
            input,
            &input_shape,
            pad_axis,
            input_shape[pad_axis] - 1,
            crate::vpux::dialect::ie::append_loc_str(
                loc,
                &format!("slice_{}_edge_backward_{i}", input_shape[pad_axis] - 1),
            ),
        )?);
    }
    concat_axis(
        rw,
        anchor,
        input,
        sub_slices,
        pad_axis,
        pad_begin,
        pad_end,
        loc.to_string(),
    )
}

/// convertPerAxisForReflectPad (:119-151).
fn convert_per_axis_for_reflect_pad(
    rw: &mut PatternRewriter,
    anchor: OpId,
    input: ValueId,
    pad_begin: i64,
    pad_end: i64,
    pad_axis: usize,
    loc: &str,
) -> Result<ValueId, String> {
    if pad_end == 0 && pad_begin == 0 {
        return Ok(input);
    }
    let input_shape = rw.ctx.value(input).ty.shape.raw().to_vec();
    let mut sub_slices = Vec::new();
    for idx in (1..=pad_begin).rev() {
        sub_slices.push(slice_data(
            rw,
            anchor,
            input,
            &input_shape,
            pad_axis,
            idx,
            crate::vpux::dialect::ie::append_loc_str(loc, &format!("slice_{idx}_reflect_forward")),
        )?);
    }
    sub_slices.push(input);
    for idx in 1..=pad_end {
        let offset = input_shape[pad_axis] - 1 - idx;
        sub_slices.push(slice_data(
            rw,
            anchor,
            input,
            &input_shape,
            pad_axis,
            offset,
            crate::vpux::dialect::ie::append_loc_str(
                loc,
                &format!("slice_{offset}_reflect_backward"),
            ),
        )?);
    }
    concat_axis(
        rw,
        anchor,
        input,
        sub_slices,
        pad_axis,
        pad_begin,
        pad_end,
        loc.to_string(),
    )
}

struct NonConstantPadConverter;

impl RewritePattern for NonConstantPadConverter {
    fn name(&self) -> &'static str {
        "ConvertNonConstantPadToSliceAndConcatPass::NonConstantPadConverter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_non_constant_pad_to_slice_and_concat.cpp:153-185"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(PAD())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != PAD() {
            return Ok(false);
        }
        // (:27-48) shouldConvertPadOp
        if is_dynamic(rw.ctx, op) {
            return Ok(false);
        }
        let mode = match rw.ctx.get_attr(op, "mode") {
            Some(Attribute::Opaque(m)) => m.trim().to_string(),
            _ => return Ok(false),
        };
        let edge = mode == EDGE;
        let reflect = mode == REFLECT;
        if !edge && !reflect {
            return Ok(false);
        }
        // (:161-164) — the pads ATTRs (VPUX_THROW_UNLESS when missing)
        let pads_begin = rw
            .ctx
            .get_attr(op, "pads_begin_attr")
            .and_then(|a| a.as_int_array().map(|v| v.to_vec()))
            .ok_or_else(|| {
                "ConvertNonConstantPadToSliceAndConcat: cannot get pad begin and pad end value"
                    .to_string()
            })?;
        let pads_end = rw
            .ctx
            .get_attr(op, "pads_end_attr")
            .and_then(|a| a.as_int_array().map(|v| v.to_vec()))
            .ok_or_else(|| {
                "ConvertNonConstantPadToSliceAndConcat: cannot get pad begin and pad end value"
                    .to_string()
            })?;

        // (:166-178) — per axis from the LAST dim up
        let pad_loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
        let mut input = rw.ctx.op(op).operands[0];
        let input_rank = rw.ctx.value(input).ty.shape.rank();
        for axis in (0..input_rank).rev() {
            let new_loc =
                crate::vpux::dialect::ie::append_loc_str(&pad_loc, &format!("pad_axis_{axis}"));
            if reflect {
                input = convert_per_axis_for_reflect_pad(
                    rw,
                    op,
                    input,
                    pads_begin[axis],
                    pads_end[axis],
                    axis,
                    &new_loc,
                )?;
            }
            if edge {
                input = convert_per_axis_for_edge_pad(
                    rw,
                    op,
                    input,
                    pads_begin[axis],
                    pads_end[axis],
                    axis,
                    &new_loc,
                )?;
            }
        }
        // (:180) — replaceOp(padOp, input)
        rw.replace_op(op, &[input]);
        Ok(true)
    }
}

pub struct ConvertNonConstantPadToSliceAndConcatPass;

impl Pass for ConvertNonConstantPadToSliceAndConcatPass {
    fn name(&self) -> &'static str {
        "IE.convert-non-constant-pad-to-slice-and-concat"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_non_constant_pad_to_slice_and_concat.cpp:27-211 + pipelines.cpp:396"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(NonConstantPadConverter));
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
    use crate::vpux::ir::{BlockId, OpBuilder};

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

    /// The convert2DReflectPad lit case: [1,8,13,29] REFLECT
    /// pads [0,0,1,2]/[0,0,2,1] -> the W-axis concat first
    /// ([slice@2, slice@1, input, slice@27] on axis 3 -> [.., 32]),
    /// then the H-axis concat over it
    /// ([slice@1, concat0, slice@11, slice@10] on axis 2 -> [.., 16, 32]).
    #[test]
    fn test_2d_reflect_pad() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let in_ty = ty(vec![1, 8, 13, 29], ElemType::F16);
        let pad_op = {
            let mut b = OpBuilder::new(&mut ctx);
            let src = b.create(
                OpName::new("IE", "FakeQuantize"),
                vec![],
                vec![in_ty.clone()],
                body,
            );
            let in_v = b.ctx().op(src).results[0];
            let pad_op = b.create(
                OpName::new("IE", "Pad"),
                vec![in_v],
                vec![ty(vec![1, 8, 16, 32], ElemType::F16)],
                body,
            );
            let pad_res = b.ctx().op(pad_op).results[0];
            b.create(OpName::new("func", "return"), vec![pad_res], vec![], body);
            pad_op
        };
        ctx.set_attr(pad_op, "mode", Attribute::Opaque(REFLECT.into()));
        ctx.set_attr(
            pad_op,
            "pads_begin_attr",
            Attribute::IntArray(vec![0, 0, 1, 2]),
        );
        ctx.set_attr(
            pad_op,
            "pads_end_attr",
            Attribute::IntArray(vec![0, 0, 2, 1]),
        );

        let mut pass = ConvertNonConstantPadToSliceAndConcatPass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();

        let ops = ctx.walk_block(body);
        // no Pad survives; the graph is FQ + 6 slices + 2 concats + return
        assert!(ops.iter().all(|&o| ctx.op(o).name != PAD()));
        let slices: Vec<&OpId> = ops.iter().filter(|&&o| ctx.op(o).name == SLICE()).collect();
        let concats: Vec<&OpId> = ops
            .iter()
            .filter(|&&o| ctx.op(o).name == CONCAT())
            .collect();
        assert_eq!(slices.len(), 6, "3 W + 3 H slices");
        assert_eq!(concats.len(), 2);
        // the W-axis concat (axis 3, 4 inputs) precedes the H-axis one
        let mut sorted = concats.clone();
        sorted.sort_by_key(|&&o| ops.iter().position(|&x| x == o).unwrap());
        let (w, h) = (sorted[0], sorted[1]);
        let axis_of = |o: &OpId| match ctx.get_attr(*o, "per_axis") {
            Some(Attribute::Int { value, .. }) => Some(*value),
            _ => None,
        };
        assert_eq!(axis_of(w), Some(3));
        assert_eq!(axis_of(h), Some(2));
        assert_eq!(ctx.op(*w).operands.len(), 4);
        assert_eq!(ctx.op(*h).operands.len(), 4);
        // the H concat's second input is the W concat (the lit chain)
        assert_eq!(ctx.op(*h).operands[1], ctx.op(*w).results[0]);
        // the W concat's offsets/sizes pattern: first slice at offset 2,
        // second at 1, input, then 29-1-1 = 27
        let slice_offsets = |value: crate::vpux::ir::ValueId| {
            let def = ctx.defining_op(value).expect("slice definer");
            ctx.get_attr(def, "static_offsets")
                .and_then(|a| a.as_int_array().map(|v| v.to_vec()))
        };
        assert_eq!(
            slice_offsets(ctx.op(*w).operands[0]),
            Some(vec![0, 0, 0, 2]),
            "reflect begin: offset = pad_begin"
        );
        assert_eq!(
            slice_offsets(ctx.op(*w).operands[3]),
            Some(vec![0, 0, 0, 27])
        );
        // the final result shape
        let ret = ops
            .iter()
            .find(|&&o| ctx.op(o).name == OpName::new("func", "return"))
            .unwrap();
        let h_res = ctx.value(ctx.op(*h).results[0]);
        assert_eq!(ctx.op(*ret).operands[0], ctx.op(*h).results[0]);
        assert_eq!(h_res.ty.shape.raw(), &[1, 8, 16, 32]);
    }

    /// EDGE repeats the boundary rows: begin slices at offset 0, end
    /// slices at offset size-1 (the convert2DEdgePad lit case).
    #[test]
    fn test_2d_edge_pad() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let in_ty = ty(vec![1, 8, 13, 29], ElemType::F16);
        let pad_op = {
            let mut b = OpBuilder::new(&mut ctx);
            let src = b.create(
                OpName::new("IE", "FakeQuantize"),
                vec![],
                vec![in_ty.clone()],
                body,
            );
            let in_v = b.ctx().op(src).results[0];
            let pad_op = b.create(
                OpName::new("IE", "Pad"),
                vec![in_v],
                vec![ty(vec![1, 8, 16, 32], ElemType::F16)],
                body,
            );
            let pad_res = b.ctx().op(pad_op).results[0];
            b.create(OpName::new("func", "return"), vec![pad_res], vec![], body);
            pad_op
        };
        ctx.set_attr(pad_op, "mode", Attribute::Opaque(EDGE.into()));
        ctx.set_attr(
            pad_op,
            "pads_begin_attr",
            Attribute::IntArray(vec![0, 0, 1, 2]),
        );
        ctx.set_attr(
            pad_op,
            "pads_end_attr",
            Attribute::IntArray(vec![0, 0, 2, 1]),
        );

        let mut pass = ConvertNonConstantPadToSliceAndConcatPass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();

        let ops = ctx.walk_block(body);
        assert!(ops.iter().all(|&o| ctx.op(o).name != PAD()));
        let concats: Vec<OpId> = ops
            .iter()
            .filter(|&&o| ctx.op(o).name == CONCAT())
            .copied()
            .collect();
        assert_eq!(concats.len(), 2);
        let w = concats
            .iter()
            .find(|&&c| {
                ctx.get_attr(c, "per_axis")
                    .map(|a| matches!(a, Attribute::Int { value: 3, .. }))
                    .unwrap_or(false)
            })
            .copied()
            .unwrap();
        // edge: begin slices at offset 0, end slices at 29-1 = 28
        let slice_offsets = |value: crate::vpux::ir::ValueId| {
            let def = ctx.defining_op(value).expect("slice definer");
            ctx.get_attr(def, "static_offsets")
                .and_then(|a| a.as_int_array().map(|v| v.to_vec()))
        };
        assert_eq!(slice_offsets(ctx.op(w).operands[0]), Some(vec![0, 0, 0, 0]));
        assert_eq!(
            slice_offsets(ctx.op(w).operands[3]),
            Some(vec![0, 0, 0, 28])
        );
    }

    /// CONSTANT-mode pads decline (ConvertPadToConcat's class).
    #[test]
    fn test_constant_mode_declines() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let in_ty = ty(vec![1, 8, 13, 29], ElemType::F16);
        let mut b = OpBuilder::new(&mut ctx);
        let src = b.create(
            OpName::new("IE", "FakeQuantize"),
            vec![],
            vec![in_ty.clone()],
            body,
        );
        let in_v = b.ctx().op(src).results[0];
        let pad_op = b.create(
            OpName::new("IE", "Pad"),
            vec![in_v],
            vec![ty(vec![1, 8, 14, 30], ElemType::F16)],
            body,
        );
        let pad_res = b.ctx().op(pad_op).results[0];
        b.create(OpName::new("func", "return"), vec![pad_res], vec![], body);
        drop(b);
        ctx.set_attr(
            pad_op,
            "mode",
            Attribute::Opaque("#IE.pad_mode<CONSTANT>".into()),
        );

        let mut pass = ConvertNonConstantPadToSliceAndConcatPass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();
        assert!(ctx.walk_block(body).iter().any(|&o| o == pad_op));
    }
}
