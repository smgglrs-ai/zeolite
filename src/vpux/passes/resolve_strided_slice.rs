//! `IE::ResolveStridedSlicePass` — dialect/IE/transforms/passes/
//! resolve_strided_slice.cpp (255 l), 1:1.
//!
//! THE MILE-13 STRIDEDSLICE +56 ROW OWNER (dump-first pinned): the
//! reference resolves every attr-form IE.StridedSlice to
//! IE.Slice(+IE.Reshape) at this pass' four pinned sites (probe-ds13-bcc:
//! the rotate-half chains enter ConvertBranchesConcatToConv as IE.Slice
//! with the VariadicSplit_ locs — member 7's ConvertVariadicSplitTo-
//! StridedSlice products, resolved here). Our walk kept the 56 exit
//! StridedSlices because this pass was a gap; ours also folded the 56
//! identity windows later (member 44/45 DCE) where the reference had
//! already resolved them at the first site.
//!
//! The plan builder is ov's `make_slice_plan` (ov-src
//! src/core/src/op/util/slice_plan.cpp:15-199) — the desugaring of
//! begins/ends/strides + the five masks into absolute begins/ends/
//! strides + reshape_out_shape + reverse_axes, translated 1:1 below.

use crate::vpux::dialect::ie;
use crate::vpux::ir::rewriter::{PatternRewriter, RewritePattern};
use crate::vpux::ir::types::{MemoryKind, NdType, Shape};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{drivers, Pass, PassContext, PassError};
use std::collections::BTreeSet;

/// ov `SlicePlan` (slice_plan.hpp:31-46).
#[derive(Default, Debug)]
pub(crate) struct SlicePlan {
    pub(crate) begins: Vec<i64>,
    pub(crate) ends: Vec<i64>,
    pub(crate) strides: Vec<i64>,
    pub(crate) reshape_in_shape: Vec<i64>,
    pub(crate) reshape_out_shape: Vec<i64>,
    pub(crate) reverse_axes: BTreeSet<usize>,
}

/// ov slice_plan.cpp:15-199 `make_slice_plan` — 1:1 (the masks are the
/// ov AxisSets: the axis indices whose mask entry is 1).
#[allow(clippy::too_many_arguments)]
pub(crate) fn make_slice_plan(
    input_shape: &[i64],
    begins: &[i64],
    ends: &[i64],
    strides: &[i64],
    lower_bounds_mask: &BTreeSet<usize>,
    upper_bounds_mask: &BTreeSet<usize>,
    new_axis_mask: &BTreeSet<usize>,
    shrink_axis_mask: &BTreeSet<usize>,
    ellipsis_mask: &BTreeSet<usize>,
) -> Result<SlicePlan, String> {
    if begins.len() != ends.len() || ends.len() != strides.len() {
        return Err("make_slice_plan: begins/ends/strides rank mismatch".into());
    }
    let num_slice_indices = begins.len();

    let mut num_real_axes = 0usize;
    let mut num_shrink_axes = 0usize;
    let mut num_new_axes = 0usize;
    let mut ellipsis_found = false;
    for i in 0..num_slice_indices {
        if ellipsis_mask.contains(&i) {
            if ellipsis_found {
                return Err("make_slice_plan: multiple ellipses".into());
            }
            ellipsis_found = true;
        } else if new_axis_mask.contains(&i) {
            num_new_axes += 1;
        } else {
            if shrink_axis_mask.contains(&i) {
                num_shrink_axes += 1;
            }
            num_real_axes += 1;
        }
    }
    if num_real_axes > input_shape.len() {
        return Err(format!(
            "make_slice_plan: num_real_axes={num_real_axes} > input rank {}",
            input_shape.len()
        ));
    }

    let ellipsis_size = input_shape.len() - num_real_axes;

    let mut p = SlicePlan {
        begins: vec![0; num_real_axes + ellipsis_size],
        ends: vec![0; num_real_axes + ellipsis_size],
        strides: vec![0; num_real_axes + ellipsis_size],
        reshape_in_shape: vec![0; num_real_axes + ellipsis_size],
        reshape_out_shape: vec![0; num_new_axes + num_real_axes + ellipsis_size - num_shrink_axes],
        reverse_axes: BTreeSet::new(),
    };

    let mut i_in = 0usize;
    let mut i_out = 0usize;

    macro_rules! expand_ellipsis {
        () => {
            for _ in 0..ellipsis_size {
                p.begins[i_in] = 0;
                p.ends[i_in] = input_shape[i_in];
                p.strides[i_in] = 1;
                p.reshape_in_shape[i_in] = input_shape[i_in];
                p.reshape_out_shape[i_out] = input_shape[i_in];
                i_in += 1;
                i_out += 1;
            }
        };
    }

    for i in 0..num_slice_indices {
        if new_axis_mask.contains(&i) {
            // "newaxis": reshape_out_shape gets a 1, reshape_in does not.
            p.reshape_out_shape[i_out] = 1;
            i_out += 1;
        } else if shrink_axis_mask.contains(&i) {
            let mut begin = begins[i];
            // no clipping for shrunken axes: out of bounds is an error
            if begin < -(input_shape[i_in]) || begin >= input_shape[i_in] {
                return Err(format!(
                    "make_slice_plan: shrink axis begin {begin} out of bounds for dim {}",
                    input_shape[i_in]
                ));
            }
            if begin < 0 {
                begin += input_shape[i_in];
            }
            p.begins[i_in] = begin;
            p.ends[i_in] = begin + 1;
            p.strides[i_in] = 1;
            p.reshape_in_shape[i_in] = 1;
            i_in += 1;
        } else if ellipsis_mask.contains(&i) {
            expand_ellipsis!();
        } else {
            let is_reverse = strides[i] < 0;
            let mut real_begin = begins[i];
            if lower_bounds_mask.contains(&i) {
                real_begin = if is_reverse { input_shape[i_in] - 1 } else { 0 };
            } else if real_begin < 0 {
                real_begin += input_shape[i_in];
            }
            let max_real_begin = input_shape[i_in] - if is_reverse { 1 } else { 0 };
            real_begin = real_begin.clamp(0, max_real_begin);

            let mut real_end = ends[i];
            if upper_bounds_mask.contains(&i) {
                real_end = if is_reverse { -1 } else { input_shape[i_in] };
            } else if real_end < 0 {
                real_end += input_shape[i_in];
            }
            let min_real_end = if is_reverse { -1 } else { 0 };
            real_end = real_end.clamp(min_real_end, input_shape[i_in]);

            if strides[i] == 0 {
                return Err("make_slice_plan: stride is zero".into());
            }
            let mut real_stride = strides[i].abs();

            if is_reverse {
                real_end += (real_begin - real_end - 1).max(0) % real_stride;
                std::mem::swap(&mut real_begin, &mut real_end);
                real_begin += 1;
                real_end += 1;
                p.reverse_axes.insert(i_out);
            }
            if real_end < real_begin {
                real_end = real_begin;
            }

            let dim = if real_end <= real_begin {
                0
            } else {
                (real_end - real_begin - 1) / real_stride + 1
            };
            p.reshape_in_shape[i_in] = dim;
            p.reshape_out_shape[i_out] = dim;

            let slice_size = real_end - real_begin;
            if slice_size > 0 && real_stride > slice_size {
                real_stride = slice_size;
            }
            if real_stride == slice_size {
                real_end = real_begin + 1;
                real_stride = 1;
            }

            p.begins[i_in] = real_begin;
            p.ends[i_in] = real_end;
            p.strides[i_in] = real_stride;
            i_in += 1;
            i_out += 1;
        }
    }
    if !ellipsis_found {
        expand_ellipsis!();
    }
    Ok(p)
}

/// strided_slice.cpp:107-125 `IE::StridedSliceOp::isSimplified`.
fn is_simplified(ctx: &IrContext, op: OpId) -> bool {
    let masks_all_zero = |key: &str| -> bool {
        ctx.get_attr(op, key)
            .and_then(|a| a.as_int_array())
            .map(|v| v.iter().all(|&x| x == 0))
            .unwrap_or(true)
    };
    let attr_all_positive = |key: &str| -> bool {
        ctx.get_attr(op, key)
            .and_then(|a| a.as_int_array())
            .map(|v| v.iter().all(|&x| x >= 0))
            .unwrap_or(false)
    };
    masks_all_zero("new_axis_mask")
        && masks_all_zero("shrink_axis_mask")
        && masks_all_zero("ellipsis_mask")
        && masks_all_zero("begin_mask")
        && masks_all_zero("end_mask")
        && attr_all_positive("begins")
        && attr_all_positive("ends")
}

/// resolve_strided_slice.cpp:26-58 `shouldConvertStridedSliceOp`.
fn should_convert_strided_slice(ctx: &IrContext, op: OpId) -> bool {
    let attr = |key: &str| ctx.get_attr(op, key).and_then(|a| a.as_int_array());
    if attr("begins").is_none() || attr("ends").is_none() || attr("strides").is_none() {
        return false;
    }
    // dynamic shapes stay StridedSlice (the activation-shave form); the
    // substrate's shapes are always static
    let input_shape = ctx.value(ctx.op(op).operands[0]).ty.shape.raw();
    let begins_rank = attr("begins").unwrap().len();
    let ends_rank = attr("ends").unwrap().len();
    let strides_rank = attr("strides").unwrap().len();
    let has_same_rank = begins_rank == input_shape.len()
        && ends_rank == input_shape.len()
        && strides_rank == input_shape.len();
    let strides_all_one = attr("strides").unwrap().iter().all(|&v| v == 1);
    if is_simplified(ctx, op) && !strides_all_one && has_same_rank {
        return false;
    }
    !is_simplified(ctx, op) || strides_all_one || !has_same_rank
}

/// resolve_strided_slice.cpp:94-127 `SlicePlanning::getSlicePlan` —
/// the masks are the axis sets where the mask array carries a 1.
fn get_slice_plan(ctx: &IrContext, op: OpId) -> Result<SlicePlan, String> {
    let axis_set = |key: &str| -> BTreeSet<usize> {
        let mut set = BTreeSet::new();
        if let Some(arr) = ctx.get_attr(op, key).and_then(|a| a.as_int_array()) {
            for (index, v) in arr.iter().enumerate() {
                if *v == 1 {
                    set.insert(index);
                }
            }
        }
        set
    };
    let arr = |key: &str| -> Result<Vec<i64>, String> {
        ctx.get_attr(op, key)
            .and_then(|a| a.as_int_array())
            .map(|v| v.to_vec())
            .ok_or_else(|| format!("getSlicePlan: '{key}' attr is null"))
    };
    let begins = arr("begins")?;
    let ends = arr("ends")?;
    let strides = arr("strides")?;
    let input_shape = ctx.value(ctx.op(op).operands[0]).ty.shape.raw().to_vec();
    make_slice_plan(
        &input_shape,
        &begins,
        &ends,
        &strides,
        &axis_set("begin_mask"),
        &axis_set("end_mask"),
        &axis_set("new_axis_mask"),
        &axis_set("shrink_axis_mask"),
        &axis_set("ellipsis_mask"),
    )
}

/// IE::SliceOp::create(rewriter, loc, source, offsets, sizes).
fn create_slice(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    source: ValueId,
    offsets: &[i64],
    sizes: &[i64],
) -> ValueId {
    let in_ty = rw.ctx.value(source).ty.clone();
    let out_ty = NdType::new(
        Shape(sizes.to_vec()),
        in_ty.order,
        in_ty.elem_type,
        MemoryKind::DDR,
    );
    let op = rw.create_before(
        anchor,
        OpName::new("IE", "Slice"),
        vec![source],
        vec![out_ty],
    );
    rw.ctx.op_mut(op).loc = Some(loc.to_string());
    rw.ctx
        .set_attr(op, "static_offsets", Attribute::IntArray(offsets.to_vec()));
    rw.ctx
        .set_attr(op, "static_sizes", Attribute::IntArray(sizes.to_vec()));
    rw.ctx.op(op).results[0]
}

/// IE::ConcatOp::create(rewriter, loc, inputs, Dim(axis)).
fn create_concat(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    inputs: &[ValueId],
    axis: usize,
) -> ValueId {
    let in_ty = rw.ctx.value(inputs[0]).ty.clone();
    let mut shape = in_ty.shape.raw().to_vec();
    shape[axis] = inputs
        .iter()
        .map(|&v| rw.ctx.value(v).ty.shape.raw()[axis])
        .sum();
    let out_ty = NdType::new(Shape(shape), in_ty.order, in_ty.elem_type, MemoryKind::DDR);
    let op = rw.create_before(
        anchor,
        OpName::new("IE", "Concat"),
        inputs.to_vec(),
        vec![out_ty],
    );
    rw.ctx.op_mut(op).loc = Some(loc.to_string());
    rw.ctx.set_attr(
        op,
        "per_axis",
        Attribute::Int {
            value: axis as i64,
            width: 64,
        },
    );
    rw.ctx.op(op).results[0]
}

/// resolve_strided_slice.cpp:81-232 `SlicePlanning` — the StridedSlice
/// resolver.
struct SlicePlanning;

impl RewritePattern for SlicePlanning {
    fn name(&self) -> &'static str {
        "ResolveStridedSlicePass::SlicePlanning"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/resolve_strided_slice.cpp:81-232"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(ie::STRIDED_SLICE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != ie::STRIDED_SLICE() {
            return Ok(false);
        }
        if !should_convert_strided_slice(rw.ctx, op) {
            return Ok(false);
        }
        let mut plan = get_slice_plan(rw.ctx, op)?;
        let input = rw.ctx.op(op).operands[0];
        let mut begin_attr = plan.begins.clone();

        let new_result: ValueId;
        if plan.strides.iter().any(|&v| v > 1) {
            // :142-152 — the stride>1 arm: a SIMPLIFIED StridedSlice over
            // the plan's absolute window (zeroed masks); a later site's
            // shouldConvert declines it (the activation-shave form)
            let in_ty = rw.ctx.value(input).ty.clone();
            let out_shape = plan.reshape_out_shape.clone();
            let out_ty = NdType::new(
                Shape(out_shape),
                in_ty.order,
                in_ty.elem_type,
                MemoryKind::DDR,
            );
            let zeroes = vec![0i64; plan.begins.len()];
            let new_op = rw.create_before(op, ie::STRIDED_SLICE(), vec![input], vec![out_ty]);
            rw.ctx.op_mut(new_op).loc = Some(ie::take_op_loc(rw.ctx, op, "slice_in"));
            for (k, v) in [
                ("begins", Attribute::IntArray(plan.begins.clone())),
                ("ends", Attribute::IntArray(plan.ends.clone())),
                ("strides", Attribute::IntArray(plan.strides.clone())),
                ("begin_mask", Attribute::IntArray(zeroes.clone())),
                ("end_mask", Attribute::IntArray(zeroes.clone())),
                ("new_axis_mask", Attribute::IntArray(zeroes.clone())),
                ("shrink_axis_mask", Attribute::IntArray(zeroes.clone())),
                ("ellipsis_mask", Attribute::IntArray(zeroes)),
            ] {
                rw.ctx.set_attr(new_op, k, v);
            }
            new_result = rw.ctx.op(new_op).results[0];
        } else {
            // :153-218 — the Slice arm
            let mut source = input;
            for &axis in &plan.reverse_axes {
                // :156-195 — reverse the axis via a Concat of 1-sized
                // Slices, then correct the window indices
                let in_shape = rw.ctx.value(source).ty.shape.raw().to_vec();
                let slice_nums = in_shape[axis];
                let mut concat_inputs = Vec::new();
                let mut slice_offset = vec![0i64; in_shape.len()];
                let mut slice_shape = in_shape.clone();
                slice_shape[axis] = 1;
                for i in 0..slice_nums {
                    slice_offset[axis] = i;
                    concat_inputs.push(create_slice(
                        rw,
                        op,
                        &ie::take_op_loc(rw.ctx, op, &format!("slice_{i}_{axis}")),
                        source,
                        &slice_offset,
                        &slice_shape,
                    ));
                }
                concat_inputs.reverse();
                source = create_concat(
                    rw,
                    op,
                    &ie::take_op_loc(rw.ctx, op, &format!("concat_in_{axis}")),
                    &concat_inputs,
                    axis,
                );
                let temp = plan.begins[axis];
                plan.begins[axis] = slice_nums - plan.ends[axis];
                plan.ends[axis] = slice_nums - temp;
                begin_attr = plan.begins.clone();
            }
            let mut sizes: Vec<i64> = plan
                .ends
                .iter()
                .zip(plan.begins.iter())
                .map(|(&e, &b)| e - b)
                .collect();
            let mut new_input_shape = rw.ctx.value(source).ty.shape.raw().to_vec();
            // :201-215 — merge adjacent 1-dims for rank>4 inputs
            if let Some(index) = sizes.windows(2).position(|w| w[0] == w[1]) {
                if sizes[index] == 1 && new_input_shape[index] == 1 && new_input_shape.len() > 4 {
                    sizes.remove(index);
                    let mut new_begin = plan.begins.clone();
                    new_begin.remove(index);
                    begin_attr = new_begin;
                    new_input_shape.remove(index);
                    source = ie::create_or_fold_reshape(
                        rw.ctx,
                        crate::vpux::ir::InsertPos::Before(op),
                        &ie::take_op_loc(rw.ctx, op, &format!("slice_{index}")),
                        source,
                        new_input_shape,
                    );
                }
            }
            new_result = create_slice(
                rw,
                op,
                &ie::take_op_loc(rw.ctx, op, "slice_source"),
                source,
                &begin_attr,
                &sizes,
            );
        }
        // :220-227 — the output reshape to reshape_out_shape
        let mut output_shape = plan.reshape_out_shape.clone();
        if output_shape.is_empty() {
            output_shape.push(1);
        }
        let out = ie::create_or_fold_reshape(
            rw.ctx,
            crate::vpux::ir::InsertPos::Before(op),
            &ie::take_op_loc(rw.ctx, op, "reshape_out"),
            new_result,
            output_shape,
        );
        rw.replace_op(op, &[out]);
        Ok(true)
    }
}

/// resolve_strided_slice.cpp:238-245 `safeRunOnFunc` —
/// walkAndApplyPatterns.
pub struct ResolveStridedSlicePass;

impl Pass for ResolveStridedSlicePass {
    fn name(&self) -> &'static str {
        "IE.resolve-strided-slice"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/resolve_strided_slice.cpp:238-245"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = crate::vpux::ir::rewriter::PatternSet::new();
            set.add(Box::new(SlicePlanning));
            drivers::walk_and_apply_patterns(module, body, set).map_err(|e| PassError {
                pass: "IE.resolve-strided-slice",
                message: e,
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::DimsOrder;
    use crate::vpux::ir::types::ElemType;
    use crate::vpux::ir::OpBuilder;

    fn f16(shape: Vec<i64>) -> NdType {
        let rank = shape.len();
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(rank),
            ElemType::F16,
            MemoryKind::DDR,
        )
    }

    fn build_func(ctx: &mut IrContext) -> crate::vpux::ir::BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    #[allow(clippy::too_many_arguments)]
    fn strided_slice(
        ctx: &mut IrContext,
        body: crate::vpux::ir::BlockId,
        in_ty: NdType,
        out_ty: NdType,
        begins: Vec<i64>,
        ends: Vec<i64>,
        strides: Vec<i64>,
        begin_mask: Vec<i64>,
        end_mask: Vec<i64>,
    ) -> OpId {
        let mut b = OpBuilder::new(ctx);
        let arg = b.ctx().add_block_arg(body, in_ty);
        let op = b.create(
            OpName::new("IE", "StridedSlice"),
            vec![arg],
            vec![out_ty],
            body,
        );
        for (k, v) in [
            ("begins", Attribute::IntArray(begins)),
            ("ends", Attribute::IntArray(ends)),
            ("strides", Attribute::IntArray(strides)),
            ("begin_mask", Attribute::IntArray(begin_mask)),
            ("end_mask", Attribute::IntArray(end_mask)),
            ("new_axis_mask", Attribute::IntArray(vec![])),
            ("shrink_axis_mask", Attribute::IntArray(vec![])),
            ("ellipsis_mask", Attribute::IntArray(vec![])),
        ] {
            b.ctx().set_attr(op, k, v);
        }
        let out = b.ctx().op(op).results[0];
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        op
    }

    /// The rotate-half form (the corpus fire): [1,12,1,128] split on W —
    /// resolves to IE.Slice [0,0,0,64]/[1,12,1,64] with the identity
    /// reshape_out folded away.
    #[test]
    fn resolves_the_masked_split_form() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let op = strided_slice(
            &mut ctx,
            body,
            f16(vec![1, 12, 1, 128]),
            f16(vec![1, 12, 1, 64]),
            vec![0, 0, 0, 64],
            vec![1, 12, 1, 128],
            vec![1, 1, 1, 1],
            vec![1, 1, 1, 0],
            vec![1, 1, 1, 0],
        );
        let mut rw = PatternRewriter::new(&mut ctx);
        assert!(SlicePlanning.match_and_rewrite(op, &mut rw).unwrap());
        let names: Vec<String> = ctx
            .walk_block(body)
            .into_iter()
            .map(|o| ctx.op(o).name.to_string())
            .collect();
        assert!(names.contains(&"IE.Slice".to_string()));
        assert!(!names.contains(&"IE.StridedSlice".to_string()));
        // the reshape_out over the identical shape folds away
        assert!(!names.contains(&"IE.Reshape".to_string()));
        let slice = ctx
            .walk_block(body)
            .into_iter()
            .find(|&o| ctx.op(o).name == OpName::new("IE", "Slice"))
            .unwrap();
        assert_eq!(
            ctx.get_attr(slice, "static_offsets")
                .unwrap()
                .as_int_array()
                .unwrap(),
            vec![0, 0, 0, 64]
        );
        assert_eq!(
            ctx.get_attr(slice, "static_sizes")
                .unwrap()
                .as_int_array()
                .unwrap(),
            vec![1, 12, 1, 64]
        );
    }

    /// shouldConvert declines the simplified stride>1 same-rank form
    /// (the activation-shave window).
    #[test]
    fn declines_simplified_strided() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let op = strided_slice(
            &mut ctx,
            body,
            f16(vec![1, 4, 8]),
            f16(vec![1, 4, 4]),
            vec![0, 0, 0],
            vec![1, 4, 8],
            vec![1, 1, 2],
            vec![],
            vec![],
        );
        assert!(!should_convert_strided_slice(&ctx, op));
    }

    /// make_slice_plan: the masked 4D split plan (the ov semantics —
    /// masked axes take the full extent, the split axis the window).
    #[test]
    fn slice_plan_matches_ov_semantics() {
        let empty = BTreeSet::new();
        let mut lower = BTreeSet::new();
        lower.insert(0);
        lower.insert(1);
        lower.insert(2);
        let mut upper = BTreeSet::new();
        upper.insert(0);
        upper.insert(1);
        upper.insert(2);
        let p = make_slice_plan(
            &[1, 12, 1, 128],
            &[0, 0, 0, 64],
            &[1, 12, 1, 128],
            &[1, 1, 1, 1],
            &lower,
            &upper,
            &empty,
            &empty,
            &empty,
        )
        .unwrap();
        assert_eq!(p.begins, vec![0, 0, 0, 64]);
        assert_eq!(p.ends, vec![1, 12, 1, 128]);
        assert_eq!(p.strides, vec![1, 1, 1, 1]);
        assert_eq!(p.reshape_out_shape, vec![1, 12, 1, 64]);
        assert!(p.reverse_axes.is_empty());
    }
}
