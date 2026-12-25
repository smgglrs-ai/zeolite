//! IE.propagate-affine-reshape — propagate_affine_reshape.cpp (1967 l).
//! THE wave-4 honest remainder: a greedy pattern set (the default
//! `applyPatternsGreedily` config — :1927-1959) carrying SIXTEEN patterns
//! plus the Reshape/AffineReshape/ShapeCast canonicalization sets
//! (:1956-1958). The pass moves AffineReshape ops through their consumer
//! layers (toward the outputs) and folds reshape chains, so the
//! AdjustLayout stage downstream sees fewer, larger reshapes.
//!
//! Corpus-relevant roots at the pinned position (wave-4 gate-asserted
//! input inventory zdec2=45 / gqa=6 / m4=2 / mnist=2 AffineReshapes):
//! Transpose/SoftMax/Multiply/Add/Gather + the Eltwise-trait one-input
//! ops; the Concat/Expand/Slice/MVN/AvgPool/Convert/QuantizeCast roots
//! are corpus-absent (gate-proven below) but fully translated.

use std::collections::BTreeSet;

use crate::vpux::dialect::ie;
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{DimsOrder, NdType, Shape};
use crate::vpux::ir::{Attribute, InsertPos, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::canonicalizer::{
    create_reassociation_map, infer_affine_reshape_output_layout,
};
use crate::vpux::passes::drivers;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::propagate_transpose::ELTWISE_TRAIT_OPS;
use crate::vpux::passes::{Pass, PassContext, PassError};

fn single_use(ctx: &IrContext, v: ValueId) -> bool {
    ctx.value(v).uses.len() == 1
}

fn shape_of(ctx: &IrContext, v: ValueId) -> Vec<i64> {
    ctx.value(v).ty.shape.raw().to_vec()
}

/// IE::isPerAxisQuant (quantization.cpp:29-33) — the value's element
/// type is a UniformQuantizedPerAxisType (on this substrate: the
/// NdType's quant decoration is the UniformPerAxis form).
fn is_per_axis_quant(ctx: &IrContext, v: ValueId) -> bool {
    matches!(
        ctx.value(v).ty.quant.as_deref(),
        Some(crate::vpux::ir::types::QuantizedType::UniformPerAxis { .. })
    )
}

/// utils/shape_utils.cpp `getPositiveAxisInd`.
fn positive_axis_ind(axis: i64, rank: usize) -> i64 {
    if axis < 0 {
        axis + rank as i64
    } else {
        axis
    }
}

/// The single-use AffineReshape defining `v`, if any.
fn single_use_ar_def(ctx: &IrContext, v: ValueId) -> Option<OpId> {
    if !single_use(ctx, v) {
        return None;
    }
    let def = ctx.defining_op(v)?;
    if ctx.op(def).name.to_string() == "IE.AffineReshape" {
        Some(def)
    } else {
        None
    }
}

/// Any AffineReshape defining `v` (the MoveThroughLayer form has NO
/// single-use requirement — only the transpose/multiply forms do).
fn ar_def(ctx: &IrContext, v: ValueId) -> Option<OpId> {
    let def = ctx.defining_op(v)?;
    if ctx.op(def).name.to_string() == "IE.AffineReshape" {
        Some(def)
    } else {
        None
    }
}

/// Create an IE.ShapeCast (shape_manipulation.td def IE_ShapeCastOp):
/// the input reinterpreted with a new shape (same order/elem).
fn create_shape_cast(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    input: ValueId,
    shape: &[i64],
) -> ValueId {
    let in_ty = rw.ctx.value(input).ty.clone();
    let out_ty = NdType::new(
        Shape(shape.to_vec()),
        in_ty.order,
        in_ty.elem_type,
        in_ty.mem_kind,
    );
    let op = rw.create_before(
        anchor,
        OpName::new("IE", "ShapeCast"),
        vec![input],
        vec![out_ty],
    );
    rw.ctx.op_mut(op).loc = Some(loc.to_string());
    rw.ctx
        .set_attr(op, "shape_value", Attribute::IntArray(shape.to_vec()));
    rw.ctx.op(op).results[0]
}

/// Clone a layer op with new operands (rewriter.clone + the attrs/loc
/// carried), with the output type `out_ty`.
fn clone_layer(
    rw: &mut PatternRewriter,
    orig: OpId,
    operands: Vec<ValueId>,
    out_ty: NdType,
) -> OpId {
    let name = rw.ctx.op(orig).name.clone();
    let new = rw.create_before(orig, name, operands, vec![out_ty]);
    rw.ctx.op_mut(new).loc = rw.ctx.op(orig).loc.clone();
    for (k, v) in rw.ctx.op(orig).attrs.clone() {
        rw.ctx.set_attr(new, &k, v);
    }
    new
}

/// The new AffineReshape created by every move-through rewrite: AR over
/// the moved layer's output, with the ORIGINAL AR's dim_mapping and the
/// ORIGINAL layer's output shape, at takeOpLoc(origOp, "reshape_out").
fn move_through_tail(
    rw: &mut PatternRewriter,
    orig_op: OpId,
    new_layer_out: ValueId,
    ar: OpId,
    out_shape: &[i64],
) -> Result<bool, String> {
    let dim_mapping = ie::ar_dim_mapping(rw.ctx, ar)?;
    // the output layout: the AR's own inferReturnTypeComponents — the
    // inferAffineReshapeOutputLayout walk over the moved layer's output
    // order (the same layout inference ConvertToAffineReshape uses)
    let in_order = rw.ctx.value(new_layer_out).ty.order;
    let out_order = infer_affine_reshape_output_layout(&in_order.to_permutation(), &dim_mapping)
        .ok_or_else(|| {
            format!(
                "AffineReshape layout inference failed at '{:?}'",
                rw.ctx.op(orig_op).loc
            )
        })?;
    let loc = ie::take_op_loc(rw.ctx, orig_op, "reshape_out");
    let new = ie::create_affine_reshape(
        rw.ctx,
        InsertPos::Before(orig_op),
        &loc,
        new_layer_out,
        &dim_mapping,
        out_shape,
        out_order,
    );
    let res = rw.ctx.op(new).results[0];
    rw.replace_op(orig_op, &[res]);
    Ok(true)
}

// ---------------------------------------------------------------------------
// MoveThroughTranspose (:123-288)
// ---------------------------------------------------------------------------

struct MoveThroughTranspose;

impl RewritePattern for MoveThroughTranspose {
    fn name(&self) -> &'static str {
        "MoveThroughTranspose"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/propagate_affine_reshape.cpp:123-288"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(ie::TRANSPOSE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != ie::TRANSPOSE() {
            return Ok(false);
        }
        // :137-139
        let input = rw.ctx.op(op).operands[0];
        let Some(ar) = single_use_ar_def(rw.ctx, input) else {
            return Ok(false);
        };
        let ar_input = rw.ctx.op(ar).operands[0];
        let affine_in_shape = shape_of(rw.ctx, ar_input);
        let affine_out_shape = shape_of(rw.ctx, input);
        let dim_mapping = ie::ar_dim_mapping(rw.ctx, ar)?;
        let order = ie::transpose_get_order(rw.ctx, op)?;
        let final_shape = shape_of(rw.ctx, rw.ctx.op(op).results[0]);

        // :155-161 — the axes the Transpose modifies
        let modified_axes: BTreeSet<i64> = order
            .iter()
            .enumerate()
            .filter(|(i, &o)| o != *i as i64)
            .map(|(i, _)| i as i64)
            .collect();

        // :164-203 — the fast path: modified axes neither split nor merged
        if !ie::are_modified_axes_split_or_merged(
            &dim_mapping,
            &affine_in_shape,
            &affine_out_shape,
            &modified_axes,
            false,
        ) {
            let inverted = ie::invert_dim_mapping_with_axes_not_split_or_merged(
                &dim_mapping,
                &affine_in_shape,
                &affine_out_shape,
            );
            let mut new_perm: Vec<i64> = (0..affine_in_shape.len() as i64).collect();
            for out_dim in 0..order.len() {
                if order[out_dim] != out_dim as i64 {
                    new_perm[inverted[out_dim] as usize] = inverted[order[out_dim] as usize];
                }
            }
            // :186-193 — validate the permutation
            let mut used = vec![false; affine_in_shape.len()];
            let mut ok = true;
            for &p in &new_perm {
                if p < 0 || p as usize >= affine_in_shape.len() || used[p as usize] {
                    ok = false;
                    break;
                }
                used[p as usize] = true;
            }
            if !ok {
                return Ok(false);
            }
            let loc = ie::take_op_loc(rw.ctx, op, "transpose_in");
            let new_t = ie::create_transpose(rw, op, ar_input, new_perm);
            let no = rw.ctx.defining_op(new_t).unwrap();
            rw.ctx.op_mut(no).loc = Some(loc);
            return move_through_tail(rw, op, new_t, ar, &final_shape);
        }

        // :205-208 — the advanced path is 4D-only
        if affine_in_shape.len() != 4 {
            return Ok(false);
        }
        // :210-213 — the advanced path needs Transpose -> AffineReshape
        // (the AR's input itself a single-use Transpose)
        let Some(prev_transpose) = single_use_transpose_def(rw.ctx, ar_input) else {
            return Ok(false);
        };
        let _ = prev_transpose;

        // 1. (:212-218) output index -> final position
        let mut out_to_final = vec![0i64; affine_out_shape.len()];
        for (final_idx, &o) in order.iter().enumerate() {
            out_to_final[o as usize] = final_idx as i64;
        }
        // 2. (:218-231) per input index, the non-trivial final positions
        let mut non_trivial_final_idxs_for_in: Vec<Vec<i64>> = vec![vec![]; affine_in_shape.len()];
        for (in_idx, mapped) in dim_mapping.iter().enumerate() {
            for &out_idx in mapped {
                let final_idx = out_to_final[out_idx as usize];
                if final_shape[final_idx as usize] > 1 {
                    non_trivial_final_idxs_for_in[in_idx].push(final_idx);
                }
            }
            // :226-230 — must be sorted
            let v = &mut non_trivial_final_idxs_for_in[in_idx];
            if v.windows(2).any(|w| w[0] > w[1]) {
                return Ok(false);
            }
        }
        // 3. (:233-245) — contiguous
        for v in &non_trivial_final_idxs_for_in {
            if v.windows(2).any(|w| w[1] != w[0] + 1) {
                return Ok(false);
            }
        }
        // 4. (:245-263) sort the input dims by their final position
        let get_start_idx = |idx: usize| -> i64 {
            if !non_trivial_final_idxs_for_in[idx].is_empty() {
                *non_trivial_final_idxs_for_in[idx].first().unwrap()
            } else {
                dim_mapping[idx]
                    .iter()
                    .map(|&out_idx| out_to_final[out_idx as usize])
                    .min()
                    .unwrap_or(i64::MAX)
            }
        };
        let mut new_order_vec: Vec<i64> = (0..affine_in_shape.len() as i64).collect();
        new_order_vec.sort_by_key(|&a| get_start_idx(a as usize));
        // 5. (:263-267) the shape after the new Transpose
        let new_transposed_shape: Vec<i64> = new_order_vec
            .iter()
            .map(|&i| affine_in_shape[i as usize])
            .collect();
        // 6. (:269-274) the new dim_mapping
        let Some(reassoc) = create_reassociation_map(&new_transposed_shape, &final_shape) else {
            return Ok(false);
        };
        // 7. (:276-286)
        let loc = ie::take_op_loc(rw.ctx, op, "transpose_in");
        let new_t = ie::create_transpose(rw, op, ar_input, new_order_vec);
        let no = rw.ctx.defining_op(new_t).unwrap();
        rw.ctx.op_mut(no).loc = Some(loc);
        let new_out = new_t;
        let in_order = rw.ctx.value(new_out).ty.order;
        let out_order = infer_affine_reshape_output_layout(&in_order.to_permutation(), &reassoc)
            .ok_or_else(|| "advanced-path AR layout inference failed".to_string())?;
        let rloc = ie::take_op_loc(rw.ctx, op, "reshape_out");
        let new = ie::create_affine_reshape(
            rw.ctx,
            InsertPos::Before(op),
            &rloc,
            new_out,
            &reassoc,
            &final_shape,
            out_order,
        );
        let res = rw.ctx.op(new).results[0];
        rw.replace_op(op, &[res]);
        Ok(true)
    }
}

fn single_use_transpose_def(ctx: &IrContext, v: ValueId) -> Option<OpId> {
    if !single_use(ctx, v) {
        return None;
    }
    let def = ctx.defining_op(v)?;
    if ctx.op(def).name == ie::TRANSPOSE() {
        Some(def)
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// MoveThroughLayer<IE::ExpandOp> — MoveThroughExpand (:429-499)
// ---------------------------------------------------------------------------

struct MoveThroughExpand;

impl RewritePattern for MoveThroughExpand {
    fn name(&self) -> &'static str {
        "MoveThroughExpand"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/propagate_affine_reshape.cpp:429-499 (MoveThroughLayer :55-117)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Expand"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name.to_string() != "IE.Expand" {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let Some(ar) = ar_def(rw.ctx, input) else {
            return Ok(false);
        };
        let ar_input = rw.ctx.op(ar).operands[0];
        let affine_in_shape = shape_of(rw.ctx, ar_input);
        let affine_out_shape = shape_of(rw.ctx, input);
        let dim_mapping = ie::ar_dim_mapping(rw.ctx, ar)?;

        // :438-449 getModifiedAxis: the padded axes
        let pads_begin = int_array_attr(rw.ctx, op, "pads_begin").unwrap_or_default();
        let pads_end = int_array_attr(rw.ctx, op, "pads_end").unwrap_or_default();
        let modified_axes: BTreeSet<i64> = (0..pads_begin.len())
            .filter(|&i| pads_begin[i] != 0 || pads_end[i] != 0)
            .map(|i| i as i64)
            .collect();
        if ie::are_modified_axes_split_or_merged(
            &dim_mapping,
            &affine_in_shape,
            &affine_out_shape,
            &modified_axes,
            false,
        ) {
            return Ok(false);
        }
        // :451-481 getNewAttrs: the pads remapped through the inverted
        // mapping
        let inverted = ie::invert_dim_mapping_with_axes_not_split_or_merged(
            &dim_mapping,
            &affine_in_shape,
            &affine_out_shape,
        );
        let mut new_pads_begin = vec![0i64; affine_in_shape.len()];
        let mut new_pads_end = vec![0i64; affine_in_shape.len()];
        for out_dim in 0..pads_begin.len() {
            let in_dim = inverted[out_dim] as usize;
            if pads_begin[out_dim] != 0 {
                new_pads_begin[in_dim] = pads_begin[out_dim];
            }
            if pads_end[out_dim] != 0 {
                new_pads_end[in_dim] = pads_end[out_dim];
            }
        }
        // the clone: Expand over the AR's input with the new pads; the
        // output shape follows the pads (inferReturnTypes SHAPE — the
        // layout follows the input, the manual order fix the reference
        // documents in MoveThroughOneInputEltwise :1603-1610)
        let mut new_ty = rw.ctx.value(ar_input).ty.clone();
        let new_shape: Vec<i64> = affine_in_shape
            .iter()
            .zip(new_pads_begin.iter().zip(new_pads_end.iter()))
            .map(|(&s, (&b, &e))| s + b + e)
            .collect();
        new_ty.shape = Shape(new_shape);
        let new_expand = clone_layer(rw, op, vec![ar_input], new_ty);
        rw.ctx.set_attr(
            new_expand,
            "pads_begin",
            Attribute::IntArray(new_pads_begin),
        );
        rw.ctx
            .set_attr(new_expand, "pads_end", Attribute::IntArray(new_pads_end));
        let out = rw.ctx.op(new_expand).results[0];
        let out_shape = shape_of(rw.ctx, rw.ctx.op(op).results[0]);
        move_through_tail(rw, op, out, ar, &out_shape)
    }
}

fn int_array_attr(ctx: &IrContext, op: OpId, name: &str) -> Option<Vec<i64>> {
    ctx.get_attr(op, name)
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
}

// ---------------------------------------------------------------------------
// MoveThroughConcat (:505-840)
// ---------------------------------------------------------------------------

struct MoveThroughConcat;

impl RewritePattern for MoveThroughConcat {
    fn name(&self) -> &'static str {
        "MoveThroughConcat"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/propagate_affine_reshape.cpp:505-840"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Concat"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name.to_string() != "IE.Concat" {
            return Ok(false);
        }
        // :630-634
        if rw.ctx.get_attr(op, "static_offsets").is_none() {
            return Ok(false);
        }
        let inputs: Vec<ValueId> = rw.ctx.op(op).operands.clone();
        if inputs.len() < 2 {
            return Ok(false);
        }
        let modified_axes = ie::get_concat_axes(rw.ctx, op);
        if modified_axes.is_empty() {
            return Ok(false);
        }
        // :657-661 — no Concat users (the multi-concat chains bail)
        for &input in &inputs {
            for u in &rw.ctx.value(input).uses.clone() {
                if u.op != op && rw.ctx.op(u.op).name.to_string() == "IE.Concat" {
                    return Ok(false);
                }
            }
        }
        let _ = &inputs;
        // users of THIS concat must not be concats
        for u in rw.ctx.value(rw.ctx.op(op).results[0]).uses.clone() {
            if rw.ctx.op(u.op).name.to_string() == "IE.Concat" {
                return Ok(false);
            }
        }

        // :664-666 — the single-AffineReshape-input optimization
        if let Some(single_ar) = ie::find_single_op_from_largest_input(
            rw.ctx,
            &inputs,
            &modified_axes,
            &OpName::new("IE", "AffineReshape"),
        ) {
            if analyze_single_ar_pattern(rw.ctx, single_ar, &modified_axes) {
                return handle_single_affine_reshape_input(
                    rw,
                    op,
                    single_ar,
                    &inputs,
                    &modified_axes,
                );
            }
            // a failed analysis returns nullptr from the reference's
            // analyzeSingleAffineReshapePattern — the original logic runs
        }

        // :673-728 — the original logic: ALL inputs must be AffineReshapes
        let mut new_inputs: Vec<ValueId> = Vec::new();
        let mut dims_mapping: Option<Vec<Vec<i64>>> = None;
        let mut shape_before: Option<Vec<i64>> = None;
        for &input in &inputs {
            let Some(parent) = ar_def(rw.ctx, input) else {
                return Ok(false);
            };
            let parent_input = rw.ctx.op(parent).operands[0];
            if !new_inputs.is_empty() {
                let prev = new_inputs.last().unwrap();
                if shape_of(rw.ctx, *prev).len() != shape_of(rw.ctx, parent_input).len() {
                    return Ok(false);
                }
            }
            let this_mapping = ie::ar_dim_mapping(rw.ctx, parent)?;
            if let Some(dm) = &dims_mapping {
                if &this_mapping != dm {
                    return Ok(false);
                }
            } else {
                dims_mapping = Some(this_mapping);
            }
            let cur_before = shape_of(rw.ctx, parent_input);
            if let Some(before) = &shape_before {
                let different = before
                    .iter()
                    .zip(cur_before.iter())
                    .filter(|(a, b)| a != b)
                    .count() as usize;
                if different > modified_axes.len() {
                    return Ok(false);
                }
            } else {
                shape_before = Some(cur_before);
            }
            let affine_in_shape = shape_of(rw.ctx, parent_input);
            let affine_out_shape = shape_of(rw.ctx, input);
            if ie::are_modified_axes_split_or_merged(
                dims_mapping.as_ref().unwrap(),
                &affine_in_shape,
                &affine_out_shape,
                &modified_axes,
                false,
            ) {
                return Ok(false);
            }
            new_inputs.push(parent_input);
        }
        let dims_mapping = dims_mapping.unwrap();

        // :730-739 — the new offsets
        let old_offsets = concat_offsets_attr(rw.ctx, op);
        let Some(new_offsets) = get_concat_offsets_parameters(
            &old_offsets,
            &dims_mapping,
            &inputs,
            &new_inputs,
            rw.ctx,
        ) else {
            return Ok(false);
        };
        let out_shape = shape_of(rw.ctx, rw.ctx.op(op).results[0]);
        let new_concat = create_concat(rw, op, "concat_in", &new_inputs, &new_offsets);
        let new_concat_op = rw.ctx.defining_op(new_concat).unwrap();
        let in_order = rw.ctx.value(new_concat).ty.order;
        let out_order =
            infer_affine_reshape_output_layout(&in_order.to_permutation(), &dims_mapping)
                .ok_or("MoveThroughConcat AR layout inference failed")?;
        let loc = ie::take_op_loc(rw.ctx, op, "reshape_out");
        let new = ie::create_affine_reshape(
            rw.ctx,
            InsertPos::After(new_concat_op),
            &loc,
            new_concat,
            &dims_mapping,
            &out_shape,
            out_order,
        );
        let res = rw.ctx.op(new).results[0];
        rw.replace_op(op, &[res]);
        Ok(true)
    }
}

/// The `static_offsets` attr (the per-input offset rows, flattened).
fn concat_offsets_attr(ctx: &IrContext, concat: OpId) -> Vec<Vec<i64>> {
    let rank = ctx.value(ctx.op(concat).results[0]).ty.shape.rank();
    ctx.get_attr(concat, "static_offsets")
        .and_then(|a| a.as_int_array())
        .map(|flat| {
            flat.chunks(rank)
                .map(|c| c.to_vec())
                .collect::<Vec<Vec<i64>>>()
        })
        .unwrap_or_default()
}

fn create_concat(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc_suffix: &str,
    inputs: &[ValueId],
    offsets: &[Vec<i64>],
) -> ValueId {
    let rank = offsets[0].len();
    let flat: Vec<i64> = offsets.iter().flat_map(|r| r.iter().copied()).collect();
    // IE::ConcatOp::create's inferred return type — the offsets form of
    // the concat type inference (the dual of infer_concat_offsets,
    // concat_utils.cpp:98-110): per dim, max over inputs of
    // offset + size. (A per-dim SUM over inputs is WRONG — it scales
    // every non-axis dim by the input count; the mile-17 marshalling-
    // concat corruption: 12 x [1,2048,1,1] concat'd on axis 0 came out
    // [12, 24576, 12, 12] instead of [12, 2048, 1,1], silently — AR
    // dim_mapping does not validate numel — and the corrupted shapes
    // population-gated every downstream MemPermute canonicalizer arm.)
    let out_shape: Vec<i64> = (0..rank)
        .map(|d| {
            inputs
                .iter()
                .zip(offsets.iter())
                .map(|(&i, off)| off[d] + rw.ctx.value(i).ty.shape.raw()[d])
                .max()
                .unwrap_or(0)
        })
        .collect();
    let in_ty = rw.ctx.value(inputs[0]).ty.clone();
    let out_ty = NdType::new(
        Shape(out_shape),
        in_ty.order,
        in_ty.elem_type,
        in_ty.mem_kind,
    );
    let op = rw.create_before(
        anchor,
        OpName::new("IE", "Concat"),
        inputs.to_vec(),
        vec![out_ty],
    );
    let loc = ie::take_op_loc(rw.ctx, anchor, loc_suffix);
    rw.ctx.op_mut(op).loc = Some(loc);
    rw.ctx
        .set_attr(op, "static_offsets", Attribute::IntArray(flat));
    rw.ctx.op(op).results[0]
}

/// `IE::ConcatOp::create(rewriter, loc, inputs, axis)` — the AXIS form
/// (concat_utils.cpp: the per_axis attr carries the axis; the offsets
/// derive from it). The print form is `per_axis = #IE.Concat<axis =
/// N : i64>` (the static_offsets form prints only when per_axis is
/// absent).
fn create_concat_axis(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc_suffix: &str,
    inputs: &[ValueId],
    axis: usize,
) -> ValueId {
    let shapes: Vec<Vec<i64>> = inputs
        .iter()
        .map(|&v| rw.ctx.value(v).ty.shape.raw().to_vec())
        .collect();
    let offsets = ie::infer_concat_offsets(&shapes, axis as i64);
    let val = create_concat(rw, anchor, loc_suffix, inputs, &offsets);
    let op = rw.ctx.defining_op(val).unwrap();
    rw.ctx.set_attr(
        op,
        "per_axis",
        Attribute::Int {
            value: axis as i64,
            width: 64,
        },
    );
    val
}

/// propagate_affine_reshape.cpp:524-587 `getConcatOffsetsParameters`.
fn get_concat_offsets_parameters(
    old_offsets: &[Vec<i64>],
    dim_mapping: &[Vec<i64>],
    old_inputs: &[ValueId],
    new_inputs: &[ValueId],
    ctx: &IrContext,
) -> Option<Vec<Vec<i64>>> {
    let mut new_offsets_list = Vec::with_capacity(old_offsets.len());
    for (idx, (&old_input, &new_input)) in old_inputs.iter().zip(new_inputs.iter()).enumerate() {
        let in_reshape_shape = ctx.value(new_input).ty.shape.raw();
        let output_reshape_shape = ctx.value(old_input).ty.shape.raw();
        let old_offset = &old_offsets[idx];
        let mut new_offset = vec![0i64; in_reshape_shape.len()];
        let mut prev_dim: i64 = -1;
        let mut prev_offset: i64 = -1;
        for index in 0..in_reshape_shape.len() {
            let input_reshape_size = in_reshape_shape[index];
            let dims = &dim_mapping[index];
            for &dim in dims {
                if input_reshape_size != output_reshape_shape[dim as usize] {
                    continue;
                }
                // :545-549
                if dims.iter().any(|&elem| {
                    output_reshape_shape[elem as usize] != 1
                        && output_reshape_shape[elem as usize] != input_reshape_size
                }) {
                    return None;
                }
                new_offset[index] = old_offset[dim as usize];
                // :556-561 — expanding to multiple 1s
                if let Some(&dim_one) = dims.iter().find(|&&elem| {
                    output_reshape_shape[elem as usize] == 1 && old_offset[elem as usize] != 0
                }) {
                    new_offset[index] = old_offset[dim_one as usize];
                }
                if index > 0 && new_offset[index] == prev_offset && dim == prev_dim {
                    new_offset[index] = 0;
                } else {
                    prev_offset = new_offset[index];
                }
                prev_dim = dim;
                break;
            }
        }
        new_offsets_list.push(new_offset);
    }
    Some(new_offsets_list)
}

/// :589-624 `analyzeSingleAffineReshapePattern` (the validations;
/// returns whether the single-AR optimization applies).
fn analyze_single_ar_pattern(
    ctx: &IrContext,
    single_ar: OpId,
    modified_axes: &BTreeSet<i64>,
) -> bool {
    let affine_input = ctx.op(single_ar).operands[0];
    let affine_input_shape = shape_of(ctx, affine_input);
    let affine_output_shape = shape_of(ctx, ctx.op(single_ar).results[0]);
    let Ok(dim_mapping) = ie::ar_dim_mapping(ctx, single_ar) else {
        return false;
    };
    if ie::are_modified_axes_split_or_merged(
        &dim_mapping,
        &affine_input_shape,
        &affine_output_shape,
        modified_axes,
        false,
    ) {
        return false;
    }
    // :610-624 — ComputeOp (Conv/GroupConv/Eltwise) -> [Transpose] -> AR
    let compute_op = match ctx.defining_op(affine_input) {
        Some(d) if ctx.op(d).name == ie::TRANSPOSE() => ctx.defining_op(ctx.op(d).operands[0]),
        Some(d) => Some(d),
        None => None,
    };
    match compute_op {
        Some(c) => is_valid_compute_op(ctx, c),
        None => false,
    }
}

/// propagate_transpose_affine_reshape_common.cpp:34-37
/// `isValidComputeOp`: Conv/GroupConv or an Eltwise-trait op.
fn is_valid_compute_op(ctx: &IrContext, op: OpId) -> bool {
    let n = ctx.op(op).name.to_string();
    if n == "IE.Convolution" || n == "IE.GroupConvolution" {
        return true;
    }
    ELTWISE_TRAIT_OPS.contains(&n.strip_prefix("IE.").unwrap_or(&n))
}

/// :743-840 `handleSingleAffineReshapeInput`.
fn handle_single_affine_reshape_input(
    rw: &mut PatternRewriter,
    op: OpId,
    single_ar: OpId,
    inputs: &[ValueId],
    modified_axes: &BTreeSet<i64>,
) -> Result<bool, String> {
    match handle_single_affine_reshape_input_opt(rw, op, single_ar, inputs, modified_axes)? {
        Some(r) => Ok(r),
        None => Ok(false),
    }
}

fn handle_single_affine_reshape_input_opt(
    rw: &mut PatternRewriter,
    op: OpId,
    single_ar: OpId,
    inputs: &[ValueId],
    modified_axes: &BTreeSet<i64>,
) -> Result<Option<bool>, String> {
    let affine_input = rw.ctx.op(single_ar).operands[0];
    let affine_input_shape = shape_of(rw.ctx, affine_input);
    let affine_output_shape = shape_of(rw.ctx, rw.ctx.op(single_ar).results[0]);
    let dim_mapping = ie::ar_dim_mapping(rw.ctx, single_ar)?;

    // :760-773 — the input-space concat axis
    let orig_concat_axis = *modified_axes.iter().next().unwrap();
    let mut new_concat_axis: i64 = -1;
    for (in_idx, out_dims) in dim_mapping.iter().enumerate() {
        if out_dims.contains(&orig_concat_axis)
            && affine_input_shape[in_idx] == affine_output_shape[orig_concat_axis as usize]
        {
            new_concat_axis = in_idx as i64;
            break;
        }
    }
    if new_concat_axis == -1 {
        return Ok(None);
    }

    // :775-783 — the inverse mapping (or ShapeCast)
    let inverse = create_reassociation_map(&affine_output_shape, &affine_input_shape);
    let use_shape_cast = inverse.is_none();
    let inverse = inverse.unwrap_or_default();

    // :785-817 — the new inputs
    let mut new_inputs: Vec<ValueId> = Vec::with_capacity(inputs.len());
    for (idx, &input) in inputs.iter().enumerate() {
        if let Some(parent) = ar_def(rw.ctx, input) {
            new_inputs.push(rw.ctx.op(parent).operands[0]);
        } else {
            let input_shape = shape_of(rw.ctx, input);
            let mut target_shape = affine_input_shape.clone();
            if affine_input_shape[new_concat_axis as usize] != 1 {
                for &out_dim in &dim_mapping[new_concat_axis as usize] {
                    if affine_output_shape[out_dim as usize] != 1 {
                        target_shape[new_concat_axis as usize] = input_shape[out_dim as usize];
                        break;
                    }
                }
            }
            if use_shape_cast {
                let loc = format!("{}.shapecast_in{}", ie::value_location(rw.ctx, input), idx);
                new_inputs.push(create_shape_cast(rw, op, &loc, input, &target_shape));
            } else {
                let loc = format!("{}.reshape_in{}", ie::value_location(rw.ctx, input), idx);
                let in_order = rw.ctx.value(input).ty.order;
                let out_order =
                    infer_affine_reshape_output_layout(&in_order.to_permutation(), &inverse)
                        .ok_or("single-AR inverse layout inference failed")?;
                let new = ie::create_affine_reshape(
                    rw.ctx,
                    InsertPos::Before(op),
                    &loc,
                    input,
                    &inverse,
                    &target_shape,
                    out_order,
                );
                new_inputs.push(rw.ctx.op(new).results[0]);
            }
        }
    }

    // :819-829 — the new concat with inferred offsets
    let new_input_shapes: Vec<Vec<i64>> = new_inputs.iter().map(|&v| shape_of(rw.ctx, v)).collect();
    let offsets = ie::infer_concat_offsets(&new_input_shapes, new_concat_axis);
    let out_shape = shape_of(rw.ctx, rw.ctx.op(op).results[0]);
    let new_concat = create_concat(rw, op, "concat_in", &new_inputs, &offsets);
    let new_concat_op = rw.ctx.defining_op(new_concat).unwrap();
    let in_order = rw.ctx.value(new_concat).ty.order;
    let out_order = infer_affine_reshape_output_layout(&in_order.to_permutation(), &dim_mapping)
        .ok_or("single-AR forward layout inference failed")?;
    let loc = ie::take_op_loc(rw.ctx, op, "reshape_out");
    let new = ie::create_affine_reshape(
        rw.ctx,
        InsertPos::After(new_concat_op),
        &loc,
        new_concat,
        &dim_mapping,
        &out_shape,
        out_order,
    );
    let res = rw.ctx.op(new).results[0];
    rw.replace_op(op, &[res]);
    Ok(Some(true))
}

// ---------------------------------------------------------------------------
// MoveThroughSoftmax (:845-879)
// ---------------------------------------------------------------------------

/// propagate_transpose_affine_reshape_common.cpp:86-136
/// `getNewSoftmaxAxisAfterSwappingWithAffineReshape`.
fn get_new_softmax_axis_after_swapping_with_affine_reshape(
    ctx: &IrContext,
    softmax: OpId,
    ar: Option<OpId>,
) -> Option<i64> {
    let ar = ar?;
    if !single_use(ctx, ctx.op(ar).results[0]) {
        return None;
    }
    if ie::does_affine_reshape_change_rank(ctx, ar) {
        return None;
    }
    let ar_input = ctx.op(ar).operands[0];
    let affine_in_shape = shape_of(ctx, ar_input);
    let affine_out_shape = shape_of(ctx, ctx.op(ar).results[0]);
    let dim_mapping = ie::ar_dim_mapping(ctx, ar).ok()?;
    let softmax_axis = positive_axis_ind(ie::softmax_axis(ctx, softmax), affine_out_shape.len());
    let modified_axes = BTreeSet::from([softmax_axis]);
    if ie::are_modified_axes_split_or_merged(
        &dim_mapping,
        &affine_in_shape,
        &affine_out_shape,
        &modified_axes,
        false,
    ) {
        return None;
    }
    let inverted = ie::invert_dim_mapping_with_axes_not_split_or_merged(
        &dim_mapping,
        &affine_in_shape,
        &affine_out_shape,
    );
    let new_axis = inverted[softmax_axis as usize];
    let strip = |s: &[i64]| -> Vec<i64> { s.iter().copied().filter(|&d| d != 1).collect() };
    if strip(&affine_in_shape) == strip(&affine_out_shape) {
        return Some(new_axis);
    }
    let has_pad = int_array_attr(ctx, softmax, "pad_size").is_some()
        || int_array_attr(ctx, softmax, "padSize").is_some()
        || ctx.get_attr(softmax, "padSize").is_some()
        || ctx.get_attr(softmax, "pad_size").is_some();
    if has_pad && new_axis != softmax_axis {
        return None;
    }
    Some(new_axis)
}

struct MoveThroughSoftmax;

impl RewritePattern for MoveThroughSoftmax {
    fn name(&self) -> &'static str {
        "MoveThroughSoftmax"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/propagate_affine_reshape.cpp:845-879"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(ie::SOFTMAX())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != ie::SOFTMAX() {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let ar = ar_def(rw.ctx, input);
        let Some(new_axis) =
            get_new_softmax_axis_after_swapping_with_affine_reshape(rw.ctx, op, ar)
        else {
            return Ok(false);
        };
        let ar = ar.unwrap();
        let ar_input = rw.ctx.op(ar).operands[0];
        let _dim_mapping = ie::ar_dim_mapping(rw.ctx, ar)?;
        // SoftMaxOp::create(..., affineReshapeOp.getInput().getType(), ...)
        // — the new SoftMax output type IS the AR input's type
        let out_ty = rw.ctx.value(ar_input).ty.clone();
        let loc = ie::take_op_loc(rw.ctx, op, "softmax_in");
        let new_sm = rw.create_before(op, ie::SOFTMAX(), vec![ar_input], vec![out_ty]);
        rw.ctx.op_mut(new_sm).loc = Some(loc);
        for (k, v) in rw.ctx.op(op).attrs.clone() {
            rw.ctx.set_attr(new_sm, &k, v);
        }
        let sm_out = rw.ctx.op(new_sm).results[0];
        // SoftMaxOp::create's axis arg — written under the pretty
        // spelling the source op carried (axisInd for imported IR,
        // axis for the builder form), replacing the stale value
        let axis_key = if rw.ctx.get_attr(new_sm, "axisInd").is_some() {
            "axisInd"
        } else {
            "axis"
        };
        rw.ctx.set_attr(
            new_sm,
            axis_key,
            Attribute::Int {
                value: new_axis,
                width: 64,
            },
        );
        let out_shape = shape_of(rw.ctx, rw.ctx.op(op).results[0]);
        move_through_tail(rw, op, sm_out, ar, &out_shape)
    }
}

// ---------------------------------------------------------------------------
// MoveThroughMVN (:884-945)
// ---------------------------------------------------------------------------

struct MoveThroughMvn;

impl RewritePattern for MoveThroughMvn {
    fn name(&self) -> &'static str {
        "MoveThroughMVN"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/propagate_affine_reshape.cpp:884-945"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "MVN"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name.to_string() != "IE.MVN" {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let Some(ar) = single_use_ar_def(rw.ctx, input) else {
            return Ok(false);
        };
        let ar_input = rw.ctx.op(ar).operands[0];
        let mut across_channels = rw
            .ctx
            .get_attr(op, "across_channels")
            .and_then(|a| match a {
                Attribute::Bool(b) => Some(*b),
                _ => None,
            })
            .unwrap_or(false);
        let mvn_in_shape = shape_of(rw.ctx, input);
        let pre_shape = shape_of(rw.ctx, ar_input);
        if pre_shape.len() != 4 {
            return Ok(false);
        }
        let ch = |s: &[i64], across: bool| s[2] * s[3] * if across { s[1] } else { 1 };
        let (in_ch, out_ch) = (
            ch(&mvn_in_shape, across_channels),
            ch(&pre_shape, across_channels),
        );
        if in_ch != out_ch {
            if !across_channels && mvn_in_shape[1] == 1 && mvn_in_shape[0] == pre_shape[0] {
                across_channels = true;
            } else {
                return Ok(false);
            }
        }
        // the new MVN over the AR input, output type = the AR input's
        let out_ty = rw.ctx.value(ar_input).ty.clone();
        let new_mvn = clone_layer(rw, op, vec![ar_input], out_ty);
        rw.ctx
            .set_attr(new_mvn, "across_channels", Attribute::Bool(across_channels));
        let mvn_out = rw.ctx.op(new_mvn).results[0];
        let out_shape = shape_of(rw.ctx, rw.ctx.op(op).results[0]);
        move_through_tail(rw, op, mvn_out, ar, &out_shape)
    }
}

// ---------------------------------------------------------------------------
// MoveThroughEltwiseGeneric<IE::AvgPoolOp> (:953-1015) — the verify
// callback is IE::isEltwisePooling<AvgPool> (pooling_utils.hpp:19-38:
// kernel/strides all 1, pads all 0)
// ---------------------------------------------------------------------------

fn is_eltwise_pooling(ctx: &IrContext, op: OpId) -> bool {
    let ones = |a: Option<Vec<i64>>| a.map(|v| v.iter().all(|&x| x == 1)).unwrap_or(false);
    let zeros = |a: Option<Vec<i64>>| a.map(|v| v.iter().all(|&x| x == 0)).unwrap_or(false);
    ones(int_array_attr(ctx, op, "kernel_size"))
        && ones(int_array_attr(ctx, op, "strides"))
        && zeros(int_array_attr(ctx, op, "pads_begin"))
        && zeros(int_array_attr(ctx, op, "pads_end"))
}

struct MoveThroughEltwiseGenericAvgPool;

impl RewritePattern for MoveThroughEltwiseGenericAvgPool {
    fn name(&self) -> &'static str {
        "MoveThroughEltwiseGeneric<AvgPool>"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/propagate_affine_reshape.cpp:953-1015"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "AvgPool"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name.to_string() != "IE.AvgPool" {
            return Ok(false);
        }
        if rw.ctx.op(op).operands.len() != 1 || rw.ctx.op(op).results.len() != 1 {
            return Ok(false);
        }
        if !is_eltwise_pooling(rw.ctx, op) {
            return Ok(false);
        }
        move_through_generic_layer(rw, op)
    }
}

/// The MoveThroughEltwiseGeneric body (:966-1014): single-input
/// layout-preserving op, same rank, cloned onto the AR input.
fn move_through_generic_layer(rw: &mut PatternRewriter, op: OpId) -> Result<bool, String> {
    let input = rw.ctx.op(op).operands[0];
    let Some(ar) = single_use_ar_def(rw.ctx, input) else {
        return Ok(false);
    };
    let ar_input = rw.ctx.op(ar).operands[0];
    if shape_of(rw.ctx, ar_input).len() != shape_of(rw.ctx, input).len() {
        return Ok(false);
    }
    // :997-1001 — layout-preserving only
    let in_order = rw.ctx.value(input).ty.order;
    let out_order = rw.ctx.value(rw.ctx.op(op).results[0]).ty.order;
    if in_order != out_order {
        return Ok(false);
    }
    // the clone keeps the AR input's layout (the manual output-order fix
    // :1004-1010) and the layer's own element type (INCLUDING its quant
    // decoration — the quantized-output swap carries !qElemType)
    let mut new_ty = rw.ctx.value(ar_input).ty.clone();
    let layer_out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
    new_ty.elem_type = layer_out_ty.elem_type;
    new_ty.quant = layer_out_ty.quant.clone();
    let new_op = clone_layer(rw, op, vec![ar_input], new_ty);
    let new_out = rw.ctx.op(new_op).results[0];
    let out_shape = shape_of(rw.ctx, rw.ctx.op(op).results[0]);
    move_through_tail(rw, op, new_out, ar, &out_shape)
}

// ---------------------------------------------------------------------------
// MoveThroughMultiply (:1020-1237)
// ---------------------------------------------------------------------------

fn is_const_input(ctx: &IrContext, v: ValueId) -> bool {
    ctx.defining_op(v)
        .map(|d| ctx.op(d).name.to_string() == "const.Declare")
        .unwrap_or(false)
}

struct MoveThroughMultiply;

impl RewritePattern for MoveThroughMultiply {
    fn name(&self) -> &'static str {
        "MoveThroughMultiply"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/propagate_affine_reshape.cpp:1020-1237"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(ie::MULTIPLY())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != ie::MULTIPLY() {
            return Ok(false);
        }
        // :1041-1046 — the broadcast-const-input path
        let operands = rw.ctx.op(op).operands.clone();
        if operands.iter().any(|&v| is_const_input(rw.ctx, v)) {
            return process_multiply_with_broadcast_const_input(rw, op);
        }
        // :1048-1075 — both inputs single-use non-rank-changing ARs with
        // the same mapping and input type
        let (in1, in2) = (operands[0], operands[1]);
        let Some(ar1) = single_use_ar_def(rw.ctx, in1) else {
            return Ok(false);
        };
        if ie::does_affine_reshape_change_rank(rw.ctx, ar1) {
            return Ok(false);
        }
        let Some(ar2) = single_use_ar_def(rw.ctx, in2) else {
            return Ok(false);
        };
        if ie::does_affine_reshape_change_rank(rw.ctx, ar2) {
            return Ok(false);
        }
        if ie::ar_dim_mapping(rw.ctx, ar1)? != ie::ar_dim_mapping(rw.ctx, ar2)? {
            return Ok(false);
        }
        if rw.ctx.value(rw.ctx.op(ar1).operands[0]).ty
            != rw.ctx.value(rw.ctx.op(ar2).operands[0]).ty
        {
            return Ok(false);
        }
        // :1077-1091 — the new Multiply over the AR inputs, output shape
        // = the AR input shape, order = the AR input order
        let ar1_input = rw.ctx.op(ar1).operands[0];
        let ar2_input = rw.ctx.op(ar2).operands[0];
        let mut new_ty = rw.ctx.value(ar1_input).ty.clone();
        let mul_out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        new_ty.elem_type = mul_out_ty.elem_type;
        // the quantized-output swap carries the quant decoration
        new_ty.quant = mul_out_ty.quant.clone();
        let new_mul = clone_layer(rw, op, vec![ar1_input, ar2_input], new_ty);
        let new_out = rw.ctx.op(new_mul).results[0];
        let out_shape = shape_of(rw.ctx, rw.ctx.op(op).results[0]);
        move_through_tail(rw, op, new_out, ar1, &out_shape)
    }
}

/// :1112-1232 `processMultiplyOpWithBroadCastConstInput`.
fn process_multiply_with_broadcast_const_input(
    rw: &mut PatternRewriter,
    op: OpId,
) -> Result<bool, String> {
    let operands = rw.ctx.op(op).operands.clone();
    // :1127-1135 — the non-const input: a single-use non-rank-changing AR
    let non_const = operands.iter().copied().find(|&v| {
        single_use_ar_def(rw.ctx, v)
            .map(|ar| !ie::does_affine_reshape_change_rank(rw.ctx, ar))
            .unwrap_or(false)
    });
    let Some(input) = non_const else {
        return Ok(false);
    };
    let ar = ar_def(rw.ctx, input).unwrap();
    let ar_input = rw.ctx.op(ar).operands[0];
    let affine_in_shape = shape_of(rw.ctx, ar_input);
    let affine_out_shape = shape_of(rw.ctx, input);
    let orig_out_shape = shape_of(rw.ctx, rw.ctx.op(op).results[0]);
    if affine_out_shape != orig_out_shape {
        return Ok(false);
    }
    // :1146-1150
    let Some(&const_input_val) = operands.iter().find(|&&v| is_const_input(rw.ctx, v)) else {
        return Err("Multiply const input not found".to_string());
    };
    let const_in_shape = shape_of(rw.ctx, const_input_val);
    let is_scalar = const_in_shape.iter().all(|&d| d == 1);
    let is_vector = const_in_shape.iter().filter(|&&d| d == 1).count() == const_in_shape.len() - 1;
    if !is_vector && !is_scalar {
        return Ok(false);
    }
    let mut const_input = const_input_val;
    if is_vector {
        // :1157-1205 — the vector const: reshape the non-broadcast dim
        // back to its pre-reshape position and reorder to the AR input's
        // order
        let dim_order = rw.ctx.value(const_input_val).ty.order;
        let non_broadcast_dim_idx = const_in_shape.iter().position(|&d| d != 1).unwrap() as i64;
        let non_broadcast_dim_size = const_in_shape[non_broadcast_dim_idx as usize];
        if affine_out_shape[non_broadcast_dim_idx as usize] != non_broadcast_dim_size {
            return Err(format!(
                "Unsupported broadcast at '{:?}'",
                rw.ctx.op(op).loc
            ));
        }
        let non_const_in_mem_shape = dim_order.to_memory_order(&Shape(affine_out_shape.clone()));
        let non_broadcast_mem_dim = dim_order
            .to_mem_dim(crate::vpux::ir::types::Dim(non_broadcast_dim_idx))
            .unwrap();
        let size_before = (0..non_broadcast_mem_dim.ind())
            .map(|i| non_const_in_mem_shape[i as usize])
            .product::<i64>();
        let mem_before = dim_order.to_memory_order(&Shape(affine_in_shape.clone()));
        let mem_before_arr = mem_before;
        let found = (0..mem_before_arr.len() as i64).rev().find(|&dim| {
            (0..dim)
                .map(|i| mem_before_arr[i as usize])
                .product::<i64>()
                == size_before
        });
        let Some(non_broadcast_dim_before) = found else {
            return Ok(false);
        };
        let non_broadcast_dim_before = dim_order
            .to_dim(crate::vpux::ir::types::MemDim(non_broadcast_dim_before))
            .unwrap();
        if affine_in_shape[non_broadcast_dim_before.ind() as usize] != non_broadcast_dim_size {
            return Ok(false);
        }
        let mut new_const_shape = vec![1i64; affine_out_shape.len()];
        new_const_shape[non_broadcast_dim_before.ind() as usize] = non_broadcast_dim_size;
        let loc = ie::take_op_loc(rw.ctx, op, "reshape_const");
        let reshaped = ie::create_or_fold_reshape(
            rw.ctx,
            InsertPos::Before(op),
            &loc,
            const_input_val,
            new_const_shape.clone(),
        );
        // the folded const's ContentAttr print form (base window +
        // appended #const.Reshape) is stamped by create_or_fold_reshape
        // itself — the centralized ReshapeOp::fold translation
        // createOrFold<IE::ReorderOp> to the AR input's order
        let ar_in_order = rw.ctx.value(ar_input).ty.order;
        let cur_order = rw.ctx.value(reshaped).ty.order;
        const_input = if cur_order == ar_in_order {
            reshaped
        } else {
            let rloc = ie::take_op_loc(rw.ctx, op, "reorder_const");
            let r = ie::create_reorder(rw.ctx, InsertPos::Before(op), &rloc, reshaped, ar_in_order);
            rw.ctx.op(r).results[0]
        };
    }
    // :1207-1229 — the new Multiply: output = the AR input type with the
    // original output's element type
    let mut new_ty = rw.ctx.value(ar_input).ty.clone();
    let mul_out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
    new_ty.elem_type = mul_out_ty.elem_type;
    // the quantized-output swap carries the quant decoration
    new_ty.quant = mul_out_ty.quant.clone();
    let new_mul = clone_layer(rw, op, vec![ar_input, const_input], new_ty);
    let new_out = rw.ctx.op(new_mul).results[0];
    let out_shape = shape_of(rw.ctx, rw.ctx.op(op).results[0]);
    move_through_tail(rw, op, new_out, ar, &out_shape)
}

// ---------------------------------------------------------------------------
// MoveThroughSlice (:1475-1563)
// ---------------------------------------------------------------------------

struct MoveThroughSlice;

impl RewritePattern for MoveThroughSlice {
    fn name(&self) -> &'static str {
        "MoveThroughSlice"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/propagate_affine_reshape.cpp:1475-1563"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Slice"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name.to_string() != "IE.Slice" {
            return Ok(false);
        }
        let Some(static_offsets) = int_array_attr(rw.ctx, op, "static_offsets") else {
            return Ok(false);
        };
        let Some(static_sizes) = int_array_attr(rw.ctx, op, "static_sizes") else {
            return Ok(false);
        };
        let input = rw.ctx.op(op).operands[0];
        let Some(ar) = ar_def(rw.ctx, input) else {
            return Ok(false);
        };
        let ar_input = rw.ctx.op(ar).operands[0];
        let affine_input_shape = shape_of(rw.ctx, ar_input);
        let affine_output_shape = shape_of(rw.ctx, input);
        let dim_mapping = ie::ar_dim_mapping(rw.ctx, ar)?;

        // :1492-1506 getModifiedAxis — over the AR's SLICE users
        let mut modified_axes: BTreeSet<i64> = BTreeSet::new();
        for u in &rw.ctx.value(rw.ctx.op(ar).results[0]).uses.clone() {
            if rw.ctx.op(u.op).name.to_string() == "IE.Slice" {
                let in_shape = shape_of(rw.ctx, rw.ctx.op(u.op).operands[0]);
                if let Some(sizes) = int_array_attr(rw.ctx, u.op, "static_sizes") {
                    for (i, &s) in sizes.iter().enumerate() {
                        if s != in_shape[i] {
                            modified_axes.insert(i as i64);
                        }
                    }
                }
            }
        }
        if modified_axes.is_empty() || modified_axes.len() > 1 {
            return Ok(false);
        }
        if ie::are_modified_axes_split_or_merged(
            &dim_mapping,
            &affine_input_shape,
            &affine_output_shape,
            &modified_axes,
            false,
        ) {
            return Ok(false);
        }
        let inverted = ie::invert_dim_mapping_with_axes_not_split_or_merged(
            &dim_mapping,
            &affine_input_shape,
            &affine_output_shape,
        );
        let new_slice_axis = inverted[*modified_axes.iter().next().unwrap() as usize] as usize;
        let mut new_offsets = vec![0i64; affine_input_shape.len()];
        let mut new_sizes = affine_input_shape.clone();
        new_offsets[new_slice_axis] =
            static_offsets[*modified_axes.iter().next().unwrap() as usize];
        new_sizes[new_slice_axis] = static_sizes[*modified_axes.iter().next().unwrap() as usize];

        // clone the Slice on the AR input with the new offsets/sizes; the
        // output shape = the original slice output shape with the sliced
        // axis swapped
        let mut new_ty = rw.ctx.value(ar_input).ty.clone();
        let mut new_shape = affine_input_shape.clone();
        new_shape[new_slice_axis] = new_sizes[new_slice_axis];
        new_ty.shape = Shape(new_shape);
        let new_slice = clone_layer(rw, op, vec![ar_input], new_ty);
        rw.ctx.set_attr(
            new_slice,
            "static_offsets",
            Attribute::IntArray(new_offsets),
        );
        rw.ctx
            .set_attr(new_slice, "static_sizes", Attribute::IntArray(new_sizes));
        let new_out = rw.ctx.op(new_slice).results[0];
        let out_shape = shape_of(rw.ctx, rw.ctx.op(op).results[0]);
        move_through_tail(rw, op, new_out, ar, &out_shape)
    }
}

// ---------------------------------------------------------------------------
// MoveThroughAdd (:1264-1370)
// ---------------------------------------------------------------------------

struct MoveThroughAdd;

impl RewritePattern for MoveThroughAdd {
    fn name(&self) -> &'static str {
        "MoveThroughAdd"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/propagate_affine_reshape.cpp:1264-1370"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Add"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name.to_string() != "IE.Add" {
            return Ok(false);
        }
        // LFM r31 instrument: the decline-point trace (ZEOLITE_DEBUG_MTA,
        // stderr-only, blob-neutral) — the MoveThroughAdd arm the layer-2
        // SDPA transposition rides on (the output-AR fold whose absence
        // kept the mask Add in the [1,32,1,1152] domain).
        let dbg = std::env::var("ZEOLITE_DEBUG_MTA").is_ok();
        let mta_loc = rw.ctx.op(op).loc.clone();
        let d = |msg: &str| {
            if dbg {
                eprintln!("MTA[{mta_loc:?}] {msg}");
            }
        };
        if rw.ctx.op(op).operands.len() != 2 {
            return Ok(false);
        }
        let (in1, in2) = (rw.ctx.op(op).operands[0], rw.ctx.op(op).operands[1]);
        if rw.ctx.value(in1).ty != rw.ctx.value(in2).ty {
            d("decline: input types differ");
            return Ok(false);
        }
        // :1287 — per-axis quant IO bars the swap
        if is_per_axis_quant(rw.ctx, rw.ctx.op(op).results[0]) || is_per_axis_quant(rw.ctx, in1) {
            d("decline: per-axis quant");
            return Ok(false);
        }
        // per-axis quant is corpus-absent (f16); the gate
        let (input_order, output_order) = (
            rw.ctx.value(in1).ty.order,
            rw.ctx.value(rw.ctx.op(op).results[0]).ty.order,
        );
        if input_order != output_order {
            d("decline: the ODU-permute order gate");
            return Ok(false);
        }
        // :1293-1304 — pick the AffineReshape input
        let (mut affine_reshape_input, mut another_input) = (in1, in2);
        let mut input_ar = ar_def(rw.ctx, in1);
        if input_ar.is_none() {
            affine_reshape_input = in2;
            another_input = in1;
            input_ar = ar_def(rw.ctx, in2);
        }
        let Some(input_ar) = input_ar else {
            d("decline: no AffineReshape input");
            return Ok(false);
        };
        if !single_use(rw.ctx, affine_reshape_input) {
            if dbg {
                let n = rw
                    .ctx
                    .values
                    .get(affine_reshape_input.0 as usize)
                    .map(|v| v.uses.len())
                    .unwrap_or(0);
                d(&format!("decline: the AR is multi-use ({n} entries)"));
            } else {
                d("decline: the AR is multi-use");
            }
            return Ok(false);
        }
        // :1314-1320 — the AR's input must be Conv/GroupConv/Add
        let ar_input = rw.ctx.op(input_ar).operands[0];
        let Some(parent) = rw.ctx.defining_op(ar_input) else {
            return Ok(false);
        };
        let parent_name = rw.ctx.op(parent).name.to_string();
        if !matches!(
            parent_name.as_str(),
            "IE.Convolution" | "IE.GroupConvolution" | "IE.Add"
        ) {
            d(&format!("decline: the AR parent is {parent_name}"));
            return Ok(false);
        }
        // :1322-1334 — 4D, channel-aligned, batch 1
        let ar_in_ty = rw.ctx.value(ar_input).ty.clone();
        if ar_in_ty.shape.rank() != 4 {
            return Ok(false);
        }
        let alignment = crate::vpux::dialect::layout_info::nce::get_alignment(&ar_in_ty.elem_type);
        let ar_in_shape = ar_in_ty.shape.raw();
        if ar_in_shape[1] % alignment != 0 || ar_in_shape[0] > 1 {
            d("decline: the channel/batch gate");
            return Ok(false);
        }
        // :1336-1353 — the per-channel scale gate (no scale attr on the
        // corpus Adds; the reference gate preserved)
        if rw.ctx.get_attr(op, "scale").is_some() {
            let orig_out_shape = shape_of(rw.ctx, rw.ctx.op(op).results[0]);
            if ar_in_shape[1] != orig_out_shape[1] {
                return Ok(false);
            }
        }
        // :1355-1369 — ShapeCast the other input to the AR input's shape,
        // clone the Add, move the AR through
        let input_shape = ar_in_shape.to_vec();
        let loc = ie::take_op_loc(rw.ctx, op, "shapecast_in");
        let cast = create_shape_cast(rw, op, &loc, another_input, &input_shape);
        let (new_in1, new_in2) = if affine_reshape_input == in1 {
            (ar_input, cast)
        } else {
            (cast, ar_input)
        };
        let mut new_ty = rw.ctx.value(ar_input).ty.clone();
        new_ty.elem_type = rw.ctx.value(rw.ctx.op(op).results[0]).ty.elem_type;
        // :1360-1363 — newOutputType = origOutputType.changeShape: the
        // ORIGINAL OUTPUT's element type INCLUDING its quant decoration
        // (the mixed-precision swap's Add prints !qElemType)
        new_ty.quant = rw.ctx.value(rw.ctx.op(op).results[0]).ty.quant.clone();
        let new_add = clone_layer(rw, op, vec![new_in1, new_in2], new_ty);
        let new_out = rw.ctx.op(new_add).results[0];
        let out_shape = shape_of(rw.ctx, rw.ctx.op(op).results[0]);
        d("FIRE");
        move_through_tail(rw, op, new_out, input_ar, &out_shape)
    }
}

// ---------------------------------------------------------------------------
// MoveThroughOneInputEltwise (:1569-1653) — the OpTrait pattern
// ---------------------------------------------------------------------------

struct MoveThroughOneInputEltwise;

impl RewritePattern for MoveThroughOneInputEltwise {
    fn name(&self) -> &'static str {
        "MoveThroughOneInputEltwise"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/propagate_affine_reshape.cpp:1569-1653"
    }
    fn root_op(&self) -> Option<OpName> {
        None
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        let name = rw.ctx.op(op).name.clone();
        let short = name.op.clone();
        if !ELTWISE_TRAIT_OPS.contains(&short.as_str()) {
            return Ok(false);
        }
        if rw.ctx.op(op).operands.len() != 1 || rw.ctx.op(op).results.len() != 1 {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let Some(ar) = single_use_ar_def(rw.ctx, input) else {
            return Ok(false);
        };
        // :1596 — per-axis quant IO bars the swap
        if is_per_axis_quant(rw.ctx, input) || is_per_axis_quant(rw.ctx, rw.ctx.op(op).results[0]) {
            return Ok(false);
        }
        // :1592-1596 — per-axis quant gate (corpus f16)
        // :1598-1604 — ConvertShapeTo4D's 2D->4D->2D sandwich stays
        if ie::does_affine_reshape_change_rank(rw.ctx, ar) {
            return Ok(false);
        }
        // :1606-1613 — no benefit propagating into a WIDER element type
        let src_bits = rw.ctx.value(input).ty.elem_type.bit_width();
        let dst_bits = rw
            .ctx
            .value(rw.ctx.op(op).results[0])
            .ty
            .elem_type
            .bit_width();
        if src_bits < dst_bits {
            return Ok(false);
        }
        // :1615-1624 — Transpose -> AR -> Eltwise stays (the transpose
        // performs better feeding the AR)
        if let Some(t) = rw.ctx.defining_op(rw.ctx.op(ar).operands[0]) {
            if rw.ctx.op(t).name == ie::TRANSPOSE()
                && !single_use(rw.ctx, rw.ctx.op(ar).operands[0])
            {
                return Ok(false);
            }
        }
        move_through_generic_layer(rw, op)
    }
}

// ---------------------------------------------------------------------------
// MoveThroughConvert (:1668-1714)
// ---------------------------------------------------------------------------

struct MoveThroughConvert;

impl RewritePattern for MoveThroughConvert {
    fn name(&self) -> &'static str {
        "MoveThroughConvert"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/propagate_affine_reshape.cpp:1668-1714"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Convert"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name.to_string() != "IE.Convert" {
            return Ok(false);
        }
        if rw.ctx.value(rw.ctx.op(op).results[0]).ty.shape.rank() != 4 {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let Some(ar) = single_use_ar_def(rw.ctx, input) else {
            return Ok(false);
        };
        // the E#161180 subgraph constraint: AR's input is an Add
        let ar_input = rw.ctx.op(ar).operands[0];
        let Some(add) = rw.ctx.defining_op(ar_input) else {
            return Ok(false);
        };
        if rw.ctx.op(add).name.to_string() != "IE.Add" {
            return Ok(false);
        }
        // isConvertBeneficial: all users view-like/return, recursively
        if !is_convert_beneficial(rw.ctx, op) {
            return Ok(false);
        }
        let dst_elem = rw.ctx.value(rw.ctx.op(op).results[0]).ty.elem_type;
        let loc = ie::take_op_loc(rw.ctx, op, "convert_in");
        let new_conv =
            ie::create_or_fold_convert(rw.ctx, InsertPos::Before(op), &loc, ar_input, dst_elem);
        let new_out = match rw.ctx.defining_op(new_conv) {
            Some(d) => rw.ctx.op(d).results[0],
            None => new_conv,
        };
        let out_shape = shape_of(rw.ctx, rw.ctx.op(op).results[0]);
        move_through_tail(rw, op, new_out, ar, &out_shape)
    }
}

/// :1655-1665 `isConvertBeneficial`.
fn is_convert_beneficial(ctx: &IrContext, op: OpId) -> bool {
    // a user with no results (func.return) has no users of its own —
    // the reference's getUsers() is empty there (:1681-1684)
    let Some(result) = ctx.op(op).results.first() else {
        return true;
    };
    let users: Vec<OpId> = ctx.value(*result).uses.iter().map(|u| u.op).collect();
    if users.is_empty() {
        return true;
    }
    users.iter().all(|&u| {
        let n = ctx.op(u).name.to_string();
        let is_view_like_or_return = is_pure_view_op(&n) || n == "func.return";
        is_view_like_or_return && is_convert_beneficial(ctx, u)
    })
}

fn is_pure_view_op(name: &str) -> bool {
    matches!(
        name,
        "IE.AffineReshape"
            | "IE.LayoutCast"
            | "IE.PermuteCast"
            | "IE.QuantizeCast"
            | "IE.Reshape"
            | "IE.ShapeCast"
            | "IE.Squeeze"
            | "IE.Unsqueeze"
    )
}

// ---------------------------------------------------------------------------
// MoveThroughQuantizeCast (:1755-1807)
// ---------------------------------------------------------------------------

struct MoveThroughQuantizeCast;

impl RewritePattern for MoveThroughQuantizeCast {
    fn name(&self) -> &'static str {
        "MoveThroughQuantizeCast"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/propagate_affine_reshape.cpp:1755-1807"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "QuantizeCast"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name.to_string() != "IE.QuantizeCast" {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let Some(ar) = single_use_ar_def(rw.ctx, input) else {
            return Ok(false);
        };
        if !single_use(rw.ctx, rw.ctx.op(op).results[0]) {
            return Ok(false);
        }
        // :1777 — per-axis quant IO bars the swap
        if is_per_axis_quant(rw.ctx, input) || is_per_axis_quant(rw.ctx, rw.ctx.op(op).results[0]) {
            return Ok(false);
        }
        // :1784-1796 — the swap fires when the cast feeds an AR or closes
        // a QuantizeCast -> AR(s) -> QuantizeCast chain
        let users: Vec<OpId> = rw
            .ctx
            .value(rw.ctx.op(op).results[0])
            .uses
            .iter()
            .map(|u| u.op)
            .collect();
        let user_is_ar = users
            .first()
            .map(|&u| rw.ctx.op(u).name.to_string() == "IE.AffineReshape")
            .unwrap_or(false);
        if !user_is_ar && !enables_quantize_cast_pair_fusion(rw.ctx, op, ar) {
            return Ok(false);
        }
        // :1798-1805 — the moved cast keeps its QUANT decoration (the
        // dst elem type is the quantized type; the result = the AR
        // input's shape with the cast's own elem/quant)
        let qc_res_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let ar_input = rw.ctx.op(ar).operands[0];
        let mut out_ty = rw.ctx.value(ar_input).ty.clone();
        out_ty.elem_type = qc_res_ty.elem_type;
        out_ty.quant = qc_res_ty.quant.clone();
        let loc = ie::take_op_loc(rw.ctx, op, "quantize_in");
        let new_qc = rw.create_before(
            op,
            OpName::new("IE", "QuantizeCast"),
            vec![ar_input],
            vec![out_ty],
        );
        rw.ctx.op_mut(new_qc).loc = Some(loc);
        for (k, v) in rw.ctx.op(op).attrs.clone() {
            rw.ctx.set_attr(new_qc, &k, v);
        }
        let new_out = rw.ctx.op(new_qc).results[0];
        let out_shape = shape_of(rw.ctx, rw.ctx.op(op).results[0]);
        move_through_tail(rw, op, new_out, ar, &out_shape)
    }
}

/// :1723-1743 `enablesQuantizeCastPairFusion` — the cast's dst quant
/// type has a QUANTILE storage (the LUT form), and its AffineReshape
/// producer chain (single-use reshapes) terminates in a single-use
/// upstream QuantizeCast: lifting places the pair adjacent for the
/// FuseQuantizeCasts canonicalization.
fn enables_quantize_cast_pair_fusion(ctx: &IrContext, qc: OpId, ar: OpId) -> bool {
    let dst_quant = match ctx.value(ctx.op(qc).results[0]).ty.quant.as_deref() {
        Some(q) => q.clone(),
        None => return false,
    };
    if !matches!(
        dst_quant.storage(),
        crate::vpux::ir::types::QuantStorage::Quantile(_)
    ) {
        return false;
    }
    let mut chain_src = ctx.op(ar).operands[0];
    loop {
        match ctx.defining_op(chain_src) {
            Some(up) if ctx.op(up).name == OpName::new("IE", "AffineReshape") => {
                if !single_use(ctx, ctx.op(up).results[0]) {
                    return false;
                }
                chain_src = ctx.op(up).operands[0];
            }
            Some(up) if ctx.op(up).name == OpName::new("IE", "QuantizeCast") => {
                return single_use(ctx, ctx.op(up).results[0]);
            }
            _ => return false,
        }
    }
}

// ---------------------------------------------------------------------------
// MoveUpThroughGather (:1816-1901)
// ---------------------------------------------------------------------------

struct MoveUpThroughGather;

impl RewritePattern for MoveUpThroughGather {
    fn name(&self) -> &'static str {
        "MoveUpThroughGather"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/propagate_affine_reshape.cpp:1816-1901"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Gather"))
    }
    #[allow(unused_assignments)]
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name.to_string() != "IE.Gather" {
            return Ok(false);
        }
        if !single_use(rw.ctx, rw.ctx.op(op).results[0]) {
            return Ok(false);
        }
        let (input, indices) = (rw.ctx.op(op).operands[0], rw.ctx.op(op).operands[1]);
        if shape_of(rw.ctx, indices).len() != 1 {
            return Ok(false);
        }
        let batch_dims = rw
            .ctx
            .get_attr(op, "batch_dims")
            .and_then(|a| a.as_int())
            .unwrap_or(0);
        if batch_dims != 0 {
            return Ok(false);
        }
        if shape_of(rw.ctx, input).len() != shape_of(rw.ctx, rw.ctx.op(op).results[0]).len() {
            return Ok(false);
        }
        // the lit pretty spelling is axis_value (the .td attr name);
        // both keys accepted
        let axis_attr = rw
            .ctx
            .get_attr(op, "axis_value")
            .or_else(|| rw.ctx.get_attr(op, "axis"));
        if axis_attr.is_none() {
            return Ok(false);
        }
        // :1840-1843 — the single user is an AffineReshape
        let users: Vec<OpId> = rw
            .ctx
            .value(rw.ctx.op(op).results[0])
            .uses
            .iter()
            .map(|u| u.op)
            .collect();
        let Some(&ar) = users
            .first()
            .filter(|_| users.len() == 1)
            .filter(|&&u| rw.ctx.op(u).name.to_string() == "IE.AffineReshape")
        else {
            return Ok(false);
        };
        let orig_axis = positive_axis_ind(
            axis_attr.and_then(|a| a.as_int()).unwrap_or(0),
            shape_of(rw.ctx, input).len(),
        );
        let mut new_axis = orig_axis;
        // :1847-1877 isUnsqueezeAffineReshape
        let ar_input = rw.ctx.op(ar).operands[0];
        let in_shape = shape_of(rw.ctx, ar_input);
        let out_shape = shape_of(rw.ctx, rw.ctx.op(ar).results[0]);
        if out_shape.len() <= in_shape.len() || in_shape[orig_axis as usize] == 1 {
            return Ok(false);
        }
        let mut is_unsqueeze = false;
        {
            let (mut in_idx, mut out_idx) = (0i64, 0i64);
            while (in_idx as usize) < in_shape.len() && (out_idx as usize) < out_shape.len() {
                if in_shape[in_idx as usize] == out_shape[out_idx as usize] {
                    if orig_axis == in_idx {
                        new_axis = out_idx;
                    }
                    in_idx += 1;
                    out_idx += 1;
                    continue;
                }
                if out_shape[out_idx as usize] == 1 {
                    out_idx += 1;
                    continue;
                }
                if in_shape[in_idx as usize] == 1 {
                    in_idx += 1;
                    continue;
                }
                break;
            }
            // the loop ran to completion without a mismatch
            is_unsqueeze =
                (in_idx as usize) >= in_shape.len() || (out_idx as usize) >= out_shape.len();
            // re-run to set new_axis correctly if we broke early (the
            // reference returns false there — mirror by discarding)
            if !is_unsqueeze {
                return Ok(false);
            }
        }
        // :1879-1896
        let gather_in_shape = shape_of(rw.ctx, input);
        let mut new_in_shape = out_shape.clone();
        new_in_shape[new_axis as usize] = gather_in_shape[orig_axis as usize];
        let dim_mapping = ie::ar_dim_mapping(rw.ctx, ar)?;
        // the in-AR's result order — the ORIGINAL AR's output order (the
        // reference's new AR [8,64]->[1,1,8,64] lands in the same rank-4
        // default order the original unsqueeze produced; passing the
        // rank-2 INPUT order would mis-type the result)
        let in_order = rw.ctx.value(rw.ctx.op(ar).results[0]).ty.order;
        let ar_loc = ie::take_op_loc(rw.ctx, op, "reshape_in");
        let in_ar = ie::create_affine_reshape(
            rw.ctx,
            InsertPos::Before(op),
            &ar_loc,
            input,
            &dim_mapping,
            &new_in_shape,
            in_order,
        );
        let ar_out = rw.ctx.op(in_ar).results[0];
        // the new Gather over the pre-reshape input, output type = the
        // original AR's output type
        let out_ty = rw.ctx.value(rw.ctx.op(ar).results[0]).ty.clone();
        let loc = ie::take_op_loc(rw.ctx, op, "gather_out");
        let new_gather = rw.create_before(
            ar,
            OpName::new("IE", "Gather"),
            vec![ar_out, indices],
            vec![out_ty],
        );
        rw.ctx.op_mut(new_gather).loc = Some(loc);
        for (k, v) in rw.ctx.op(op).attrs.clone() {
            rw.ctx.set_attr(new_gather, &k, v);
        }
        // the remapped axis under BOTH spellings (the substrate key
        // `axis` the readers use; the lit pretty key `axis_value` the
        // re-print carries)
        rw.ctx.set_attr(
            new_gather,
            "axis",
            Attribute::Int {
                value: new_axis,
                width: 64,
            },
        );
        rw.ctx.set_attr(
            new_gather,
            "axis_value",
            Attribute::Int {
                value: new_axis,
                width: 64,
            },
        );
        let g_out = rw.ctx.op(new_gather).results[0];
        // replaceOp(affineReshapeOp, newGatherOp.getOutput()) — the OLD
        // Gather stays (dead)
        rw.replace_op(ar, &[g_out]);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// ConcatReshapeConcat (:1372-1469)
// ---------------------------------------------------------------------------

struct ConcatReshapeConcat;

impl RewritePattern for ConcatReshapeConcat {
    fn name(&self) -> &'static str {
        "ConcatReshapeConcat"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/propagate_affine_reshape.cpp:1372-1469"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Concat"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name.to_string() != "IE.Concat" {
            return Ok(false);
        }
        if !single_use(rw.ctx, rw.ctx.op(op).results[0]) {
            return Ok(false);
        }
        if rw.ctx.get_attr(op, "static_offsets").is_none() {
            return Ok(false);
        }
        // :1395-1405 — Concat -> AR -> Concat
        let out = rw.ctx.op(op).results[0];
        let users: Vec<OpId> = rw.ctx.value(out).uses.iter().map(|u| u.op).collect();
        let Some(&reshape) = users.first().filter(|_| users.len() == 1) else {
            return Ok(false);
        };
        if rw.ctx.op(reshape).name.to_string() != "IE.AffineReshape"
            || !single_use(rw.ctx, rw.ctx.op(reshape).results[0])
        {
            return Ok(false);
        }
        let reshape_out = rw.ctx.op(reshape).results[0];
        let rusers: Vec<OpId> = rw
            .ctx
            .value(reshape_out)
            .uses
            .iter()
            .map(|u| u.op)
            .collect();
        let Some(&out_concat) = rusers.first().filter(|_| rusers.len() == 1) else {
            return Ok(false);
        };
        if rw.ctx.op(out_concat).name.to_string() != "IE.Concat" {
            return Ok(false);
        }
        // :1406-1417 — E-91195: the inner dim must exceed the 32-byte DMA
        // data path
        let final_out_ty = rw.ctx.value(rw.ctx.op(out_concat).results[0]).ty.clone();
        let mem_shape = final_out_ty.mem_shape();
        let non_one: Vec<i64> = mem_shape.iter().copied().filter(|&d| d != 1).collect();
        let elem_bytes = (final_out_ty.elem_type.bit_width() / 8) as i64;
        let inner_dim_length_byte = elem_bytes * non_one.last().unwrap_or(&0);
        if inner_dim_length_byte < 32 {
            return Ok(false);
        }
        // :1419-1428
        let affine_in_shape = shape_of(rw.ctx, rw.ctx.op(reshape).operands[0]);
        let affine_out_shape = shape_of(rw.ctx, reshape_out);
        let modified_axes = ie::get_concat_axes(rw.ctx, op);
        let dim_mapping = ie::ar_dim_mapping(rw.ctx, reshape)?;
        if ie::are_modified_axes_split_or_merged(
            &dim_mapping,
            &affine_in_shape,
            &affine_out_shape,
            &modified_axes,
            true,
        ) {
            return Ok(false);
        }
        // :1430-1452 — per-input AR + the new concat axis
        let inputs: Vec<ValueId> = rw.ctx.op(op).operands.clone();
        let mut new_inputs: Vec<ValueId> = Vec::new();
        let mut new_concat_axes: BTreeSet<i64> = BTreeSet::new();
        for &input in &inputs {
            let Some(info) = ie::infer_output_shape_after_affine_reshape_before_concat(
                &shape_of(rw.ctx, input),
                &modified_axes,
                &affine_out_shape,
                &dim_mapping,
            ) else {
                return Ok(false);
            };
            let (new_concat_dim, new_shape) = info;
            new_concat_axes.insert(new_concat_dim);
            let in_order = rw.ctx.value(input).ty.order;
            let out_order =
                infer_affine_reshape_output_layout(&in_order.to_permutation(), &dim_mapping)
                    .ok_or("ConcatReshapeConcat layout inference failed")?;
            let loc = format!(
                "{}.reshape_{}",
                rw.ctx.op(reshape).loc.clone().unwrap_or_default(),
                new_inputs.len()
            );
            let new_ar = ie::create_affine_reshape(
                rw.ctx,
                InsertPos::Before(op),
                &loc,
                input,
                &dim_mapping,
                &new_shape,
                out_order,
            );
            new_inputs.push(rw.ctx.op(new_ar).results[0]);
        }
        if new_concat_axes.len() != 1 {
            return Ok(false);
        }
        let new_axis = *new_concat_axes.iter().next().unwrap();
        let new_input_shapes: Vec<Vec<i64>> =
            new_inputs.iter().map(|&v| shape_of(rw.ctx, v)).collect();
        let offsets = ie::infer_concat_offsets(&new_input_shapes, new_axis);
        // :1454-1461 — replace the RESHAPE with the new concat, erase the
        // original concat
        let new_concat_val = create_concat(rw, reshape, "concat_in", &new_inputs, &offsets);
        rw.replace_op(reshape, &[new_concat_val]);
        rw.erase_op(op);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// MoveAffineReshapePermuteCastThroughConcat (:317-423)
// ---------------------------------------------------------------------------

struct MoveAffineReshapePermuteCastThroughConcat;

impl RewritePattern for MoveAffineReshapePermuteCastThroughConcat {
    fn name(&self) -> &'static str {
        "MoveAffineReshapePermuteCastThroughConcat"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/propagate_affine_reshape.cpp:317-423"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Concat"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name.to_string() != "IE.Concat" {
            return Ok(false);
        }
        // :335-341 — concat on exactly one axis
        let out_shape = shape_of(rw.ctx, rw.ctx.op(op).results[0]);
        let axes = ie::get_concat_axes_from_offsets(rw.ctx, op, &out_shape);
        if axes.len() != 1 {
            return Ok(false);
        }
        let concat_axis = *axes.iter().next().unwrap();
        let inputs: Vec<ValueId> = rw.ctx.op(op).operands.clone();
        let mut new_concat_inputs: Vec<ValueId> = Vec::new();
        let mut first_ar: Option<OpId> = None;
        for &input in &inputs {
            // :347-352 — every input is an AR
            let Some(second_ar) = ar_def(rw.ctx, input) else {
                return Ok(false);
            };
            // :354-367 — the 4D [N,C,H,1]->[1,1,H,W]-shaped AR
            let affine_in_shape = shape_of(rw.ctx, rw.ctx.op(second_ar).operands[0]);
            let affine_out_shape = shape_of(rw.ctx, input);
            if affine_in_shape.len() != 4 || affine_out_shape.len() != 4 {
                return Ok(false);
            }
            if affine_in_shape[2] != 1
                || affine_in_shape[3] != 1
                || affine_out_shape[0] != 1
                || affine_out_shape[1] != 1
            {
                return Ok(false);
            }
            // :369-375 — a PermuteCast parent with the concat axis as N
            let pc_input = rw.ctx.op(second_ar).operands[0];
            let Some(pc) = rw
                .ctx
                .defining_op(pc_input)
                .filter(|&d| rw.ctx.op(d).name.to_string() == "IE.PermuteCast")
            else {
                return Ok(false);
            };
            let mem_perm = permute_cast_mem_perm(rw.ctx, pc);
            if mem_perm.dim_at(0).map(|d| d.ind()).unwrap_or(-1) != concat_axis {
                return Ok(false);
            }
            // :377-382 — the first AR above the PermuteCast
            let pc_in = rw.ctx.op(pc).operands[0];
            let Some(first) = ar_def(rw.ctx, pc_in) else {
                return Ok(false);
            };
            first_ar = Some(first);
            // :384-392 — at most 2 non-one dims
            let input_shape = shape_of(rw.ctx, pc_in);
            if input_shape.iter().filter(|&&d| d != 1).count() > 2 {
                return Ok(false);
            }
            new_concat_inputs.push(rw.ctx.op(first).operands[0]);
        }
        let first_ar = first_ar.unwrap();
        // :394-421 — the rewrite
        let concat_output_shape = shape_of(rw.ctx, rw.ctx.op(op).results[0]);
        let reshape1_out_shape = shape_of(rw.ctx, rw.ctx.op(first_ar).results[0]);
        // IE::ConcatOp::create(rewriter, .., newConcatInputs, Dims4D::Act::N)
        // — the AXIS form (per_axis, not static_offsets)
        let new_concat = create_concat_axis(rw, op, "concat_in", &new_concat_inputs, 0);
        let dim_mapping = ie::ar_dim_mapping(rw.ctx, first_ar)?;
        let mut new_shape1 = vec![
            concat_output_shape[1],
            reshape1_out_shape[1],
            reshape1_out_shape[2],
            1,
        ];
        new_shape1[3] = 1;
        let in_order = rw.ctx.value(new_concat).ty.order;
        let out_order =
            infer_affine_reshape_output_layout(&in_order.to_permutation(), &dim_mapping)
                .ok_or("MoveAffineReshapePermuteCastThroughConcat layout inference failed")?;
        let loc = ie::take_op_loc(rw.ctx, op, "reshape_out");
        let new_ar = ie::create_affine_reshape(
            rw.ctx,
            InsertPos::After(rw.ctx.defining_op(new_concat).unwrap()),
            &loc,
            new_concat,
            &dim_mapping,
            &new_shape1,
            out_order,
        );
        let ar_out = rw.ctx.op(new_ar).results[0];
        // the new PermuteCast: NCHW dst, NCHW mem perm (identity)
        let pc = ie::create_permute_cast(
            rw.ctx,
            InsertPos::After(new_ar),
            &ie::take_op_loc(rw.ctx, op, "permute_out"),
            ar_out,
            DimsOrder::NCHW,
            DimsOrder::from_num_dims(4),
        )
        .map_err(|e| e)?;
        let pc_out = rw.ctx.op(pc).results[0];
        // the output AR: {{N, C}, {H}, {W}, {W}}
        let out_dim_mapping = vec![vec![0, 1], vec![2], vec![3], vec![3]];
        let pc_order = rw.ctx.value(pc_out).ty.order;
        let final_order =
            infer_affine_reshape_output_layout(&pc_order.to_permutation(), &out_dim_mapping)
                .ok_or("final AR layout inference failed")?;
        let final_loc = ie::take_op_loc(rw.ctx, op, "reshape_out");
        let final_ar = ie::create_affine_reshape(
            rw.ctx,
            InsertPos::After(pc),
            &final_loc,
            pc_out,
            &out_dim_mapping,
            &concat_output_shape,
            final_order,
        );
        let res = rw.ctx.op(final_ar).results[0];
        rw.replace_op(op, &[res]);
        Ok(true)
    }
}

/// The PermuteCast `mem_perm` attr read back as a DimsOrder — the
/// resolved `mem_perm_value` IntArray shadow first (the parse resolves
/// the `#map` alias spellings), the legacy string spellings after.
fn permute_cast_mem_perm(ctx: &IrContext, pc: OpId) -> DimsOrder {
    if let Some(Attribute::IntArray(perm)) = ctx.get_attr(pc, "mem_perm_value") {
        if let Ok(o) = DimsOrder::from_permutation(
            &perm
                .iter()
                .map(|&d| crate::vpux::ir::types::Dim::unchecked(d))
                .collect::<Vec<_>>(),
        ) {
            return o;
        }
    }
    let s = ctx
        .get_attr(pc, "mem_perm")
        .and_then(|a| a.as_str().map(|s| s.to_string()))
        .unwrap_or_default();
    parse_order_str(&s)
}

fn parse_order_str(s: &str) -> DimsOrder {
    if s == "NCHW" {
        return DimsOrder::NCHW;
    }
    // "[0, 1, 2, 3]"-form
    let nums: Vec<i64> = s
        .trim_matches(|c| c == '[' || c == ']')
        .split(',')
        .filter_map(|p| p.trim().parse().ok())
        .collect();
    let perm: Vec<crate::vpux::ir::types::Dim> = nums
        .iter()
        .map(|&n| crate::vpux::ir::types::Dim(n))
        .collect();
    DimsOrder::from_permutation(&perm).unwrap_or_else(|_| DimsOrder::from_num_dims(nums.len()))
}

// ---------------------------------------------------------------------------
// IE::MoveTransposeAffineReshapeThroughAdd
// (rewriters/propagate_transpose_affine_reshape_common.cpp:139-570) —
// the benefitHigh pattern shared with propagate-transpose
// ---------------------------------------------------------------------------

pub struct MoveTransposeAffineReshapeThroughAdd;

#[derive(PartialEq, Clone, Copy)]
enum InputsMode {
    Symmetry,
    Asymmetry,
    Unsupported,
}

impl RewritePattern for MoveTransposeAffineReshapeThroughAdd {
    fn name(&self) -> &'static str {
        "MoveTransposeAffineReshapeThroughAdd"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/rewriters/propagate_transpose_affine_reshape_common.cpp:139-570"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Add"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name.to_string() != "IE.Add" {
            return Ok(false);
        }
        if rw.ctx.op(op).operands.len() != 2 {
            return Ok(false);
        }
        let (input1, input2) = (rw.ctx.op(op).operands[0], rw.ctx.op(op).operands[1]);
        if shape_of(rw.ctx, input1) != shape_of(rw.ctx, input2) {
            return Ok(false);
        }
        let (mode, transpose_op, ar_op) = check_add_inputs_mode(rw.ctx, input1, input2);
        if mode == InputsMode::Unsupported {
            return Ok(false);
        }
        let reshape_input = shape_of(rw.ctx, rw.ctx.op(ar_op).operands[0]);
        let add_input = shape_of(rw.ctx, input1);
        if reshape_input.len() != add_input.len() {
            return Ok(false);
        }
        // :505-513 — the NCE alignment gate
        let t_input = rw.ctx.op(transpose_op).operands[0];
        let t_in_ty = rw.ctx.value(t_input).ty.clone();
        let alignment = crate::vpux::dialect::layout_info::nce::get_alignment(&t_in_ty.elem_type);
        let input_shape = t_in_ty.shape.raw().to_vec();
        if input_shape[1] % alignment != 0 || input_shape[0] > 1 {
            return Ok(false);
        }
        // :515-536 — the per-channel scale gate
        if rw.ctx.get_attr(op, "scale").is_some() {
            if input_shape[1] != add_input[1] {
                return Ok(false);
            }
            let order = ie::transpose_get_order(rw.ctx, transpose_op)?;
            let perm = order_to_dims_order(&order);
            if perm.dim_at(1).map(|d| d.ind()).unwrap_or(-1) != 1 {
                return Ok(false);
            }
        }
        if !is_beneficial_conversion(rw.ctx, op, mode) {
            return Ok(false);
        }
        // :538-541 — the shared transpose order (mapped to NCHW)
        let t_order = ie::transpose_get_order(rw.ctx, transpose_op)?;
        let t_dims = order_to_dims_order(&t_order);
        let nchw_perm: Vec<i64> = { ie::get_permutation_from_orders(&t_dims, &DimsOrder::NCHW) };
        // :543-571 getInputValue
        let get_input_value = |rw: &mut PatternRewriter,
                               input_value: ValueId|
         -> Result<ValueId, String> {
            if mode == InputsMode::Symmetry {
                let reshape = ar_def(rw.ctx, input_value).ok_or("Can't find AffineReshapeOp")?;
                let t = rw
                    .ctx
                    .defining_op(rw.ctx.op(reshape).operands[0])
                    .filter(|&d| rw.ctx.op(d).name == ie::TRANSPOSE())
                    .ok_or("Can't find TransposeOp")?;
                return Ok(rw.ctx.op(t).operands[0]);
            }
            let is_ar = rw
                .ctx
                .defining_op(input_value)
                .map(|d| rw.ctx.op(d).name.to_string() == "IE.AffineReshape")
                .unwrap_or(false);
            if is_ar {
                let reshape = ar_def(rw.ctx, input_value).unwrap();
                let t = rw
                    .ctx
                    .defining_op(rw.ctx.op(reshape).operands[0])
                    .filter(|&d| rw.ctx.op(d).name == ie::TRANSPOSE())
                    .ok_or("Can't find TransposeOp")?;
                return Ok(rw.ctx.op(t).operands[0]);
            }
            // block arg or non-AR: Reshape + Transpose
            let loc = ie::take_op_loc(rw.ctx, op, "reshape_in");
            let reshaped = ie::create_or_fold_reshape(
                rw.ctx,
                InsertPos::Before(op),
                &loc,
                input_value,
                reshape_input.clone(),
            );
            let tloc = ie::take_op_loc(rw.ctx, op, "transpose_in");
            let t = ie::create_transpose(rw, op, reshaped, nchw_perm.clone());
            let to = rw.ctx.defining_op(t).unwrap();
            rw.ctx.op_mut(to).loc = Some(tloc);
            Ok(t)
        };
        let new_input1 = get_input_value(rw, input1)?;
        let new_input2 = get_input_value(rw, input2)?;
        // :573-583 — the new Add
        let orig_out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let mut new_add_ty = NdType::new(
            Shape(input_shape.clone()),
            orig_out_ty.order,
            orig_out_ty.elem_type,
            orig_out_ty.mem_kind,
        );
        new_add_ty.order = orig_out_ty.order;
        // the quantized Add's output carries its quant decoration
        new_add_ty.quant = orig_out_ty.quant.clone();
        let add_loc = ie::take_op_loc(rw.ctx, op, "as_add");
        let new_add = rw.create_before(
            op,
            OpName::new("IE", "Add"),
            vec![new_input1, new_input2],
            vec![new_add_ty],
        );
        rw.ctx.op_mut(new_add).loc = Some(add_loc);
        for (k, v) in rw.ctx.op(op).attrs.clone() {
            rw.ctx.set_attr(new_add, &k, v);
        }
        let mut output_val = rw.ctx.op(new_add).results[0];
        // :585-594 — the post QuantizeCast (corpus-absent; carried)
        let first_user = rw
            .ctx
            .value(rw.ctx.op(op).results[0])
            .uses
            .first()
            .map(|u| u.op);
        let post_qc = first_user.filter(|&u| {
            rw.ctx.op(u).name.to_string() == "IE.QuantizeCast"
                && single_use(rw.ctx, rw.ctx.op(op).results[0])
        });
        if let Some(qc) = post_qc {
            let qc_out_ty = rw.ctx.value(rw.ctx.op(qc).results[0]).ty.clone();
            let mut ty = rw.ctx.value(output_val).ty.clone();
            ty.elem_type = qc_out_ty.elem_type;
            ty.quant = qc_out_ty.quant.clone();
            let qloc = ie::take_op_loc(rw.ctx, op, "qcast");
            let new_qc = rw.create_before(
                op,
                OpName::new("IE", "QuantizeCast"),
                vec![output_val],
                vec![ty],
            );
            rw.ctx.op_mut(new_qc).loc = Some(qloc);
            for (k, v) in rw.ctx.op(qc).attrs.clone() {
                rw.ctx.set_attr(new_qc, &k, v);
            }
            output_val = rw.ctx.op(new_qc).results[0];
        }
        // :596-601 — Transpose + AffineReshape on the output
        let t_out_loc = ie::take_op_loc(rw.ctx, op, "transpose_out");
        let new_t = ie::create_transpose(rw, op, output_val, t_order.clone());
        let nto = rw.ctx.defining_op(new_t).unwrap();
        rw.ctx.op_mut(nto).loc = Some(t_out_loc);
        let t_out = rw.ctx.op(nto).results[0];
        let dim_mapping = ie::ar_dim_mapping(rw.ctx, ar_op)?;
        let out_shape = shape_of(rw.ctx, rw.ctx.op(ar_op).results[0]);
        let in_order = rw.ctx.value(t_out).ty.order;
        let out_order =
            infer_affine_reshape_output_layout(&in_order.to_permutation(), &dim_mapping)
                .ok_or("MoveTransposeAffineReshapeThroughAdd layout inference failed")?;
        let rloc = ie::take_op_loc(rw.ctx, op, "reshape_out");
        let new_ar = ie::create_affine_reshape(
            rw.ctx,
            InsertPos::After(nto),
            &rloc,
            t_out,
            &dim_mapping,
            &out_shape,
            out_order,
        );
        let res = rw.ctx.op(new_ar).results[0];
        // :603-612
        match post_qc {
            None => {
                rw.replace_op(op, &[res]);
            }
            Some(qc) => {
                rw.replace_op(qc, &[res]);
                rw.erase_op(op);
            }
        }
        Ok(true)
    }
}

fn order_to_dims_order(order: &[i64]) -> DimsOrder {
    let perm: Vec<crate::vpux::ir::types::Dim> = order
        .iter()
        .map(|&n| crate::vpux::ir::types::Dim(n))
        .collect();
    DimsOrder::from_permutation(&perm).unwrap_or_else(|_| DimsOrder::from_num_dims(order.len()))
}

/// :139-269 `checkAddInputsMode`.
fn check_add_inputs_mode(
    ctx: &IrContext,
    input1: ValueId,
    input2: ValueId,
) -> (InputsMode, OpId, OpId) {
    let get_transpose_and_reshape = |input: ValueId| -> Option<(OpId, OpId)> {
        let reshape = ar_def(ctx, input)?;
        let t_input = ctx.op(reshape).operands[0];
        let transpose = single_use_transpose_def(ctx, t_input)?;
        Some((transpose, reshape))
    };
    // :171-193 — both inputs the same Transpose->AR chain
    if input1 == input2 && ctx.value(input1).uses.len() == 2 {
        if let Some((t, r)) = get_transpose_and_reshape(input1) {
            return (InputsMode::Symmetry, t, r);
        }
    }
    // :196-237 — symmetrical distinct chains with the same shapes/order
    if let (Some((t1, r1)), Some((t2, r2))) = (
        get_transpose_and_reshape(input1),
        get_transpose_and_reshape(input2),
    ) {
        let r1_single = single_use(ctx, ctx.op(r1).results[0]);
        let r2_single = single_use(ctx, ctx.op(r2).results[0]);
        let same_reshapes = ctx.value(ctx.op(r1).operands[0]).ty
            == ctx.value(ctx.op(r2).operands[0]).ty
            && ctx.value(ctx.op(r1).results[0]).ty == ctx.value(ctx.op(r2).results[0]).ty;
        let o1 = ie::transpose_order(ctx, t1);
        let o2 = ie::transpose_order(ctx, t2);
        let same_transposes = ctx.value(ctx.op(t1).operands[0]).ty
            == ctx.value(ctx.op(t2).operands[0]).ty
            && o1.is_some()
            && o1 == o2;
        if r1_single && r2_single && same_reshapes && same_transposes {
            return (InputsMode::Symmetry, t1, r1);
        }
    }
    // :240-266 — asymmetrical: one chain + a Select/Convert/Const/blockarg
    let is_supported_non_ar = |v: ValueId| -> bool {
        match ctx.defining_op(v) {
            None => true,
            Some(d) => matches!(
                ctx.op(d).name.to_string().as_str(),
                "IE.Select" | "IE.Convert" | "const.Declare"
            ),
        }
    };
    let g1 = get_transpose_and_reshape(input1);
    let g2 = get_transpose_and_reshape(input2);
    if let Some((t, r)) = g1 {
        if g2.is_none() && single_use(ctx, input2) && is_supported_non_ar(input2) {
            return (InputsMode::Asymmetry, t, r);
        }
    }
    if let Some((t, r)) = g2 {
        if g1.is_none() && single_use(ctx, input1) && is_supported_non_ar(input1) {
            return (InputsMode::Asymmetry, t, r);
        }
    }
    (InputsMode::Unsupported, OpId(0), OpId(0))
}

/// :271-420 `isBeneficialConversion`.
fn is_beneficial_conversion(ctx: &IrContext, op: OpId, mode: InputsMode) -> bool {
    if !single_use(ctx, ctx.op(op).results[0]) {
        return false;
    }
    if mode == InputsMode::Symmetry {
        return true;
    }
    // :291-307 — the asymmetry analysis
    let (input1, input2) = (ctx.op(op).operands[0], ctx.op(op).operands[1]);
    let (ar_input_op, non_ar_input) = if ar_def(ctx, input1).is_some() {
        (input1, input2)
    } else if ar_def(ctx, input2).is_some() {
        (input2, input1)
    } else {
        return false;
    };
    let non_ar_def = ctx.defining_op(non_ar_input);
    // :327-340 — a Const input fuses into the chain
    if non_ar_def
        .map(|d| ctx.op(d).name.to_string() == "const.Declare")
        .unwrap_or(false)
    {
        return true;
    }
    // :369-388 — the asymmetric-with-softmax pattern
    let out = ctx.op(op).results[0];
    let mut child = ctx.value(out).uses.first().map(|u| u.op);
    if let Some(c) = child {
        if ctx.op(c).name.to_string() == "IE.Concat" {
            if !single_use(ctx, out) {
                return false;
            }
            child = ctx.value(ctx.op(c).results[0]).uses.first().map(|u| u.op);
        }
    }
    if let Some(c) = child {
        if ctx.op(c).name.to_string() == "IE.SoftMax" {
            let non_ar_shape = shape_of(ctx, non_ar_input);
            if non_ar_shape.iter().filter(|&&d| d != 1).count() == 2 {
                return true;
            }
        }
    }
    let _ = ar_input_op;
    // :422-464 — the generic pattern: the output chain must fold
    let mut child = ctx.value(out).uses.first().map(|u| u.op);
    let child_ar = match child {
        Some(c) if ctx.op(c).name.to_string() == "IE.AffineReshape" => Some(c),
        Some(c)
            if matches!(
                ctx.op(c).name.to_string().as_str(),
                "IE.QuantizeCast" | "IE.SoftMax"
            ) && single_use(ctx, ctx.op(c).results[0]) =>
        {
            child = ctx.value(ctx.op(c).results[0]).uses.first().map(|u| u.op);
            child.filter(|&c| ctx.op(c).name.to_string() == "IE.AffineReshape")
        }
        _ => None,
    };
    let Some(child_ar) = child_ar else {
        return false;
    };
    if !single_use(ctx, ctx.op(child_ar).results[0]) {
        return false;
    }
    let child_transpose = ctx
        .value(ctx.op(child_ar).results[0])
        .uses
        .first()
        .map(|u| u.op)
        .filter(|&u| ctx.op(u).name == ie::TRANSPOSE());
    if child_transpose.is_none() {
        return false;
    }
    // :447-453 — the child softmax must be swappable
    if let Some(first) = ctx.value(out).uses.first().map(|u| u.op) {
        if ctx.op(first).name.to_string() == "IE.SoftMax" {
            if get_new_softmax_axis_after_swapping_with_affine_reshape(
                ctx,
                first,
                ar_def(ctx, ctx.op(first).operands[0]),
            )
            .is_none()
            {
                return false;
            }
        }
    }
    // :455-463 — adjacent ARs fold
    let ar = ar_def(
        ctx,
        if ar_def(ctx, input1).is_some() {
            input1
        } else {
            input2
        },
    )
    .unwrap();
    ctx.value(ctx.op(ar).operands[0]).ty == ctx.value(ctx.op(child_ar).results[0]).ty
}

// ---------------------------------------------------------------------------
// The pass (:1927-1959)
// ---------------------------------------------------------------------------

pub struct PropagateAffineReshapePass;

impl Pass for PropagateAffineReshapePass {
    fn name(&self) -> &'static str {
        "IE.propagate-affine-reshape"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/propagate_affine_reshape.cpp:1927-1959 (safeRunOnFunc)"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(MoveThroughTranspose));
            set.add(Box::new(MoveThroughExpand));
            set.add(Box::new(MoveThroughConcat));
            set.add(Box::new(MoveThroughSoftmax));
            set.add(Box::new(MoveThroughMvn));
            set.add(Box::new(MoveThroughEltwiseGenericAvgPool));
            set.add(Box::new(MoveThroughMultiply));
            set.add(Box::new(MoveThroughSlice));
            set.add(Box::new(MoveTransposeAffineReshapeThroughAdd));
            set.add(Box::new(MoveAffineReshapePermuteCastThroughConcat));
            set.add(Box::new(MoveThroughAdd));
            set.add(Box::new(MoveThroughOneInputEltwise));
            set.add(Box::new(MoveThroughConvert));
            set.add(Box::new(ConcatReshapeConcat));
            set.add(Box::new(MoveThroughQuantizeCast));
            set.add(Box::new(MoveUpThroughGather));
            // :1956-1958 — the Reshape/AffineReshape/ShapeCast
            // canonicalization sets ride in the SAME greedy set
            set.add(Box::new(CanonicalizerReshapeSet));
            drivers::apply_patterns_greedily(module, body, set, 10).map_err(|e| PassError {
                pass: "IE.propagate-affine-reshape",
                message: e,
            })?;
        }
        Ok(())
    }
}

/// The ReshapeOp/AffineReshapeOp/ShapeCastOp canonicalization members the
/// reference registers (:1956-1958): FuseReshapes +
/// ConvertToAffineReshape (reshape.cpp:155-222) + the AffineReshape
/// fusion (affine_reshape.cpp) + the ShapeCast fusion (shapecast.cpp).
/// The substrate's canonicalizer forms (canonicalizer.rs) carry the
/// first two; the AR/ShapeCast fusions are the same fuse-over-prev form.
struct CanonicalizerReshapeSet;

impl RewritePattern for CanonicalizerReshapeSet {
    fn name(&self) -> &'static str {
        "Reshape/AffineReshape/ShapeCast::getCanonicalizationPatterns"
    }
    fn reference(&self) -> &'static str {
        "propagate_affine_reshape.cpp:1956-1958 (reshape.cpp:155-222, affine_reshape.cpp, shapecast.cpp)"
    }
    fn root_op(&self) -> Option<OpName> {
        None
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        let name = rw.ctx.op(op).name.to_string();
        // FuseReshapes (reshape.cpp:155-170) — the same fuse-over-prev
        // form for all three view ops
        if matches!(
            name.as_str(),
            "IE.Reshape" | "IE.AffineReshape" | "IE.ShapeCast" | "IE.Squeeze" | "IE.Unsqueeze"
        ) {
            let input = rw.ctx.op(op).operands[0];
            let Some(prev) = rw.ctx.defining_op(input) else {
                return Ok(false);
            };
            let prev_name = rw.ctx.op(prev).name.to_string();
            if !matches!(
                prev_name.as_str(),
                "IE.Squeeze" | "IE.Unsqueeze" | "IE.Reshape" | "IE.AffineReshape" | "IE.ShapeCast"
            ) {
                return Ok(false);
            }
            let prev_input = rw.ctx.op(prev).operands[0];
            let out_shape = shape_of(rw.ctx, rw.ctx.op(op).results[0]);
            let out_order = rw.ctx.value(rw.ctx.op(op).results[0]).ty.order;
            // the fused op keeps the OUTER op's own name, type
            // (shape+order of the outer result), and non-shape attrs
            let mut new_ty = rw.ctx.value(prev_input).ty.clone();
            new_ty.shape = Shape(out_shape.clone());
            new_ty.order = out_order;
            let fused_op = rw.create_before(
                op,
                rw.ctx.op(op).name.clone(),
                vec![prev_input],
                vec![new_ty],
            );
            rw.ctx.op_mut(fused_op).loc = Some(format!(
                "{}.fused_with_other",
                rw.ctx.op(op).loc.clone().unwrap_or_default()
            ));
            for (k, v) in rw.ctx.op(op).attrs.clone() {
                if !matches!(k.as_str(), "shape" | "shape_value" | "dim_mapping") {
                    rw.ctx.set_attr(fused_op, &k, v);
                }
            }
            rw.ctx
                .set_attr(fused_op, "shape", Attribute::IntArray(out_shape.clone()));
            // the fused op keeping the OUTER name must stay READABLE: an
            // IE.AffineReshape fusion without a dim_mapping is a stand-in
            // (ar_dim_mapping fails "missed dim_mapping" downstream).
            // FuseAffineReshapes (affine_reshape.cpp) composes the
            // mapping; the substrate form derives it from the fused
            // input/output shapes (create_reassociation_map — the same
            // derivation ConvertToAffineReshape uses) and declines the
            // fusion when the shape pair has no expressible mapping.
            if name == "IE.AffineReshape" {
                let prev_in_shape = shape_of(rw.ctx, prev_input);
                match crate::vpux::passes::canonicalizer::create_reassociation_map(
                    &prev_in_shape,
                    &out_shape,
                ) {
                    Some(mapping) => {
                        rw.ctx
                            .set_attr(fused_op, "dim_mapping", ie::ar_dim_mapping_attr(&mapping));
                        rw.ctx.set_attr(
                            fused_op,
                            "shape_value",
                            Attribute::IntArray(out_shape.clone()),
                        );
                    }
                    None => {
                        // not expressible as an AffineReshape — undo the
                        // just-created fused op and decline
                        rw.erase_op(fused_op);
                        return Ok(false);
                    }
                }
            }
            let res = rw.ctx.op(fused_op).results[0];
            rw.replace_op(op, &[res]);
            return Ok(true);
        }
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::ElemType;
    use crate::vpux::ir::types::{MemoryKind, Shape};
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

    fn run_pass(ctx: &mut IrContext) {
        PropagateAffineReshapePass
            .run(ctx, &PassContext::default())
            .unwrap();
    }

    fn make_ar(
        b: &mut crate::vpux::ir::OpBuilder,
        body: crate::vpux::ir::BlockId,
        input: ValueId,
        mapping: Vec<Vec<i64>>,
        out_shape: Vec<i64>,
    ) -> OpId {
        let in_order = b.ctx().value(input).ty.order;
        let out_order =
            infer_affine_reshape_output_layout(&in_order.to_permutation(), &mapping).unwrap();
        let out_shape2 = out_shape.clone();
        let op = b.create(
            OpName::new("IE", "AffineReshape"),
            vec![input],
            vec![f16(out_shape, out_order)],
            body,
        );
        b.ctx()
            .set_attr(op, "dim_mapping", ie::ar_dim_mapping_attr(&mapping));
        b.ctx()
            .set_attr(op, "shape_value", Attribute::IntArray(out_shape2));
        op
    }

    /// :505-840 MoveThroughConcat — THE MILE-17 MARSHALLING-CONCAT SHAPE
    /// PIN. Two [1,2048,1,1] args through permutation ARs to
    /// [1,1,1,2048], concat'd on axis 1. The new concat (over the AR
    /// parents) must carry the OFFSETS-INFERRED output shape
    /// [1,2048,1,2] (per-dim max(offset+size) — IE::ConcatOp::create's
    /// inferred return type), NOT the per-dim input sum [2,4096,2,2]:
    /// the sum scaled every non-axis dim by the input count on the DS
    /// graph (12 x [1,2048,1,1] -> [12,24576,12,12]), silently corrupting
    /// the K-split marshalling chains (AR dim_mapping never validates
    /// numel) and population-gating the downstream MemPermute arms.
    #[test]
    fn move_through_concat_infers_offsets_shape() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let mut ars = Vec::new();
            for _ in 0..2 {
                let arg = b
                    .ctx()
                    .add_block_arg(body, f16(vec![1, 2048, 1, 1], DimsOrder::from_num_dims(4)));
                // in0->out0, in1->out3, in2->out2, in3->out1 (the
                // [1,2048,1,1] -> [1,1,1,2048] permutation AR)
                ars.push(make_ar(
                    &mut b,
                    body,
                    arg,
                    vec![vec![0], vec![3], vec![2], vec![1]],
                    vec![1, 1, 1, 2048],
                ));
            }
            let inputs: Vec<ValueId> = {
                let bctx = b.ctx();
                ars.iter().map(|&a| bctx.op(a).results[0]).collect()
            };
            let cat = b.create(
                OpName::new("IE", "Concat"),
                inputs,
                vec![f16(vec![1, 2, 1, 2048], DimsOrder::from_num_dims(4))],
                body,
            );
            b.ctx().set_attr(
                cat,
                "static_offsets",
                Attribute::IntArray(vec![0, 0, 0, 0, 0, 1, 0, 0]),
            );
            let cv = b.ctx().op(cat).results[0];
            b.create(OpName::new("func", "return"), vec![cv], vec![], body);
        }
        run_pass(&mut ctx);
        for &o in ctx.walk_block(body).iter() {
            if ctx.op(o).name.to_string() != "IE.Concat" {
                continue;
            }
            let shape = ctx.value(ctx.op(o).results[0]).ty.shape.raw().to_vec();
            assert_eq!(
                shape,
                vec![1, 2048, 1, 2],
                "the new concat's shape is offsets-inferred, not the per-dim input sum"
            );
        }
        // the return still sees the original [1,2,1,2048] form (the
        // trailing reshape_out AR)
        let ret = ctx
            .walk_block(body)
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name.to_string() == "func.return")
            .unwrap();
        let ret_in = ctx.op(ret).operands[0];
        assert_eq!(
            ctx.value(ret_in).ty.shape.raw().to_vec(),
            vec![1, 2, 1, 2048]
        );
    }

    /// The LFM ROUND-31 form: the scale conv's OUTPUT AffineReshape
    /// ([1,32,4,288] -> [1,32,1,1152], the AdjustConvolutionInputShape
    /// product) over the mask_add Add — MoveThroughAdd (:1264-1370)
    /// must move the AR through to the Add's output (the reference's
    /// own SDPA form: the Add retyped into the conv's balance domain,
    /// the marshalling ShapeCast on the other input, the AR composed
    /// over the moved Add). The diagnostic pin for the layer-2 SDPA
    /// transposition root.
    #[test]
    fn move_through_add_fires_on_the_sdpa_output_ar() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let perm = DimsOrder::from_permutation(&[
            crate::vpux::ir::types::Dim::unchecked(0),
            crate::vpux::ir::types::Dim::unchecked(2),
            crate::vpux::ir::types::Dim::unchecked(3),
            crate::vpux::ir::types::Dim::unchecked(1),
        ])
        .unwrap();
        {
            let mut b = OpBuilder::new(&mut ctx);
            // the conv's balance-domain output form
            let conv_in = b.ctx().add_block_arg(body, f16(vec![1, 32, 4, 288], perm));
            let filter = b.ctx().add_block_arg(body, f16(vec![32, 1, 1, 1], perm));
            let conv = b.create(
                OpName::new("IE", "GroupConvolution"),
                vec![conv_in, filter],
                vec![f16(vec![1, 32, 4, 288], perm)],
                body,
            );
            let conv_out = b.ctx().op(conv).results[0];
            // the loc-less output AR (outDimMappingOnH, the [1,32,1,1152]
            // original output shape)
            let ar = make_ar(
                &mut b,
                body,
                conv_out,
                vec![vec![0], vec![1], vec![2, 3], vec![3]],
                vec![1, 32, 1, 1152],
            );
            let arv = b.ctx().op(ar).results[0];
            // the tile's marshalled form (the PQ ShapeCast, already at the
            // AR's output type)
            let tile = b.ctx().add_block_arg(body, f16(vec![1, 32, 1, 1152], perm));
            let sc = b.create(
                OpName::new("IE", "ShapeCast"),
                vec![tile],
                vec![f16(vec![1, 32, 1, 1152], perm)],
                body,
            );
            b.ctx()
                .set_attr(sc, "shape_value", Attribute::IntArray(vec![1, 32, 1, 1152]));
            let scv = b.ctx().op(sc).results[0];
            let add = b.create(
                OpName::new("IE", "Add"),
                vec![arv, scv],
                vec![f16(vec![1, 32, 1, 1152], perm)],
                body,
            );
            b.ctx().op_mut(add).loc = Some("mask_add.as_add".into());
            let av = b.ctx().op(add).results[0];
            b.create(OpName::new("func", "return"), vec![av], vec![], body);
        }
        run_pass(&mut ctx);
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        assert_eq!(
            names,
            vec![
                "IE.GroupConvolution",
                "IE.ShapeCast",     // the marshalling kept
                "IE.Add",           // moved above the AR — [1,32,4,288]
                "IE.AffineReshape", // the AR composed over the Add
                "func.return",
            ],
            "MoveThroughAdd moves the output AR through the mask Add"
        );
        // the moved Add runs in the conv's balance domain
        let add = ops[2];
        assert_eq!(
            ctx.value(ctx.op(add).results[0]).ty.shape.raw().to_vec(),
            vec![1, 32, 4, 288]
        );
        // the AR over the Add restores the original [1,32,1,1152] shape
        assert_eq!(
            ctx.value(ctx.op(ops[3]).results[0]).ty.shape.raw().to_vec(),
            vec![1, 32, 1, 1152]
        );
    }

    /// :845-879 — the SoftMax moves above its input AffineReshape with the
    /// remapped axis; a new AR lands below the SoftMax.
    #[test]
    fn move_through_softmax_fires() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let arg = b
                .ctx()
                .add_block_arg(body, f16(vec![2, 3, 4], DimsOrder::from_num_dims(3)));
            // rank-preserving AR [2,3,4] -> [2,12,1]: in0->out0, in1->out1,
            // in2->{out1,out2} (the softmax axis 0 is untouched)
            let ar = make_ar(
                &mut b,
                body,
                arg,
                vec![vec![0], vec![1], vec![1, 2]],
                vec![2, 12, 1],
            );
            let arv = b.ctx().op(ar).results[0];
            let sm = b.create(
                OpName::new("IE", "SoftMax"),
                vec![arv],
                vec![f16(vec![2, 12, 1], DimsOrder::from_num_dims(3))],
                body,
            );
            b.ctx().set_attr(
                sm,
                "axis",
                Attribute::Int {
                    value: 0,
                    width: 64,
                },
            );
            b.ctx().op_mut(sm).loc = Some("sm".into());
            let smv = b.ctx().op(sm).results[0];
            b.create(OpName::new("func", "return"), vec![smv], vec![], body);
        }
        run_pass(&mut ctx);
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        assert_eq!(
            names,
            vec!["IE.SoftMax", "IE.AffineReshape", "func.return"],
            "the SoftMax moves above the AR"
        );
        let sm = ops[0];
        // the softmax axis 0 maps back through the inverted mapping to
        // the in dim 0 (the untouched dim)
        assert_eq!(
            ctx.get_attr(sm, "axis").and_then(|a| a.as_int()),
            Some(0),
            "the softmax axis remaps through the inverted mapping"
        );
        assert_eq!(ctx.op(sm).loc.as_deref(), Some("sm.softmax_in"));
        assert_eq!(ctx.op(ops[1]).loc.as_deref(), Some("sm.reshape_out"));
    }

    /// :1569-1653 — a one-input Eltwise op (Swish) above a single-use
    /// non-rank-changing AR moves above it.
    #[test]
    fn move_through_one_input_eltwise_fires() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let arg = b
                .ctx()
                .add_block_arg(body, f16(vec![1, 8, 4], DimsOrder::from_num_dims(3)));
            let ar = make_ar(
                &mut b,
                body,
                arg,
                vec![vec![0], vec![1], vec![1, 2]],
                vec![1, 8, 4],
            );
            let arv = b.ctx().op(ar).results[0];
            let sw = b.create(
                OpName::new("IE", "Swish"),
                vec![arv],
                vec![f16(vec![1, 8, 4], DimsOrder::from_num_dims(3))],
                body,
            );
            b.ctx().op_mut(sw).loc = Some("sw".into());
            let swv = b.ctx().op(sw).results[0];
            b.create(OpName::new("func", "return"), vec![swv], vec![], body);
        }
        run_pass(&mut ctx);
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        // ROUND-7: the moved AR is a view-like IDENTITY (its input and
        // output types are equal — the same [1,8,4] f16 form), so the
        // greedy driver's fold step (AffineReshapeOp::fold,
        // affine_reshape.cpp:130-139: "if input and output type are
        // equal, it's a no-op") removes it, as the reference's driver
        // does
        assert_eq!(names, vec!["IE.Swish", "func.return"]);
        // the return reads the Swish's output directly
        assert_eq!(ctx.op(ops[1]).operands[0], ctx.op(ops[0]).results[0]);
    }

    /// :1816-1901 — MoveUpThroughGather: the unsqueeze AR below a Gather
    /// moves above it.
    #[test]
    fn move_up_through_gather_fires() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let arg = b
                .ctx()
                .add_block_arg(body, f16(vec![4, 6], DimsOrder::from_num_dims(2)));
            let idx = b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![f16(vec![2], DimsOrder::from_num_dims(1))],
                body,
            );
            let idxv = b.ctx().op(idx).results[0];
            let g = b.create(
                OpName::new("IE", "Gather"),
                vec![arg, idxv],
                vec![f16(vec![2, 6], DimsOrder::from_num_dims(2))],
                body,
            );
            b.ctx().set_attr(
                g,
                "axis",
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
            let gv = b.ctx().op(g).results[0];
            // the unsqueeze AR: [2,6] -> [1,2,6] ([[0,1],[2]])
            let ar = make_ar(&mut b, body, gv, vec![vec![0, 1], vec![2]], vec![1, 2, 6]);
            let arv = b.ctx().op(ar).results[0];
            b.create(OpName::new("func", "return"), vec![arv], vec![], body);
        }
        run_pass(&mut ctx);
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops
            .iter()
            .map(|&o| ctx.op(o).name.to_string())
            .filter(|n| n != "const.Declare")
            .collect();
        assert_eq!(
            names,
            vec!["IE.AffineReshape", "IE.Gather", "func.return"],
            "the AR moves above the Gather"
        );
        // the new AR reshapes the gather input [4,6] -> [1,4,6] and the
        // new Gather reads it with the remapped axis 1
        let new_ar = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name.to_string() == "IE.AffineReshape")
            .unwrap();
        let new_g = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name.to_string() == "IE.Gather")
            .unwrap();
        assert_eq!(
            ctx.value(ctx.op(new_ar).results[0]).ty.shape.raw(),
            &[1, 4, 6]
        );
        assert_eq!(
            ctx.get_attr(new_g, "axis").and_then(|a| a.as_int()),
            Some(1)
        );
    }
}
