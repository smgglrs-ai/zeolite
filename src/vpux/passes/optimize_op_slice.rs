//! `IE::createOptimizeOpSlicePass` — dialect/IE/transforms/passes/
//! optimize_op_slice.cpp (596 l), 1:1.
//!
//! FOUR patterns over TWO collectOpsAndApplyPatterns sweeps
//! (:566-590): {ConcatSliceRewriter, TileSliceRewriter,
//! RMSSliceRewriter} then {SliceConcatRewriter} — the substrate's
//! drivers::collect_ops_and_apply_patterns (which runs the local DCE
//! erasing the orphaned producers, walk_utils.cpp:65-68).
//!
//!  - ConcatSliceRewriter (:37-140): a Slice whose (possibly
//!    AffineReshape-wrapped) source is a static-offsets Concat becomes
//!    a slice of the ONE input tensor that contains it — the AR arm
//!    re-derives the per-input shapes through
//!    inferOutputShapeAfterAffineReshapeBeforeConcat and re-bases the
//!    concat offsets through inferConcatOffsets.
//!  - TileSliceRewriter (:33-137): a Slice of a (possibly AR-wrapped)
//!    Tile with exactly one non-1 repeat and no positive offsets
//!    becomes a smaller Tile (+ the AR re-stamp).
//!  - RMSSliceRewriter (:461-549): Slice(RMS) becomes RMS(Slice) —
//!    direct and through an AffineReshape (the modified axes mapped
//!    back through invertDimMappingWithAxesNotSplitOrMerged, the
//!    normalization dim never sliced).
//!  - SliceConcatRewriter (:151-258, the second sweep): several
//!    CONTINUOUS slices of one parent that feed one concat in order
//!    become ONE big slice + the re-pointed concat; a differing
//!    slice/concat axis inserts a PermuteCast when the mem-shape
//!    permutation is trivial (isTrivialPermute).
//!
//! The lit: optimize_op_slice.mlir (31 cases, 61 CHECKs) — the
//! Concat/Tile/RMS opt + no-opt forms and the slice-concat fusions
//! with the NHWC-order PermuteCast arm.

use crate::vpux::dialect::ie::{
    ar_dim_mapping, are_modified_axes_split_or_merged, create_affine_reshape, create_permute_cast,
    get_concat_axes, get_permutation_from_orders, infer_concat_offsets,
    infer_output_shape_after_affine_reshape_before_concat,
    invert_dim_mapping_with_axes_not_split_or_merged, take_op_loc,
};
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{Dim, DimsOrder};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::canonicalizer::is_trivial_permute;
use crate::vpux::passes::convert_groupconv_to_conv::create_slice_or_fold;
use crate::vpux::passes::drivers::collect_ops_and_apply_patterns;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::optimize_slice_expand::get_single_diff_axis;
use crate::vpux::passes::{Pass, PassContext, PassError};

const SLICE: fn() -> OpName = || OpName::new("IE", "Slice");
const CONCAT: fn() -> OpName = || OpName::new("IE", "Concat");
const TILE: fn() -> OpName = || OpName::new("IE", "Tile");
const AFFINE_RESHAPE: fn() -> OpName = || OpName::new("IE", "AffineReshape");
const RMS: fn() -> OpName = || OpName::new("IE", "RMS");

/// int-array attr read.
fn int_array(ctx: &IrContext, op: OpId, key: &str) -> Option<Vec<i64>> {
    ctx.get_attr(op, key)
        .and_then(|a| a.as_int_array().map(|v| v.to_vec()))
}

fn shape_of(ctx: &IrContext, v: ValueId) -> Vec<i64> {
    ctx.value(v).ty.shape.raw().to_vec()
}

fn is_op(ctx: &IrContext, op: OpId, name: OpName) -> bool {
    ctx.op(op).name == name
}

/// The def op when it is `name` (:47-51's getDefiningOp<T> chain).
fn def_of_kind(ctx: &IrContext, v: ValueId, name: OpName) -> Option<OpId> {
    ctx.defining_op(v).filter(|&d| is_op(ctx, d, name))
}

/// hasOneUse — exactly one use.
fn has_one_use(ctx: &IrContext, v: ValueId) -> bool {
    ctx.value(v).uses.len() == 1
}

// ---------------------------------------------------------------------------
// TileSliceRewriter (:33-137)
// ---------------------------------------------------------------------------

/// TileSliceRewriter.
struct TileSliceRewriter;

impl RewritePattern for TileSliceRewriter {
    fn name(&self) -> &'static str {
        "OptimizeOpSlicePass::TileSliceRewriter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/optimize_op_slice.cpp:33-137"
    }
    fn benefit(&self) -> u32 {
        1
    }
    fn root_op(&self) -> Option<OpName> {
        Some(SLICE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if !is_op(rw.ctx, op, SLICE()) {
            return Ok(false);
        }
        let source = rw.ctx.op(op).operands[0];
        // (:56-60) — the AR-wrapped source chain
        let reshape_op = def_of_kind(rw.ctx, source, AFFINE_RESHAPE());
        let has_reshape = reshape_op.is_some();
        let tile_op = match reshape_op {
            Some(ar) => def_of_kind(rw.ctx, rw.ctx.op(ar).operands[0], TILE()),
            None => def_of_kind(rw.ctx, source, TILE()),
        };
        let Some(tile_op) = tile_op else {
            return Ok(false);
        };
        // (:61-64) — one use
        if !has_one_use(rw.ctx, rw.ctx.op(tile_op).results[0]) {
            return Ok(false);
        }
        // (:65-70) — exactly one non-1 repeat (the parsed lit form
        // carries the pretty key `repeats_values`; the created form
        // `repeats_value`)
        let Some(repeats) = int_array(rw.ctx, tile_op, "repeats_value")
            .or_else(|| int_array(rw.ctx, tile_op, "repeats_values"))
        else {
            return Ok(false);
        };
        if repeats.iter().filter(|&&r| r != 1).count() != 1 {
            return Ok(false);
        }
        // (:71-76) — the single-diff axes
        let tile_input = rw.ctx.op(tile_op).operands[0];
        let Some(tile_axis) = get_single_diff_axis(
            &shape_of(rw.ctx, tile_input),
            &shape_of(rw.ctx, rw.ctx.op(tile_op).results[0]),
        ) else {
            return Ok(false);
        };
        let Some(slice_axis) = get_single_diff_axis(
            &shape_of(rw.ctx, source),
            &shape_of(rw.ctx, rw.ctx.op(op).results[0]),
        ) else {
            return Ok(false);
        };
        // (:78-83) — no positive offsets
        let Some(slice_offset) = int_array(rw.ctx, op, "static_offsets") else {
            return Ok(false);
        };
        let slice_size =
            int_array(rw.ctx, op, "static_sizes").ok_or("IE.Slice missed static_sizes")?;
        if slice_offset.iter().any(|&o| o > 0) {
            return Ok(false);
        }
        // (:85-113) — the new repeat value
        let new_repeat_value = if !has_reshape {
            // no reshape: tile and slice axis must be the same
            if tile_axis != slice_axis {
                return Ok(false);
            }
            slice_size[slice_axis]
        } else {
            let ar = reshape_op.unwrap();
            let dim_mapping = ar_dim_mapping(rw.ctx, ar)?;
            let mapped_dim = &dim_mapping[tile_axis];
            if mapped_dim.len() > 1 || mapped_dim[0] != slice_axis as i64 {
                return Ok(false);
            }
            let reshape_input_shape = shape_of(rw.ctx, rw.ctx.op(ar).operands[0]);
            // the dims merged with the tile axis through the same
            // singleton mapping
            let mut merged_dim: Vec<usize> = Vec::new();
            for (index, cur_mapping) in dim_mapping.iter().enumerate() {
                if index == tile_axis {
                    continue;
                }
                if cur_mapping.len() == 1 && cur_mapping[0] == mapped_dim[0] {
                    merged_dim.push(index);
                }
            }
            if merged_dim.is_empty() {
                slice_size[slice_axis]
            } else if merged_dim.len() == 1 {
                let d = reshape_input_shape[merged_dim[0]];
                if slice_size[slice_axis] % d == 0 {
                    slice_size[slice_axis] / d
                } else {
                    return Ok(false);
                }
            } else {
                return Ok(false);
            }
        };
        // (:115-127) — the smaller Tile
        let mut repeats_on_new_shape = repeats.clone();
        repeats_on_new_shape[tile_axis] = new_repeat_value;
        let mut tile_input_shape = shape_of(rw.ctx, tile_input);
        tile_input_shape[tile_axis] = new_repeat_value;
        let mut new_output_ty = rw.ctx.value(rw.ctx.op(tile_op).results[0]).ty.clone();
        new_output_ty.shape = crate::vpux::ir::types::Shape(tile_input_shape);
        let new_tile = rw.create_before(op, TILE(), vec![tile_input], vec![new_output_ty]);
        rw.ctx.op_mut(new_tile).loc = Some(take_op_loc(rw.ctx, op, "tile_in"));
        rw.ctx.set_attr(
            new_tile,
            "repeats_value",
            Attribute::IntArray(repeats_on_new_shape),
        );
        let new_tile_result = rw.ctx.op(new_tile).results[0];
        // (:129-135) — the replace: the AR re-stamp or the tile itself
        if has_reshape {
            let ar = reshape_op.unwrap();
            let dim_mapping = ar_dim_mapping(rw.ctx, ar)?;
            let slice_out_shape = shape_of(rw.ctx, rw.ctx.op(op).results[0]);
            let in_perm = rw
                .ctx
                .value(rw.ctx.op(ar).operands[0])
                .ty
                .order
                .to_permutation();
            let Some(out_order) =
                crate::vpux::passes::canonicalizer::infer_affine_reshape_output_layout(
                    &in_perm,
                    &dim_mapping,
                )
            else {
                return Ok(false);
            };
            let new_ar = create_affine_reshape(
                rw.ctx,
                crate::vpux::ir::InsertPos::Before(op),
                &rw.ctx.op(op).loc.clone().unwrap_or_default(),
                new_tile_result,
                &dim_mapping,
                &slice_out_shape,
                out_order,
            );
            rw.replace_op(op, &[rw.ctx.op(new_ar).results[0]]);
        } else {
            rw.replace_op(op, &[new_tile_result]);
        }
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// ConcatSliceRewriter (:37-140)
// ---------------------------------------------------------------------------

/// ConcatSliceRewriter.
struct ConcatSliceRewriter;

impl RewritePattern for ConcatSliceRewriter {
    fn name(&self) -> &'static str {
        "OptimizeOpSlicePass::ConcatSliceRewriter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/optimize_op_slice.cpp:37-140"
    }
    fn benefit(&self) -> u32 {
        1
    }
    fn root_op(&self) -> Option<OpName> {
        Some(SLICE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if !is_op(rw.ctx, op, SLICE()) {
            return Ok(false);
        }
        let source = rw.ctx.op(op).operands[0];
        // (:49-53) — the AR-wrapped source chain
        let reshape_op = def_of_kind(rw.ctx, source, AFFINE_RESHAPE());
        let has_reshape = reshape_op.is_some();
        let concat_op = match reshape_op {
            Some(ar) => def_of_kind(rw.ctx, rw.ctx.op(ar).operands[0], CONCAT()),
            None => def_of_kind(rw.ctx, source, CONCAT()),
        };
        let Some(concat_op) = concat_op else {
            return Ok(false);
        };
        // (:55-57) — the static-offsets form only
        if rw.ctx.get_attr(concat_op, "static_offsets").is_none() {
            return Ok(false);
        }
        // (:59-66) — the NCHW-compatible order gate (#E135787)
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        if out_ty.order != DimsOrder::from_num_dims(out_ty.shape.rank()) {
            return Ok(false);
        }
        let slice_offset =
            int_array(rw.ctx, op, "static_offsets").ok_or("IE.Slice missed static_offsets")?;
        let slice_out_shape = out_ty.shape.raw().to_vec();
        // the concat's per-input offset rows (the substrate's FLAT
        // static_offsets form re-rowed by the input rank)
        let concat_operands = rw.ctx.op(concat_op).operands.clone();
        let flat_offsets = int_array(rw.ctx, concat_op, "static_offsets")
            .ok_or("IE.Concat missed static_offsets")?;
        let row = if concat_operands.is_empty() {
            0
        } else {
            flat_offsets.len() / concat_operands.len()
        };
        if row == 0 || row * concat_operands.len() != flat_offsets.len() {
            return Ok(false);
        }
        let mut concat_offsets: Vec<Vec<i64>> =
            flat_offsets.chunks(row).map(|r| r.to_vec()).collect();
        // (:68-110) — the input shapes (the AR arm re-derives them)
        let mut new_input_shapes: Vec<Vec<i64>> = Vec::new();
        if has_reshape {
            let ar = reshape_op.unwrap();
            let dim_mapping = ar_dim_mapping(rw.ctx, ar)?;
            let affine_out_shape = shape_of(rw.ctx, rw.ctx.op(ar).results[0]);
            let concat_axes = get_concat_axes(rw.ctx, concat_op);
            let mut new_concat_axes: std::collections::BTreeSet<i64> =
                std::collections::BTreeSet::new();
            for &input in &concat_operands {
                let new_shape_info = infer_output_shape_after_affine_reshape_before_concat(
                    &shape_of(rw.ctx, input),
                    &concat_axes,
                    &affine_out_shape,
                    &dim_mapping,
                );
                let Some((new_concat_dim, new_shape)) = new_shape_info else {
                    return Ok(false);
                };
                new_input_shapes.push(new_shape);
                new_concat_axes.insert(new_concat_dim);
            }
            if new_concat_axes.len() != 1 {
                return Ok(false);
            }
            // (:91-95) — a single-axis slice
            let Some(slice_axis) =
                get_single_diff_axis(&shape_of(rw.ctx, source), &slice_out_shape)
            else {
                return Ok(false);
            };
            // (:97-104) — the dims before the concat axis are 1
            let concat_axis = *get_concat_axes(rw.ctx, concat_op).iter().next().unwrap();
            let concat_out_shape = shape_of(rw.ctx, rw.ctx.op(concat_op).results[0]);
            for i in slice_axis..concat_axis as usize {
                if concat_out_shape[i] != 1 {
                    return Ok(false);
                }
            }
            // (:106-108) — the re-derived offsets
            concat_offsets =
                infer_concat_offsets(&new_input_shapes, *new_concat_axes.iter().next().unwrap());
        } else {
            for &input in &concat_operands {
                new_input_shapes.push(shape_of(rw.ctx, input));
            }
        }
        // (:110-137) — the containing input
        for (idx, (&cur_val, cur_offset)) in concat_operands.iter().zip(&concat_offsets).enumerate()
        {
            let cur_shape = &new_input_shapes[idx];
            // isSubTensor (:113-121)
            let is_sub_tensor = (0..slice_out_shape.len()).all(|d| {
                slice_offset[d] >= cur_offset[d]
                    && cur_offset[d] + cur_shape.get(d).copied().unwrap_or(0)
                        >= slice_offset[d] + slice_out_shape[d]
            });
            if !is_sub_tensor {
                continue;
            }
            // (:130-133) — the AR re-stamp on the input
            let mut cur_val = cur_val;
            if has_reshape {
                let ar = reshape_op.unwrap();
                let dim_mapping = ar_dim_mapping(rw.ctx, ar)?;
                let in_perm = rw.ctx.value(cur_val).ty.order.to_permutation();
                let Some(out_order) =
                    crate::vpux::passes::canonicalizer::infer_affine_reshape_output_layout(
                        &in_perm,
                        &dim_mapping,
                    )
                else {
                    return Ok(false);
                };
                let new_ar = create_affine_reshape(
                    rw.ctx,
                    crate::vpux::ir::InsertPos::Before(op),
                    &take_op_loc(rw.ctx, ar, "affine_in"),
                    cur_val,
                    &dim_mapping,
                    cur_shape,
                    out_order,
                );
                cur_val = rw.ctx.op(new_ar).results[0];
            }
            // (:135-137) — the re-based slice
            let mut new_offsets = slice_offset.clone();
            for (o, c) in new_offsets.iter_mut().zip(cur_offset.iter()) {
                *o -= c;
            }
            let result = create_slice_or_fold(
                rw,
                op,
                &rw.ctx.op(op).loc.clone().unwrap_or_default(),
                cur_val,
                &new_offsets,
                &slice_size_of(rw.ctx, op),
            )?;
            // (:138-139) — replaceAllUsesWith (the origOp dies in the
            // driver's local DCE)
            let out = rw.ctx.op(op).results[0];
            rw.ctx.replace_all_uses_with(out, result);
            return Ok(true);
        }
        Ok(false)
    }
}

fn slice_size_of(ctx: &IrContext, op: OpId) -> Vec<i64> {
    int_array(ctx, op, "static_sizes").unwrap_or_else(|| shape_of(ctx, ctx.op(op).results[0]))
}

// ---------------------------------------------------------------------------
// SliceConcatRewriter (:151-258)
// ---------------------------------------------------------------------------

/// isContinuousSlices (:151-161).
fn is_continuous_slices(slice_ops: &[OpId], slice_dim: usize, ctx: &IrContext) -> bool {
    for idx in 0..slice_ops.len() - 1 {
        let pre_offsets = int_array(ctx, slice_ops[idx], "static_offsets").unwrap_or_default();
        let pre_sizes = int_array(ctx, slice_ops[idx], "static_sizes").unwrap_or_default();
        let next_offsets = int_array(ctx, slice_ops[idx + 1], "static_offsets").unwrap_or_default();
        if pre_offsets[slice_dim] + pre_sizes[slice_dim] != next_offsets[slice_dim] {
            return false;
        }
    }
    true
}

/// SliceConcatRewriter (the second sweep).
struct SliceConcatRewriter;

impl RewritePattern for SliceConcatRewriter {
    fn name(&self) -> &'static str {
        "OptimizeOpSlicePass::SliceConcatRewriter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/optimize_op_slice.cpp:151-258"
    }
    fn benefit(&self) -> u32 {
        1
    }
    fn root_op(&self) -> Option<OpName> {
        Some(SLICE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if !is_op(rw.ctx, op, SLICE()) {
            return Ok(false);
        }
        let mut slice_parent = rw.ctx.op(op).operands[0];
        let out_shape = shape_of(rw.ctx, rw.ctx.op(op).results[0]);
        // (:166-169) — a single-axis slice
        let Some(ref_slice_axis) =
            get_single_diff_axis(&shape_of(rw.ctx, slice_parent), &out_shape)
        else {
            return Ok(false);
        };
        // (:171-173) — one use
        let op_result = rw.ctx.op(op).results[0];
        if !has_one_use(rw.ctx, op_result) {
            return Ok(false);
        }
        // (:175-179) — the single user is a concat
        let concat_op = rw.ctx.value(op_result).uses.first().map(|u| u.op);
        let Some(concat_op) = concat_op.filter(|&c| is_op(rw.ctx, c, CONCAT())) else {
            return Ok(false);
        };
        // (:181-184) — a single-axis concat
        let concat_out_shape = shape_of(rw.ctx, rw.ctx.op(concat_op).results[0]);
        let Some(concat_axis) = get_single_diff_axis(&out_shape, &concat_out_shape) else {
            return Ok(false);
        };
        // (:186-208) — collect the sibling slices with the same axis,
        // one use, and the same concat user
        let parent_uses: Vec<OpId> = rw
            .ctx
            .value(slice_parent)
            .uses
            .iter()
            .map(|u| u.op)
            .collect();
        let mut slice_ops: Vec<OpId> = Vec::new();
        for user in parent_uses {
            if !is_op(rw.ctx, user, SLICE()) {
                continue;
            }
            let user_result = rw.ctx.op(user).results[0];
            let Some(user_axis) = get_single_diff_axis(
                &shape_of(rw.ctx, rw.ctx.op(user).operands[0]),
                &shape_of(rw.ctx, user_result),
            ) else {
                return Ok(false);
            };
            if user_axis != ref_slice_axis {
                return Ok(false);
            }
            if !has_one_use(rw.ctx, user_result) {
                return Ok(false);
            }
            if rw.ctx.value(user_result).uses.first().map(|u| u.op) == Some(concat_op) {
                slice_ops.push(user);
            }
        }
        if slice_ops.len() < 2 {
            return Ok(false);
        }
        // (:210-216) — sort by the slice offset
        slice_ops.sort_by_key(|&s| {
            int_array(rw.ctx, s, "static_offsets").unwrap_or_default()[ref_slice_axis]
        });
        // (:218-220) — only continuous slices
        if !is_continuous_slices(&slice_ops, ref_slice_axis, rw.ctx) {
            return Ok(false);
        }
        // (:222-243) — the concat's operand run must be exactly the
        // sorted slice sequence
        let concat_operands = rw.ctx.op(concat_op).operands.clone();
        let mut concat_slice_parent: Vec<OpId> = Vec::new();
        let mut first_slice_matched = false;
        for &operand in &concat_operands {
            if let Some(slice) = rw
                .ctx
                .defining_op(operand)
                .filter(|&d| is_op(rw.ctx, d, SLICE()))
            {
                if slice == slice_ops[0] {
                    first_slice_matched = true;
                }
                if first_slice_matched {
                    concat_slice_parent.push(slice);
                    if slice == *slice_ops.last().unwrap() {
                        break;
                    }
                    continue;
                }
            }
            if first_slice_matched {
                break;
            }
        }
        if concat_slice_parent != slice_ops {
            return Ok(false);
        }
        // (:245-262) — the differing-axis PermuteCast
        if concat_axis != ref_slice_axis {
            let in_ty = rw.ctx.value(slice_parent).ty.clone();
            let dims_order = in_ty.order;
            let mut perm_vec: Vec<i64> = dims_order
                .to_permutation()
                .iter()
                .map(|d| d.0 as i64)
                .collect();
            let ca = Dim(concat_axis as i64);
            let sa = Dim(ref_slice_axis as i64);
            perm_vec.swap(
                dims_order.dim_pos(ca).map_err(|e| e)?,
                dims_order.dim_pos(sa).map_err(|e| e)?,
            );
            let perm_dims: Vec<Dim> = perm_vec.iter().map(|&p| Dim(p)).collect();
            let new_order = DimsOrder::from_permutation(&perm_dims).map_err(|e| e)?;
            let mem_perm_vec = get_permutation_from_orders(&dims_order, &new_order);
            let mem_shape = in_ty.mem_shape();
            if !is_trivial_permute(&mem_shape, &mem_perm_vec) {
                return Ok(false);
            }
            let mem_perm_dims: Vec<Dim> = mem_perm_vec.iter().map(|&p| Dim(p)).collect();
            let mem_perm_order = DimsOrder::from_permutation(&mem_perm_dims).map_err(|e| e)?;
            let pc = create_permute_cast(
                rw.ctx,
                crate::vpux::ir::InsertPos::Before(op),
                &take_op_loc(rw.ctx, op, "permute_in"),
                slice_parent,
                dims_order,
                mem_perm_order,
            )?;
            slice_parent = rw.ctx.op(pc).results[0];
        }
        // (:264-271) — the ONE big slice
        let first_offsets = int_array(rw.ctx, slice_ops[0], "static_offsets")
            .ok_or("IE.Slice missed static_offsets")?;
        let mut slice_offset = vec![0i64; first_offsets.len()];
        slice_offset[concat_axis] = first_offsets[ref_slice_axis];
        let mut slice_shape = shape_of(rw.ctx, slice_parent);
        slice_shape[concat_axis] = slice_ops
            .iter()
            .map(|&s| int_array(rw.ctx, s, "static_sizes").unwrap_or_default()[ref_slice_axis])
            .sum();
        let new_slice = rw.create_before(
            op,
            SLICE(),
            vec![slice_parent],
            vec![{
                let mut t = rw.ctx.value(slice_parent).ty.clone();
                t.shape = crate::vpux::ir::types::Shape(slice_shape.clone());
                t
            }],
        );
        rw.ctx.op_mut(new_slice).loc = Some(take_op_loc(rw.ctx, op, "slice_in"));
        rw.ctx.set_attr(
            new_slice,
            "static_offsets",
            Attribute::IntArray(slice_offset),
        );
        rw.ctx.set_attr(
            new_slice,
            "static_sizes",
            Attribute::IntArray(slice_shape.clone()),
        );
        let new_slice_result = rw.ctx.op(new_slice).results[0];
        // (:273-289) — the re-pointed concat
        let mut concat_input: Vec<ValueId> = Vec::new();
        for &operand in &concat_operands {
            match rw
                .ctx
                .defining_op(operand)
                .filter(|&d| is_op(rw.ctx, d, SLICE()))
            {
                Some(slice) if slice_ops.contains(&slice) => {
                    if !concat_input.contains(&new_slice_result) {
                        concat_input.push(new_slice_result);
                    }
                }
                _ => concat_input.push(operand),
            }
        }
        let new_concat_result = if concat_input.len() == 1 {
            // createOrFold<IE::ConcatOp> — the one-input fold
            // (concat.cpp:648-654): the concat IS its input
            concat_input[0]
        } else {
            let new_concat_ty = crate::vpux::passes::convert_pad_to_concat::infer_concat_out_type(
                rw.ctx,
                &concat_input,
                concat_axis,
            )?;
            let new_concat =
                rw.create_before(op, CONCAT(), concat_input.clone(), vec![new_concat_ty]);
            rw.ctx.op_mut(new_concat).loc = Some(take_op_loc(rw.ctx, op, "concat"));
            rw.ctx.set_attr(
                new_concat,
                "per_axis",
                Attribute::Int {
                    value: concat_axis as i64,
                    width: 64,
                },
            );
            rw.ctx.op(new_concat).results[0]
        };
        // (:277-285) — moveAfter every operand's defining op the concat
        // precedes (the re-pointed concat lands after its parents)
        let block = rw.ctx.op(op).block.expect("the pattern op in a block");
        if let Some(new_concat) = rw.ctx.defining_op(new_concat_result) {
            for &operand in &concat_input {
                if let Some(parent) = rw.ctx.defining_op(operand) {
                    let order = rw.ctx.walk_block(block);
                    let (pp, cp) = (
                        order.iter().position(|&x| x == parent),
                        order.iter().position(|&x| x == new_concat),
                    );
                    if let (Some(pp), Some(cp)) = (pp, cp) {
                        if cp < pp {
                            rw.ctx.move_after(new_concat, parent);
                        }
                    }
                }
            }
        }
        // (:287-288)
        rw.replace_op(concat_op, &[new_concat_result]);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// RMSSliceRewriter (:461-549)
// ---------------------------------------------------------------------------

/// RMSSliceRewriter.
struct RMSSliceRewriter;

impl RewritePattern for RMSSliceRewriter {
    fn name(&self) -> &'static str {
        "OptimizeOpSlicePass::RMSSliceRewriter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/optimize_op_slice.cpp:461-549"
    }
    fn benefit(&self) -> u32 {
        1
    }
    fn root_op(&self) -> Option<OpName> {
        Some(SLICE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if !is_op(rw.ctx, op, SLICE()) {
            return Ok(false);
        }
        let source = rw.ctx.op(op).operands[0];
        let slice_offsets =
            int_array(rw.ctx, op, "static_offsets").ok_or("IE.Slice missed static_offsets")?;
        let slice_sizes =
            int_array(rw.ctx, op, "static_sizes").ok_or("IE.Slice missed static_sizes")?;
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        // (:470-486) — Case 1: direct RMS -> Slice
        if let Some(rms_op) = def_of_kind(rw.ctx, source, RMS()) {
            if !has_one_use(rw.ctx, rw.ctx.op(rms_op).results[0]) {
                return Ok(false);
            }
            let rms_input = rw.ctx.op(rms_op).operands[0];
            let rms_input_shape = shape_of(rw.ctx, rms_input);
            let norm_dim = rms_input_shape.len() - 1;
            if slice_offsets[norm_dim] != 0 || slice_sizes[norm_dim] != rms_input_shape[norm_dim] {
                return Ok(false);
            }
            let input_slice = create_slice(
                rw,
                op,
                "slice_in",
                rms_input,
                &slice_offsets,
                &slice_sizes,
                &out_ty,
            );
            let new_rms = create_rms(rw, op, rms_op, input_slice, &out_ty);
            rw.replace_op(op, &[new_rms]);
            return Ok(true);
        }
        // (:488-498) — Case 2: RMS -> AffineReshape -> Slice
        let Some(reshape_op) = def_of_kind(rw.ctx, source, AFFINE_RESHAPE()) else {
            return Ok(false);
        };
        if !has_one_use(rw.ctx, rw.ctx.op(reshape_op).results[0]) {
            return Ok(false);
        }
        let Some(rms_op) = def_of_kind(rw.ctx, rw.ctx.op(reshape_op).operands[0], RMS()) else {
            return Ok(false);
        };
        if !has_one_use(rw.ctx, rw.ctx.op(rms_op).results[0]) {
            return Ok(false);
        }
        let rms_output_shape = shape_of(rw.ctx, rw.ctx.op(rms_op).results[0]);
        let reshape_out_shape = shape_of(rw.ctx, source);
        let dim_mapping = ar_dim_mapping(rw.ctx, reshape_op)?;
        // (:506-512) — the non-trivially sliced output axes
        let mut modified_axes: std::collections::BTreeSet<i64> = std::collections::BTreeSet::new();
        for i in 0..slice_offsets.len() {
            if slice_offsets[i] != 0 || slice_sizes[i] != reshape_out_shape[i] {
                modified_axes.insert(i as i64);
            }
        }
        if modified_axes.is_empty() {
            return Ok(false);
        }
        // (:514-518) — reject split/merge across the sliced axes
        if are_modified_axes_split_or_merged(
            &dim_mapping,
            &rms_output_shape,
            &reshape_out_shape,
            &modified_axes,
            false,
        ) {
            return Ok(false);
        }
        // (:520-530) — map the offsets/sizes into the RMS output space
        let inverted = invert_dim_mapping_with_axes_not_split_or_merged(
            &dim_mapping,
            &rms_output_shape,
            &reshape_out_shape,
        );
        let mut rms_offsets = vec![0i64; rms_output_shape.len()];
        let mut rms_sizes = rms_output_shape.clone();
        for &out_dim in &modified_axes {
            let in_dim = inverted[out_dim as usize] as usize;
            rms_offsets[in_dim] = slice_offsets[out_dim as usize];
            rms_sizes[in_dim] = slice_sizes[out_dim as usize];
        }
        // (:532-535) — the normalization dim is never sliced
        let norm_dim = rms_output_shape.len() - 1;
        if rms_offsets[norm_dim] != 0 || rms_sizes[norm_dim] != rms_output_shape[norm_dim] {
            return Ok(false);
        }
        let rms_input = rw.ctx.op(rms_op).operands[0];
        let input_slice_ty = {
            let mut t = rw.ctx.value(rms_input).ty.clone();
            t.shape = crate::vpux::ir::types::Shape(rms_sizes.clone());
            t
        };
        let input_slice = create_slice(
            rw,
            op,
            "slice_in",
            rms_input,
            &rms_offsets,
            &rms_sizes,
            &input_slice_ty,
        );
        let new_rms_result = create_rms(rw, op, rms_op, input_slice, &input_slice_ty);
        // (:537-543) — the AR re-stamp carrying the slice's own shape
        let in_perm = rw.ctx.value(new_rms_result).ty.order.to_permutation();
        let Some(out_order) =
            crate::vpux::passes::canonicalizer::infer_affine_reshape_output_layout(
                &in_perm,
                &dim_mapping,
            )
        else {
            return Ok(false);
        };
        let new_ar = create_affine_reshape(
            rw.ctx,
            crate::vpux::ir::InsertPos::Before(op),
            &rw.ctx.op(op).loc.clone().unwrap_or_default(),
            new_rms_result,
            &dim_mapping,
            out_ty.shape.raw(),
            out_order,
        );
        rw.replace_op(op, &[rw.ctx.op(new_ar).results[0]]);
        Ok(true)
    }
}

/// The input Slice (IE::SliceOp::create — the plain, non-folding form
/// the RMS rewrites use: the input is never a const in the lit forms).
fn create_slice(
    rw: &mut PatternRewriter,
    anchor_op: OpId,
    loc_suffix: &str,
    input: ValueId,
    offsets: &[i64],
    sizes: &[i64],
    out_ty: &crate::vpux::ir::types::NdType,
) -> ValueId {
    let slice = rw.create_before(anchor_op, SLICE(), vec![input], vec![out_ty.clone()]);
    rw.ctx.op_mut(slice).loc = Some(take_op_loc(rw.ctx, anchor_op, loc_suffix));
    rw.ctx.set_attr(
        slice,
        "static_offsets",
        Attribute::IntArray(offsets.to_vec()),
    );
    rw.ctx
        .set_attr(slice, "static_sizes", Attribute::IntArray(sizes.to_vec()));
    rw.ctx.op(slice).results[0]
}

/// IE::RMSOp::create(rewriter, takeOpLoc(rms, "rms_out"), inputSlice,
/// gamma, eps, eps_mode) — the attrs carried verbatim from the
/// original RMS.
fn create_rms(
    rw: &mut PatternRewriter,
    anchor_op: OpId,
    rms_op: OpId,
    input: ValueId,
    out_ty: &crate::vpux::ir::types::NdType,
) -> ValueId {
    let gamma = rw.ctx.op(rms_op).operands[1];
    let new_rms = rw.create_before(anchor_op, RMS(), vec![input, gamma], vec![out_ty.clone()]);
    rw.ctx.op_mut(new_rms).loc = Some(take_op_loc(rw.ctx, rms_op, "rms_out"));
    for key in ["eps", "eps_mode"] {
        if let Some(a) = rw.ctx.get_attr(rms_op, key).cloned() {
            rw.ctx.set_attr(new_rms, key, a);
        }
    }
    rw.ctx.op(new_rms).results[0]
}

// ---------------------------------------------------------------------------
// OptimizeOpSlicePass (:551-590)
// ---------------------------------------------------------------------------

/// OptimizeOpSlicePass.
pub struct OptimizeOpSlicePass;

impl Pass for OptimizeOpSlicePass {
    fn name(&self) -> &'static str {
        "IE.optimize-op-slice"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/optimize_op_slice.cpp:551-590 + pipelines.cpp:406"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            // (:570-578) — the first sweep
            let mut set = PatternSet::new();
            set.add(Box::new(ConcatSliceRewriter));
            set.add(Box::new(TileSliceRewriter));
            set.add(Box::new(RMSSliceRewriter));
            collect_ops_and_apply_patterns(module, body, set).map_err(|e| PassError {
                pass: self.name(),
                message: e,
            })?;
            // (:580-586) — the second sweep
            let mut set = PatternSet::new();
            set.add(Box::new(SliceConcatRewriter));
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

    /// isContinuousSlices over three offset-adjacent slices.
    #[test]
    fn continuous_slices() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let mut b = crate::vpux::ir::OpBuilder::new(&mut ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        let mk = |ctx: &mut IrContext, off: i64, size: i64| -> OpId {
            let mut b = crate::vpux::ir::OpBuilder::new(ctx);
            let t = crate::vpux::ir::types::NdType::new(
                crate::vpux::ir::types::Shape(vec![8]),
                DimsOrder::from_num_dims(1),
                crate::vpux::ir::types::ElemType::F16,
                crate::vpux::ir::types::MemoryKind::DDR,
            );
            let op = b.create(SLICE(), vec![], vec![t.clone()], body);
            ctx.set_attr(op, "static_offsets", Attribute::IntArray(vec![off]));
            ctx.set_attr(op, "static_sizes", Attribute::IntArray(vec![size]));
            op
        };
        let slices = vec![mk(&mut ctx, 0, 2), mk(&mut ctx, 2, 3), mk(&mut ctx, 5, 3)];
        assert!(is_continuous_slices(&slices, 0, &ctx));
        let gapped = vec![mk(&mut ctx, 0, 2), mk(&mut ctx, 3, 3)];
        assert!(!is_continuous_slices(&gapped, 0, &ctx));
    }
}
