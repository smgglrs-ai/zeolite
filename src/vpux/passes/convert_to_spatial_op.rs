//! `IE::createConvertToSpatialOpPass` — dialect/IE/transforms/passes/
//! convert_to_spatial_op.cpp (417 l), 1:1.
//!
//! STATUS (pass-coverage round 4, unit-block B): COMPLETE —
//! registered (mod.rs), wired at the pinned buildConvertToEfficientOps
//! slot (pipelines.cpp:481), lit-arbitrated (10/10 over the ported
//! file), and the wave4 translated pin flipped.
//!
//! THE THREE PATTERNS:
//!  - `TransposeInterpolation` (:51-187): a NON-spatial Interpolate
//!    (the interpolation axes are not the trailing H/W pair by IO
//!    shapes) is transposed into the spatial frame — Transpose
//!    (non-interp axes first, interpolation axes last), a rebuilt
//!    Interpolate at the re-indexed axes/scales/sizes, and the
//!    inverse-permutation Transpose back. The 2-axis form remaps the
//!    axes to [rank-1, rank-2]; the rank-sized form permutes the
//!    scales/sizes through inMemPerm.
//!  - `TransposeRoll` (:193-288, benefit 1 — registered ONLY under
//!    config::hasEnableSEPtrsOperations, safeRunOnFunc :402-404): a
//!    Roll at [C] or [C,H] whose SERollOpModel support check
//!    (se_op_models.hpp:310-376, translated with its
//!    isNCEConvSupported channel-alignment delegation) declines
//!    becomes NWCH-transposed, re-axised at [H] / [H, W] with a fresh
//!    axes const, and transposed back (the mem-shape gate at :245-260
//!    — N==1 and mem[1] % alignment == 0 in the transposed frame).
//!  - `DecomposeRollToSliceConcat` (:294-368, benefit 0): every other
//!    Roll decomposes axis-by-axis into tail/head Slice pairs + the
//!    static-offsets Concat (the wrapping part first).
//!
//! THE DRIVER: collectOpsAndApplyPatterns (:391-406).
//!
//! THE LIT-COVERAGE DECISION: the family's file
//! convert_to_spatial_op.mlir (REQUIRES: platform-NPU3720 ||
//! platform-NPU4000 || ...) runs at the NPU4000 pin; its RUN line
//! stamps `enable-se-ptrs-operations=true` through --init-compiler —
//! the family gate's option resolver reproduces the stamp (the
//! family_gate_opts precedent), so TransposeRoll is REGISTERED as in
//! the reference run.

use crate::vpux::dialect::ie::{append_loc_str, get_permutation_from_orders, take_op_loc};
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{DimsOrder, ElemType, NdType, Shape};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::convert_nearest_to_broadcast_or_strided_concat::has_enable_se_ptrs_operations;
use crate::vpux::passes::drivers::collect_ops_and_apply_patterns;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const INTERPOLATE: fn() -> OpName = || OpName::new("IE", "Interpolate");
const ROLL: fn() -> OpName = || OpName::new("IE", "Roll");
const TRANSPOSE: fn() -> OpName = || OpName::new("IE", "Transpose");
const CONCAT: fn() -> OpName = || OpName::new("IE", "Concat");
const CONST_DECLARE: fn() -> OpName = || OpName::new("const", "Declare");

/// Dims4D::Act indices (NCHW).
const ACT_N: usize = 0;
const ACT_C: usize = 1;
const ACT_H: usize = 2;
const ACT_W: usize = 3;

/// VPU::NCEInvariant::getAlignment at f16 (the roll gates only meet
/// f16 fixtures; the alignment the SERollOpModel delegates to).
fn nce_alignment(elem: ElemType) -> i64 {
    (128 / i64::from(elem.bit_width())).max(16)
}

/// getInterpolationAxes (:71-93) — the axes the IO shapes interpolate
/// over, with the single-axis adjustment (the partner axis added).
fn get_interpolation_axes(input_shape: &[i64], output_shape: &[i64]) -> Vec<i64> {
    let rank = input_shape.len() as i64;
    let mut axes = Vec::new();
    for i in 0..input_shape.len() {
        if input_shape[i] != output_shape[i] {
            axes.push(i as i64);
        }
    }
    if axes.len() == 1 {
        if axes[0] == rank - 1 {
            axes.insert(0, axes[0] - 1);
        } else {
            axes.push(axes[0] + 1);
        }
    }
    axes
}

/// isSpatialInterpolation (:95-103).
fn is_spatial_interpolation(axes: &[i64], rank: i64) -> bool {
    for i in 0..axes.len() {
        if axes[axes.len() - 1 - i] != rank - 1 - i as i64 {
            return false;
        }
    }
    true
}

/// The permuted result type of a Transpose (out[i] = in[perm[i]]; the
/// order re-derived at the rank, the quant decoration carried).
fn transposed_ty(ctx: &IrContext, input: ValueId, perm: &[i64]) -> Result<NdType, String> {
    let in_ty = ctx.value(input).ty.clone();
    if perm.len() != in_ty.shape.rank() {
        return Err("ConvertToSpatialOp: permutation rank mismatch".into());
    }
    let out_shape: Vec<i64> = perm
        .iter()
        .map(|&p| in_ty.shape.raw()[p as usize])
        .collect();
    let mut ty = NdType::new(
        Shape(out_shape),
        DimsOrder::from_num_dims(perm.len()),
        in_ty.elem_type,
        in_ty.mem_kind,
    );
    ty.quant = in_ty.quant.clone();
    Ok(ty)
}

/// createInputTranspose / createOutTranspose (:32-45) — the order
/// attr and (for the output form) the INVERSE permutation.
fn create_transpose_at(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    input: ValueId,
    perm: &[i64],
) -> Result<ValueId, String> {
    let ty = transposed_ty(rw.ctx, input, perm)?;
    let op = rw.create_before(anchor, TRANSPOSE(), vec![input], vec![ty]);
    rw.ctx.op_mut(op).loc = Some(loc.to_string());
    rw.ctx
        .set_attr(op, "order", Attribute::IntArray(perm.to_vec()));
    Ok(rw.ctx.op(op).results[0])
}

/// inversePermutation (mlir::inversePermutation): inv[perm[i]] = i.
fn inverse_permutation(perm: &[i64]) -> Vec<i64> {
    let mut inv = vec![0i64; perm.len()];
    for (i, &p) in perm.iter().enumerate() {
        inv[p as usize] = i as i64;
    }
    inv
}

/// TransposeInterpolation (:51-187).
struct TransposeInterpolation;

impl RewritePattern for TransposeInterpolation {
    fn name(&self) -> &'static str {
        "ConvertToSpatialOpPass::TransposeInterpolation"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_to_spatial_op.cpp:51-187"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(INTERPOLATE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != INTERPOLATE() {
            return Ok(false);
        }
        // (:107-110) — all three attrs must be present
        let sizes_attr = rw.ctx.get_attr(op, "sizes_attr").cloned();
        let scales_attr = rw.ctx.get_attr(op, "scales_attr").cloned();
        let axes_attr = rw.ctx.get_attr(op, "axes_attr").cloned();
        if sizes_attr.is_none() || scales_attr.is_none() || axes_attr.is_none() {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let input_shape = rw.ctx.value(input).ty.shape.raw().to_vec();
        let output_shape = rw
            .ctx
            .value(rw.ctx.op(op).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        let rank = input_shape.len() as i64;
        // (:113-120) — the bypass on spatial forms
        let real_axes = get_interpolation_axes(&input_shape, &output_shape);
        if is_spatial_interpolation(&real_axes, rank) {
            return Ok(false);
        }
        // (:127-140) — inMemPerm: the non-interpolation axes first,
        // the interpolation axes last
        let mut in_mem_perm: Vec<i64> = Vec::new();
        for i in 0..input_shape.len() {
            if !real_axes.contains(&(i as i64)) {
                in_mem_perm.push(i as i64);
            }
        }
        for &axis in &real_axes {
            in_mem_perm.push(axis);
        }
        // (:139-140) — the input Transpose
        let in_transpose = create_transpose_at(
            rw,
            op,
            &take_op_loc(rw.ctx, op, "transpose_in"),
            input,
            &in_mem_perm,
        )?;
        // (:143-166) — the new axes/scales/sizes
        let orig_axes: Vec<i64> = axes_attr
            .unwrap()
            .as_int_array()
            .map(|a| a.to_vec())
            .unwrap_or_default();
        let orig_scales: Vec<f64> = match &scales_attr {
            Some(Attribute::FloatArray(v)) => v.clone(),
            Some(Attribute::Opaque(t)) => t
                .trim()
                .trim_start_matches('[')
                .trim_end_matches(']')
                .split(',')
                .filter_map(|e| e.trim().parse::<f64>().ok())
                .collect(),
            _ => Vec::new(),
        };
        let orig_sizes: Vec<i64> = sizes_attr
            .unwrap()
            .as_int_array()
            .map(|a| a.to_vec())
            .unwrap_or_default();
        let (new_axes, new_scales, new_sizes) = if orig_axes.len() == 2 {
            let mut a = Vec::new();
            for i in 0..orig_axes.len() {
                a.insert(0, rank - 1 - i as i64);
            }
            (a, orig_scales.clone(), orig_sizes.clone())
        } else if orig_axes.len() == input_shape.len() {
            let s: Vec<f64> = (0..orig_scales.len())
                .map(|i| orig_scales[in_mem_perm[i] as usize])
                .collect();
            let z: Vec<i64> = (0..orig_sizes.len())
                .map(|i| orig_sizes[in_mem_perm[i] as usize])
                .collect();
            (orig_axes.clone(), s, z)
        } else {
            return Ok(false);
        };
        // (:173-177) — the new Interpolate: the carried `attr` body +
        // operandSegmentSizes + the re-indexed axes/scales/sizes; the
        // result type = the transposed input with the sizes applied at
        // the new axes
        let mut out_shape = rw.ctx.value(in_transpose).ty.shape.raw().to_vec();
        for (i, &axis) in new_axes.iter().enumerate() {
            if let Some(&s) = new_sizes.get(i) {
                out_shape[axis as usize] = s;
            }
        }
        let mut new_interp_ty = rw.ctx.value(in_transpose).ty.clone();
        new_interp_ty.shape = Shape(out_shape);
        let new_interpolate =
            rw.create_before(op, INTERPOLATE(), vec![in_transpose], vec![new_interp_ty]);
        rw.ctx.op_mut(new_interpolate).loc = rw.ctx.op(op).loc.clone();
        for key in ["attr", "operandSegmentSizes"] {
            if let Some(a) = rw.ctx.get_attr(op, key).cloned() {
                rw.ctx.set_attr(new_interpolate, key, a);
            }
        }
        rw.ctx
            .set_attr(new_interpolate, "axes_attr", Attribute::IntArray(new_axes));
        rw.ctx.set_attr(
            new_interpolate,
            "scales_attr",
            Attribute::FloatArray(new_scales),
        );
        rw.ctx.set_attr(
            new_interpolate,
            "sizes_attr",
            Attribute::IntArray(new_sizes),
        );
        let new_interpolate_result = rw.ctx.op(new_interpolate).results[0];
        // (:180-184) — the output Transpose (the inverse permutation)
        let out_perm = inverse_permutation(&in_mem_perm);
        let orig_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let out_transpose =
            rw.create_before(op, TRANSPOSE(), vec![new_interpolate_result], vec![orig_ty]);
        rw.ctx.op_mut(out_transpose).loc = Some(take_op_loc(rw.ctx, op, "transpose_out"));
        rw.ctx
            .set_attr(out_transpose, "order", Attribute::IntArray(out_perm));
        let out = rw.ctx.op(out_transpose).results[0];
        rw.replace_op(op, &[out]);
        Ok(true)
    }
}

/// getShiftAndAxesForRollOp (IE/utils/roll_utils.cpp:54-104) — the
/// const-window int vector read + the negative normalization + the
/// optional spatial adjustment (adjustSpatialShiftAxes :32-50).
#[allow(clippy::too_many_arguments)]
fn get_shift_and_axes_for_roll_op(
    ctx: &IrContext,
    op: OpId,
    input_shape: &[i64],
    adjust_spatial: bool,
) -> Option<(Vec<i64>, Vec<i64>)> {
    // parseIntVector (:20-32): only const.Declare inputs
    let parse_int_vector = |v: ValueId| -> Option<Vec<i64>> {
        let def = ctx.defining_op(v)?;
        if ctx.op(def).name != CONST_DECLARE() {
            return None;
        }
        let bytes = ctx
            .get_attr(def, "content_bytes")
            .and_then(|a| a.as_byte_slice())?;
        let elem = ctx.value(v).ty.elem_type;
        let width = (elem.bit_width() / 8).max(1) as usize;
        if bytes.len() % width != 0 {
            return None;
        }
        let mut vals = Vec::with_capacity(bytes.len() / width);
        for chunk in bytes.chunks_exact(width) {
            let mut b = [0u8; 8];
            b[..width].copy_from_slice(chunk);
            vals.push(i64::from_le_bytes(b));
        }
        Some(vals)
    };
    let operands = ctx.op(op).operands.clone();
    if operands.len() < 3 {
        return None;
    }
    let mut shifts = parse_int_vector(operands[1])?;
    let axes = parse_int_vector(operands[2])?;
    let input_shape_rank = input_shape.len() as i64;
    // (:66-73) — the negative axes
    let positive_axes: Vec<i64> = axes
        .iter()
        .map(|&a| if a < 0 { a + input_shape_rank } else { a })
        .collect();
    // (:75-77) — a scalar shift broadcasts to all axes
    if shifts.len() == 1 {
        shifts = vec![shifts[0]; positive_axes.len()];
    }
    // (:78-83) — the negative shifts wrap at their axis
    let positive_shift: Vec<i64> = shifts
        .iter()
        .zip(positive_axes.iter())
        .map(|(&s, &a)| {
            if s < 0 {
                s + input_shape[a as usize]
            } else {
                s
            }
        })
        .collect();
    // (:86-88 / :32-50) — adjustSpatialShiftAxes
    if adjust_spatial {
        let (shift, axes) = {
            let mut shift = positive_shift;
            let mut axes = positive_axes;
            if axes.len() == 1 {
                if axes[0] == ACT_H as i64 {
                    shift = vec![shift[0], 0];
                    axes = vec![ACT_H as i64, ACT_W as i64];
                } else if axes[0] == ACT_W as i64 {
                    shift = vec![0, shift[0]];
                    axes = vec![ACT_H as i64, ACT_W as i64];
                }
            } else if axes.len() == 2 && axes[0] == ACT_W as i64 && axes[1] == ACT_H as i64 {
                shift = vec![shift[1], shift[0]];
                axes = vec![ACT_H as i64, ACT_W as i64];
            }
            (shift, axes)
        };
        return Some((shift, axes));
    }
    Some((positive_shift, positive_axes))
}

/// SERollOpModel<IE::RollOp>::isSupported
/// (IE/interfaces/se_op_models.hpp:310-376) at the
/// checkLayout=false / checkChannelAlignment=true overload —
/// VPU::isNCEConvSupported's channel-alignment arm over the synthetic
/// [C, C, 1, 1] weights (conv_utils.cpp:43-99).
fn se_roll_is_supported(
    ctx: &IrContext,
    op: OpId,
    input_shape: &[i64],
    output_shape: &[i64],
) -> bool {
    if input_shape.len() != 4 || output_shape.len() != 4 {
        return false;
    }
    let Some((_, axes)) = get_shift_and_axes_for_roll_op(ctx, op, input_shape, true) else {
        return false;
    };
    if axes.len() != 2 {
        return false;
    }
    if axes[0] != ACT_H as i64 || axes[1] != ACT_W as i64 {
        return false;
    }
    // the synthetic 1x1 conv's channel alignment (KY=KX=SY=SX=1,
    // pads 0, dilations [1,1] all pass isAttrsSupported)
    let alignment = nce_alignment(ctx.value(ctx.op(op).operands[0]).ty.elem_type);
    input_shape[ACT_C] % alignment == 0 && output_shape[ACT_C] % alignment == 0
}

/// TransposeRoll (:193-288) — benefit 1 (getBenefitLevels(2)[0]).
struct TransposeRoll;

impl RewritePattern for TransposeRoll {
    fn name(&self) -> &'static str {
        "ConvertToSpatialOpPass::TransposeRoll"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_to_spatial_op.cpp:193-288"
    }
    fn benefit(&self) -> u32 {
        1
    }
    fn root_op(&self) -> Option<OpName> {
        Some(ROLL())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != ROLL() {
            return Ok(false);
        }
        // (:214-218) — the SE-supported decline
        let input = rw.ctx.op(op).operands[0];
        let input_shape = rw.ctx.value(input).ty.shape.raw().to_vec();
        let output_shape = rw
            .ctx
            .value(rw.ctx.op(op).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        if se_roll_is_supported(rw.ctx, op, &input_shape, &output_shape) {
            return Ok(false);
        }
        // (:220-224) — 4D only
        if input_shape.len() != 4 {
            return Ok(false);
        }
        // (:226-237) — the shift/axes (adjustSpatial=true)
        let Some((_, axes)) = get_shift_and_axes_for_roll_op(rw.ctx, op, &input_shape, true) else {
            return Ok(false);
        };
        if axes.len() > 2 {
            return Ok(false);
        }
        // (:239-250) — only [C] and [C, H] roll (the NWCH frame puts
        // them on the spatial tail)
        if axes.len() == 1 && axes[0] != ACT_C as i64 {
            return Ok(false);
        }
        if axes.len() == 2 && (axes[0] != ACT_C as i64 || axes[1] != ACT_H as i64) {
            return Ok(false);
        }
        // (:252-262) — the transposed-frame gate:
        // getPermutationFromOrders(inputType.getDimsOrder(), NWCH)
        // (the NCHW-identity input -> [0, 3, 1, 2]), then
        // newInShapeAfterTranspose = toMemoryOrder(shape) with the
        // ACT-indexed N/C slots checked
        let new_in_perm = get_permutation_from_orders(&DimsOrder::NCHW, &DimsOrder::NWCH);
        let new_in_order = DimsOrder::from_permutation(
            &new_in_perm
                .iter()
                .map(|&p| crate::vpux::ir::types::Dim(p))
                .collect::<Vec<_>>(),
        )
        .map_err(|e| format!("ConvertToSpatialOp: {e}"))?;
        let new_in_shape_after_transpose =
            new_in_order.to_memory_order(&Shape(input_shape.clone()));
        let align = nce_alignment(rw.ctx.value(input).ty.elem_type);
        if new_in_shape_after_transpose[ACT_N] != 1
            || new_in_shape_after_transpose[ACT_C] % align != 0
        {
            return Ok(false);
        }
        // (:267-276) — the new axes const at the ORIGINAL axes
        // value's type/loc (Const::createConst). CREATED BEFORE the
        // input transpose: the reference's own lit CHECKs pin the
        // printed order (the axes/shifts CHECK-DAG block must close
        // before the INPUT_TRANSPOSE plain CHECK — the const prints
        // ahead of the transposes, the DeclarationOp creation's own
        // insertion discipline), so the translation creates it first.
        let new_axes: Vec<i64> = if axes.len() == 1 {
            vec![ACT_H as i64]
        } else {
            vec![ACT_H as i64, ACT_W as i64]
        };
        let axes_count = new_axes.len() as i64;
        let axes_value = rw.ctx.op(op).operands[2];
        let mut new_axes_ty = rw.ctx.value(axes_value).ty.clone();
        new_axes_ty.shape = Shape(vec![axes_count]);
        new_axes_ty.order = DimsOrder::from_num_dims(1);
        let axes_elem = new_axes_ty.elem_type;
        let width = (axes_elem.bit_width() / 8).max(1) as usize;
        let axes_bytes: Vec<u8> = new_axes
            .iter()
            .flat_map(|&v| v.to_le_bytes()[..width].to_vec())
            .collect();
        let new_axes_const = rw.create_before(op, CONST_DECLARE(), vec![], vec![new_axes_ty]);
        rw.ctx.op_mut(new_axes_const).loc =
            Some(crate::vpux::dialect::ie::value_location(rw.ctx, axes_value));
        let shared: std::sync::Arc<[u8]> = axes_bytes.into();
        rw.ctx
            .set_attr(new_axes_const, "content", Attribute::Bytes(shared.clone()));
        rw.ctx
            .set_attr(new_axes_const, "content_bytes", Attribute::Bytes(shared));
        let new_axes_value = rw.ctx.op(new_axes_const).results[0];
        // (:264-265) — the input Transpose
        let new_roll_input_result = create_transpose_at(
            rw,
            op,
            &take_op_loc(rw.ctx, op, "transpose_in"),
            input,
            &new_in_perm,
        )?;
        // (:278-279) — the new Roll (the shift carried verbatim)
        let new_roll_ty = rw.ctx.value(new_roll_input_result).ty.clone();
        let new_roll = rw.create_before(
            op,
            ROLL(),
            vec![
                new_roll_input_result,
                rw.ctx.op(op).operands[1],
                new_axes_value,
            ],
            vec![new_roll_ty],
        );
        rw.ctx.op_mut(new_roll).loc = rw.ctx.op(op).loc.clone();
        let new_roll_result = rw.ctx.op(new_roll).results[0];
        // (:283-285) — the output Transpose (the inverse permutation)
        let out_perm = inverse_permutation(&new_in_perm);
        let orig_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let out_transpose = rw.create_before(op, TRANSPOSE(), vec![new_roll_result], vec![orig_ty]);
        rw.ctx.op_mut(out_transpose).loc = Some(take_op_loc(rw.ctx, op, "transpose_out"));
        rw.ctx
            .set_attr(out_transpose, "order", Attribute::IntArray(out_perm));
        let out = rw.ctx.op(out_transpose).results[0];
        rw.replace_op(op, &[out]);
        Ok(true)
    }
}

/// DecomposeRollToSliceConcat (:294-368) — benefit 0.
struct DecomposeRollToSliceConcat;

impl RewritePattern for DecomposeRollToSliceConcat {
    fn name(&self) -> &'static str {
        "ConvertToSpatialOpPass::DecomposeRollToSliceConcat"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_to_spatial_op.cpp:294-368"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(ROLL())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != ROLL() {
            return Ok(false);
        }
        let location = rw.ctx.op(op).loc.clone().unwrap_or_default();
        let data = rw.ctx.op(op).operands[0];
        let input_shape = rw.ctx.value(data).ty.shape.raw().to_vec();
        // (:315-319) — the shift/axes (adjustSpatial=false)
        let Some((shifts, axes)) = get_shift_and_axes_for_roll_op(rw.ctx, op, &input_shape, false)
        else {
            return Ok(false);
        };
        let rank = input_shape.len();
        // (:326-331) — all-zero shifts stand
        if shifts.iter().all(|&s| s == 0) {
            return Ok(false);
        }
        // (:334-364) — per axis: the tail (wrapping part) first, then
        // the head, concat at the roll axis
        let mut current = data;
        for (idx, (&axis, &shift)) in axes.iter().zip(shifts.iter()).enumerate() {
            if shift == 0 {
                continue;
            }
            let dim_size = input_shape[axis as usize];
            let split_point = dim_size - shift;
            // tailSlice: [splitPoint .. dimSize)
            let mut tail_offsets = vec![0i64; rank];
            let mut tail_sizes = input_shape.clone();
            tail_offsets[axis as usize] = split_point;
            tail_sizes[axis as usize] = shift;
            // headSlice: [0 .. splitPoint)
            let head_offsets = vec![0i64; rank];
            let mut head_sizes = input_shape.clone();
            head_sizes[axis as usize] = split_point;
            let slice_tail =
                crate::vpux::passes::convert_nearest_to_broadcast_or_strided_concat::create_slice(
                    rw,
                    op,
                    &append_loc_str(&location, &format!("slice_tail_{idx}")),
                    current,
                    &tail_offsets,
                    &tail_sizes,
                );
            let slice_head =
                crate::vpux::passes::convert_nearest_to_broadcast_or_strided_concat::create_slice(
                    rw,
                    op,
                    &append_loc_str(&location, &format!("slice_head_{idx}")),
                    current,
                    &head_offsets,
                    &head_sizes,
                );
            // IE::ConcatOp::create(rewriter, loc, {tail, head}, axis)
            // — the static-offsets form (concat.cpp's Dim-axis create
            // computes the rows; per_axis stays null)
            let input_shapes = vec![
                rw.ctx.value(slice_tail).ty.shape.raw().to_vec(),
                rw.ctx.value(slice_head).ty.shape.raw().to_vec(),
            ];
            let offsets = crate::vpux::dialect::ie::infer_concat_offsets(&input_shapes, axis);
            let mut out_shape = input_shapes[0].clone();
            out_shape[axis as usize] =
                input_shapes[0][axis as usize] + input_shapes[1][axis as usize];
            let mut concat_ty = rw.ctx.value(slice_tail).ty.clone();
            concat_ty.shape = Shape(out_shape);
            let concat =
                rw.create_before(op, CONCAT(), vec![slice_tail, slice_head], vec![concat_ty]);
            rw.ctx.op_mut(concat).loc = Some(append_loc_str(&location, &format!("concat_{idx}")));
            let flat: Vec<i64> = offsets.iter().flatten().copied().collect();
            rw.ctx
                .set_attr(concat, "static_offsets", Attribute::IntArray(flat));
            current = rw.ctx.op(concat).results[0];
        }
        // (:366-367)
        rw.replace_op(op, &[current]);
        Ok(true)
    }
}

/// ConvertToSpatialOpPass (:391-406) — TransposeRoll registered only
/// under config::hasEnableSEPtrsOperations(moduleOp).
pub struct ConvertToSpatialOpPass;

impl Pass for ConvertToSpatialOpPass {
    fn name(&self) -> &'static str {
        "IE.convert-to-spatial-op"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_to_spatial_op.cpp:374-417 + pipelines.cpp:481"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        let se_enabled = has_enable_se_ptrs_operations(module);
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(TransposeInterpolation));
            if se_enabled {
                set.add(Box::new(TransposeRoll));
            }
            set.add(Box::new(DecomposeRollToSliceConcat));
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
    use crate::vpux::ir::types::MemoryKind;

    /// @ConvertToSpatialInterpolation — the axes [1, 2] interpolation
    /// transposed into the spatial frame (the #NWCH / #NHWC pair, the
    /// axes remapped to [2, 3]).
    #[test]
    fn test_interpolation_transposed() {
        let mut ctx = IrContext::default();
        let body = {
            let mb = ctx.module_block();
            let mut b = crate::vpux::ir::OpBuilder::new(&mut ctx);
            let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            body
        };
        let input = ctx.add_block_arg(
            body,
            NdType::new(
                Shape(vec![1, 16, 16, 64]),
                DimsOrder::from_num_dims(4),
                ElemType::F16,
                MemoryKind::DDR,
            ),
        );
        let op = {
            let mut b = crate::vpux::ir::OpBuilder::new(&mut ctx);
            b.create(
                INTERPOLATE(),
                vec![input],
                vec![NdType::new(
                    Shape(vec![1, 32, 32, 64]),
                    DimsOrder::from_num_dims(4),
                    ElemType::F16,
                    MemoryKind::DDR,
                )],
                body,
            )
        };
        ctx.set_attr(
            op,
            "attr",
            Attribute::Opaque(
                "#IE.Interpolate<mode = <NEAREST>, shape_calc_mode = <SIZES>, coord_mode = <ASYMMETRIC>, nearest_mode = <FLOOR>, antialias = false, pads_begin = [0, 0, 0, 0], pads_end = [0, 0, 0, 0], cube_coeff = -7.500000e-01 : f64>".into(),
            ),
        );
        ctx.set_attr(op, "axes_attr", Attribute::IntArray(vec![1, 2]));
        ctx.set_attr(
            op,
            "operandSegmentSizes",
            Attribute::IntArray(vec![1, 0, 0, 0]),
        );
        ctx.set_attr(op, "scales_attr", Attribute::FloatArray(vec![1.0, 1.0]));
        ctx.set_attr(op, "sizes_attr", Attribute::IntArray(vec![32, 32]));
        let out = ctx.op(op).results[0];
        let mut b = crate::vpux::ir::OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ConvertToSpatialOpPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        assert!(!ops.iter().any(|&o| o == op));
        let interp = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name == INTERPOLATE())
            .unwrap();
        assert_eq!(
            ctx.get_attr(interp, "axes_attr"),
            Some(&Attribute::IntArray(vec![2, 3]))
        );
        assert_eq!(
            ctx.value(ctx.op(interp).operands[0])
                .ty
                .shape
                .raw()
                .to_vec(),
            vec![1, 64, 16, 16]
        );
        assert_eq!(
            ctx.value(ctx.op(interp).results[0]).ty.shape.raw().to_vec(),
            vec![1, 64, 32, 32]
        );
        // the transpose pair: NWCH in, NHWC out
        let trs: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == TRANSPOSE())
            .collect();
        assert_eq!(trs.len(), 2);
        assert_eq!(
            ctx.get_attr(trs[0], "order"),
            Some(&Attribute::IntArray(vec![0, 3, 1, 2]))
        );
        assert_eq!(
            ctx.get_attr(trs[1], "order"),
            Some(&Attribute::IntArray(vec![0, 2, 3, 1]))
        );
    }

    /// @ConvertToSliceConcatSingleAxis — the roll decompose (TransposeRoll
    /// declines: the transposed-frame W is not aligned).
    #[test]
    fn test_roll_decompose() {
        let mut ctx = IrContext::default();
        let body = {
            let mb = ctx.module_block();
            let mut b = crate::vpux::ir::OpBuilder::new(&mut ctx);
            let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            body
        };
        let mk_const = |ctx: &mut IrContext, vals: &[i64]| -> ValueId {
            let ty = NdType::new(
                Shape(vec![vals.len() as i64]),
                DimsOrder::from_num_dims(1),
                ElemType::I32,
                MemoryKind::DDR,
            );
            let op = {
                let mut b = crate::vpux::ir::OpBuilder::new(ctx);
                b.create(CONST_DECLARE(), vec![], vec![ty], body)
            };
            let bytes: Vec<u8> = vals
                .iter()
                .flat_map(|&v| (v as i32).to_le_bytes())
                .collect();
            let shared: std::sync::Arc<[u8]> = bytes.into();
            ctx.set_attr(op, "content", Attribute::Bytes(shared.clone()));
            ctx.set_attr(op, "content_bytes", Attribute::Bytes(shared));
            ctx.op(op).results[0]
        };
        let data = ctx.add_block_arg(
            body,
            NdType::new(
                Shape(vec![1, 64, 9, 10]),
                DimsOrder::from_num_dims(4),
                ElemType::F16,
                MemoryKind::DDR,
            ),
        );
        let shift = mk_const(&mut ctx, &[5]);
        let axes = mk_const(&mut ctx, &[1]);
        let roll = {
            let mut b = crate::vpux::ir::OpBuilder::new(&mut ctx);
            b.create(
                ROLL(),
                vec![data, shift, axes],
                vec![NdType::new(
                    Shape(vec![1, 64, 9, 10]),
                    DimsOrder::from_num_dims(4),
                    ElemType::F16,
                    MemoryKind::DDR,
                )],
                body,
            )
        };
        let out = ctx.op(roll).results[0];
        let mut b = crate::vpux::ir::OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ConvertToSpatialOpPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        assert!(!ops.iter().any(|&o| o == roll));
        // tail [59..64) size 5, head [0..59), concat at axis 1 with
        // the head offset 5
        let concat = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name == CONCAT())
            .unwrap();
        assert_eq!(
            ctx.get_attr(concat, "static_offsets"),
            Some(&Attribute::IntArray(vec![0, 0, 0, 0, 0, 5, 0, 0]))
        );
    }

    /// @ConvertToSpatialRollAtChannelAndHeight — TransposeRoll fires
    /// under the SEPtrs option (the config.PipelineOptions stamp).
    #[test]
    fn test_roll_transpose_se_enabled() {
        let mut ctx = IrContext::default();
        let body = {
            let mb = ctx.module_block();
            let mut b = crate::vpux::ir::OpBuilder::new(&mut ctx);
            let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            body
        };
        // the SEPtrs option stamp (the lit RUN line's
        // enable-se-ptrs-operations=true)
        {
            let mb = ctx.module_block();
            let mut b = crate::vpux::ir::OpBuilder::new(&mut ctx);
            let op = b.create(OpName::new("config", "PipelineOptions"), vec![], vec![], mb);
            ctx.set_attr(op, "EnableSEPtrsOperations", Attribute::Bool(true));
        }
        let mk_const = |ctx: &mut IrContext, vals: &[i64]| -> ValueId {
            let ty = NdType::new(
                Shape(vec![vals.len() as i64]),
                DimsOrder::from_num_dims(1),
                ElemType::I32,
                MemoryKind::DDR,
            );
            let op = {
                let mut b = crate::vpux::ir::OpBuilder::new(ctx);
                b.create(CONST_DECLARE(), vec![], vec![ty], body)
            };
            let bytes: Vec<u8> = vals
                .iter()
                .flat_map(|&v| (v as i32).to_le_bytes())
                .collect();
            let shared: std::sync::Arc<[u8]> = bytes.into();
            ctx.set_attr(op, "content", Attribute::Bytes(shared.clone()));
            ctx.set_attr(op, "content_bytes", Attribute::Bytes(shared));
            ctx.op(op).results[0]
        };
        let data = ctx.add_block_arg(
            body,
            NdType::new(
                Shape(vec![1, 7, 9, 64]),
                DimsOrder::from_num_dims(4),
                ElemType::F16,
                MemoryKind::DDR,
            ),
        );
        let shift = mk_const(&mut ctx, &[5, 4]);
        let axes = mk_const(&mut ctx, &[1, 2]);
        let roll = {
            let mut b = crate::vpux::ir::OpBuilder::new(&mut ctx);
            b.create(
                ROLL(),
                vec![data, shift, axes],
                vec![NdType::new(
                    Shape(vec![1, 7, 9, 64]),
                    DimsOrder::from_num_dims(4),
                    ElemType::F16,
                    MemoryKind::DDR,
                )],
                body,
            )
        };
        let out = ctx.op(roll).results[0];
        let mut b = crate::vpux::ir::OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ConvertToSpatialOpPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        // the new roll at [H, W] over the NWCH frame
        let rolls: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == ROLL())
            .collect();
        assert_eq!(rolls.len(), 1);
        assert_eq!(
            ctx.value(ctx.op(rolls[0]).operands[0])
                .ty
                .shape
                .raw()
                .to_vec(),
            vec![1, 64, 7, 9]
        );
        let new_axes_const = ctx.defining_op(ctx.op(rolls[0]).operands[2]).unwrap();
        assert_eq!(
            ctx.value(ctx.op(new_axes_const).results[0])
                .ty
                .shape
                .raw()
                .to_vec(),
            vec![2]
        );
        let bytes = ctx
            .get_attr(new_axes_const, "content_bytes")
            .and_then(|a| a.as_byte_slice())
            .unwrap();
        assert_eq!(i32::from_le_bytes(bytes[4..8].try_into().unwrap()), 3);
    }
}
