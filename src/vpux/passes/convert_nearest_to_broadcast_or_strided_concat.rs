//! `IE::createConvertNearestToBroadCastOrStridedConcatPass` — dialect/
//! IE/transforms/passes/convert_nearest_to_broadcast_or_strided_concat
//! .cpp (265 l), 1:1 — the first member of the AdjustForVU resize
//! family.
//!
//! The pipeline position: the 4th member of `buildAdjustForVPUPipeline`
//! (dialect/IE/transforms/pipelines.cpp:384) — after
//! ConvertPaddingsToFloorMode (:383), before
//! ConvertBilinearToStridedConcatAndConv (:385).
//!
//! Two OpRewritePatterns on IE.Interpolate, benefit-ordered
//! (getBenefitLevels(2) = [1, 0], utils/passes.cpp:22-28 — higher
//! benefit first):
//!  - NearestToBroadcastConverter (:93-118): a broadcast-equivalent
//!    nearest interpolate (isBroadCastInterpolate,
//!    IE/utils/interpolate_utils.cpp:290-346 — every resized axis
//!    either keeps its size or has an input dim of 1) becomes
//!    IE.Broadcast over an out_shape const (the si64 storage cast to
//!    si32 riding the ContentAttr transform chain).
//!  - NearestToStridedConcatConverter (:138-236): an N-times
//!    ASYMMETRIC nearest upsampling becomes the scaleX-wide
//!    strided-concat + scaleY-high strided-concat pair
//!    (IE.Concat {per_axis = axis, offset 1, stride scale}), the
//!    CEIL/ROUND_PREFER nearest modes' offset windows recovered by
//!    IE::createPadding (interpolate_utils.cpp:56-97 — the boundary
//!    row slices + plain concat), and a FakeQuantize sandwich
//!    propagating the output FQ onto the width concat
//!    (IE::createFQ, IE/utils/quantization.cpp:854-861).
//!
//! The SEPtrs gate (:47-52): when config.EnableSEPtrsOperations is on,
//! an interpolate the Storage-Element path supports declines —
//! SEInterpolateOpModel<IE::InterpolateOp>::isSupported
//! (IE/interfaces/se_op_models.hpp:53-190; the interface attaches per
//! NPU37XX/dialect/IE/interfaces/se_op.cpp:153 and every arch
//! registers the same model, NPU40XX/50XX/60XX interfaces_registry).
//! The lit tree's own SEPtrs cases pin it: the <8-channel cost model
//! (:104-127 — a small total spatial size keeps NEAREST on SHAVE, so
//! the conversion proceeds; a large one takes the SE path, so the
//! interpolate survives).
//!
//! The driver (:243-255): mlir::walkAndApplyPatterns — the walk
//! driver (no worklist revisit, no folding), the substrate's
//! drivers::walk_and_apply_patterns.
//!
//! The substrate form of the attrs: the .td storage keys
//! (image.td:82-129 IE_InterpolateOp) — `attr` carries the
//! #IE.Interpolate<...> struct print verbatim (parsed here),
//! `axes_attr`/`sizes_attr` IntArray, `scales_attr` the float-list
//! Opaque, `operandSegmentSizes` [1, 0, 0, 0].

use crate::vpux::dialect::ie::take_op_loc;
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers::walk_and_apply_patterns;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const INTERPOLATE: fn() -> OpName = || OpName::new("IE", "Interpolate");
const FAKE_QUANTIZE: fn() -> OpName = || OpName::new("IE", "FakeQuantize");

// ---------------------------------------------------------------------------
// The #IE.Interpolate<...> attr body (image.td IE_InterpolateAttr's
// struct(params) assemblyFormat)
// ---------------------------------------------------------------------------

/// The Interpolate attr's fields (the subset the pass reads):
/// interpolate_utils.cpp's attrs.getMode()/getCoordMode()/
/// getNearestMode()/getAntialias()/getPadsBegin()/getPadsEnd()/
/// getShapeCalcMode().
pub(crate) struct InterpAttrs {
    pub(crate) mode: String,
    pub(crate) coord_mode: String,
    pub(crate) nearest_mode: String,
    pub(crate) antialias: bool,
    pub(crate) pads_begin: Option<Vec<i64>>,
    pub(crate) pads_end: Option<Vec<i64>>,
    pub(crate) shape_calc_mode: String,
}

/// Split on depth-0 commas (the `<>`/`[]`-nested enum/array bodies stay
/// whole).
pub(crate) fn split_depth0_commas(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut start = 0usize;
    for (i, ch) in s.bytes().enumerate() {
        match ch {
            b'<' | b'[' | b'(' => depth += 1,
            b'>' | b']' | b')' => depth -= 1,
            b',' if depth == 0 => {
                out.push(&s[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    out.push(&s[start..]);
    out
}

fn parse_bracketed_ints(v: &str) -> Option<Vec<i64>> {
    let inner = v.trim().strip_prefix('[')?.strip_suffix(']')?;
    let mut out = Vec::new();
    for e in inner.split(',') {
        out.push(e.trim().parse::<i64>().ok()?);
    }
    Some(out)
}

impl InterpAttrs {
    /// Parse the `attr` storage key's value; None = the op carries no
    /// Interpolate attr (the verifier upstream guarantees one — a
    /// missing attr declines every gate below, and
    /// SEInterpolateOpModel's own null check does the same).
    pub(crate) fn parse(ctx: &IrContext, op: OpId) -> Option<InterpAttrs> {
        let raw = match ctx.get_attr(op, "attr") {
            Some(Attribute::Opaque(t)) => t,
            _ => return None,
        };
        let t = raw.trim();
        let body = t.strip_prefix("#IE.Interpolate<")?.strip_suffix('>')?;
        let mut out = InterpAttrs {
            mode: String::new(),
            coord_mode: String::new(),
            nearest_mode: String::new(),
            antialias: false,
            pads_begin: None,
            pads_end: None,
            shape_calc_mode: String::new(),
        };
        for part in split_depth0_commas(body) {
            let Some((k, v)) = part.split_once('=') else {
                continue;
            };
            let (k, v) = (k.trim(), v.trim());
            match k {
                "antialias" => out.antialias = v == "true",
                "coord_mode" => out.coord_mode = v.trim_matches('<').trim_matches('>').to_string(),
                "mode" => out.mode = v.trim_matches('<').trim_matches('>').to_string(),
                "nearest_mode" => {
                    out.nearest_mode = v.trim_matches('<').trim_matches('>').to_string()
                }
                "pads_begin" => out.pads_begin = parse_bracketed_ints(v),
                "pads_end" => out.pads_end = parse_bracketed_ints(v),
                "shape_calc_mode" => {
                    out.shape_calc_mode = v.trim_matches('<').trim_matches('>').to_string()
                }
                _ => {} // cube_coeff and friends — not this pass's reads
            }
        }
        Some(out)
    }
}

/// extractIntVector over the ATTR arm (IE/utils/interpolate_utils.cpp
/// :20-36): the axes/sizes IntArray attrs; missing = mlir::failure (the
/// callers' VPUX_THROW_UNLESS arms are the callers').
fn extract_int_attr(ctx: &IrContext, op: OpId, key: &str) -> Option<Vec<i64>> {
    ctx.get_attr(op, key)
        .and_then(|a| a.as_int_array().map(|v| v.to_vec()))
}

/// isEquivalentToNearestAsymmetricInterpolate
/// (IE/utils/interpolate_utils.cpp:260-288): a NEAREST 2x
/// HALF_PIXEL/PYTORCH_HALF_PIXEL interpolate with the rounded nearest
/// modes — the form an ASYMMETRIC FLOOR interpolate computes the same
/// values for (ConvertToNearest's second gate).
pub(crate) fn is_equivalent_to_nearest_asymmetric_interpolate(
    ctx: &IrContext,
    op: OpId,
    attrs: &InterpAttrs,
) -> bool {
    // (:262-264)
    if attrs.mode != "NEAREST" {
        return false;
    }
    // (:266-275)
    let input_shape = ctx.value(ctx.op(op).operands[0]).ty.shape.raw().to_vec();
    let output_shape = ctx.value(ctx.op(op).results[0]).ty.shape.raw().to_vec();
    if input_shape.len() != 4 || output_shape.len() != 4 {
        return false;
    }
    if input_shape[3] * 2 != output_shape[3] || input_shape[2] * 2 != output_shape[2] {
        return false;
    }
    // (:277-282)
    if attrs.coord_mode != "HALF_PIXEL" && attrs.coord_mode != "PYTORCH_HALF_PIXEL" {
        return false;
    }
    // (:284-287)
    attrs.nearest_mode == "ROUND_PREFER_CEIL" || attrs.nearest_mode == "ROUND_PREFER_FLOOR"
}

/// extractFPVector over the ATTR arm (:86-105): the scales float list
/// (the Opaque form the lit grammar keeps).
fn extract_fp_attr(ctx: &IrContext, op: OpId, key: &str) -> Option<Vec<f64>> {
    match ctx.get_attr(op, key) {
        Some(Attribute::Opaque(t)) => {
            let inner = t.trim().strip_prefix('[')?.strip_suffix(']')?;
            let mut out = Vec::new();
            for e in inner.split(',') {
                out.push(e.trim().parse::<f64>().ok()?);
            }
            Some(out)
        }
        // the typed F64ArrayAttr form the parser produces
        Some(Attribute::FloatArray(v)) => Some(v.clone()),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// The conversion gates (convert_nearest_to_broadcast_or_strided_concat
// .cpp:30-55 + interpolate_utils.cpp:290-346)
// ---------------------------------------------------------------------------

/// shouldConvertToStrideConcat (:30-40): NEAREST, no antialias,
/// ASYMMETRIC coordinates, a 2- or 4-element axes attr, and both
/// spatial dims N-times the input. The C++ indexes Dims4D::Act::W/H
/// unconditionally — only a 4D tensor reaches a meaningful result
/// (a lower-rank shape reads out of bounds there; the reachable
/// behavior on such input is a decline).
fn should_convert_to_stride_concat(
    ctx: &IrContext,
    op: OpId,
    attrs: &InterpAttrs,
) -> Result<bool, String> {
    let axes_len = extract_int_attr(ctx, op, "axes_attr").map(|v| v.len());
    let valid_axes_attr_size = axes_len == Some(2) || axes_len == Some(4);
    let input_shape = ctx.value(ctx.op(op).operands[0]).ty.shape.raw().to_vec();
    let out_shape = ctx.value(ctx.op(op).results[0]).ty.shape.raw().to_vec();
    // The C++ indexes Dims4D::Act::W/H unconditionally — only a 4D
    // tensor reaches a defined result there (a lower-rank shape reads
    // out of bounds in the reference; the decline is the substrate's
    // defined analogue).
    if input_shape.len() != 4 || out_shape.len() != 4 {
        return Ok(false);
    }
    Ok(attrs.mode == "NEAREST"
        && !attrs.antialias
        && attrs.coord_mode == "ASYMMETRIC"
        && valid_axes_attr_size
        && out_shape[3] % input_shape[3] == 0
        && out_shape[2] % input_shape[2] == 0)
}

/// isBroadCastInterpolate (IE/utils/interpolate_utils.cpp:290-346):
/// zero pads, and every resized axis either keeps its size or has an
/// input dim of 1 (SIZES over the sizes attr, SCALES over the scales
/// attr — the operand-carried forms decline, isSizesAsParameter/
/// isScalesAsParameter's value==nullptr arm).
pub(crate) fn is_broadcast_interpolate(
    ctx: &IrContext,
    op: OpId,
    attrs: &InterpAttrs,
) -> Result<bool, String> {
    // (:294-302) — a null pad attr counts as all-zero
    let pad_value_is_null = |pad: &Option<Vec<i64>>| {
        pad.as_ref()
            .map(|p| p.iter().all(|&v| v == 0))
            .unwrap_or(true)
    };
    if !pad_value_is_null(&attrs.pads_begin) || !pad_value_is_null(&attrs.pads_end) {
        return Ok(false);
    }
    // (:308-310) — VPUX_THROW_UNLESS(succeeded(axes), "Cannot get axes
    // Attr")
    let Some(axes_values) = extract_int_attr(ctx, op, "axes_attr") else {
        return Err("Cannot get axes Attr".to_string());
    };
    let input_shape = ctx.value(ctx.op(op).operands[0]).ty.shape.raw().to_vec();
    if attrs.shape_calc_mode == "SIZES" {
        // (:313-315) — the reference re-checks `axes` here (its own
        // copy/paste); the sizes extraction is what can fail
        let Some(size_values) = extract_int_attr(ctx, op, "sizes_attr") else {
            return Err("Cannot get size Attr".to_string());
        };
        // (:316-318)
        if size_values.len() != axes_values.len() {
            return Err(format!(
                "Num of elements sizes tensor tensor: {} should be equal to number of indices in axes: {}",
                size_values.len(),
                axes_values.len()
            ));
        }
        // (:320-325)
        Ok(axes_values
            .iter()
            .zip(&size_values)
            .all(|(&axis, &out_dim_size)| {
                let in_dim_size = input_shape.get(axis as usize).copied().unwrap_or(0);
                in_dim_size == out_dim_size || (in_dim_size != out_dim_size && in_dim_size == 1)
            }))
    } else if attrs.shape_calc_mode == "SCALES" {
        // (:327-329) — isScalesAsParameter: the operand form declines
        // (the lit grammar's operandSegmentSizes [1, 0, 0, 0] leaves
        // the scales operand null → not a parameter)
        // (:330-335) — VPUX_THROW_UNLESS(succeeded(scales), ...)
        let Some(scales_values) = extract_fp_attr(ctx, op, "scales_attr") else {
            return Err("Cannot get scales Attr".to_string());
        };
        if scales_values.len() != axes_values.len() {
            return Err(format!(
                "Num of elements scales tensor tensor: {} should be equal to number of indices in axes: {}",
                scales_values.len(),
                axes_values.len()
            ));
        }
        // (:337-342)
        Ok(axes_values
            .iter()
            .zip(&scales_values)
            .all(|(&axis, &scale)| {
                let in_dim_size = input_shape.get(axis as usize).copied().unwrap_or(0);
                scale == 1.0 || (scale != 1.0 && in_dim_size == 1)
            }))
    } else {
        // (:345) — VPUX_THROW
        Err(format!(
            "Doesn't support shape_calculation_mode: {}",
            attrs.shape_calc_mode
        ))
    }
}

// ---------------------------------------------------------------------------
// The SEPtrs support check (IE/interfaces/se_op_models.hpp:53-190 —
// SEInterpolateOpModel::isSupported at the checkLayout=false /
// checkChannelAlignment=false / checkBatch=false overload)
// ---------------------------------------------------------------------------

/// VPU::isSupportedNCEInterpolateScales
/// (VPU/utils/nce_interpolate_utils.cpp:29-56): 4D only, N and C
/// untouched, integer scales only.
fn is_supported_nce_interpolate_scales(scales: &[f64]) -> bool {
    scales.len() == 4
        && scales
            .iter()
            .all(|&s| s == 1.0 || (s - s.floor()).abs() < f64::EPSILON)
}

/// VPU::getNCEInterpolateScales (VPU/utils/nce_interpolate_utils.cpp
/// :58-90): the per-dim out/in ratios (ALIGN_CORNERS re-ratios through
/// the -1 endpoints), None when the NCE scales are unsupported.
fn get_nce_interpolate_scales(
    input_shape: &[i64],
    output_shape: &[i64],
    coord_mode: &str,
) -> Result<Option<Vec<f64>>, String> {
    if input_shape.len() != output_shape.len() {
        return Err(format!(
            "Input and output should have the same rank. Got {len}D input, {len2}D output",
            len = input_shape.len(),
            len2 = output_shape.len()
        ));
    }
    let mut scales: Vec<f64> = input_shape
        .iter()
        .zip(output_shape.iter())
        .map(|(&i, &o)| o as f64 / i as f64)
        .collect();
    if coord_mode == "ALIGN_CORNERS" {
        for dim in 0..scales.len() {
            if scales[dim] != 1.0 {
                let new_in = if input_shape[dim] as f64 == 1.0 {
                    1.0
                } else {
                    (input_shape[dim] - 1) as f64
                };
                let new_out = if output_shape[dim] as f64 == 1.0 {
                    1.0
                } else {
                    (output_shape[dim] - 1) as f64
                };
                scales[dim] = new_out / new_in;
            }
        }
    }
    Ok(if is_supported_nce_interpolate_scales(&scales) {
        Some(scales)
    } else {
        None
    })
}

/// VPU::getNCEInterpolateKernelSize
/// (VPU/utils/nce_interpolate_utils.cpp:160-192): NEAREST is the 1x1
/// kernel; BILINEAR (LINEAR/LINEAR_ONNX) takes the scale pair (the
/// HALF_PIXEL forms round up on even scales).
fn get_nce_interpolate_kernel_size(scales: &[f64], mode: &str, coord_mode: &str) -> Vec<i64> {
    let mut scale_h = scales[2] as i64;
    let mut scale_w = scales[3] as i64;
    if mode == "NEAREST" {
        vec![1, 1]
    } else {
        match coord_mode {
            "HALF_PIXEL" | "PYTORCH_HALF_PIXEL" => {
                if scale_h % 2 == 0 {
                    scale_h += 1;
                }
                if scale_w % 2 == 0 {
                    scale_w += 1;
                }
                vec![scale_h, scale_w]
            }
            _ => vec![scale_h, scale_w],
        }
    }
}

/// SEInterpolateOpModel<IE::InterpolateOp>::isSupported
/// (se_op_models.hpp:53-190) at the three-false overload
/// shouldConvertInterpolateOp calls (:47-52).
pub(crate) fn se_interpolate_is_supported(
    ctx: &IrContext,
    op: OpId,
    attrs: &InterpAttrs,
    max_kernel_size: i64,
) -> bool {
    let input_ty = ctx.value(ctx.op(op).operands[0]).ty.clone();
    let output_ty = ctx.value(ctx.op(op).results[0]).ty.clone();
    let input_shape = input_ty.shape.raw().to_vec();
    let output_shape = output_ty.shape.raw().to_vec();
    // (:73-77) — dynamic shapes decline
    if input_ty.shape.is_dynamic() || output_ty.shape.is_dynamic() {
        return false;
    }
    // (:78-86) — VPU::NCEInvariant::VPU_DIMENSION_LIMIT = 8192
    const VPU_DIMENSION_LIMIT: i64 = 8192;
    if input_shape
        .iter()
        .chain(&output_shape)
        .any(|&d| d > VPU_DIMENSION_LIMIT)
    {
        return false;
    }
    // (:88-92) — antialias is not supported
    if attrs.antialias {
        return false;
    }
    // (:98-102) — the NCE scales gate (4D, N/C untouched, integer)
    let Ok(Some(scales)) =
        get_nce_interpolate_scales(&input_shape, &output_shape, &attrs.coord_mode)
    else {
        return false;
    };
    // (:104-127) — the <8-channel cost model: a small total spatial
    // size performs better on SHAVE (E#156089's 1320720 threshold for
    // NEAREST, E#228181's for bilinear), so the SE path declines
    if input_shape[1] < 8 {
        let total_spatial_size =
            input_shape[2] * input_shape[3] + output_shape[2] * output_shape[3];
        if attrs.mode == "NEAREST" {
            if total_spatial_size < 1320720 {
                return false;
            }
        } else {
            if total_spatial_size < (256 * 256) + (1024 * 1024) {
                return false;
            }
        }
    }
    // (:129-141) — the mode/coord restrictions
    if attrs.mode == "NEAREST" {
        if attrs.coord_mode == "ALIGN_CORNERS" {
            return false;
        }
    } else if attrs.mode == "LINEAR" || attrs.mode == "LINEAR_ONNX" {
        if attrs.coord_mode == "TF_HALF_PIXEL_FOR_NN" {
            return false;
        }
    } else {
        return false;
    }
    // (:143-153) — only interpolate ops without padding
    let has_non_zero_pads = |p: &Option<Vec<i64>>| {
        p.as_ref()
            .map(|v| v.iter().any(|&pad| pad != 0))
            .unwrap_or(false)
    };
    if has_non_zero_pads(&attrs.pads_begin) || has_non_zero_pads(&attrs.pads_end) {
        return false;
    }
    // (:155-167) — kernelSize must be in range [1:maxKernelSize]
    for kernel in get_nce_interpolate_kernel_size(&scales, &attrs.mode, &attrs.coord_mode) {
        if kernel > max_kernel_size || kernel <= 0 {
            return false;
        }
    }
    // checkLayout / checkChannelAlignment / checkBatch are false at
    // this overload — the remaining arms do not run
    true
}

/// shouldConvertInterpolateOp (:42-55): the SEPtrs-enabled decline,
/// else either converter's gate.
fn should_convert_interpolate_op(
    ctx: &IrContext,
    op: OpId,
    attrs: &InterpAttrs,
    is_se_ptrs_enabled: bool,
    max_kernel_size: i64,
) -> Result<bool, String> {
    if is_se_ptrs_enabled && se_interpolate_is_supported(ctx, op, attrs, max_kernel_size) {
        return Ok(false);
    }
    Ok(should_convert_to_stride_concat(ctx, op, attrs)?
        || is_broadcast_interpolate(ctx, op, attrs)?)
}

// ---------------------------------------------------------------------------
// The creation helpers
// ---------------------------------------------------------------------------

/// config::hasEnableSEPtrsOperations
/// (config/utils/config_option_utils.cpp:71) on the lit-substrate
/// form: the config.PipelineOptions op's option attr.
pub(crate) fn has_enable_se_ptrs_operations(ctx: &IrContext) -> bool {
    ctx.get_ops_by_name(ctx.module_block(), "config", "PipelineOptions")
        .into_iter()
        .any(|op| ctx.get_attr(op, "EnableSEPtrsOperations") == Some(&Attribute::Bool(true)))
}

/// config::getNPUConstraints(ctx).maxKernelSize — arch37xx's
/// DPU_MAX_KERNEL_SIZE = 11 (NPU3720/NPU4000), arch50xx's = 15
/// (NPU5010/NPU6010); the substrate's default platform is NPU4000.
pub(crate) fn max_kernel_size_for(platform: Option<&str>) -> i64 {
    match platform {
        Some("NPU5010") | Some("NPU6010") => 15,
        _ => 11,
    }
}

/// IE::SliceOp::create's inferred result type (the input's frame with
/// the slice sizes).
pub(crate) fn create_slice(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    input: ValueId,
    offsets: &[i64],
    sizes: &[i64],
) -> ValueId {
    let mut out_ty = rw.ctx.value(input).ty.clone();
    out_ty.shape = Shape(sizes.to_vec());
    let slice = rw.create_before(
        anchor,
        OpName::new("IE", "Slice"),
        vec![input],
        vec![out_ty],
    );
    rw.ctx.op_mut(slice).loc = Some(loc.to_string());
    rw.ctx.set_attr(
        slice,
        "static_offsets",
        Attribute::IntArray(offsets.to_vec()),
    );
    rw.ctx
        .set_attr(slice, "static_sizes", Attribute::IntArray(sizes.to_vec()));
    rw.ctx.op(slice).results[0]
}

/// IE::ConcatOp::create's ConcatAttr (concat.cpp:57-59): offset/stride
/// stay null at their 0/1 defaults (the struct print elides them), the
/// strided form carries both.
fn concat_per_axis_attr(axis: usize, offset: i64, stride: i64) -> Attribute {
    if offset == 0 && stride == 1 {
        return Attribute::Int {
            value: axis as i64,
            width: 64,
        };
    }
    let mut s = format!("#IE.Concat<axis = {axis} : i64");
    if offset != 0 {
        s.push_str(&format!(", offset = {offset} : i64"));
    }
    if stride != 1 {
        s.push_str(&format!(", stride = {stride} : i64"));
    }
    s.push('>');
    Attribute::Opaque(s)
}

/// IE::ConcatOp::create(rewriter, loc, inputs, axis[, offset, stride])
/// — the inferred result type (data_movement.cpp:231-303 — the first
/// input's frame, the axis dim grown to the operand sum) + the
/// per_axis attr.
pub(crate) fn create_concat(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    inputs: Vec<ValueId>,
    axis: usize,
    offset: i64,
    stride: i64,
) -> Result<ValueId, String> {
    let out_ty =
        crate::vpux::passes::convert_pad_to_concat::infer_concat_out_type(rw.ctx, &inputs, axis)?;
    let concat = rw.create_before(anchor, OpName::new("IE", "Concat"), inputs, vec![out_ty]);
    rw.ctx.op_mut(concat).loc = Some(loc.to_string());
    rw.ctx.set_attr(
        concat,
        "per_axis",
        concat_per_axis_attr(axis, offset, stride),
    );
    Ok(rw.ctx.op(concat).results[0])
}

/// IE::createPadding (IE/utils/interpolate_utils.cpp:56-97): the
/// boundary row slices + the plain concat that recovers the CEIL /
/// ROUND_PREFER offset windows.
#[allow(clippy::too_many_arguments)]
pub(crate) fn create_padding(
    rw: &mut PatternRewriter,
    interp_op: OpId,
    input: ValueId,
    axis: usize,
    forward_pad: i64,
    backpad: i64,
    loc_prefix: &str,
) -> Result<ValueId, String> {
    let input_shape = rw.ctx.value(input).ty.shape.raw().to_vec();
    let mut forward_offsets = vec![0i64; input_shape.len()];
    let mut back_offsets = vec![0i64; input_shape.len()];
    let mut forward_sizes = input_shape.clone();
    let mut back_sizes = input_shape.clone();

    // (:65-72)
    if forward_pad < 0 {
        forward_sizes[axis] += forward_pad;
        forward_offsets[axis] = -forward_pad;
    } else {
        forward_sizes[axis] = 1;
        forward_offsets[axis] = 0;
    }
    // (:74-75)
    back_offsets[axis] = input_shape[axis] - 1;
    back_sizes[axis] = 1;

    // (:76-84) — the two boundary slices
    let forward_sub_slice = create_slice(
        rw,
        interp_op,
        &take_op_loc(rw.ctx, interp_op, &format!("{loc_prefix}_forward_slice")),
        input,
        &forward_offsets,
        &forward_sizes,
    );
    let back_sub_slice = create_slice(
        rw,
        interp_op,
        &take_op_loc(rw.ctx, interp_op, &format!("{loc_prefix}_backward_slice")),
        input,
        &back_offsets,
        &back_sizes,
    );

    // (:86-95) — the slice assembly
    let mut sub_slices: Vec<ValueId> = Vec::new();
    if forward_pad == 0 {
        sub_slices.push(input);
    } else if forward_pad < 0 {
        sub_slices.push(forward_sub_slice);
    } else {
        for _ in 0..forward_pad {
            sub_slices.push(forward_sub_slice);
        }
        sub_slices.push(input);
    }
    if backpad != 0 {
        for _ in 0..backpad {
            sub_slices.push(back_sub_slice);
        }
    }
    // (:96-97) — IE::ConcatOp::create(subSlices, axis): the PLAIN form
    // (offset 0 / stride 1)
    create_concat(
        rw,
        interp_op,
        &take_op_loc(rw.ctx, interp_op, &format!("{loc_prefix}_pad_slice_concat")),
        sub_slices,
        axis,
        0,
        1,
    )
}

/// IE::createFQ (IE/utils/quantization.cpp:854-861): the output FQ
/// re-stamped over `input` — the same low/high consts and attrs, the
/// output type reshaped to the input's shape.
pub(crate) fn create_fq(
    rw: &mut PatternRewriter,
    anchor: OpId,
    input: ValueId,
    fq: OpId,
    loc: &str,
) -> Option<ValueId> {
    let fq_out_ty = rw.ctx.value(rw.ctx.op(fq).results[0]).ty.clone();
    let mut new_output_type = fq_out_ty;
    new_output_type.shape = rw.ctx.value(input).ty.shape.clone();
    // the operand snapshot (the rewriter mutates below)
    let od = rw.ctx.op(fq);
    if od.operands.len() < 5 {
        return None;
    }
    let operands = vec![
        input,
        od.operands[1],
        od.operands[2],
        od.operands[3],
        od.operands[4],
    ];
    let new_fq = rw.create_before(anchor, FAKE_QUANTIZE(), operands, vec![new_output_type]);
    rw.ctx.op_mut(new_fq).loc = Some(loc.to_string());
    for key in ["levels_or_low_fp_type", "auto_broadcast"] {
        if let Some(a) = rw.ctx.get_attr(fq, key).cloned() {
            rw.ctx.set_attr(new_fq, key, a);
        }
    }
    Some(rw.ctx.op(new_fq).results[0])
}

/// The out_shape const (:108-113): RankedTensorType::get({rank}, si64)
/// content cast to si32 — the si64 base window + the
/// #const.CastElemType<si32> transform the print carries.
fn create_out_shape_const(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    out_shape: &[i64],
) -> ValueId {
    let rank = out_shape.len() as i64;
    let res_ty = NdType::new(
        Shape(vec![rank]),
        DimsOrder::from_num_dims(1),
        ElemType::I32,
        MemoryKind::DDR,
    );
    let op = rw.create_before(
        anchor,
        OpName::new("const", "Declare"),
        vec![],
        vec![res_ty],
    );
    rw.ctx.op_mut(op).loc = Some(loc.to_string());
    // the MATERIALIZED si32 window (what a consumer reads) + the si64
    // base window the print shows (const_print_parts reads
    // lit_base_bytes at lit_base_type)
    let materialized: Vec<u8> = out_shape
        .iter()
        .flat_map(|&d| (d as i32).to_le_bytes())
        .collect();
    let base: Vec<u8> = out_shape.iter().flat_map(|&d| d.to_le_bytes()).collect();
    let shared: std::sync::Arc<[u8]> = materialized.into();
    rw.ctx
        .set_attr(op, "content", Attribute::Bytes(shared.clone()));
    rw.ctx
        .set_attr(op, "content_bytes", Attribute::Bytes(shared));
    rw.ctx
        .set_attr(op, "lit_base_bytes", Attribute::Bytes(base.into()));
    rw.ctx.set_attr(
        op,
        "lit_base_type",
        Attribute::Opaque(format!("tensor<{rank}xsi64>")),
    );
    rw.ctx.set_attr(
        op,
        "lit_transforms",
        Attribute::Opaque("[#const.CastElemType<si32>]".into()),
    );
    rw.ctx.op(op).results[0]
}

// ---------------------------------------------------------------------------
// The patterns
// ---------------------------------------------------------------------------

/// NearestToBroadcastConverter (:78-118).
struct NearestToBroadcastConverter {
    is_se_ptrs_enabled: bool,
    max_kernel_size: i64,
}

impl RewritePattern for NearestToBroadcastConverter {
    fn name(&self) -> &'static str {
        "ConvertNearestToBroadcastOrStridedConcatPass::NearestToBroadcastConverter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_nearest_to_broadcast_or_strided_concat.cpp:78-118"
    }
    fn benefit(&self) -> u32 {
        1 // getBenefitLevels(2)[0]
    }
    fn root_op(&self) -> Option<OpName> {
        Some(INTERPOLATE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != INTERPOLATE() {
            return Ok(false);
        }
        let Some(attrs) = InterpAttrs::parse(rw.ctx, op) else {
            return Ok(false);
        };
        // (:95-99)
        let should_convert = should_convert_interpolate_op(
            rw.ctx,
            op,
            &attrs,
            self.is_se_ptrs_enabled,
            self.max_kernel_size,
        )? && is_broadcast_interpolate(rw.ctx, op, &attrs)?;
        if !should_convert {
            return Ok(false);
        }
        // (:102) — the owned snapshots (the rewriter mutates below)
        let input = rw.ctx.op(op).operands[0];
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let out_shape = out_ty.shape.raw().to_vec();
        // (:104-106) — the second isBroadCastInterpolate check is
        // (:95)'s own redundancy; the gate already returned true
        // (:108-113) — the out_shape const
        let shape_const =
            create_out_shape_const(rw, op, &take_op_loc(rw.ctx, op, "out_shape"), &out_shape);
        // (:114-115) — replaceOpWithNewOp<IE::BroadcastOp>(origOp,
        // input, shapeConst, nullptr, NUMPY)
        let broadcast = rw.create_before(
            op,
            OpName::new("IE", "Broadcast"),
            vec![input, shape_const],
            vec![out_ty],
        );
        rw.ctx.op_mut(broadcast).loc = rw.ctx.op(op).loc.clone();
        rw.ctx.set_attr(
            broadcast,
            "mode",
            Attribute::Opaque("#IE.broadcast_type<NUMPY>".into()),
        );
        let res = rw.ctx.op(broadcast).results[0];
        rw.replace_op(op, &[res]);
        Ok(true)
    }
}

/// NearestToStridedConcatConverter (:122-236).
struct NearestToStridedConcatConverter {
    is_se_ptrs_enabled: bool,
    max_kernel_size: i64,
}

impl RewritePattern for NearestToStridedConcatConverter {
    fn name(&self) -> &'static str {
        "ConvertNearestToBroadcastOrStridedConcatPass::NearestToStridedConcatConverter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_nearest_to_broadcast_or_strided_concat.cpp:122-236"
    }
    fn benefit(&self) -> u32 {
        0 // getBenefitLevels(2)[1]
    }
    fn root_op(&self) -> Option<OpName> {
        Some(INTERPOLATE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != INTERPOLATE() {
            return Ok(false);
        }
        let Some(attrs) = InterpAttrs::parse(rw.ctx, op) else {
            return Ok(false);
        };
        // (:140-144)
        let should_convert = should_convert_interpolate_op(
            rw.ctx,
            op,
            &attrs,
            self.is_se_ptrs_enabled,
            self.max_kernel_size,
        )? && should_convert_to_stride_concat(rw.ctx, op, &attrs)?;
        if !should_convert {
            return Ok(false);
        }
        // (:146-149) — the owned snapshots
        let input = rw.ctx.op(op).operands[0];
        let output = rw.ctx.op(op).results[0];
        let input_shape = rw.ctx.value(input).ty.shape.raw().to_vec();
        let out_shape = rw.ctx.value(output).ty.shape.raw().to_vec();
        let nearest_mode = attrs.nearest_mode.clone();

        // (:151-163) — the spatial dims
        let out_shape_size = out_shape.len();
        let (output_w, output_h) = if out_shape_size == 2 {
            (out_shape[1], out_shape[0])
        } else if out_shape_size == 4 {
            (out_shape[3], out_shape[2])
        } else {
            return Err(format!("Wrong number of spatial dims: {out_shape_size}"));
        };

        // (:165-167) — VPUX_THROW_UNLESS: only N times upsampling
        // (the 4D gate already guaranteed it; the 2D arm's Dims4D
        // indexing above is the C++'s own precondition — the gate
        // declines below-4D inputs before this point is reachable)
        if input_shape.len() < 4 {
            return Err("Only N times upsampling is supported".to_string());
        }
        if output_w % input_shape[3] != 0 || output_h % input_shape[2] != 0 {
            return Err("Only N times upsampling is supported".to_string());
        }

        let scale_x = output_w / input_shape[3];
        let scale_y = output_h / input_shape[2];

        // (:172-175) — the FQ sandwich's endpoints
        let input_fq = rw
            .ctx
            .defining_op(input)
            .filter(|&o| rw.ctx.op(o).name == FAKE_QUANTIZE());
        let output_fq = rw
            .ctx
            .value(output)
            .uses
            .first()
            .map(|u| u.op)
            .filter(|&o| rw.ctx.op(o).name == FAKE_QUANTIZE());

        // (:177-189) — the width concat
        let width_slices: Vec<ValueId> = vec![input; scale_x as usize];
        let mut width_concat_op = if width_slices.len() != 1 {
            create_concat(
                rw,
                op,
                &take_op_loc(rw.ctx, op, "wslices_concat"),
                width_slices.clone(),
                3, // Dims4D::Act::W
                1,
                scale_x,
            )?
        } else {
            width_slices[0]
        };

        // (:191-195) — the FQ propagation over the width concat (the
        // inputFQ endpoint is the gate, the outputFQ the template)
        if let (Some(_), Some(out_fq)) = (input_fq, output_fq) {
            let fq_loc = take_op_loc(rw.ctx, out_fq, "fq_out");
            if let Some(fq_result) = create_fq(rw, op, width_concat_op, out_fq, &fq_loc) {
                width_concat_op = fq_result;
            }
        }

        // (:196-202) — the height concat
        let height_slices: Vec<ValueId> = vec![width_concat_op; scale_y as usize];
        let result_concat = if height_slices.len() != 1 {
            create_concat(
                rw,
                op,
                &take_op_loc(rw.ctx, op, "hslices_concat"),
                height_slices,
                2, // Dims4D::Act::H
                1,
                scale_y,
            )?
        } else {
            width_concat_op
        };

        // (:204-223) — the nearest-mode offset windows
        let (mut pad_w, mut pad_h) = (0i64, 0i64);
        if nearest_mode == "CEIL" {
            pad_w = scale_x - 1;
            pad_h = scale_y - 1;
        }
        if nearest_mode == "ROUND_PREFER_CEIL" || nearest_mode == "ROUND_PREFER_FLOOR" {
            if scale_x % 2 == 0 && nearest_mode == "ROUND_PREFER_FLOOR" {
                pad_w = scale_x / 2 - 1;
            } else {
                pad_w = scale_x / 2;
            }
            if scale_y % 2 == 0 && nearest_mode == "ROUND_PREFER_FLOOR" {
                pad_h = scale_y / 2 - 1;
            } else {
                pad_h = scale_y / 2;
            }
        }
        let need_padding_w = pad_w != 0;
        let need_padding_h = pad_h != 0;

        // (:227-232) — the padding recovery
        let tensor_padded_width = if need_padding_w {
            create_padding(rw, op, result_concat, 3, -pad_w, pad_w, "width")?
        } else {
            result_concat
        };
        let tensor_padded = if need_padding_h {
            create_padding(rw, op, tensor_padded_width, 2, -pad_h, pad_h, "height")?
        } else {
            tensor_padded_width
        };

        // (:234)
        rw.replace_op(op, &[tensor_padded]);
        Ok(true)
    }
}

pub struct ConvertNearestToBroadcastOrStridedConcatPass;

impl Pass for ConvertNearestToBroadcastOrStridedConcatPass {
    fn name(&self) -> &'static str {
        "IE.convert-nearest-to-broadcast-or-strided-concat"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_nearest_to_broadcast_or_strided_concat.cpp:61-265 + pipelines.cpp:384"
    }
    fn run(&mut self, module: &mut IrContext, ctx: &PassContext) -> Result<(), PassError> {
        // (:247) — config::hasEnableSEPtrsOperations(moduleOp)
        let is_se_ptrs_enabled = has_enable_se_ptrs_operations(module);
        let max_kernel_size = max_kernel_size_for(ctx.platform);
        for body in func_bodies(module) {
            // (:249-252) — the benefit levels order the two converters
            let mut set = PatternSet::new();
            set.add(Box::new(NearestToBroadcastConverter {
                is_se_ptrs_enabled,
                max_kernel_size,
            }));
            set.add(Box::new(NearestToStridedConcatConverter {
                is_se_ptrs_enabled,
                max_kernel_size,
            }));
            // (:254) — walkAndApplyPatterns (the walk driver: each op
            // once, no fold, no DCE)
            walk_and_apply_patterns(module, body, set).map_err(|e| PassError {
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
    use crate::vpux::ir::types::ElemType;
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
    /// walk driver erases the replaced Interpolate, and an unused tail
    /// stays (no DCE on this driver), but the return keeps the chain
    /// observable regardless.
    fn ret(ctx: &mut IrContext, value: ValueId, body: BlockId) -> OpId {
        let mut b = OpBuilder::new(ctx);
        b.create(OpName::new("func", "return"), vec![value], vec![], body)
    }

    fn interp_attr(mode: &str, coord: &str, nearest: &str, calc: &str) -> String {
        format!(
            "#IE.Interpolate<antialias = false, coord_mode = <{coord}>, \
             cube_coeff = -7.500000e-01 : f64, mode = <{mode}>, \
             nearest_mode = <{nearest}>, pads_begin = [0, 0, 0, 0], \
             pads_end = [0, 0, 0, 0], shape_calc_mode = <{calc}>>"
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn interpolate(
        ctx: &mut IrContext,
        in_v: ValueId,
        out_t: NdType,
        attr: &str,
        axes: Vec<i64>,
        scales: Vec<f64>,
        sizes: Vec<i64>,
        body: BlockId,
    ) -> OpId {
        let op = build(ctx, INTERPOLATE(), vec![in_v], out_t, body);
        ctx.set_attr(op, "attr", Attribute::Opaque(attr.into()));
        ctx.set_attr(op, "axes_attr", Attribute::IntArray(axes));
        ctx.set_attr(
            op,
            "operandSegmentSizes",
            Attribute::IntArray(vec![1, 0, 0, 0]),
        );
        let scales_text = scales
            .iter()
            .map(|s| format!("{s:e}"))
            .collect::<Vec<_>>()
            .join(", ");
        ctx.set_attr(
            op,
            "scales_attr",
            Attribute::Opaque(format!("[{scales_text}]")),
        );
        ctx.set_attr(op, "sizes_attr", Attribute::IntArray(sizes));
        ctx.op_mut(op).loc = Some("loc".into());
        op
    }

    fn fq_consts(ctx: &mut IrContext, body: BlockId) -> (ValueId, ValueId) {
        let mk = |ctx: &mut IrContext, v: f32| {
            let c = build(
                ctx,
                OpName::new("const", "Declare"),
                vec![],
                ty(vec![1, 1, 1, 1], ElemType::F16),
                body,
            );
            let bytes = crate::vpux::lit::mlir::f64_to_elem_bytes(v as f64, ElemType::F16)
                .unwrap_or_default();
            let shared: std::sync::Arc<[u8]> = bytes.into();
            ctx.set_attr(c, "content", Attribute::Bytes(shared.clone()));
            ctx.set_attr(c, "content_bytes", Attribute::Bytes(shared));
            ctx.op(c).results[0]
        };
        (mk(ctx, 0.0), mk(ctx, 1.0))
    }

    fn fake_quantize(
        ctx: &mut IrContext,
        input: ValueId,
        out_t: NdType,
        lo: ValueId,
        hi: ValueId,
        body: BlockId,
    ) -> OpId {
        let fq = build(
            ctx,
            FAKE_QUANTIZE(),
            vec![input, lo, hi, lo, hi],
            out_t,
            body,
        );
        ctx.set_attr(
            fq,
            "auto_broadcast",
            Attribute::Opaque("#IE.auto_broadcast_type<NUMPY>".into()),
        );
        ctx.set_attr(
            fq,
            "levels_or_low_fp_type",
            Attribute::Int {
                value: 256,
                width: 64,
            },
        );
        ctx.op_mut(fq).loc = Some("fq_loc".into());
        fq
    }

    fn per_axis(op: &IrContext, o: OpId) -> Option<String> {
        match op.get_attr(o, "per_axis") {
            Some(Attribute::Int { value, .. }) => Some(format!("#IE.Concat<axis = {value} : i64>")),
            Some(Attribute::Opaque(s)) => Some(s.clone()),
            _ => None,
        }
    }

    /// The ConvertNearestToStridedConcat_HW lit shape: 2x FLOOR — the
    /// W-axis strided concat under the H-axis strided concat, no
    /// slices (FLOOR pads nothing), the return rewired.
    #[test]
    fn test_hw_strided_concat_chain() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let in_v = arg(&mut ctx, ty(vec![1, 128, 6, 10], ElemType::F32), body);
        let interp = interpolate(
            &mut ctx,
            in_v,
            ty(vec![1, 128, 12, 20], ElemType::F32),
            &interp_attr("NEAREST", "ASYMMETRIC", "FLOOR", "SIZES"),
            vec![2, 3],
            vec![2.0, 2.0],
            vec![12, 20],
            body,
        );
        let interp_result = ctx.op(interp).results[0];
        ret(&mut ctx, interp_result, body);
        let mut pass = ConvertNearestToBroadcastOrStridedConcatPass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();

        let ops = ctx.walk_block(body);
        assert!(ops.iter().all(|&o| ctx.op(o).name != INTERPOLATE()));
        let concats: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "Concat"))
            .collect();
        assert_eq!(concats.len(), 2);
        // the W concat precedes the H concat; the H concat consumes it
        let (w, h) = (concats[0], concats[1]);
        assert_eq!(
            per_axis(&ctx, w),
            Some("#IE.Concat<axis = 3 : i64, offset = 1 : i64, stride = 2 : i64>".into())
        );
        assert_eq!(
            per_axis(&ctx, h),
            Some("#IE.Concat<axis = 2 : i64, offset = 1 : i64, stride = 2 : i64>".into())
        );
        assert_eq!(ctx.op(w).operands, vec![in_v, in_v]);
        assert_eq!(ctx.op(h).operands, vec![ctx.op(w).results[0]; 2]);
        assert_eq!(
            ctx.value(ctx.op(w).results[0]).ty.shape.raw(),
            &[1, 128, 6, 20]
        );
        assert_eq!(
            ctx.value(ctx.op(h).results[0]).ty.shape.raw(),
            &[1, 128, 12, 20]
        );
        // the locs: wslices_concat / hslices_concat off the interp loc
        assert_eq!(ctx.op(w).loc.as_deref(), Some("loc.wslices_concat"));
        assert_eq!(ctx.op(h).loc.as_deref(), Some("loc.hslices_concat"));
        // the return reads the H concat
        let ret_op = ops
            .iter()
            .find(|&&o| ctx.op(o).name == OpName::new("func", "return"))
            .unwrap();
        assert_eq!(ctx.op(*ret_op).operands[0], ctx.op(h).results[0]);
    }

    /// The CeilMode lit shape: scaleX/scaleY 2 with CEIL — both
    /// paddings, the boundary slices and the plain pad concats.
    #[test]
    fn test_ceil_mode_padding() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let in_v = arg(&mut ctx, ty(vec![1, 2, 4, 4], ElemType::F16), body);
        let interp = interpolate(
            &mut ctx,
            in_v,
            ty(vec![1, 2, 8, 8], ElemType::F16),
            &interp_attr("NEAREST", "ASYMMETRIC", "CEIL", "SIZES"),
            vec![2, 3],
            vec![1.5, 1.5],
            vec![8, 8],
            body,
        );
        let interp_result = ctx.op(interp).results[0];
        ret(&mut ctx, interp_result, body);
        let mut pass = ConvertNearestToBroadcastOrStridedConcatPass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();

        let ops = ctx.walk_block(body);
        let slices: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "Slice"))
            .collect();
        let concats: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "Concat"))
            .collect();
        assert_eq!(slices.len(), 4);
        assert_eq!(concats.len(), 4); // wslices, hslices, width pad, height pad
                                      // the width pad concat: [forward_slice(1..7), backward_slice(7..8)]
                                      // over the hslices result
        let pad_w = concats[2];
        assert_eq!(
            per_axis(&ctx, pad_w),
            Some("#IE.Concat<axis = 3 : i64>".into())
        );
        assert_eq!(ctx.op(pad_w).operands.len(), 2);
        let offs = |o: OpId| {
            ctx.get_attr(o, "static_offsets")
                .and_then(|a| a.as_int_array().map(|v| v.to_vec()))
                .unwrap()
        };
        let sizes = |o: OpId| {
            ctx.get_attr(o, "static_sizes")
                .and_then(|a| a.as_int_array().map(|v| v.to_vec()))
                .unwrap()
        };
        assert_eq!(offs(slices[0]), vec![0, 0, 0, 1]);
        assert_eq!(sizes(slices[0]), vec![1, 2, 8, 7]);
        assert_eq!(offs(slices[1]), vec![0, 0, 0, 7]);
        assert_eq!(sizes(slices[1]), vec![1, 2, 8, 1]);
        // the height pad concat over the width pad result
        let pad_h = concats[3];
        assert_eq!(
            per_axis(&ctx, pad_h),
            Some("#IE.Concat<axis = 2 : i64>".into())
        );
        assert_eq!(ctx.op(pad_h).operands.len(), 2);
        assert_eq!(ctx.op(pad_h).operands[0], ctx.op(slices[2]).results[0]);
        assert_eq!(offs(slices[2]), vec![0, 0, 1, 0]);
        assert_eq!(sizes(slices[2]), vec![1, 2, 7, 8]);
        assert_eq!(offs(slices[3]), vec![0, 0, 7, 0]);
        assert_eq!(sizes(slices[3]), vec![1, 2, 1, 8]);
        // the locs carry the pass's suffixes
        assert_eq!(
            ctx.op(slices[0]).loc.as_deref(),
            Some("loc.width_forward_slice")
        );
        assert_eq!(
            ctx.op(pad_w).loc.as_deref(),
            Some("loc.width_pad_slice_concat")
        );
        assert_eq!(
            ctx.op(pad_h).loc.as_deref(),
            Some("loc.height_pad_slice_concat")
        );
        // the final shape: the fully padded 1x2x8x8
        let ret_op = ops
            .iter()
            .find(|&&o| ctx.op(o).name == OpName::new("func", "return"))
            .unwrap();
        assert_eq!(
            ctx.value(ctx.op(*ret_op).operands[0]).ty.shape.raw(),
            &[1, 2, 8, 8]
        );
    }

    /// The NearestToBroadCastConverterWithSIZESMode lit shape: the
    /// broadcast converter wins (benefit 1) — the out_shape const +
    /// the NUMPY broadcast.
    #[test]
    fn test_broadcast_converter() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let in_v = arg(&mut ctx, ty(vec![1, 96, 1, 1], ElemType::F32), body);
        let interp = interpolate(
            &mut ctx,
            in_v,
            ty(vec![1, 96, 33, 33], ElemType::F32),
            &interp_attr("NEAREST", "ASYMMETRIC", "ROUND_PREFER_FLOOR", "SIZES"),
            vec![2, 3],
            vec![33.0, 33.0],
            vec![33, 33],
            body,
        );
        let interp_result = ctx.op(interp).results[0];
        ret(&mut ctx, interp_result, body);
        let mut pass = ConvertNearestToBroadcastOrStridedConcatPass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();

        let ops = ctx.walk_block(body);
        assert!(ops.iter().all(|&o| ctx.op(o).name != INTERPOLATE()));
        assert!(
            ops.iter()
                .all(|&o| ctx.op(o).name != OpName::new("IE", "Concat")),
            "the broadcast converter must win over the strided one"
        );
        let consts: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == OpName::new("const", "Declare"))
            .collect();
        assert_eq!(consts.len(), 1);
        // the const's print metadata: the si64 base + the si32 cast
        assert_eq!(
            ctx.get_attr(consts[0], "lit_base_type"),
            Some(&Attribute::Opaque("tensor<4xsi64>".into()))
        );
        assert_eq!(
            ctx.get_attr(consts[0], "lit_transforms"),
            Some(&Attribute::Opaque("[#const.CastElemType<si32>]".into()))
        );
        assert_eq!(ctx.value(ctx.op(consts[0]).results[0]).ty.shape.raw(), &[4]);
        assert_eq!(ctx.op(consts[0]).loc.as_deref(), Some("loc.out_shape"));
        // the broadcast: [input, shape_const] + NUMPY + the original
        // output type
        let bcast = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name == OpName::new("IE", "Broadcast"))
            .unwrap();
        assert_eq!(
            ctx.op(bcast).operands,
            vec![in_v, ctx.op(consts[0]).results[0]]
        );
        assert_eq!(
            ctx.get_attr(bcast, "mode"),
            Some(&Attribute::Opaque("#IE.broadcast_type<NUMPY>".into()))
        );
        assert_eq!(
            ctx.value(ctx.op(bcast).results[0]).ty.shape.raw(),
            &[1, 96, 33, 33]
        );
    }

    /// The ConvertNearestToStridedConcatFQPropagation lit shape: the
    /// width concat is wrapped in a copy of the output FQ.
    #[test]
    fn test_fq_propagation() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let (lo, hi) = fq_consts(&mut ctx, body);
        let raw = arg(&mut ctx, ty(vec![1, 128, 6, 10], ElemType::F16), body);
        let in_fq = fake_quantize(
            &mut ctx,
            raw,
            ty(vec![1, 128, 6, 10], ElemType::F16),
            lo,
            hi,
            body,
        );
        let in_v = ctx.op(in_fq).results[0];
        let interp = interpolate(
            &mut ctx,
            in_v,
            ty(vec![1, 128, 12, 20], ElemType::F16),
            &interp_attr("NEAREST", "ASYMMETRIC", "FLOOR", "SCALES"),
            vec![2, 3],
            vec![0.05, 0.02],
            vec![12, 20],
            body,
        );
        let interp_result = ctx.op(interp).results[0];
        let out_fq = fake_quantize(
            &mut ctx,
            interp_result,
            ty(vec![1, 128, 12, 20], ElemType::F16),
            lo,
            hi,
            body,
        );
        let out_fq_result = ctx.op(out_fq).results[0];
        ret(&mut ctx, out_fq_result, body);
        let mut pass = ConvertNearestToBroadcastOrStridedConcatPass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();

        let ops = ctx.walk_block(body);
        let fqs: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == FAKE_QUANTIZE())
            .collect();
        // input FQ, the width-concat wrap, the output FQ (the arg's
        // FakeQuantize producer was replaced by a plain source op in
        // `arg`... it still exists below — the source op is a
        // FakeQuantize with no operands)
        assert_eq!(fqs.len(), 4);
        // the wrap FQ: input = the W concat, output type reshaped
        let w_concat = ops
            .iter()
            .copied()
            .find(|&o| {
                ctx.op(o).name == OpName::new("IE", "Concat")
                    && per_axis(&ctx, o)
                        .as_deref()
                        .map(|s| s.contains("axis = 3"))
                        .unwrap_or(false)
            })
            .unwrap();
        let wrap = ops
            .iter()
            .copied()
            .find(|&o| {
                ctx.op(o).name == FAKE_QUANTIZE()
                    && ctx.op(o).operands.first() == ctx.op(w_concat).results.first()
            })
            .expect("the width concat is FQ-wrapped");
        assert_eq!(
            ctx.value(ctx.op(wrap).results[0]).ty.shape.raw(),
            &[1, 128, 6, 20]
        );
        assert_eq!(ctx.op(wrap).loc.as_deref(), Some("fq_loc.fq_out"));
        assert_eq!(
            ctx.get_attr(wrap, "levels_or_low_fp_type"),
            Some(&Attribute::Int {
                value: 256,
                width: 64
            })
        );
        // the H concat consumes the wrap, and the original output FQ
        // consumes the H concat
        let h_concat = ops
            .iter()
            .copied()
            .find(|&o| {
                ctx.op(o).name == OpName::new("IE", "Concat")
                    && per_axis(&ctx, o)
                        .as_deref()
                        .map(|s| s.contains("axis = 2"))
                        .unwrap_or(false)
            })
            .unwrap();
        assert_eq!(ctx.op(h_concat).operands, vec![ctx.op(wrap).results[0]; 2]);
        assert_eq!(ctx.op(out_fq).operands[0], ctx.op(h_concat).results[0]);
    }

    /// The declines: a non-N-times upsampling keeps the Interpolate;
    /// a LINEAR mode keeps it; SEPtrs-enabled support keeps it (the
    /// large-spatial <8-channel case).
    #[test]
    fn test_declines() {
        // non-N-times: 513 is not a multiple of 103
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let in_v = arg(&mut ctx, ty(vec![1, 32, 103, 103], ElemType::F32), body);
        let interp = interpolate(
            &mut ctx,
            in_v,
            ty(vec![1, 32, 513, 513], ElemType::F32),
            &interp_attr("NEAREST", "ASYMMETRIC", "FLOOR", "SIZES"),
            vec![0, 1, 2, 3],
            vec![1.0, 1.0, 4.98, 4.98],
            vec![1, 32, 513, 513],
            body,
        );
        let interp_result = ctx.op(interp).results[0];
        ret(&mut ctx, interp_result, body);
        let mut pass = ConvertNearestToBroadcastOrStridedConcatPass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();
        assert!(ctx.walk_block(body).iter().any(|&o| o == interp));

        // LINEAR mode: neither converter's business
        let mut ctx2 = IrContext::default();
        let body2 = func_body(&mut ctx2);
        let in_v2 = arg(&mut ctx2, ty(vec![1, 128, 6, 10], ElemType::F32), body2);
        let interp2 = interpolate(
            &mut ctx2,
            in_v2,
            ty(vec![1, 128, 12, 20], ElemType::F32),
            &interp_attr("LINEAR", "ASYMMETRIC", "FLOOR", "SIZES"),
            vec![2, 3],
            vec![2.0, 2.0],
            vec![12, 20],
            body2,
        );
        let interp2_result = ctx2.op(interp2).results[0];
        ret(&mut ctx2, interp2_result, body2);
        let mut pass = ConvertNearestToBroadcastOrStridedConcatPass;
        pass.run(&mut ctx2, &PassContext::default()).unwrap();
        assert!(ctx2.walk_block(body2).iter().any(|&o| o == interp2));

        // SEPtrs enabled + supported (the large-spatial <8-channel
        // case): the interpolate declines and survives
        let mut ctx3 = IrContext::default();
        let body3 = func_body(&mut ctx3);
        {
            let mb = ctx3.module_block();
            let mut b = OpBuilder::new(&mut ctx3);
            let c = b.create(OpName::new("config", "PipelineOptions"), vec![], vec![], mb);
            ctx3.set_attr(c, "EnableSEPtrsOperations", Attribute::Bool(true));
        }
        let in_v3 = arg(&mut ctx3, ty(vec![1, 3, 736, 1280], ElemType::F32), body3);
        let interp3 = interpolate(
            &mut ctx3,
            in_v3,
            ty(vec![1, 3, 1472, 2560], ElemType::F32),
            &interp_attr("NEAREST", "ASYMMETRIC", "FLOOR", "SIZES"),
            vec![2, 3],
            vec![2.0, 2.0],
            vec![1472, 2560],
            body3,
        );
        let interp3_result = ctx3.op(interp3).results[0];
        ret(&mut ctx3, interp3_result, body3);
        let mut pass = ConvertNearestToBroadcastOrStridedConcatPass;
        pass.run(&mut ctx3, &PassContext::default()).unwrap();
        assert!(
            ctx3.walk_block(body3).iter().any(|&o| o == interp3),
            "the SEPtrs-supported interpolate must survive"
        );

        // SEPtrs enabled + the small-spatial <8-channel case: the SE
        // path declines, the strided concat proceeds
        let mut ctx4 = IrContext::default();
        let body4 = func_body(&mut ctx4);
        {
            let mb = ctx4.module_block();
            let mut b = OpBuilder::new(&mut ctx4);
            let c = b.create(OpName::new("config", "PipelineOptions"), vec![], vec![], mb);
            ctx4.set_attr(c, "EnableSEPtrsOperations", Attribute::Bool(true));
        }
        let in_v4 = arg(&mut ctx4, ty(vec![1, 4, 160, 160], ElemType::F32), body4);
        let interp4 = interpolate(
            &mut ctx4,
            in_v4,
            ty(vec![1, 4, 640, 640], ElemType::F32),
            &interp_attr("NEAREST", "ASYMMETRIC", "FLOOR", "SIZES"),
            vec![2, 3],
            vec![4.0, 4.0],
            vec![640, 640],
            body4,
        );
        let interp4_result = ctx4.op(interp4).results[0];
        ret(&mut ctx4, interp4_result, body4);
        let mut pass = ConvertNearestToBroadcastOrStridedConcatPass;
        pass.run(&mut ctx4, &PassContext::default()).unwrap();
        assert!(
            !ctx4.walk_block(body4).iter().any(|&o| o == interp4),
            "the small-spatial SEPtrs case still converts"
        );
    }
}
