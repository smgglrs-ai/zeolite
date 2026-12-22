//! `IE::createConvertGroupConvToConvPass` — dialect/IE/transforms/
//! passes/convert_groupconv_to_conv.cpp (733 l), 1:1.
//!
//! STATUS (round 3, session end): DRAFT — TRANSLATED BUT NOT YET
//! REGISTERED (mod.rs), NOT WIRED (the :393 + buildConvertToEfficient
//! Ops slots both still gap markers), and NOT LIT-ARBITRATED (the
//! ported convert_groupconv_to_conv.mlir sits in tests/lit/data/
//! convert-groupconv-to-conv/ with an empty bootstrap table). The
//! three patterns are transcribed (the Multiply converter, the
//! SingleConv const-transform arm with the FQ pad consts, the
//! MultiConv slice arm) with the canConvertGroupConvToConv gate
//! (incl. the NCEDepthConv support surface + the HandleLargePads
//! projection); the unit tests cover the plain SingleConv, the DW
//! decline, and the MultiConv fallback. REMAINING WORK: register in
//! mod.rs, run the lit bootstrap (the FQ + AffineReshape composition
//! cases may need the ContentAttr compose machinery the canonicalizer
//! carries — try_swap_subview_before_affine_reshape), record Findings
//! where the AR-wrapped transform composition diverges (never weaken
//! a CHECK), wire BOTH pinned slots (:393 + the earlier
//! IE.convert-groupconv-to-conv site), bump the wave4 pin +2, full
//! suite + blob + fmt, commit.
//!
//! The pipeline position: TWO sites — the AdjustForVU member
//! (pipelines.cpp:393, after ConvertGroupTransposedConvToTransposed
//! Conv :392) and the buildConvertToEfficientOps member (pipelines
//! .cpp:474-500, the `IE.convert-groupconv-to-conv` gap marker's own
//! slot). ONE Pass impl is pushed at both (the reference runs the
//! same pass twice — the CanonicalizerPass precedent).
//!
//! THREE benefit-ordered patterns (safeRunOnFunc :704-720:
//! benefitHigh / benefitMid / benefitLow):
//!  - DepthwiseConvSinglePixelInputToMultiplyConverter (:90-215): the
//!    depthwise 1x1-spatial + padded-kernel form becomes Tile +
//!    per-position weight slices + the per-axis weights Concat + a
//!    Reshape + an IE.Multiply.
//!  - GroupConvToSingleConvConverter (:218-432): the per-group
//!    weights windows on the weights const's ContentAttr
//!    (transform().subview().padWithZero() — the #const.SubView +
//!    #const.PadWithZero transform chains; the FQ arm's separate
//!    zero-pad consts + per-axis Concats carrying the quantized
//!    padValue from getZeroPoint's getQuantizedType), the OC-axis
//!    weights Concat, the FQ re-stamp (the per-axis IC-quant params
//!    reshaped to the OC axis), and the IE.Convolution.
//!  - GroupConvToMultiConvConverter (:435-533): the non-const /
//!    big-filter fallback — the per-group input/weights/bias slices
//!    + per-group IE.Convolutions + the C-axis Concat.
//!
//! The conversion gate IE::canConvertGroupConvToConv (IE/utils/
//! convolution_utils.cpp:123-188, the isAttrCheckEnabled=false /
//! checkHandleLargePads=true overload): the 4D + non-dilated gates,
//! the depthwise NCEDepthConvolution support surface (the direct
//! support check + the HandleLargePads projection — VPU::NCEDepth
//! ConvolutionOp::isSupported at the two-false overload +
//! NCEInvariant's alignment/isAttrsSupported checks).
//!
//! The driver: mlir::walkAndApplyPatterns — the walk driver, the
//! substrate's drivers::walk_and_apply_patterns.

use crate::vpux::dialect::ie::{take_op_loc};
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers::walk_and_apply_patterns;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::split_fake_quant::get_scales_and_zero_points;
use crate::vpux::passes::{Pass, PassContext, PassError};

const GROUP_CONVOLUTION: fn() -> OpName = || OpName::new("IE", "GroupConvolution");

/// int-array attr read.
fn int_array(ctx: &IrContext, op: OpId, key: &str) -> Option<Vec<i64>> {
    ctx.get_attr(op, key)
        .and_then(|a| a.as_int_array().map(|v| v.to_vec()))
}

/// Dims4D::Filter — [OC, IC, KY, KX].
const FILTER_OC: usize = 0;
const FILTER_IC: usize = 1;

/// VPU::NCEInvariant::getAlignment (nce_invariant.cpp:135-138).
fn nce_alignment(elem: ElemType) -> i64 {
    (128 / i64::from(elem.bit_width())).max(16)
}

/// VPU::NCEInvariant::verifyPads (nce_invariant.cpp:40-60).
fn verify_pads(ky: i64, kx: i64, top: i64, bottom: i64, left: i64, right: i64) -> bool {
    (0..=ky / 2).contains(&top)
        && (0..=ky / 2).contains(&bottom)
        && (0..=kx / 2).contains(&left)
        && (0..=kx / 2).contains(&right)
}

/// VPU::NCEInvariant::isAttrsSupported (nce_invariant.cpp:82-109) at
/// maxKernelSize 11 (the NPU4000 pin).
fn nce_is_attrs_supported(
    ky: i64,
    kx: i64,
    sy: i64,
    sx: i64,
    top: i64,
    bottom: i64,
    left: i64,
    right: i64,
) -> bool {
    const MAX_KERNEL: i64 = 11;
    if ky > MAX_KERNEL || ky <= 0 || kx > MAX_KERNEL || kx <= 0 {
        return false;
    }
    const NCE_MAX_STRIDE_SIZE: i64 = 8;
    !(sy > NCE_MAX_STRIDE_SIZE || sy <= 0 || sx > NCE_MAX_STRIDE_SIZE || sx <= 0)
        && verify_pads(ky, kx, top, bottom, left, right)
}

/// VPU::NCEInvariant::isInputActTypeSupported /
/// isOutputActTypeSupported (nce_invariant.cpp:146-233) at the
/// alignment arms: the C dim aligned to the elem alignment (the
/// NCHW channel-major form takes 1 — the layout arm this overload
/// never runs; the substrate's tensors are the NCHW-frame types).
fn is_aligned_act_type(shape: &[i64], alignment: i64) -> bool {
    shape.len() == 4 && (shape[1] % alignment == 0 || shape[1] == 1)
}

/// canBecomeNCEDepthConvAfterHandleLargePads
/// (IE/utils/convolution_utils.cpp:30-91): the 1x1-kernel and
/// single-pixel declines, the large-padding projection (pads reduced
/// to kernel/2), and the NCE support surface on the reduced pads.
fn can_become_nce_depth_conv_after_handle_large_pads(
    ctx: &IrContext,
    op: OpId,
    filter_shape: &[i64],
    input_shape: &[i64],
) -> bool {
    let (ky, kx) = (filter_shape[2], filter_shape[3]);
    let pads_begin = int_array(ctx, op, "pads_begin").unwrap_or_default();
    let pads_end = int_array(ctx, op, "pads_end").unwrap_or_default();
    if pads_begin.len() < 2 || pads_end.len() < 2 {
        return false;
    }
    let (top, left) = (pads_begin[0], pads_begin[1]);
    let (bottom, right) = (pads_end[0], pads_end[1]);
    // the weights const through the FQ chain
    let filter = ctx.op(op).operands[1];
    let weights_const = {
        let def = ctx.defining_op(filter);
        def.and_then(|d| {
            if ctx.op(d).name == OpName::new("IE", "FakeQuantize") {
                ctx.defining_op(ctx.op(d).operands[0])
            } else {
                Some(d)
            }
        })
        .filter(|&d| ctx.op(d).name == OpName::new("const", "Declare"))
    };
    // (:43-47) — the 1x1 kernel: HandleLargePads reduces all padding
    if ky == 1 && kx == 1 && weights_const.is_some() {
        return false;
    }
    // (:49-53) — no large padding: nothing to project
    if !(top > ky / 2 || bottom > ky / 2 || left > kx / 2 || right > kx / 2) {
        return false;
    }
    // (:55-61) — the single-pixel form: the Multiply converter is
    // better
    if input_shape[2] == 1 && input_shape[3] == 1 {
        return false;
    }
    // (:63-76) — the reduced pads projection
    let (rt, rb, rl, rr) = (
        top.min(ky / 2),
        bottom.min(ky / 2),
        left.min(kx / 2),
        right.min(kx / 2),
    );
    let strides = int_array(ctx, op, "strides").unwrap_or_default();
    if strides.len() < 2 {
        return false;
    }
    if !nce_is_attrs_supported(ky, kx, strides[0], strides[1], rt, rb, rl, rr) {
        return false;
    }
    // (:78-85) — the channel alignment on the reduced form
    let input_ty = ctx.value(ctx.op(op).operands[0]).ty.clone();
    let output_ty = ctx.value(ctx.op(op).results[0]).ty.clone();
    let input_alignment = nce_alignment(input_ty.elem_type);
    let output_alignment = nce_alignment(output_ty.elem_type);
    is_aligned_act_type(input_ty.shape.raw(), input_alignment)
        && is_aligned_act_type(output_ty.shape.raw(), output_alignment)
}

/// VPU::NCEDepthConvolutionOp::isSupported
/// (VPU/IR/ops/nce_depth_convolution.cpp:121-160) at the
/// checkLayout=false / checkChannelAlignment=false overload
/// canConvertGroupConvToConv calls: the shape/pad gates +
/// isAttrsSupported over the dilated kernel + the alignment arms the
/// alignment-mode flags enable inside isNCEDepthConvSupported.
fn nce_depth_conv_is_supported(ctx: &IrContext, op: OpId, filter_shape: &[i64], input_shape: &[i64]) -> bool {
    let output_shape = ctx.value(ctx.op(op).results[0]).ty.shape.raw().to_vec();
    if input_shape.len() != 4 || output_shape.len() != 4 {
        return false;
    }
    let (ky, kx) = (filter_shape[2], filter_shape[3]);
    let strides = int_array(ctx, op, "strides").unwrap_or_default();
    let pads_begin = int_array(ctx, op, "pads_begin").unwrap_or_default();
    let pads_end = int_array(ctx, op, "pads_end").unwrap_or_default();
    let dilations = int_array(ctx, op, "dilations").unwrap_or_default();
    if strides.len() < 2 || pads_begin.len() < 2 || pads_end.len() < 2 || dilations.len() < 2 {
        return false;
    }
    let (sy, sx) = (strides[0], strides[1]);
    let eff_ky = (ky - 1) * dilations[0] + 1;
    let eff_kx = (kx - 1) * dilations[1] + 1;
    if !nce_is_attrs_supported(
        eff_ky,
        eff_kx,
        sy,
        sx,
        pads_begin[0],
        pads_end[0],
        pads_begin[1],
        pads_end[1],
    ) {
        return false;
    }
    // the channel alignment arms (isNCEDepthConvSupported's
    // checkChannelAlignment=true inside the interface call):
    // IC == 1 with C aligned
    let input_ty = ctx.value(ctx.op(op).operands[0]).ty.clone();
    let output_ty = ctx.value(ctx.op(op).results[0]).ty.clone();
    let input_alignment = nce_alignment(input_ty.elem_type);
    let output_alignment = nce_alignment(output_ty.elem_type);
    let ic_aligned = filter_shape[FILTER_IC] == 1
        && is_aligned_act_type(input_shape, input_alignment);
    let oc_aligned = output_shape[1] % output_alignment == 0 || output_shape[1] == 1;
    ic_aligned && oc_aligned
}

/// IE::canConvertGroupConvToConv (convolution_utils.cpp:123-188) at
/// the isAttrCheckEnabled=false / checkHandleLargePads=true overload
/// every converter calls.
fn can_convert_group_conv_to_conv(ctx: &IrContext, op: OpId) -> bool {
    let Some(groups) = ctx.get_attr(op, "groups").and_then(|a| a.as_int()) else {
        return false;
    };
    let input_shape = ctx.value(ctx.op(op).operands[0]).ty.shape.raw().to_vec();
    let filter_shape = ctx.value(ctx.op(op).operands[1]).ty.shape.raw().to_vec();
    let output_shape = ctx.value(ctx.op(op).results[0]).ty.shape.raw().to_vec();
    if input_shape.len() != 4 || output_shape.len() != 4 || filter_shape.len() != 4 {
        return false;
    }
    let dilations = int_array(ctx, op, "dilations").unwrap_or_default();
    if dilations.len() != 2 || dilations[0] != 1 || dilations[1] != 1 {
        return false;
    }
    // (:152-169) — the depthwise arms
    let is_depthwise = filter_shape[FILTER_OC] == groups && input_shape[1] == groups;
    if is_depthwise {
        if nce_depth_conv_is_supported(ctx, op, &filter_shape, &input_shape) {
            return false;
        }
        if can_become_nce_depth_conv_after_handle_large_pads(ctx, op, &filter_shape, &input_shape) {
            return false;
        }
    }
    true
}

/// The conv result type ([N, filterOC, OH, OW] at the input's frame).
fn conv_out_type(
    ctx: &IrContext,
    input: ValueId,
    filter: ValueId,
    pads_begin: &[i64],
    pads_end: &[i64],
    strides: &[i64],
) -> NdType {
    let input_shape = ctx.value(input).ty.shape.raw().to_vec();
    let filter_shape = ctx.value(filter).ty.shape.raw().to_vec();
    let oh = (input_shape[2] + pads_begin[0] + pads_end[0] - filter_shape[2]).div_euclid(strides[0]) + 1;
    let ow = (input_shape[3] + pads_begin[1] + pads_end[1] - filter_shape[3]).div_euclid(strides[1]) + 1;
    let mut out_ty = ctx.value(input).ty.clone();
    out_ty.shape = Shape(vec![input_shape[0], filter_shape[0], oh, ow]);
    out_ty
}

/// IE::ConcatOp::create — the per_axis form.
fn create_concat_op(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    inputs: Vec<ValueId>,
    axis: usize,
) -> Result<ValueId, String> {
    let out_ty = crate::vpux::passes::convert_pad_to_concat::infer_concat_out_type(rw.ctx, &inputs, axis)?;
    let concat = rw.create_before(anchor, OpName::new("IE", "Concat"), inputs, vec![out_ty]);
    rw.ctx.op_mut(concat).loc = Some(loc.to_string());
    rw.ctx.set_attr(
        concat,
        "per_axis",
        Attribute::Int {
            value: axis as i64,
            width: 64,
        },
    );
    Ok(rw.ctx.op(concat).results[0])
}

/// IE::SliceOp::create — the input's frame with the slice sizes.
fn create_slice_op(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    input: ValueId,
    offsets: &[i64],
    sizes: &[i64],
) -> ValueId {
    let mut out_ty = rw.ctx.value(input).ty.clone();
    out_ty.shape = Shape(sizes.to_vec());
    let slice = rw.create_before(anchor, OpName::new("IE", "Slice"), vec![input], vec![out_ty]);
    rw.ctx.op_mut(slice).loc = Some(loc.to_string());
    rw.ctx
        .set_attr(slice, "static_offsets", Attribute::IntArray(offsets.to_vec()));
    rw.ctx
        .set_attr(slice, "static_sizes", Attribute::IntArray(sizes.to_vec()));
    rw.ctx.op(slice).results[0]
}

/// createConstantOpForPadding (:157-162): the padValue const at the
/// weights' elem type (the FQ arm's SEPARATE zero consts — the
/// quantized pad).
fn create_constant_op_for_padding(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    pad_shape: &[i64],
    elem: ElemType,
    pad_value: i64,
) -> ValueId {
    let res_ty = NdType::new(
        Shape(pad_shape.to_vec()),
        DimsOrder::from_num_dims(pad_shape.len()),
        elem,
        MemoryKind::DDR,
    );
    let op = rw.create_before(anchor, OpName::new("const", "Declare"), vec![], vec![res_ty]);
    rw.ctx.op_mut(op).loc = Some(loc.to_string());
    let total: i64 = pad_shape.iter().product::<i64>().max(0);
    let one = crate::vpux::lit::mlir::f64_to_elem_bytes(pad_value as f64, elem)
        .unwrap_or_else(|| vec![0; (elem.bit_width() / 8).max(1) as usize]);
    let bytes: Vec<u8> = one.repeat(total as usize);
    let shared: std::sync::Arc<[u8]> = bytes.into();
    rw.ctx.set_attr(op, "content", Attribute::Bytes(shared.clone()));
    rw.ctx.set_attr(op, "content_bytes", Attribute::Bytes(shared));
    rw.ctx.op(op).results[0]
}

/// getZeroPoint (:165-191): the FQ's quantized zero point through
/// getQuantizedType — the scales/zps over the const bounds at
/// (levels, isSigned), the uniform arm's zp, the per-axis arm's
/// equal-zp check.
fn get_zero_point(ctx: &IrContext, fq_op: OpId) -> Option<i64> {
    let od = ctx.op(fq_op);
    if od.operands.len() < 5 {
        return None;
    }
    let levels = match ctx.get_attr(fq_op, "levels_or_low_fp_type") {
        Some(Attribute::Int { value, .. }) => value,
        _ => return None,
    };
    let numpy = matches!(
        ctx.get_attr(fq_op, "auto_broadcast"),
        Some(Attribute::Opaque(t)) if t.contains("NUMPY")
    ) || ctx.get_attr(fq_op, "auto_broadcast").is_none();
    // the const bounds windows
    let read_f64 = |v: ValueId| -> Option<Vec<f64>> {
        let def = ctx.defining_op(v)?;
        if ctx.op(def).name != OpName::new("const", "Declare") {
            return None;
        }
        let bytes = ctx
            .get_attr(def, "content_bytes")
            .and_then(|a| a.as_byte_slice().map(|b| b.to_vec()))
            .or_else(|| ctx.get_attr(def, "content").and_then(|a| a.as_byte_slice().map(|b| b.to_vec())))?;
        let ty = ctx.value(v).ty.clone();
        let width = (ty.elem_type.bit_width() / 8).max(1) as usize;
        if width == 0 || bytes.len() % width != 0 {
            return None;
        }
        bytes
            .chunks(width)
            .map(|c| crate::vpux::lit::mlir::elem_to_f64(c, ty.elem_type))
            .collect()
    };
    let low_vals = read_f64(od.operands[1])?;
    let high_vals = read_f64(od.operands[2])?;
    // Const::hasNegativeValues(inLow)
    let is_signed = low_vals.iter().any(|&v| v < 0.0);
    let (scales, zps) = get_scales_and_zero_points(&low_vals, &high_vals, levels, is_signed, numpy)?;
    let _ = scales;
    // the per-axis arm: every zp equal
    if zps.windows(2).all(|w| w[0] == w[1]) {
        return Some(zps[0]);
    }
    None
}

/// isSupportAffineReshape (:193-231): every FQ param's non-1 axis
/// must be a NOT-SPLIT dim of the AR mapping (a singleton group) that
/// the mapping contains EXACTLY once (not merged either).
fn is_support_affine_reshape(ctx: &IrContext, reshape_op: OpId, fq_op: OpId) -> bool {
    let groups = ctx
        .get_attr(reshape_op, "dim_mapping")
        .and_then(|a| match a {
            Attribute::StrArray(items) => Some(
                items
                    .iter()
                    .map(|g| {
                        g.split(',')
                            .filter_map(|p| p.trim().parse::<i64>().ok())
                            .collect::<Vec<i64>>()
                    })
                    .collect::<Vec<Vec<i64>>>(),
            ),
            Attribute::Opaque(t) => Some(mapping_groups(&t)),
            _ => None,
        })
        .unwrap_or_default();
    // (:196-201) — notSplitAxes: the singleton mapping groups
    let not_split_axes: Vec<i64> = groups
        .iter()
        .filter(|g| g.len() == 1)
        .map(|g| g[0])
        .collect();
    // (:203-213) — getNonOneAxes per FQ param
    let get_non_one_axes = |v: ValueId| -> Vec<i64> {
        ctx.value(v)
            .ty
            .shape
            .raw()
            .iter()
            .enumerate()
            .filter(|(_, &d)| d != 1)
            .map(|(i, _)| i as i64)
            .collect()
    };
    let od = ctx.op(fq_op);
    if od.operands.len() < 5 {
        return false;
    }
    // (:215-224) — every non-1 axis is in notSplitAxes and appears
    // exactly once in the mapping (not merged)
    let is_axes_not_split_or_merged = |non_one_axes: &[i64]| -> bool {
        for &axis in non_one_axes {
            if !not_split_axes.contains(&axis) {
                return false;
            }
            if groups.iter().flatten().filter(|&&d| d == axis).count() != 1 {
                return false;
            }
        }
        true
    };
    is_axes_not_split_or_merged(&get_non_one_axes(od.operands[1]))
        && is_axes_not_split_or_merged(&get_non_one_axes(od.operands[2]))
        && is_axes_not_split_or_merged(&get_non_one_axes(od.operands[3]))
        && is_axes_not_split_or_merged(&get_non_one_axes(od.operands[4]))
}

/// The dim_mapping text form `[[0], [0], [1], [2, 3]]`.
fn mapping_groups(text: &str) -> Vec<Vec<i64>> {
    let t = text.trim();
    let inner = t
        .strip_prefix("dim_mapping = ")
        .unwrap_or(t)
        .trim()
        .trim_start_matches('=')
        .trim();
    let inner = inner
        .strip_prefix("[[")
        .and_then(|r| r.strip_suffix("]]"))
        .unwrap_or(inner.trim_start_matches('[').trim_end_matches(']'));
    let mut groups = Vec::new();
    for g in inner.split("], [") {
        let g = g.trim().trim_start_matches('[').trim_end_matches(']');
        let idxs: Vec<i64> = g
            .split(',')
            .filter_map(|p| p.trim().parse::<i64>().ok())
            .collect();
        groups.push(idxs);
    }
    groups
}

/// GroupConvToSingleConvConverter (:218-432).
struct GroupConvToSingleConvConverter;

impl RewritePattern for GroupConvToSingleConvConverter {
    fn name(&self) -> &'static str {
        "ConvertGroupConvToConvPass::GroupConvToSingleConvConverter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_groupconv_to_conv.cpp:218-432"
    }
    fn benefit(&self) -> u32 {
        1 // benefitMid
    }
    fn root_op(&self) -> Option<OpName> {
        Some(GROUP_CONVOLUTION())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != GROUP_CONVOLUTION() {
            return Ok(false);
        }
        if !can_convert_group_conv_to_conv(rw.ctx, op) {
            return Ok(false);
        }
        // (:228-233) — the shapes
        let od = rw.ctx.op(op);
        let operands = od.operands.clone();
        if operands.len() < 2 {
            return Ok(false);
        }
        let (input, weights) = (operands[0], operands[1]);
        let bias = operands.get(2).copied();
        let weights_shape = rw.ctx.value(weights).ty.shape.raw().to_vec();
        let Some(groups) = rw.ctx.get_attr(op, "groups").and_then(|a| a.as_int()) else {
            return Ok(false);
        };
        let group_in_size = weights_shape[FILTER_IC];
        let group_out_size = weights_shape[FILTER_OC] / groups;
        let input_shape = rw.ctx.value(input).ty.shape.raw().to_vec();
        let output_shape = rw
            .ctx
            .value(rw.ctx.op(op).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        let group_in_channel = input_shape[1] / groups;
        let group_out_channel = output_shape[1] / groups;
        if group_in_size != group_in_channel || group_out_size != group_out_channel {
            return Err(format!(
                "groupInSize '{group_in_size}' not equal with input channel '{group_in_channel}' or \
                 groupOutSize '{group_out_size}' not equal with output channel '{group_out_channel}'"
            ));
        }
        // (:235-261) — the weights producer forms
        let weights_cst = {
            let def = rw.ctx.defining_op(weights);
            def.filter(|&d| rw.ctx.op(d).name == OpName::new("const", "Declare"))
        };
        let mut weights_fq = {
            let def = rw.ctx.defining_op(weights);
            def.filter(|&d| rw.ctx.op(d).name == OpName::new("IE", "FakeQuantize"))
        };
        let weights_affine_reshape = {
            let def = rw.ctx.defining_op(weights);
            def.filter(|&d| rw.ctx.op(d).name == OpName::new("IE", "AffineReshape"))
        };
        let weights_reshape = {
            let def = rw.ctx.defining_op(weights);
            def.filter(|&d| rw.ctx.op(d).name == OpName::new("IE", "Reshape"))
        };
        if let Some(ar) = weights_affine_reshape {
            let fq = rw
                .ctx
                .defining_op(rw.ctx.op(ar).operands[0])
                .filter(|&d| rw.ctx.op(d).name == OpName::new("IE", "FakeQuantize"));
            match fq {
                Some(f) if is_support_affine_reshape(rw.ctx, ar, f) => {
                    weights_fq = Some(f);
                }
                _ => return Ok(false),
            }
        } else if let Some(rs) = weights_reshape {
            let fq = rw
                .ctx
                .defining_op(rw.ctx.op(rs).operands[0])
                .filter(|&d| rw.ctx.op(d).name == OpName::new("IE", "FakeQuantize"));
            match fq {
                Some(f) if is_per_tensor_fq(rw.ctx, f) => weights_fq = Some(f),
                _ => return Ok(false),
            }
        }
        // (:263-274) — the FQ arm's bookkeeping
        let mut is_weights_has_fq = false;
        let mut pad_value: i64 = 0;
        if let Some(fq) = weights_fq {
            weights_cst_ok(rw.ctx, fq).ok_or("weights FQ without a const input")?;
            is_weights_has_fq = true;
            match get_zero_point(rw.ctx, fq) {
                Some(zp) => pad_value = zp,
                None => return Ok(false),
            }
        }
        let Some(weights_cst) = weights_cst.or_else(|| {
            weights_fq.and_then(|fq| {
                rw.ctx
                    .defining_op(rw.ctx.op(fq).operands[0])
                    .filter(|&d| rw.ctx.op(d).name == OpName::new("const", "Declare"))
            })
        }) else {
            return Ok(false);
        };
        // (:276-283) — the element/mass gates
        let weights_nd_type = rw.ctx.value(rw.ctx.op(weights_cst).results[0]).ty.clone();
        let weights_elem = weights_nd_type.elem_type;
        let total_alloc: i64 = weights_nd_type
            .shape
            .raw()
            .iter()
            .product::<i64>()
            * (weights_elem.bit_width() / 8).max(1) as i64;
        let cmx_size = 1535 * 1024;
        if total_alloc > cmx_size {
            return Ok(false);
        }
        if !matches!(weights_elem, ElemType::F16 | ElemType::F32) {
            return Ok(false);
        }
        // (:285-300) — the quantization-axis gates
        let mut per_axis_weights_fq: Option<i64> = None;
        if is_weights_has_fq {
            if let Some(fq_op) = weights_fq {
                if let Some(axis) = get_fq_axis_index(rw.ctx, fq_op) {
                    if axis != FILTER_IC as i64 && axis != FILTER_OC as i64 {
                        return Ok(false);
                    }
                    if axis == FILTER_IC as i64 && weights_affine_reshape.is_none() {
                        return Ok(false);
                    }
                    per_axis_weights_fq = Some(axis);
                }
            }
        }
        // (:302-306) — the input FQ gate
        if let Some(input_fq) = rw
            .ctx
            .defining_op(input)
            .filter(|&d| rw.ctx.op(d).name == OpName::new("IE", "FakeQuantize"))
        {
            if !is_per_tensor_fq(rw.ctx, input_fq) {
                return Ok(false);
            }
        }
        // (:308-354) — the per-group weights windows
        let mut concat_inputs: Vec<ValueId> = Vec::new();
        for group_idx in 1..=groups {
            concat_inputs.push(reconstruct_group_weights(
                rw,
                op,
                weights_cst,
                group_idx,
                groups,
                group_out_size,
                group_in_size,
                &weights_shape,
                is_weights_has_fq,
                pad_value,
                per_axis_weights_fq,
                weights_affine_reshape,
                weights_reshape,
            )?);
        }
        // (:356-358) — the OC-axis weights Concat
        let weights_concat = create_concat_op(
            rw,
            op,
            &take_op_loc(rw.ctx, op, "weights_concat"),
            concat_inputs,
            FILTER_OC,
        )?;
        // (:360-377) — the FQ re-stamp: the per-axis IC-quant params
        // reshaped to the OC axis
        let mut new_weights = weights_concat;
        if is_weights_has_fq {
            let fq_op = weights_fq.unwrap();
            let update_quant_params = |rw: &mut PatternRewriter, threshold: ValueId| -> ValueId {
                let Some(axis) = per_axis_weights_fq else {
                    return threshold;
                };
                if axis == FILTER_OC as i64 {
                    return threshold;
                }
                let axis_size = rw.ctx.value(threshold).ty.shape.raw()[axis as usize];
                if axis_size == 1 {
                    return threshold;
                }
                let mut new_shape = vec![1i64; rw.ctx.value(threshold).ty.shape.rank()];
                new_shape[FILTER_OC] = axis_size;
                let loc = crate::vpux::dialect::ie::value_location(rw.ctx, threshold);
                create_reshape_op(rw, op, &loc, threshold, &new_shape)
            };
            let fq_od = rw.ctx.op(fq_op);
            if fq_od.operands.len() < 5 {
                return Err("the weights FQ is malformed".to_string());
            }
            let new_input_low = update_quant_params(rw, fq_od.operands[1]);
            let new_input_high = update_quant_params(rw, fq_od.operands[2]);
            let new_output_low = update_quant_params(rw, fq_od.operands[3]);
            let new_output_high = update_quant_params(rw, fq_od.operands[4]);
            let fq_out_ty = {
                let mut t = rw.ctx.value(new_weights).ty.clone();
                t.quant = None;
                t
            };
            let new_fq = rw.create_before(
                op,
                OpName::new("IE", "FakeQuantize"),
                vec![new_weights, new_input_low, new_input_high, new_output_low, new_output_high],
                vec![fq_out_ty],
            );
            rw.ctx.op_mut(new_fq).loc =
                Some(take_op_loc(rw.ctx, op, "weights_fq"));
            for key in ["levels_or_low_fp_type", "auto_broadcast"] {
                if let Some(a) = rw.ctx.get_attr(fq_op, key).cloned() {
                    rw.ctx.set_attr(new_fq, key, a);
                }
            }
            new_weights = rw.ctx.op(new_fq).results[0];
        }
        // (:379-386) — the Convolution
        let conv_ty = conv_out_type(
            rw.ctx,
            input,
            new_weights,
            &int_array(rw.ctx, op, "pads_begin").unwrap_or_default(),
            &int_array(rw.ctx, op, "pads_end").unwrap_or_default(),
            &int_array(rw.ctx, op, "strides").unwrap_or_default(),
        );
        let mut conv_operands = vec![input, new_weights];
        if let Some(b) = bias {
            conv_operands.push(b);
        }
        let conv = rw.create_before(
            op,
            OpName::new("IE", "Convolution"),
            conv_operands,
            vec![conv_ty],
        );
        rw.ctx.op_mut(conv).loc = rw.ctx.op(op).loc.clone();
        for (k, v) in [
            (
                "strides",
                Attribute::IntArray(int_array(rw.ctx, op, "strides").unwrap_or_default()),
            ),
            (
                "pads_begin",
                Attribute::IntArray(int_array(rw.ctx, op, "pads_begin").unwrap_or_default()),
            ),
            (
                "pads_end",
                Attribute::IntArray(int_array(rw.ctx, op, "pads_end").unwrap_or_default()),
            ),
            (
                "dilations",
                Attribute::IntArray(int_array(rw.ctx, op, "dilations").unwrap_or_default()),
            ),
        ] {
            rw.ctx.set_attr(conv, k, v);
        }
        for key in ["output_padding", "input_padding"] {
            if let Some(a) = rw.ctx.get_attr(op, key).cloned() {
                rw.ctx.set_attr(conv, key, a);
            }
        }
        let conv_result = rw.ctx.op(conv).results[0];
        rw.replace_op(op, &[conv_result]);
        Ok(true)
    }
}

fn weights_cst_ok(ctx: &IrContext, fq: OpId) -> Option<()> {
    let od = ctx.op(fq);
    if od.operands.is_empty() {
        return None;
    }
    ctx.defining_op(od.operands[0])
        .filter(|&d| ctx.op(d).name == OpName::new("const", "Declare"))
        .map(|_| ())
}

fn is_per_tensor_fq(ctx: &IrContext, fq: OpId) -> bool {
    get_fq_axis_index(ctx, fq).is_none()
}

/// IE::getFQAxisIndex (quantization.cpp): the quantized dim of the
/// FQ's per-axis bounds.
fn get_fq_axis_index(ctx: &IrContext, fq: OpId) -> Option<i64> {
    let od = ctx.op(fq);
    if od.operands.len() < 3 {
        return None;
    }
    let low_ty = ctx.value(od.operands[1]).ty.clone();
    // the per-axis form: the bounds' non-1 dims beyond the splat form
    let low_shape = low_ty.shape.raw().to_vec();
    let non_one: Vec<usize> = low_shape
        .iter()
        .enumerate()
        .filter(|(_, &d)| d != 1)
        .map(|(i, _)| i)
        .collect();
    if non_one.len() == 1 {
        return Some(non_one[0] as i64);
    }
    None
}

fn create_reshape_op(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    input: ValueId,
    shape: &[i64],
) -> ValueId {
    let mut out_ty = rw.ctx.value(input).ty.clone();
    out_ty.shape = Shape(shape.to_vec());
    let reshape = rw.create_before(anchor, OpName::new("IE", "Reshape"), vec![input], vec![out_ty]);
    rw.ctx.op_mut(reshape).loc = Some(loc.to_string());
    rw.ctx
        .set_attr(reshape, "shape", Attribute::IntArray(shape.to_vec()));
    rw.ctx.op(reshape).results[0]
}

/// reconstructGroupWeights (:308-354): the per-group weights window —
/// the const's ContentAttr subview (+ the padWithZero transform on
/// the plain arm; the SEPARATE pad consts + per-axis Concat on the
/// FQ arm).
#[allow(clippy::too_many_arguments)]
fn reconstruct_group_weights(
    rw: &mut PatternRewriter,
    op: OpId,
    weights_cst: OpId,
    group_idx: i64,
    groups: i64,
    group_out_size: i64,
    group_in_size: i64,
    weights_shape: &[i64],
    is_weights_has_fq: bool,
    pad_value: i64,
    _per_axis_weights_fq: Option<i64>,
    _weights_affine_reshape: Option<OpId>,
    _weights_reshape: Option<OpId>,
) -> Result<ValueId, String> {
    let group_weights_shape = vec![
        group_out_size,
        weights_shape[FILTER_IC],
        weights_shape[2],
        weights_shape[3],
    ];
    let offsets = vec![(group_idx - 1) * group_out_size, 0, 0, 0];
    if is_weights_has_fq {
        // (:316-341) — the pad consts + the per-group const + the
        // IC-axis Concat
        let mut concat_inputs: Vec<ValueId> = Vec::new();
        if group_idx > 1 {
            let pad_before = vec![
                group_out_size,
                (group_idx - 1) * group_in_size,
                weights_shape[2],
                weights_shape[3],
            ];
            concat_inputs.push(create_constant_op_for_padding(
                rw,
                op,
                &rw.ctx.op(op).loc.clone().unwrap_or_default(),
                &pad_before,
                rw.ctx.value(rw.ctx.op(weights_cst).results[0]).ty.elem_type,
                pad_value,
            ));
        }
        let slice_const = clone_const_with_transforms(
            rw,
            op,
            weights_cst,
            &format!(
                "#const.SubView<{}, {}>",
                int_list_text(&offsets),
                int_list_text(&group_weights_shape)
            ),
            &group_weights_shape,
        )?;
        concat_inputs.push(rw.ctx.op(slice_const).results[0]);
        if group_idx < groups {
            let pad_after = vec![
                group_out_size,
                (groups - group_idx) * group_in_size,
                weights_shape[2],
                weights_shape[3],
            ];
            concat_inputs.push(create_constant_op_for_padding(
                rw,
                op,
                &rw.ctx.op(op).loc.clone().unwrap_or_default(),
                &pad_after,
                rw.ctx.value(rw.ctx.op(weights_cst).results[0]).ty.elem_type,
                pad_value,
            ));
        }
        let concat = create_concat_op(
            rw,
            op,
            &take_op_loc(rw.ctx, op, &format!("concat_{group_idx}")),
            concat_inputs,
            FILTER_IC,
        )?;
        return Ok(concat);
    }
    // (:343-352) — the plain arm: the padWithZero transform
    let pad_before = vec![0, (group_idx - 1) * group_in_size, 0, 0];
    let pad_after = vec![0, (groups - group_idx) * group_in_size, 0, 0];
    let full_shape = vec![
        group_out_size,
        groups * group_in_size,
        weights_shape[2],
        weights_shape[3],
    ];
    let slice_const = clone_const_with_transforms(
        rw,
        op,
        weights_cst,
        &format!(
            "#const.SubView<{}, {}>",
            int_list_text(&offsets),
            int_list_text(&group_weights_shape)
        ),
        &group_weights_shape,
    )?;
    let padded = clone_const_with_transforms(
        rw,
        op,
        slice_const,
        &format!(
            "#const.PadWithZero<{}, {}>",
            int_list_text(&pad_before),
            int_list_text(&pad_after)
        ),
        &full_shape,
    )?;
    Ok(rw.ctx.op(padded).results[0])
}

fn int_list_text(vals: &[i64]) -> String {
    format!(
        "[{}]",
        vals.iter()
            .map(|v| v.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// The per-group const: the base const CLONED with the composed
/// transform list (the ContentAttr transform().subview()/
/// padWithZero() chain — the print keeps the base window/type + the
/// transforms).
fn clone_const_with_transforms(
    rw: &mut PatternRewriter,
    anchor: OpId,
    base: OpId,
    transform: &str,
    result_shape: &[i64],
) -> Result<OpId, String> {
    let mut res_ty = rw.ctx.value(rw.ctx.op(base).results[0]).ty.clone();
    res_ty.shape = Shape(result_shape.to_vec());
    let new_const = rw.create_before(
        anchor,
        OpName::new("const", "Declare"),
        vec![],
        vec![res_ty],
    );
    rw.ctx.op_mut(new_const).loc = rw.ctx.op(base).loc.clone();
    // the content window: the BASE window (the substrate's parsed-
    // transformed-const model — parse_const_declare stamps the base
    // dense window at content, the transforms stay symbolic until a
    // consumer materializes)
    for key in ["content", "content_bytes"] {
        if let Some(a) = rw.ctx.get_attr(base, key).cloned() {
            rw.ctx.set_attr(new_const, key, a);
        }
    }
    crate::vpux::passes::canonicalizer::stamp_const_transform(
        rw.ctx,
        new_const,
        base,
        transform.to_string(),
    );
    // stamp_const_transform declines when the base carries no lit
    // print metadata (a fixture const) — stamp the transform list
    // directly so the composed form is visible either way
    if rw.ctx.get_attr(new_const, "lit_transforms").is_none() {
        rw.ctx
            .set_attr(new_const, "lit_transforms", Attribute::Opaque(format!("[{transform}]")));
    }
    Ok(new_const)
}

/// GroupConvToMultiConvConverter (:435-533).
struct GroupConvToMultiConvConverter;

impl RewritePattern for GroupConvToMultiConvConverter {
    fn name(&self) -> &'static str {
        "ConvertGroupConvToConvPass::GroupConvToMultiConvConverter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_groupconv_to_conv.cpp:435-533"
    }
    fn benefit(&self) -> u32 {
        0 // benefitLow
    }
    fn root_op(&self) -> Option<OpName> {
        Some(GROUP_CONVOLUTION())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != GROUP_CONVOLUTION() {
            return Ok(false);
        }
        if !can_convert_group_conv_to_conv(rw.ctx, op) {
            return Ok(false);
        }
        let od = rw.ctx.op(op);
        let operands = od.operands.clone();
        if operands.len() < 2 {
            return Ok(false);
        }
        let (input, weights, bias) = (operands[0], operands[1], operands.get(2).copied());
        let input_shape = rw.ctx.value(input).ty.shape.raw().to_vec();
        let weights_shape = rw.ctx.value(weights).ty.shape.raw().to_vec();
        let Some(group) = rw.ctx.get_attr(op, "groups").and_then(|a| a.as_int()) else {
            return Ok(false);
        };
        let new_in_shape = vec![
            input_shape[0],
            input_shape[1] / group,
            input_shape[2],
            input_shape[3],
        ];
        let new_weights_shape = vec![
            weights_shape[FILTER_OC] / group,
            weights_shape[FILTER_IC],
            weights_shape[2],
            weights_shape[3],
        ];
        let pads_begin = int_array(rw.ctx, op, "pads_begin").unwrap_or_default();
        let pads_end = int_array(rw.ctx, op, "pads_end").unwrap_or_default();
        let strides = int_array(rw.ctx, op, "strides").unwrap_or_default();
        let dilations = int_array(rw.ctx, op, "dilations").unwrap_or_default();
        let mut slices: Vec<ValueId> = Vec::new();
        for slice_idx in 0..group {
            // (:448-454) — the input channel window
            let mut input_offsets = vec![0i64; input_shape.len()];
            input_offsets[1] = input_shape[1] / group * slice_idx;
            let input_slice = create_slice_op(
                rw,
                op,
                &take_op_loc(rw.ctx, op, &format!("slice_in_{slice_idx}")),
                input,
                &input_offsets,
                &new_in_shape,
            );
            // (:456-502) — the weights window (the FQ arm's param
            // slicing rides the FQ re-stamp)
            let mut weights_offsets = vec![0i64; weights_shape.len()];
            weights_offsets[FILTER_OC] = weights_shape[FILTER_OC] / group * slice_idx;
            let weights_slice: ValueId;
            let fake_quantize_op = rw
                .ctx
                .defining_op(weights)
                .filter(|&d| rw.ctx.op(d).name == OpName::new("IE", "FakeQuantize"));
            if let Some(fq_op) = fake_quantize_op {
                let new_fq_param_shape = vec![weights_shape[FILTER_OC] / group, 1, 1, 1];
                let fq_od = rw.ctx.op(fq_op);
                if fq_od.operands.len() < 5 {
                    return Err("the weights FQ is malformed".to_string());
                }
                let slice_fq_param = |rw: &mut PatternRewriter, v: ValueId, suffix: &str| -> ValueId {
                    let ty = rw.ctx.value(v).ty.clone();
                    if ty.shape.raw().first() == Some(&1) || ty.shape.rank() != 4 {
                        return v;
                    }
                    create_slice_op(rw, op, &take_op_loc(rw.ctx, fq_op, suffix), v, &weights_offsets, &new_fq_param_shape)
                };
                let new_input = create_slice_op(
                    rw,
                    op,
                    &take_op_loc(rw.ctx, fq_op, &format!("slice_in_{slice_idx}")),
                    fq_od.operands[0],
                    &weights_offsets,
                    &new_weights_shape,
                );
                let input_low = slice_fq_param(rw, fq_od.operands[1], &format!("slice_in_low_{slice_idx}"));
                let output_low = slice_fq_param(rw, fq_od.operands[3], &format!("slice_out_low_{slice_idx}"));
                let input_high = slice_fq_param(rw, fq_od.operands[2], &format!("slice_in_high_{slice_idx}"));
                let output_high = slice_fq_param(rw, fq_od.operands[4], &format!("slice_out_high_{slice_idx}"));
                let fq_out_ty = {
                    let mut t = rw.ctx.value(new_input).ty.clone();
                    t.quant = None;
                    t
                };
                let new_fq = rw.create_before(
                    op,
                    OpName::new("IE", "FakeQuantize"),
                    vec![new_input, input_low, input_high, output_low, output_high],
                    vec![fq_out_ty],
                );
                rw.ctx.op_mut(new_fq).loc =
                    Some(take_op_loc(rw.ctx, fq_op, &format!("weights_fq_{slice_idx}")));
                for key in ["levels_or_low_fp_type", "auto_broadcast"] {
                    if let Some(a) = rw.ctx.get_attr(fq_op, key).cloned() {
                        rw.ctx.set_attr(new_fq, key, a);
                    }
                }
                weights_slice = rw.ctx.op(new_fq).results[0];
            } else {
                weights_slice = create_slice_op(
                    rw,
                    op,
                    &take_op_loc(rw.ctx, op, &format!("weights_slice_{slice_idx}")),
                    weights,
                    &weights_offsets,
                    &new_weights_shape,
                );
            }
            // (:504-515) — the bias window
            let bias_slice: Option<ValueId> = match bias {
                Some(b) => {
                    let bias_shape = rw.ctx.value(b).ty.shape.raw().to_vec();
                    let new_bias_shape = vec![
                        bias_shape[0],
                        bias_shape[1] / group,
                        bias_shape[2],
                        bias_shape[3],
                    ];
                    let mut bias_offsets = vec![0i64; bias_shape.len()];
                    bias_offsets[1] = new_bias_shape[1] * slice_idx;
                    Some(create_slice_op(
                        rw,
                        op,
                        &rw.ctx.op(op).loc.clone().unwrap_or_default(),
                        b,
                        &bias_offsets,
                        &new_bias_shape,
                    ))
                }
                None => None,
            };
            // (:517-524) — the per-group Convolution
            let mut conv_operands = vec![input_slice, weights_slice];
            if let Some(b) = bias_slice {
                conv_operands.push(b);
            }
            let conv_ty = conv_out_type(rw.ctx, input_slice, weights_slice, &pads_begin, &pads_end, &strides);
            let new_conv_loc = crate::vpux::dialect::ie::append_loc_str(
                &rw.ctx.op(op).loc.clone().unwrap_or_default(),
                &format!("ConvertGroupConv_{slice_idx}"),
            );
            let conv = rw.create_before(
                op,
                OpName::new("IE", "Convolution"),
                conv_operands,
                vec![conv_ty],
            );
            rw.ctx.op_mut(conv).loc = Some(new_conv_loc);
            for (k, v) in [
                ("strides", Attribute::IntArray(strides.clone())),
                ("pads_begin", Attribute::IntArray(pads_begin.clone())),
                ("pads_end", Attribute::IntArray(pads_end.clone())),
                ("dilations", Attribute::IntArray(dilations.clone())),
            ] {
                rw.ctx.set_attr(conv, k, v);
            }
            slices.push(rw.ctx.op(conv).results[0]);
        }
        // (:526-529) — the C-axis Concat
        let concat = create_concat_op(
            rw,
            op,
            &rw.ctx.op(op).loc.clone().unwrap_or_default(),
            slices,
            1,
        )?;
        rw.replace_op(op, &[concat]);
        Ok(true)
    }
}

/// DepthwiseConvSinglePixelInputToMultiplyConverter (:90-215) — the
/// depthwise single-pixel form.
struct DepthwiseConvSinglePixelInputToMultiplyConverter;

impl RewritePattern for DepthwiseConvSinglePixelInputToMultiplyConverter {
    fn name(&self) -> &'static str {
        "ConvertGroupConvToConvPass::DepthwiseConvSinglePixelInputToMultiplyConverter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_groupconv_to_conv.cpp:90-215"
    }
    fn benefit(&self) -> u32 {
        2 // benefitHigh
    }
    fn root_op(&self) -> Option<OpName> {
        Some(GROUP_CONVOLUTION())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != GROUP_CONVOLUTION() {
            return Ok(false);
        }
        if !can_convert_group_conv_to_conv(rw.ctx, op) {
            return Ok(false);
        }
        // (:108-152) — isSpecialPattern
        let od = rw.ctx.op(op);
        let operands = od.operands.clone();
        if operands.len() < 2 {
            return Ok(false);
        }
        let (input, filter) = (operands[0], operands[1]);
        let input_ty = rw.ctx.value(input).ty.clone();
        let filter_ty = rw.ctx.value(filter).ty.clone();
        let output_ty = rw
            .ctx
            .value(rw.ctx.op(op).results[0])
            .ty
            .clone();
        if input_ty.shape.rank() != 4 || filter_ty.shape.rank() != 4 || output_ty.shape.rank() != 4 {
            return Ok(false);
        }
        let input_shape = input_ty.shape.raw().to_vec();
        let filter_shape = filter_ty.shape.raw().to_vec();
        let output_shape = output_ty.shape.raw().to_vec();
        let Some(groups) = rw.ctx.get_attr(op, "groups").and_then(|a| a.as_int()) else {
            return Ok(false);
        };
        let (ic, oc) = (input_shape[1], output_shape[1]);
        if groups != ic || groups != oc {
            return Ok(false);
        }
        if filter_shape[FILTER_IC] != 1 {
            return Ok(false);
        }
        if input_shape[2] != 1 || input_shape[3] != 1 {
            return Ok(false);
        }
        let pads_begin = int_array(rw.ctx, op, "pads_begin").unwrap_or_default();
        let pads_end = int_array(rw.ctx, op, "pads_end").unwrap_or_default();
        let has_padding = pads_begin.iter().chain(&pads_end).any(|&p| p > 0);
        if !has_padding {
            return Ok(false);
        }
        let (ky, kx) = (filter_shape[2], filter_shape[3]);
        if ky == 1 && kx == 1 {
            return Ok(false);
        }
        let strides = int_array(rw.ctx, op, "strides").unwrap_or_default();
        if strides.first() != Some(&1) || strides.get(1) != Some(&1) {
            return Ok(false);
        }
        let dilations = int_array(rw.ctx, op, "dilations").unwrap_or_default();
        if dilations.first() != Some(&1) || dilations.get(1) != Some(&1) {
            return Ok(false);
        }
        // (:154-215) — the conversion
        let (oh, ow) = (output_shape[2], output_shape[3]);
        let is_y_dim_kernel = ky > 1 && kx == 1;
        let is_x_dim_kernel = kx > 1 && ky == 1;
        if !is_y_dim_kernel && !is_x_dim_kernel {
            return Ok(false);
        }
        let (output_size, kernel_size, (dim_h, dim_w), concat_axis, (shape_h, shape_w)) =
            if is_y_dim_kernel {
                (oh, ky, (1i64, 0i64), 2usize, (oh, 1i64))
            } else {
                (ow, kx, (0i64, 1i64), 3usize, (1i64, ow))
            };
        if output_size > kernel_size {
            return Ok(false);
        }
        // (:168-172) — the input Tile
        let tile_ty = {
            let mut t = input_ty.clone();
            t.shape = Shape(vec![input_shape[0], input_shape[1], oh, ow]);
            t
        };
        let orig_loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
        let tiled_input = {
            let tile = rw.create_before(
                op,
                OpName::new("IE", "Tile"),
                vec![input],
                vec![tile_ty],
            );
            rw.ctx.op_mut(tile).loc =
                Some(crate::vpux::dialect::ie::append_loc_str(&orig_loc, "_tile_input"));
            rw.ctx.set_attr(
                tile,
                "repeats_value",
                Attribute::IntArray(vec![1, 1, oh, ow]),
            );
            rw.ctx.op(tile).results[0]
        };
        // (:174-190) — the per-position weight slices + the Concat
        let mut weight_slices: Vec<ValueId> = Vec::new();
        for out_pos in 0..output_size {
            let kernel_pos = kernel_size - 1 - out_pos;
            let slice_offsets = vec![0, 0, dim_h * kernel_pos, dim_w * kernel_pos];
            let slice_shape = vec![oc, 1, 1, 1];
            let slice = create_slice_op(
                rw,
                op,
                &crate::vpux::dialect::ie::append_loc_str(
                    &orig_loc,
                    &format!("_slice_weight_{out_pos}"),
                ),
                filter,
                &slice_offsets,
                &slice_shape,
            );
            weight_slices.push(slice);
        }
        let final_weights_shape = vec![1, oc, shape_h, shape_w];
        let concat_weights = create_concat_op(
            rw,
            op,
            &crate::vpux::dialect::ie::append_loc_str(&orig_loc, "_concat_weights"),
            weight_slices,
            concat_axis,
        )?;
        // (:192-196) — the reshape
        let reshaped_weights = create_reshape_op(rw, op, &orig_loc, concat_weights, &final_weights_shape);
        // (:198-209) — the weights tile (the cross-axis broadcast)
        let weights_for_multiply = if is_y_dim_kernel && ow > 1 {
            let mut t = rw.ctx.value(reshaped_weights).ty.clone();
            let mut sh = t.shape.raw().to_vec();
            sh[3] = ow;
            t.shape = Shape(sh);
            let tile = rw.create_before(
                op,
                OpName::new("IE", "Tile"),
                vec![reshaped_weights],
                vec![t],
            );
            rw.ctx.op_mut(tile).loc =
                Some(crate::vpux::dialect::ie::append_loc_str(&orig_loc, "_tile_weights"));
            rw.ctx.set_attr(tile, "repeats_value", Attribute::IntArray(vec![1, 1, 1, ow]));
            rw.ctx.op(tile).results[0]
        } else if is_x_dim_kernel && oh > 1 {
            let mut t = rw.ctx.value(reshaped_weights).ty.clone();
            let mut sh = t.shape.raw().to_vec();
            sh[2] = oh;
            t.shape = Shape(sh);
            let tile = rw.create_before(
                op,
                OpName::new("IE", "Tile"),
                vec![reshaped_weights],
                vec![t],
            );
            rw.ctx.op_mut(tile).loc =
                Some(crate::vpux::dialect::ie::append_loc_str(&orig_loc, "_tile_weights"));
            rw.ctx.set_attr(tile, "repeats_value", Attribute::IntArray(vec![1, 1, oh, 1]));
            rw.ctx.op(tile).results[0]
        } else {
            reshaped_weights
        };
        // (:211-213) — the Multiply
        let multiply_ty = output_ty.clone();
        let multiply = rw.create_before(
            op,
            OpName::new("IE", "Multiply"),
            vec![tiled_input, weights_for_multiply],
            vec![multiply_ty],
        );
        rw.ctx.op_mut(multiply).loc =
            Some(crate::vpux::dialect::ie::append_loc_str(&orig_loc, "_multiply"));
        rw.ctx.set_attr(
            multiply,
            "auto_broadcast",
            Attribute::Opaque("#IE.auto_broadcast_type<NONE_OR_EXPLICIT>".into()),
        );
        for key in ["post_op", "clamp"] {
            if let Some(a) = rw.ctx.get_attr(op, key).cloned() {
                rw.ctx.set_attr(multiply, key, a);
            }
        }
        let multiply_result = rw.ctx.op(multiply).results[0];
        rw.replace_op(op, &[multiply_result]);
        Ok(true)
    }
}

/// ConvertGroupConvToConvPass (:700-720).
pub struct ConvertGroupConvToConvPass;

impl Pass for ConvertGroupConvToConvPass {
    fn name(&self) -> &'static str {
        "IE.convert-groupconv-to-conv"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_groupconv_to_conv.cpp:700-730 + pipelines.cpp:393/:474-500"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(DepthwiseConvSinglePixelInputToMultiplyConverter));
            set.add(Box::new(GroupConvToSingleConvConverter));
            set.add(Box::new(GroupConvToMultiConvConverter));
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

    fn gconv(
        ctx: &mut IrContext,
        input: ValueId,
        weights: ValueId,
        bias: Option<ValueId>,
        out_t: NdType,
        groups: i64,
        body: BlockId,
    ) -> OpId {
        let mut operands = vec![input, weights];
        if let Some(b) = bias {
            operands.push(b);
        }
        let mut b = OpBuilder::new(ctx);
        let op = b.create(GROUP_CONVOLUTION(), operands, vec![out_t], body);
        for (k, v) in [
            ("strides", Attribute::IntArray(vec![1, 1])),
            ("pads_begin", Attribute::IntArray(vec![1, 1])),
            ("pads_end", Attribute::IntArray(vec![1, 1])),
            ("dilations", Attribute::IntArray(vec![1, 1])),
            ("groups", Attribute::Int { value: groups, width: 64 }),
        ] {
            ctx.set_attr(op, k, v);
        }
        op
    }

    /// @ConvertGroupConvToSingleConv — the plain SingleConv arm: the
    /// per-group SubView+PadWithZero consts + the OC-axis Concat + the
    /// Convolution.
    #[test]
    fn test_single_conv_plain() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let input = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 64, 80, 80], ElemType::F16),
            body,
        );
        let weights = build_val(
            &mut ctx,
            OpName::new("const", "Declare"),
            vec![],
            ty(vec![64, 16, 3, 3], ElemType::F16),
            body,
        );
        let bias = build_val(
            &mut ctx,
            OpName::new("const", "Declare"),
            vec![],
            ty(vec![1, 64, 1, 1], ElemType::F16),
            body,
        );
        let op = gconv(
            &mut ctx,
            input,
            weights,
            Some(bias),
            ty(vec![1, 64, 80, 80], ElemType::F16),
            4,
            body,
        );
        let out = ctx.op(op).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ConvertGroupConvToConvPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        assert!(!ops.iter().any(|&o| ctx.op(o).name == GROUP_CONVOLUTION()));
        // the per-group consts: 4 SubView+PadWithZero consts
        let consts: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| {
                ctx.op(o).name == OpName::new("const", "Declare")
                    && ctx
                        .get_attr(o, "lit_transforms")
                        .map(|t| {
                            matches!(t, Attribute::Opaque(s)
                                if s.contains("#const.PadWithZero<[0, 0, 0, 0], [0, 48, 0, 0]>"))
                        })
                        .unwrap_or(false)
            })
            .collect();
        assert_eq!(consts.len(), 1, "the group-0 pad window");
        let convs: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "Convolution"))
            .collect();
        assert_eq!(convs.len(), 1);
        assert_eq!(ctx.op(convs[0]).operands.len(), 3);
        assert_eq!(
            ctx.value(ctx.op(convs[0]).operands[1]).ty.shape.raw(),
            &[64, 64, 3, 3]
        );
    }

    /// @NotConvertForDWConv — the depthwise form NCE supports stays.
    #[test]
    fn test_dw_decline() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let input = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 16, 80, 80], ElemType::F16),
            body,
        );
        let weights = build_val(
            &mut ctx,
            OpName::new("const", "Declare"),
            vec![],
            ty(vec![16, 1, 3, 3], ElemType::F16),
            body,
        );
        let bias = build_val(
            &mut ctx,
            OpName::new("const", "Declare"),
            vec![],
            ty(vec![1, 16, 1, 1], ElemType::F16),
            body,
        );
        let op = gconv(
            &mut ctx,
            input,
            weights,
            Some(bias),
            ty(vec![1, 16, 80, 80], ElemType::F16),
            16,
            body,
        );
        let out = ctx.op(op).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ConvertGroupConvToConvPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert!(ctx.walk_block(body).iter().any(|&o| o == op));
    }

    /// @ConvertGroupConvToMultiConvDueToNonConstWeights — the
    /// non-const weights take the MultiConv arm.
    #[test]
    fn test_multi_conv_non_const() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let input = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 64, 80, 80], ElemType::F16),
            body,
        );
        let weights = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![64, 16, 3, 3], ElemType::F16),
            body,
        );
        let bias = build_val(
            &mut ctx,
            OpName::new("const", "Declare"),
            vec![],
            ty(vec![1, 64, 1, 1], ElemType::F16),
            body,
        );
        let op = gconv(
            &mut ctx,
            input,
            weights,
            Some(bias),
            ty(vec![1, 64, 80, 80], ElemType::F16),
            4,
            body,
        );
        let out = ctx.op(op).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ConvertGroupConvToConvPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        assert!(!ops.iter().any(|&o| ctx.op(o).name == GROUP_CONVOLUTION()));
        let convs: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "Convolution"))
            .collect();
        assert_eq!(convs.len(), 4);
        let concat: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "Concat"))
            .collect();
        assert_eq!(concat.len(), 1);
        assert_eq!(
            ctx.get_attr(concat[0], "per_axis").and_then(|a| a.as_int()),
            Some(1)
        );
    }
}
