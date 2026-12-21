//! `IE::createConvertBilinearToStridedConcatAndConvPass` — dialect/IE/
//! transforms/passes/convert_bilinear_to_strided_concat_and_conv.cpp
//! (893 l), 1:1 — the second member of the AdjustForVU resize family.
//!
//! The pipeline position: the 5th member of
//! `buildAdjustForVPUPipeline` (dialect/IE/transforms/pipelines.cpp
//! :385) — after ConvertNearestToBroadcastOrStridedConcat (:384),
//! before ConvertBroadcastToTile (:386).
//!
//! Three OpRewritePatterns on IE.Interpolate, run as TWO
//! walkAndApplyPatterns sweeps (:856-883): the first carries
//! BilinearInterpolateOpConverterV2 (benefitMid = 2, the 2x2
//! ASYMMETRIC fast path — four-to-six depthwise convs + a maxpool
//! when the CMX-concat form does not fit) and
//! BilinearInterpolateOpConverter (benefitLow = 1, the general N-times
//! path — the strided-concat nearest core + IE::createPadding's
//! boundary windows + one depthwise average conv); the second carries
//! SmallChannelPytorchHalfPixelBilinearInterpolateOpConverter (the
//! <8-channel PYTORCH/HALF_PIXEL path — Reorder to NHWC, two
//! H-only slice-concat-conv stages joined by the NHCW MemPermute, the
//! plain Convolution form that keeps W*C aligned).
//!
//! The quantized surface: an input FakeQuantize re-stamps the depthwise
//! weights through IE::createFQScaling
//! (IE/utils/quantization.cpp:874-917 — levels' [0, levels-1,
//! (levels-1)*scale] window, the low-fp storage range for the f8
//! forms), an output FakeQuantize wraps each V2 conv product
//! (IE::createFQ, :854-861).
//!
//! The SEPtrs gate (:150-155 / :268-273) and the executor gate
//! (:288-293 — arch40xx's InterpolateExecutorOpModel,
//! NPU40XX/dialect/IE/interfaces/executor_op.cpp:24-46: the 3-channel
//! exactly-2x form prefers SHAVE_ACT and declines) ride the platform
//! pin (NPU4000, the substrate's default).
//!
//! The substrate form of the attrs: the same .td storage keys as the
//! nearest family (image.td IE_InterpolateOp); the conv/pool/reorder
//! creations carry their own .td keys (convolution.td:18-46 /
//! :246-269, pooling.td:112-136, data_movement.td:391-401 / :472-481).

use crate::vpux::dialect::ie::{append_loc_str, take_op_loc};
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::convert_nearest_to_broadcast_or_strided_concat as nearest;
use crate::vpux::passes::drivers::walk_and_apply_patterns;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

use crate::vpux::passes::convert_nearest_to_broadcast_or_strided_concat::InterpAttrs;

const INTERPOLATE: fn() -> OpName = || OpName::new("IE", "Interpolate");
const FAKE_QUANTIZE: fn() -> OpName = || OpName::new("IE", "FakeQuantize");

/// convert_bilinear_to_strided_concat_and_conv.cpp:38 — the
/// SmallChannel path's scaler ceiling.
const SMALL_CHANNEL_SUPPORT_SCALER: i64 = 4;

/// CONVERT_BILINEAR_TO_STRIDED_CONCAT_CONVOLUTION_V2_SUPPORTED_SCALE —
/// the V2 fast path is the 2x2 form only.
const V2_SUPPORTED_SCALE: i64 = 2;

// ---------------------------------------------------------------------------
// The platform model (config::getNPUConstraints /
// VPU::getPlatformCapabilities — VPU/IR/attributes.cpp:47-69; the
// substrate's platform pin is NPU4000)
// ---------------------------------------------------------------------------

/// VPU::NCEInvariant::getAlignment (VPU/utils/nce_invariant.cpp:135-138):
/// max(128 / elem bit width, 16) — 16 for every float width the family
/// carries.
fn nce_alignment(elem: ElemType) -> i64 {
    (128 / i64::from(elem.bit_width())).max(16)
}

/// VPU::getTotalCMXSize (VPU/IR/attributes.cpp:147-155) at the lit
/// default (no reservations): the platform's compiler CMX workspace —
/// COMPILER_CMX_SIZE_NPU3720 = 1936 KB, the 1.5 MB class (NPU4000/
/// NPU5010) = 1536 KB - 1 KB, the 2 MB class (NPU5020/NPU6010) =
/// 2048 KB - 1 KB (utils/platform_resources.hpp:20-28).
fn total_cmx_size(platform: Option<&str>) -> i64 {
    match platform {
        Some("NPU3720") => 1936 * 1024,
        Some("NPU5010") | Some("NPU6010") => (2048 - 1) * 1024,
        // NPU4000 — the substrate's default platform
        _ => (1536 - 1) * 1024,
    }
}

/// VPU::NCEInvariant::getWeightsTableSize (nce_invariant.cpp:225-227):
/// OC * WEIGHT_TABLE_NUM_ELEMENTS_PER_OC (4) * 4 bytes.
fn weights_table_size(oc: i64) -> i64 {
    oc * 4 * 4
}

/// vpux::calculateAlignedBuffersMemoryRequirement
/// (utils/swizzling_utils.cpp:47-89) at the arch's swizzling
/// alignments (const_utils.cpp:475-483): NPU37XX takes
/// (16384, 512), NPU40XX (32768, 1024), the 50XX+ class the plain
/// (64, 1) defaults.
fn calculate_aligned_buffers_memory_requirement(
    platform: Option<&str>,
    buffer_sizes: &[i64],
) -> i64 {
    let (offset_alignment, size_alignment): (i64, i64) = match platform {
        Some("NPU3720") => (16384, 512),
        Some("NPU5010") | Some("NPU6010") => (64, 1),
        _ => (32768, 1024),
    };
    if offset_alignment == 1 && size_alignment == 1 {
        return buffer_sizes.iter().sum();
    }
    // sort by the offset-alignment PADDING each buffer needs, largest
    // padding first (llvm::sort on the delta, descending)
    let mut ordered: Vec<(i64, i64)> = buffer_sizes
        .iter()
        .map(|&b| {
            let delta = if b % offset_alignment == 0 {
                0
            } else {
                offset_alignment - b % offset_alignment
            };
            (b, delta)
        })
        .collect();
    ordered.sort_by(|a, b| b.1.cmp(&a.1));
    let mut offset = 0i64;
    for (buff, _) in ordered {
        if offset % offset_alignment != 0 {
            offset += offset_alignment - offset % offset_alignment;
        }
        offset += if buff % size_alignment == 0 {
            buff
        } else {
            (buff / size_alignment + 1) * size_alignment
        };
    }
    offset
}

/// NDTypeInterface::getTotalAllocSize on the compact dense form: the
/// element count at the element width.
fn total_alloc_size(ty: &NdType) -> i64 {
    ty.num_elements().max(0) * (i64::from(ty.elem_type.bit_width() / 8)).max(1)
}

/// arch40xx::InterpolateExecutorOpModel::getPreferredExecutors
/// (NPU40XX/dialect/IE/interfaces/executor_op.cpp:24-46): non-4D and
/// the 3-channel exactly-2x form prefer SHAVE_ACT first; everything
/// else DPU first. The SHAVE_ACT-first form declines the SmallChannel
/// gate (:288-293).
fn interpolate_prefers_shave_act(input_shape: &[i64], output_shape: &[i64]) -> bool {
    if input_shape.len() != 4 {
        return true;
    }
    if input_shape[1] == 3
        && output_shape[2] == input_shape[2] * 2
        && output_shape[3] == input_shape[3] * 2
    {
        return true;
    }
    false
}

// ---------------------------------------------------------------------------
// The conversion gates (:143-350)
// ---------------------------------------------------------------------------

/// shouldConvertBilinearInterpolate (:143-259).
fn should_convert_bilinear_interpolate(
    ctx: &IrContext,
    op: OpId,
    attrs: &InterpAttrs,
    se_ptrs: bool,
    max_kernel_size: i64,
) -> Result<bool, String> {
    // (:146-148) — isScalesAsParameter: the scales OPERAND form has
    // dynamic output shapes; the substrate's parsed op carries no
    // scales operand (operandSegmentSizes [1, 0, 0, 0]), so the
    // value==nullptr arm is the only reachable one (false)
    // (:150-155) — the SEPtrs decline
    if se_ptrs && nearest::se_interpolate_is_supported(ctx, op, attrs, max_kernel_size) {
        return Ok(false);
    }
    let input_shape = ctx.value(ctx.op(op).operands[0]).ty.shape.raw().to_vec();
    let out_shape = ctx.value(ctx.op(op).results[0]).ty.shape.raw().to_vec();
    // (:157-168)
    let is_linear = attrs.mode == "LINEAR" || attrs.mode == "LINEAR_ONNX";
    if !is_linear || attrs.antialias {
        return Ok(false);
    }
    // (:170-178) — only 4D, N and C preserved
    if input_shape.len() != 4 {
        return Ok(false);
    }
    if input_shape[0] != out_shape[0] || input_shape[1] != out_shape[1] {
        return Ok(false);
    }
    // (:180-188) — the small-channel WA (C < the NCE alignment keeps
    // the interpolate on SHAVE — the SmallChannel sweep owns it)
    let alignment = nce_alignment(ctx.value(ctx.op(op).results[0]).ty.elem_type);
    if input_shape[1] < alignment {
        return Ok(false);
    }
    // (:190-194) — the runtime's own 1x1 fast path
    if input_shape[2] == 1 && input_shape[3] == 1 {
        return Ok(false);
    }
    // (:196-202) — both axes must upscale (E#95440 downscale WA)
    if !(out_shape[3] > input_shape[3] && out_shape[2] > input_shape[2]) {
        return Ok(false);
    }
    // (:204-217) — ALIGN_CORNERS through the (out-1)/(in-1) ratios
    if attrs.coord_mode == "ALIGN_CORNERS" {
        if (out_shape[3] - 1) % (input_shape[3] - 1) != 0
            || (out_shape[2] - 1) % (input_shape[2] - 1) != 0
        {
            return Ok(false);
        }
        let scale_w = (out_shape[3] - 1) / (input_shape[3] - 1);
        let scale_h = (out_shape[2] - 1) / (input_shape[2] - 1);
        return Ok(!(scale_w > 4 && scale_h > 4));
    }
    // (:219-228)
    if attrs.coord_mode == "TF_HALF_PIXEL_FOR_NN" {
        return Ok(false);
    }
    if attrs.coord_mode == "PYTORCH_HALF_PIXEL" && (out_shape[3] == 1 || out_shape[2] == 1) {
        return Ok(false);
    }
    // (:230-233) — N-times only
    if out_shape[3] % input_shape[3] != 0 || out_shape[2] % input_shape[2] != 0 {
        return Ok(false);
    }
    let scale_w = out_shape[3] / input_shape[3];
    let scale_h = out_shape[2] / input_shape[2];
    if attrs.coord_mode == "ASYMMETRIC" {
        // (:239-245) — the Deeplab-v3 WA: !(scaleW > 4 && scaleH > 4)
        Ok(!(scale_w > 4 && scale_h > 4))
    } else if attrs.coord_mode == "PYTORCH_HALF_PIXEL" || attrs.coord_mode == "HALF_PIXEL" {
        // (:246-255) — the conv kernel must stay <= 4
        if scale_w % 2 == 0 && scale_h % 2 == 0 {
            Ok(scale_w <= 2 && scale_h <= 2)
        } else if scale_w % 2 != 0 && scale_h % 2 != 0 {
            Ok(scale_w <= 3 && scale_h <= 3)
        } else {
            Ok(false)
        }
    } else {
        Ok(false)
    }
}

/// shouldConvertHalfPixelBilinearInterpolate (:261-350) — the
/// SmallChannel sweep's gate.
fn should_convert_half_pixel_bilinear_interpolate(
    ctx: &IrContext,
    op: OpId,
    attrs: &InterpAttrs,
    se_ptrs: bool,
    max_kernel_size: i64,
) -> Result<bool, String> {
    // (:263-273) — the scales-operand and SEPtrs declines (the same
    // substrate forms as the main gate)
    if se_ptrs && nearest::se_interpolate_is_supported(ctx, op, attrs, max_kernel_size) {
        return Ok(false);
    }
    let input_shape = ctx.value(ctx.op(op).operands[0]).ty.shape.raw().to_vec();
    let output_shape = ctx.value(ctx.op(op).results[0]).ty.shape.raw().to_vec();
    let input_ty = ctx.value(ctx.op(op).operands[0]).ty.clone();
    // (:283-285)
    let is_linear = attrs.mode == "LINEAR" || attrs.mode == "LINEAR_ONNX";
    if !is_linear || attrs.antialias {
        return Ok(false);
    }
    // (:287-293) — the executor gate: execs[0] == SHAVE_ACT declines
    // (arch40xx's InterpolateExecutorOpModel)
    if interpolate_prefers_shave_act(&input_shape, &output_shape) {
        return Ok(false);
    }
    // (:295-299) — the quantized case (E#104698)
    if input_ty.quant.is_some() {
        return Ok(false);
    }
    // (:301-308)
    if input_shape[0] != 1 {
        return Ok(false);
    }
    if input_shape[0] != output_shape[0] || input_shape[1] != output_shape[1] {
        return Ok(false);
    }
    // (:310-321) — AlignedChannelsOpInterface: the converted
    // convolution must not expand through the shapeCast
    // (arch37xx::AlignedChannelsOpModel's non-Convolution arm —
    // NCEInvariant::getAlignment)
    let alignment = nce_alignment(input_ty.elem_type);
    if input_shape[1] * input_shape[3] % alignment != 0 {
        return Ok(false);
    }
    if input_shape[1] * output_shape[2] % alignment != 0 {
        return Ok(false);
    }
    // (:323-326) — channel >= 8 takes the SEP-interp path
    if input_shape[1] >= 8 {
        return Ok(false);
    }
    // (:328-332)
    if input_shape[2] == 1 && input_shape[3] == 1 {
        return Ok(false);
    }
    // (:334-337)
    if attrs.coord_mode != "PYTORCH_HALF_PIXEL" && attrs.coord_mode != "HALF_PIXEL" {
        return Ok(false);
    }
    // (:339-349)
    let scaler_height = output_shape[2] / input_shape[2];
    let scaler_width = output_shape[3] / input_shape[3];
    if scaler_height != scaler_width || scaler_height > SMALL_CHANNEL_SUPPORT_SCALER {
        return Ok(false);
    }
    Ok(input_shape[2] * scaler_height == output_shape[2]
        && input_shape[3] * scaler_width == output_shape[3])
}

// ---------------------------------------------------------------------------
// The conv/pool creation helpers (:40-141 + quantization.cpp:854-917)
// ---------------------------------------------------------------------------

/// Const::createFloatConst (const/utils/utils.cpp:111-123): the f16
/// splat at the type's own element type (a ContentAttr with no
/// transforms — the print form `dense<..> : ty`).
fn create_float_const(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    ty: &NdType,
    value: f64,
) -> ValueId {
    let op = rw.create_before(
        anchor,
        OpName::new("const", "Declare"),
        vec![],
        vec![ty.clone()],
    );
    rw.ctx.op_mut(op).loc = Some(loc.to_string());
    let bytes =
        crate::vpux::lit::mlir::f64_to_elem_bytes(value, ty.elem_type).unwrap_or_else(|| vec![0]);
    let shared: std::sync::Arc<[u8]> = bytes.into();
    rw.ctx
        .set_attr(op, "content", Attribute::Bytes(shared.clone()));
    rw.ctx
        .set_attr(op, "content_bytes", Attribute::Bytes(shared));
    let dims = ty
        .shape
        .raw()
        .iter()
        .map(|d| d.to_string())
        .collect::<Vec<_>>()
        .join("x");
    let elem_name = crate::vpux::lit::mlir::print_elem_spelling(ty.elem_type);
    let base_type_text = if dims.is_empty() {
        format!("tensor<{elem_name}>")
    } else {
        format!("tensor<{dims}x{elem_name}>")
    };
    rw.ctx
        .set_attr(op, "lit_base_type", Attribute::Opaque(base_type_text));
    // the splat: ONE element standing for the count
    rw.ctx.set_attr(
        op,
        "lit_splat_count",
        Attribute::Int {
            value: ty.num_elements().max(0),
            width: 64,
        },
    );
    rw.ctx.op(op).results[0]
}

/// Const::buildWeightsConst (const/utils/utils.cpp:200-222): the f32
/// base window + castElemType(f16) + reorder(the weight type's order)
/// — the print form `dense<..> : tensor<Sxf32>, [#const.CastElemType
/// <f16>, #const.Reorder<#NAME>]`.
fn create_weights_const(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    weight_ty: &NdType,
    values: &[f32],
) -> ValueId {
    let op = rw.create_before(
        anchor,
        OpName::new("const", "Declare"),
        vec![],
        vec![weight_ty.clone()],
    );
    rw.ctx.op_mut(op).loc = Some(loc.to_string());
    // the MATERIALIZED window (f16 bytes in the weight order) + the
    // f32 base window the print shows
    let mut base: Vec<u8> = Vec::new();
    for &v in values {
        base.extend_from_slice(&v.to_le_bytes());
    }
    let mut materialized: Vec<u8> = Vec::new();
    for &v in values {
        let bits = f32_to_f16_bits(v);
        materialized.extend_from_slice(&bits.to_le_bytes());
    }
    let shared: std::sync::Arc<[u8]> = materialized.into();
    rw.ctx
        .set_attr(op, "content", Attribute::Bytes(shared.clone()));
    rw.ctx
        .set_attr(op, "content_bytes", Attribute::Bytes(shared));
    rw.ctx
        .set_attr(op, "lit_base_bytes", Attribute::Bytes(base.into()));
    let dims = weight_ty
        .shape
        .raw()
        .iter()
        .map(|d| d.to_string())
        .collect::<Vec<_>>()
        .join("x");
    rw.ctx.set_attr(
        op,
        "lit_base_type",
        Attribute::Opaque(format!("tensor<{dims}xf32>")),
    );
    rw.ctx.set_attr(
        op,
        "lit_splat_count",
        Attribute::Int {
            value: weight_ty.num_elements().max(0),
            width: 64,
        },
    );
    let order_name = weight_ty.order.canonical_name();
    let transforms = if order_name.is_empty() {
        "[#const.CastElemType<f16>]".to_string()
    } else {
        format!("[#const.CastElemType<f16>, #const.Reorder<#{order_name}>]")
    };
    rw.ctx
        .set_attr(op, "lit_transforms", Attribute::Opaque(transforms));
    rw.ctx.op(op).results[0]
}

/// f32 -> f16 bits, round-to-nearest-even (the CastElemType<f16>
/// materialization — the same rounding the lit parser's dense<f16>
/// form uses).
fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7fffff;
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 0x1f {
        return sign | 0x7c00; // inf
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let mant = mant | 0x800000;
        let shift = 14 - new_exp;
        let half = 1u32 << (shift - 1);
        let mut m = mant >> shift;
        if (mant & half) != 0 && ((mant & (3 * half - 1)) != 0 || (m & 1) != 0) {
            m += 1;
        }
        return sign | m as u16;
    }
    let mut half = (((new_exp as u32) << 10) | (mant >> 13)) as u16;
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (half & 1) != 0) {
        half += 1;
    }
    sign | half
}

/// getStorageParams for the low-fp storage class
/// (utils/quantization.cpp:986-1020 — the storage range): f8E4M3FN is
/// [-448, 448].
fn low_fp_storage_range(low_fp: &str) -> Option<(f64, f64)> {
    match low_fp.trim() {
        "f8E4M3FN" | "f8E4M3FNUZ" | "f8E5M2" => Some((-448.0, 448.0)),
        "f4E2M1" => Some((-6.0, 6.0)),
        _ => None,
    }
}

/// IE::createFQScaling (IE/utils/quantization.cpp:874-917): the FQ
/// that scales `input` by `scale_factor` — the levels window [0,
/// levels-1, (levels-1)*scale] or the low-fp storage range scaled on
/// the output side; the low/high consts are SCALAR tensors at the
/// element type.
#[allow(clippy::too_many_arguments)]
fn create_fq_scaling(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    input: ValueId,
    scale_factor: f64,
    elem: ElemType,
    levels_or_low_fp: &Attribute,
    auto_broadcast: Option<Attribute>,
) -> Result<ValueId, String> {
    // (:877-878) — VPUX_THROW_WHEN(scaleFactor > 1.0f, ...)
    if scale_factor > 1.0 {
        return Err(format!(
            "Superunitary scaling factor causes FQ to overflow: {scale_factor} > 1.0"
        ));
    }
    // the scalar const type: RankedTensorType::get({}, elemType)
    let mut fq_arg_ty = NdType::new(
        Shape(vec![]),
        DimsOrder::from_num_dims(0),
        elem,
        MemoryKind::DDR,
    );
    fq_arg_ty.order_explicit = false;
    let input_ty = rw.ctx.value(input).ty.clone();
    let levels_attr;
    let (in_low, in_high, out_low, out_high);
    match levels_or_low_fp {
        Attribute::Int { value, .. } => {
            // (:881-884) — VPUX_THROW_WHEN(levels != 256 && != 255)
            let levels = *value;
            if levels != 256 && levels != 255 {
                return Err(format!("Got (currently) unsupported levels: {levels}"));
            }
            // (:886-888)
            let low = create_float_const(rw, anchor, loc, &fq_arg_ty, 0.0);
            let in_high_v = create_float_const(rw, anchor, loc, &fq_arg_ty, (levels - 1) as f64);
            let out_high_v = create_float_const(
                rw,
                anchor,
                loc,
                &fq_arg_ty,
                (levels - 1) as f64 * scale_factor,
            );
            levels_attr = Attribute::Int {
                value: levels,
                width: 64,
            };
            (in_low, in_high, out_low, out_high) = (low, in_high_v, low, out_high_v);
        }
        Attribute::Opaque(t) => {
            // (:892-907) — the low-fp case: the storage range scaled on
            // the output side
            let (low_val, high_val) =
                low_fp_storage_range(t).ok_or_else(|| format!("Unsupported lowFpType '{t}'"))?;
            let in_low_v = create_float_const(rw, anchor, loc, &fq_arg_ty, low_val);
            let in_high_v = create_float_const(rw, anchor, loc, &fq_arg_ty, high_val);
            let out_low_v = create_float_const(rw, anchor, loc, &fq_arg_ty, low_val * scale_factor);
            let out_high_v =
                create_float_const(rw, anchor, loc, &fq_arg_ty, high_val * scale_factor);
            levels_attr = Attribute::Opaque(t.clone());
            (in_low, in_high, out_low, out_high) = (in_low_v, in_high_v, out_low_v, out_high_v);
        }
        _ => {
            // (:912) — VPUX_THROW: neither levels nor lowFpType
            return Err("Neither levels nor lowFpType were provided.".to_string());
        }
    }
    // (:889-891 / :908-910) — the FQ over the input at its own type
    let fq = rw.create_before(
        anchor,
        FAKE_QUANTIZE(),
        vec![input, in_low, in_high, out_low, out_high],
        vec![input_ty],
    );
    rw.ctx.op_mut(fq).loc = Some(loc.to_string());
    rw.ctx.set_attr(fq, "levels_or_low_fp_type", levels_attr);
    if let Some(ab) = auto_broadcast {
        rw.ctx.set_attr(fq, "auto_broadcast", ab);
    }
    Ok(rw.ctx.op(fq).results[0])
}

/// createAverageConv (:40-83): the block-diagonal [OC, IC, KY, KX]
/// f32 weights (OC == IC — the plain Convolution simulating the
/// depthwise form) + IE.Convolution over the padded core.
#[allow(clippy::too_many_arguments)]
fn create_average_conv(
    rw: &mut PatternRewriter,
    anchor: OpId,
    input: ValueId,
    kernel_shape: (i64, i64),
    loc: &str,
    conv_stride_h: i64,
    output_shape: &[i64],
) -> Result<ValueId, String> {
    // (:43-47)
    let in_ty = rw.ctx.value(input).ty.clone();
    let in_shape = in_ty.shape.raw().to_vec();
    let (oc, ic) = (in_shape[1], in_shape[1]);
    let (ky, kx) = kernel_shape;
    // (:54-64) — the block-diagonal weights
    let weight_real_val = 1.0f32 / (ky * kx) as f32;
    let weight_shape = vec![oc, ic, ky, kx];
    let mut weights = vec![0.0f32; (oc * ic * ky * kx) as usize];
    for i in 0..oc {
        let begin = (i * ky * kx + i * ic * ky * kx) as usize;
        let end = begin + (ky * kx) as usize;
        for w in &mut weights[begin..end] {
            *w = weight_real_val;
        }
    }
    // (:66-73) — the OYXI (= NHWC-code) weight type; the identity
    // print elides it, the lit SmallChannel cases pin #NHWC
    let mut weight_ty = NdType::new(
        Shape(weight_shape),
        DimsOrder::from_code(0x1342)?,
        in_ty.elem_type,
        in_ty.mem_kind,
    );
    weight_ty.order_explicit = true;
    let weight = create_weights_const(rw, anchor, loc, &weight_ty, &weights);
    // (:75-81)
    let mut out_ty = in_ty.clone();
    out_ty.shape = Shape(output_shape.to_vec());
    let conv = rw.create_before(
        anchor,
        OpName::new("IE", "Convolution"),
        vec![input, weight],
        vec![out_ty],
    );
    rw.ctx.op_mut(conv).loc = Some(append_loc_str(loc, "interpolate_conv"));
    for (key, v) in [
        ("strides", vec![conv_stride_h, 1]),
        ("pads_begin", vec![0, 0]),
        ("pads_end", vec![0, 0]),
        ("dilations", vec![1, 1]),
    ] {
        rw.ctx.set_attr(conv, key, Attribute::IntArray(v));
    }
    Ok(rw.ctx.op(conv).results[0])
}

/// createAverageDWConv (:85-127): the depthwise [C, 1, KY, KX] weights
/// (1.0 under an input FQ — the scale rides the FQ window — else the
/// 1/(KY*KX) splat) + IE.GroupConvolution groups=C.
#[allow(clippy::too_many_arguments)]
fn create_average_dw_conv(
    rw: &mut PatternRewriter,
    anchor: OpId,
    input: ValueId,
    kernel_shape: (i64, i64),
    loc: &str,
    input_fq: Option<OpId>,
    conv_stride_h: i64,
    conv_stride_w: i64,
) -> Result<ValueId, String> {
    // (:88-93)
    let in_ty = rw.ctx.value(input).ty.clone();
    let in_shape = in_ty.shape.raw().to_vec();
    let c = in_shape[1];
    let (ky, kx) = kernel_shape;
    // (:97-102) — the weights: 1.0 under an input FQ, the average
    // splat otherwise
    let weights_scale_factor = 1.0f64 / (ky * kx) as f64;
    let weight_real_val = if input_fq.is_some() {
        1.0
    } else {
        weights_scale_factor
    };
    let weight_shape = vec![c, 1, ky, kx];
    let weight_ty = NdType::new(
        Shape(weight_shape),
        DimsOrder::from_num_dims(4),
        in_ty.elem_type,
        in_ty.mem_kind,
    );
    let mut weights = create_float_const(rw, anchor, loc, &weight_ty, weight_real_val);
    // (:104-118) — the FQ scaling over the weights
    if let Some(fq) = input_fq {
        let levels_or_low_fp = rw.ctx.get_attr(fq, "levels_or_low_fp_type").cloned();
        let auto_broadcast = rw.ctx.get_attr(fq, "auto_broadcast").cloned();
        if let Some(l) = levels_or_low_fp {
            weights = create_fq_scaling(
                rw,
                anchor,
                loc,
                weights,
                weights_scale_factor,
                in_ty.elem_type,
                &l,
                auto_broadcast,
            )?;
        }
    }
    // (:120-126) — the GroupConvolution (the inferred output: the
    // conv window over the unpadded input)
    let out_h = (in_shape[2] - ky) / conv_stride_h + 1;
    let out_w = (in_shape[3] - kx) / conv_stride_w + 1;
    let mut out_shape = in_shape.clone();
    out_shape[2] = out_h;
    out_shape[3] = out_w;
    let mut out_ty = in_ty;
    out_ty.shape = Shape(out_shape);
    let conv = rw.create_before(
        anchor,
        OpName::new("IE", "GroupConvolution"),
        vec![input, weights],
        vec![out_ty],
    );
    rw.ctx.op_mut(conv).loc = Some(append_loc_str(
        loc,
        &format!("interpolate_GroupConv_{ky}_{kx}"),
    ));
    for (key, v) in [
        ("strides", vec![conv_stride_h, conv_stride_w]),
        ("pads_begin", vec![0, 0]),
        ("pads_end", vec![0, 0]),
        ("dilations", vec![1, 1]),
    ] {
        rw.ctx.set_attr(conv, key, Attribute::IntArray(v));
    }
    rw.ctx.set_attr(
        conv,
        "groups",
        Attribute::Int {
            value: c,
            width: 64,
        },
    );
    Ok(rw.ctx.op(conv).results[0])
}

/// createMaxPool (:129-141): the 1x1 FLOOR identity pool (the
/// non-CMX-concat V2 center).
fn create_max_pool(rw: &mut PatternRewriter, anchor: OpId, input: ValueId, loc: &str) -> ValueId {
    let out_ty = rw.ctx.value(input).ty.clone();
    let pool = rw.create_before(
        anchor,
        OpName::new("IE", "MaxPool"),
        vec![input],
        vec![out_ty],
    );
    rw.ctx.op_mut(pool).loc = Some(loc.to_string());
    for (key, v) in [
        ("kernel_size", vec![1, 1]),
        ("strides", vec![1, 1]),
        ("pads_begin", vec![0, 0]),
        ("pads_end", vec![0, 0]),
    ] {
        rw.ctx.set_attr(pool, key, Attribute::IntArray(v));
    }
    rw.ctx.set_attr(
        pool,
        "rounding_type",
        Attribute::Opaque("#IE.rounding_type<FLOOR>".into()),
    );
    rw.ctx.op(pool).results[0]
}

// ---------------------------------------------------------------------------
// The patterns
// ---------------------------------------------------------------------------

/// BilinearInterpolateOpConverter (:373-541).
struct BilinearInterpolateOpConverter {
    se_ptrs: bool,
    max_kernel_size: i64,
}

impl RewritePattern for BilinearInterpolateOpConverter {
    fn name(&self) -> &'static str {
        "ConvertBilinearToStridedConcatAndConvPass::BilinearInterpolateOpConverter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_bilinear_to_strided_concat_and_conv.cpp:373-541"
    }
    fn benefit(&self) -> u32 {
        1 // vpux::benefitLow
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
        // (:421-423)
        if !should_convert_bilinear_interpolate(
            rw.ctx,
            op,
            &attrs,
            self.se_ptrs,
            self.max_kernel_size,
        )? {
            return Ok(false);
        }
        // (:426-429) — the owned snapshots
        let input = rw.ctx.op(op).operands[0];
        let input_shape = rw.ctx.value(input).ty.shape.raw().to_vec();
        let out_shape = rw
            .ctx
            .value(rw.ctx.op(op).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        let coord_mode = attrs.coord_mode.clone();
        // (:431-456) — the scale ratios
        let mut is_align_corners = false;
        let scale_w;
        let scale_h;
        let is_both_upscale = out_shape[3] > input_shape[3] && out_shape[2] > input_shape[2];
        if is_both_upscale {
            if coord_mode == "ALIGN_CORNERS" {
                is_align_corners = true;
                scale_w = (out_shape[3] - 1) / (input_shape[3] - 1);
                scale_h = (out_shape[2] - 1) / (input_shape[2] - 1);
            } else {
                scale_w = out_shape[3] / input_shape[3];
                scale_h = out_shape[2] / input_shape[2];
            }
        } else if input_shape[3] > out_shape[3] && input_shape[2] > out_shape[2] {
            // (:450-453) — the downscale ratios (unreachable: the
            // gate's E#95440 decline)
            scale_w = input_shape[3] / out_shape[3];
            scale_h = input_shape[2] / out_shape[2];
        } else {
            // (:454-455) — VPUX_THROW: mixed scaling
            return Err("Interpolate H and W must be both upscale or downscale".to_string());
        }
        // (:458-508) — the parameter window per coordinate mode
        let (mut stride_params_w, mut forward_pad_params_w, mut kernel_params_w) =
            (1i64, 1i64, 1i64);
        let (mut stride_params_h, mut forward_pad_params_h, mut kernel_params_h) =
            (1i64, 1i64, 1i64);
        if coord_mode == "PYTORCH_HALF_PIXEL" || coord_mode == "HALF_PIXEL" {
            if scale_w % 2 == 0 {
                stride_params_w = 2;
                forward_pad_params_w = 1 - scale_w;
                kernel_params_w = 2 * scale_w;
            } else {
                stride_params_w = 1;
                forward_pad_params_w = (1 - scale_w) / 2;
                kernel_params_w = scale_w;
            }
            if scale_h % 2 == 0 {
                stride_params_h = 2;
                forward_pad_params_h = 1 - scale_h;
                kernel_params_h = 2 * scale_h;
            } else {
                stride_params_h = 1;
                forward_pad_params_h = (1 - scale_h) / 2;
                kernel_params_h = scale_h;
            }
        }
        if coord_mode == "ASYMMETRIC" || is_align_corners {
            stride_params_w = 1;
            forward_pad_params_w = 0;
            kernel_params_w = scale_w;
            stride_params_h = 1;
            forward_pad_params_h = 0;
            kernel_params_h = scale_h;
        }
        let forward_pad_w = -forward_pad_params_w;
        let back_pad_w = forward_pad_params_w + kernel_params_w - stride_params_w;
        let forward_pad_h = -forward_pad_params_h;
        let back_pad_h = forward_pad_params_h + kernel_params_h - stride_params_h;
        let up_sample_w = kernel_params_w;
        let up_sample_h = kernel_params_h;
        let conv_kernel_shape_h = kernel_params_h;
        let conv_kernel_shape_w = kernel_params_w;

        // (:510) — the input FQ (the weights' FQ scaling template)
        let input_fq = rw
            .ctx
            .defining_op(input)
            .filter(|&o| rw.ctx.op(o).name == FAKE_QUANTIZE());

        // (:512-523) — the nearest core: the strided-concat pair
        let width_slices: Vec<ValueId> = vec![input; up_sample_w as usize];
        let new_op = if width_slices.len() != 1 {
            nearest::create_concat(
                rw,
                op,
                &take_op_loc(rw.ctx, op, "wslices_concat"),
                width_slices.clone(),
                3,
                1,
                up_sample_w,
            )?
        } else {
            width_slices[0]
        };
        let height_slices: Vec<ValueId> = vec![new_op; up_sample_h as usize];
        let nearest_interpolate_out = if height_slices.len() != 1 {
            nearest::create_concat(
                rw,
                op,
                &take_op_loc(rw.ctx, op, "hslices_concat"),
                height_slices,
                2,
                1,
                up_sample_h,
            )?
        } else {
            new_op
        };

        // (:525-533) — the boundary windows (ALIGN_CORNERS skips them)
        let mut tensor_padded = nearest_interpolate_out;
        if !is_align_corners {
            let tensor_padded_width = if scale_w - 1 > 0 {
                nearest::create_padding(
                    rw,
                    op,
                    nearest_interpolate_out,
                    3,
                    forward_pad_w,
                    back_pad_w,
                    "pad_w",
                )?
            } else {
                nearest_interpolate_out
            };
            tensor_padded = if scale_h - 1 > 0 {
                nearest::create_padding(
                    rw,
                    op,
                    tensor_padded_width,
                    2,
                    forward_pad_h,
                    back_pad_h,
                    "pad_wh",
                )?
            } else {
                tensor_padded_width
            };
        }

        // (:535-538) — the depthwise average conv
        let dw_conv = create_average_dw_conv(
            rw,
            op,
            tensor_padded,
            (conv_kernel_shape_h, conv_kernel_shape_w),
            &rw.ctx.op(op).loc.clone().unwrap_or_default(),
            input_fq,
            stride_params_h,
            stride_params_w,
        )?;
        rw.replace_op(op, &[dw_conv]);
        Ok(true)
    }
}

/// BilinearInterpolateOpConverterV2 (:392-689) — the 2x2 ASYMMETRIC
/// fast path (E#49791).
struct BilinearInterpolateOpConverterV2 {
    se_ptrs: bool,
    max_kernel_size: i64,
    platform: Option<&'static str>,
}

impl RewritePattern for BilinearInterpolateOpConverterV2 {
    fn name(&self) -> &'static str {
        "ConvertBilinearToStridedConcatAndConvPass::BilinearInterpolateOpConverterV2"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_bilinear_to_strided_concat_and_conv.cpp:392-689"
    }
    fn benefit(&self) -> u32 {
        2 // vpux::benefitMid — the V2 sweep runs first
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
        // (:552-559)
        if !should_convert_bilinear_interpolate(
            rw.ctx,
            op,
            &attrs,
            self.se_ptrs,
            self.max_kernel_size,
        )? {
            return Ok(false);
        }
        // (:557-559) — the single-use fast path
        let output = rw.ctx.op(op).results[0];
        if rw.ctx.value(output).uses.len() != 1 {
            return Ok(false);
        }
        // (:561-573) — the 2x2 ASYMMETRIC form only
        let input = rw.ctx.op(op).operands[0];
        let input_shape = rw.ctx.value(input).ty.shape.raw().to_vec();
        let out_shape = rw.ctx.value(output).ty.shape.raw().to_vec();
        let scale_w = out_shape[3] / input_shape[3];
        let scale_h = out_shape[2] / input_shape[2];
        if scale_w != V2_SUPPORTED_SCALE
            || scale_h != V2_SUPPORTED_SCALE
            || attrs.coord_mode != "ASYMMETRIC"
        {
            return Ok(false);
        }
        // (:575-581) — the channel-alignment gate (the four extra
        // convs make unaligned channels expensive)
        let alignment = nce_alignment(rw.ctx.value(output).ty.elem_type);
        if input_shape[1] % alignment != 0 {
            return Ok(false);
        }
        // (:583-585)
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
        let location = rw.ctx.op(op).loc.clone().unwrap_or_default();
        // (:588-592) — the right/bottom boundary pads (forward 0)
        let concat_w = nearest::create_padding(rw, op, input, 3, 0, scale_w - 1, "concat_width")?;
        let concat_wh = nearest::create_padding(rw, op, concat_w, 2, 0, scale_h - 1, "concat_ch")?;
        // (:594-604) — the left slice
        let concat_wh_shape = rw.ctx.value(concat_wh).ty.shape.raw().to_vec();
        let offsets = vec![0i64; concat_wh_shape.len()];
        let mut sizes = concat_wh_shape.clone();
        if sizes[3] <= 1 {
            return Ok(false);
        }
        sizes[3] -= 1;
        let left_slice = nearest::create_slice(
            rw,
            op,
            &append_loc_str(&location, "left_slice"),
            concat_wh,
            &offsets,
            &sizes,
        );
        // (:605-613) — the conv+FQ wrap factory
        let conv_stride_h = 1;
        let conv_stride_w = 1;
        // (:615-640) — canUseCmxConcat
        let can_use_cmx_concat = {
            let out_ty = rw.ctx.value(output).ty.clone();
            let weight_table = weights_table_size(input_shape[1]);
            let mut out_size = total_alloc_size(&out_ty) / scale_h;
            let mut in_size = out_size / scale_w;
            let mut weights_size = input_shape[1] * i64::from(out_ty.elem_type.bit_width() / 8);
            let type_size_factor = 2;
            if input_fq.is_some() {
                in_size /= type_size_factor;
                weights_size /= type_size_factor;
            }
            if output_fq.is_some() {
                out_size /= type_size_factor;
            }
            let buffers = [in_size, out_size, weights_size, weight_table];
            calculate_aligned_buffers_memory_requirement(self.platform, &buffers)
                <= total_cmx_size(self.platform)
        };
        // the closure form over the borrow checker: a small local fn
        // is not possible (needs rw), so the getAverageDWConv body is
        // inlined per call site below with the FQ wrap
        let get_average_dw_conv = |rw: &mut PatternRewriter,
                                   input: ValueId,
                                   kernel: (i64, i64),
                                   loc_suffix: &str|
         -> Result<ValueId, String> {
            let dw = create_average_dw_conv(
                rw,
                op,
                input,
                kernel,
                &append_loc_str(&location, loc_suffix),
                input_fq,
                conv_stride_h,
                conv_stride_w,
            )?;
            if let Some(out_fq) = output_fq {
                let fq_loc = take_op_loc(rw.ctx, out_fq, &format!("fq_{loc_suffix}_out"));
                if let Some(fq_result) = nearest::create_fq(rw, op, dw, out_fq, &fq_loc) {
                    return Ok(fq_result);
                }
            }
            Ok(dw)
        };
        // (:642-649) — the center: the 1x1 DW conv when the CMX
        // concat fits (uniform DPU tasks), the MaxPool otherwise
        let origin_copy = if can_use_cmx_concat {
            get_average_dw_conv(rw, input, (1, 1), "center")?
        } else {
            create_max_pool(rw, op, input, &append_loc_str(&location, "as_maxpool"))
        };
        // (:651-658) — the three averaging convs
        let average_pool_over_w = get_average_dw_conv(rw, concat_w, (1, 2), "over_w")?;
        let average_pool_over_h = get_average_dw_conv(rw, left_slice, (2, 1), "over_h")?;
        let average_pool_over_wh = get_average_dw_conv(rw, concat_wh, (2, 2), "over_wh")?;
        // (:660-670) — the W joins
        let join_over_w0 = nearest::create_concat(
            rw,
            op,
            &append_loc_str(&location, "concat_w0"),
            vec![origin_copy, average_pool_over_w],
            3,
            1,
            2,
        )?;
        let join_over_w1 = nearest::create_concat(
            rw,
            op,
            &append_loc_str(&location, "concat_w1"),
            vec![average_pool_over_h, average_pool_over_wh],
            3,
            1,
            2,
        )?;
        // (:672-679) — the CMX-concat arm: uniform DW convs + the FQ
        // wraps (w1 first, w0 second — the reference's own order)
        let (mut join_over_w0, mut join_over_w1) = (join_over_w0, join_over_w1);
        if can_use_cmx_concat {
            // (:673-674) — W0's chain completes before W1's (the
            // reference's own CHECK order)
            join_over_w0 = get_average_dw_conv(rw, join_over_w0, (1, 1), "over_w0")?;
            join_over_w1 = get_average_dw_conv(rw, join_over_w1, (1, 1), "over_w1")?;
            if let Some(out_fq) = output_fq {
                let fq_loc = take_op_loc(rw.ctx, out_fq, "fq_w1");
                if let Some(r) = nearest::create_fq(rw, op, join_over_w1, out_fq, &fq_loc) {
                    join_over_w1 = r;
                }
                let fq_loc = take_op_loc(rw.ctx, out_fq, "fq_w0");
                if let Some(r) = nearest::create_fq(rw, op, join_over_w0, out_fq, &fq_loc) {
                    join_over_w0 = r;
                }
            }
        }
        // (:681-686) — the H join
        let join_over_h = nearest::create_concat(
            rw,
            op,
            &append_loc_str(&location, "concat_h"),
            vec![join_over_w0, join_over_w1],
            2,
            1,
            2,
        )?;
        rw.replace_op(op, &[join_over_h]);
        Ok(true)
    }
}

/// SmallChannelPytorchHalfPixelBilinearInterpolateOpConverter
/// (:692-850) — the <8-channel PYTORCH/HALF_PIXEL path: two H-only
/// slice-concat-conv stages in NHWC, joined by the NHCW MemPermute.
struct SmallChannelPytorchHalfPixelBilinearInterpolateOpConverter {
    se_ptrs: bool,
    max_kernel_size: i64,
}

impl RewritePattern for SmallChannelPytorchHalfPixelBilinearInterpolateOpConverter {
    fn name(&self) -> &'static str {
        "ConvertBilinearToStridedConcatAndConvPass::SmallChannelPytorchHalfPixelBilinearInterpolateOpConverter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_bilinear_to_strided_concat_and_conv.cpp:692-850"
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
        // (:773-775)
        if !should_convert_half_pixel_bilinear_interpolate(
            rw.ctx,
            op,
            &attrs,
            self.se_ptrs,
            self.max_kernel_size,
        )? {
            return Ok(false);
        }
        // (:783-807) — the H-window parameters (the V1 form at a
        // single axis)
        let input = rw.ctx.op(op).operands[0];
        let input_shape = rw.ctx.value(input).ty.shape.raw().to_vec();
        let output_shape = rw
            .ctx
            .value(rw.ctx.op(op).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        let scale_h = output_shape[2] / input_shape[2];
        let (stride_params_h, forward_pad_params_h, kernel_params_h) = if scale_h % 2 == 0 {
            (2, 1 - scale_h, 2 * scale_h)
        } else {
            (1, (1 - scale_h) / 2, scale_h)
        };
        let forward_pad_h = -forward_pad_params_h;
        let back_pad_h = forward_pad_params_h + kernel_params_h - stride_params_h;
        let up_sample_h = kernel_params_h;
        let conv_kernel_shape_h = kernel_params_h;
        let conv_stride_h = stride_params_h;
        // (:809-828) — the slice-concat-conv stage factory
        let create_slice_concat_conv =
            |rw: &mut PatternRewriter, inp: ValueId, loc_suffix: &str| -> Result<ValueId, String> {
                let height_slices: Vec<ValueId> = vec![inp; up_sample_h as usize];
                let nearest_interpolate_out = if height_slices.len() != 1 {
                    nearest::create_concat(
                        rw,
                        op,
                        &take_op_loc(rw.ctx, op, &format!("{loc_suffix}_slices_concat")),
                        height_slices,
                        2, // Dims4D::Act::H
                        1,
                        up_sample_h,
                    )?
                } else {
                    height_slices[0]
                };
                let tensor_padded = nearest::create_padding(
                    rw,
                    op,
                    nearest_interpolate_out,
                    2,
                    forward_pad_h,
                    back_pad_h,
                    &format!("pad_h_{loc_suffix}"),
                )?;
                let in_shape = rw.ctx.value(inp).ty.shape.raw().to_vec();
                let output_shape_on_h =
                    vec![in_shape[0], in_shape[1], in_shape[2] * scale_h, in_shape[3]];
                create_average_conv(
                    rw,
                    op,
                    tensor_padded,
                    (conv_kernel_shape_h, 1),
                    &take_op_loc(rw.ctx, op, &format!("{loc_suffix}_avgconv")),
                    conv_stride_h,
                    &output_shape_on_h,
                )
            };
        // (:830-841) — the NHWC frame + the NHCW memory permutation
        let nhwc = DimsOrder::from_code(0x1342)?;
        let nwhc = DimsOrder::from_code(0x1432)?;
        let mem_perm = get_permutation_from_orders(&nhwc, &nwhc);
        let input_reorder = create_reorder(rw, op, input, &nhwc, "reorder_in_to_NWHC");
        let interpolate_h1 = create_slice_concat_conv(rw, input_reorder, "H1")?;
        let mem_permute1 =
            create_mem_permute(rw, op, interpolate_h1, &nhwc, &mem_perm, "mem_perm_H1")?;
        let interpolate_h2 = create_slice_concat_conv(rw, mem_permute1, "H2")?;
        let mem_permute2 =
            create_mem_permute(rw, op, interpolate_h2, &nhwc, &mem_perm, "mem_perm_H2")?;
        // (:843-844) — the NCHW exit reorder (the identity print elides
        // the order attr)
        let nchw = DimsOrder::from_num_dims(4);
        let output_reorder = create_reorder(rw, op, mem_permute2, &nchw, "reorder_out_to_NCHW");
        rw.replace_op(op, &[output_reorder]);
        Ok(true)
    }
}

/// getPermutationFromOrders (utils/permute_utils.cpp:133-143): the
/// memory-position permutation taking `in_order`'s layout to
/// `out_order`'s.
fn get_permutation_from_orders(in_order: &DimsOrder, out_order: &DimsOrder) -> Vec<i64> {
    let in_perm = in_order.to_permutation();
    let out_perm = out_order.to_permutation();
    out_perm
        .iter()
        .map(|d| in_perm.iter().position(|p| p.0 == d.0).unwrap() as i64)
        .collect()
}

/// IE::ReorderOp::create's inferred type: the input's frame at
/// dst_order (getTensorAttr keeps the explicit non-identity orders).
fn create_reorder(
    rw: &mut PatternRewriter,
    anchor: OpId,
    input: ValueId,
    dst_order: &DimsOrder,
    loc_suffix: &str,
) -> ValueId {
    let mut out_ty = rw.ctx.value(input).ty.clone();
    out_ty.order = *dst_order;
    out_ty.order_explicit = !dst_order.is_identity();
    let reorder = rw.create_before(
        anchor,
        OpName::new("IE", "Reorder"),
        vec![input],
        vec![out_ty],
    );
    rw.ctx.op_mut(reorder).loc = Some(take_op_loc(rw.ctx, anchor, loc_suffix));
    rw.ctx.set_attr(
        reorder,
        "dstOrder",
        Attribute::Opaque(format!("#{}", dst_order.canonical_name())),
    );
    rw.ctx.op(reorder).results[0]
}

/// IE::MemPermuteOp::create's inferred type
/// (mem_permute.cpp:31-43 inferPermuteReturnTypeComponents —
/// IE/utils/permute_infer.cpp:14-30): the input's memory shape
/// permuted by mem_perm, read back at dst_order.
fn create_mem_permute(
    rw: &mut PatternRewriter,
    anchor: OpId,
    input: ValueId,
    dst_order: &DimsOrder,
    mem_perm: &[i64],
    loc_suffix: &str,
) -> Result<ValueId, String> {
    let in_ty = rw.ctx.value(input).ty.clone();
    // toMemoryOrder -> applyPerm(mem_perm) -> toLogicalOrder
    // (permute_infer.cpp:21-25)
    let in_mem = in_ty.order.to_memory_order(&in_ty.shape);
    let out_mem: crate::vpux::ir::types::MemShape = (0..in_mem.len())
        .map(|i| in_mem[mem_perm[i] as usize])
        .collect();
    let out_shape = dst_order.to_logical_order(&out_mem);
    let mut out_ty = in_ty.clone();
    out_ty.shape = out_shape;
    out_ty.order = *dst_order;
    out_ty.order_explicit = !dst_order.is_identity();
    let perm = rw.create_before(
        anchor,
        OpName::new("IE", "MemPermute"),
        vec![input],
        vec![out_ty],
    );
    rw.ctx.op_mut(perm).loc = Some(take_op_loc(rw.ctx, anchor, loc_suffix));
    rw.ctx.set_attr(
        perm,
        "dst_order",
        Attribute::Opaque(format!("#{}", dst_order.canonical_name())),
    );
    // the permutation's own canonical DimsOrder name (getCanonicalName
    // of the mem-position map — #NHCW for the NHWC->NWHC exchange)
    let mut code = 0u64;
    for &d in mem_perm {
        code = code * 16 + (d as u64 + 1);
    }
    let name = DimsOrder::from_code(code)
        .map(|o| o.canonical_name().to_string())
        .unwrap_or_else(|_| format!("{mem_perm:?}"));
    rw.ctx
        .set_attr(perm, "mem_perm", Attribute::Opaque(format!("#{name}")));
    Ok(rw.ctx.op(perm).results[0])
}

pub struct ConvertBilinearToStridedConcatAndConvPass;

impl Pass for ConvertBilinearToStridedConcatAndConvPass {
    fn name(&self) -> &'static str {
        "IE.convert-bilinear-to-strided-concat-and-conv"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_bilinear_to_strided_concat_and_conv.cpp:356-893 + pipelines.cpp:385"
    }
    fn run(&mut self, module: &mut IrContext, ctx: &PassContext) -> Result<(), PassError> {
        // (:861) — config::hasEnableSEPtrsOperations(moduleOp)
        let se_ptrs = nearest::has_enable_se_ptrs_operations(module);
        let max_kernel_size = nearest::max_kernel_size_for(ctx.platform);
        for body in func_bodies(module) {
            // (:863-870) — the first sweep: V2 (benefitMid) before V1
            // (benefitLow)
            let mut set = PatternSet::new();
            set.add(Box::new(BilinearInterpolateOpConverterV2 {
                se_ptrs,
                max_kernel_size,
                platform: ctx.platform,
            }));
            set.add(Box::new(BilinearInterpolateOpConverter {
                se_ptrs,
                max_kernel_size,
            }));
            walk_and_apply_patterns(module, body, set).map_err(|e| PassError {
                pass: self.name(),
                message: e,
            })?;
            // (:872-882) — the second sweep: the SmallChannel path
            let mut small = PatternSet::new();
            small.add(Box::new(
                SmallChannelPytorchHalfPixelBilinearInterpolateOpConverter {
                    se_ptrs,
                    max_kernel_size,
                },
            ));
            walk_and_apply_patterns(module, body, small).map_err(|e| PassError {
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
        let src = build(ctx, OpName::new("IE", "Identity"), vec![], t, body);
        ctx.op(src).results[0]
    }

    fn ret(ctx: &mut IrContext, value: ValueId, body: BlockId) -> OpId {
        let mut b = OpBuilder::new(ctx);
        b.create(OpName::new("func", "return"), vec![value], vec![], body)
    }

    fn interp_attr(mode: &str, coord: &str, nearest: &str) -> String {
        format!(
            "#IE.Interpolate<antialias = false, coord_mode = <{coord}>, \
             cube_coeff = -7.500000e-01 : f64, mode = <{mode}>, \
             nearest_mode = <{nearest}>, pads_begin = [0, 0, 0, 0], \
             pads_end = [0, 0, 0, 0], shape_calc_mode = <SCALES>>"
        )
    }

    fn interpolate(
        ctx: &mut IrContext,
        in_v: ValueId,
        out_t: NdType,
        attr: &str,
        body: BlockId,
    ) -> OpId {
        let op = build(ctx, INTERPOLATE(), vec![in_v], out_t, body);
        ctx.set_attr(op, "attr", Attribute::Opaque(attr.into()));
        ctx.set_attr(op, "axes_attr", Attribute::IntArray(vec![2, 3]));
        ctx.set_attr(
            op,
            "operandSegmentSizes",
            Attribute::IntArray(vec![1, 0, 0, 0]),
        );
        ctx.set_attr(op, "scales_attr", Attribute::FloatArray(vec![2.0, 2.0]));
        ctx.set_attr(op, "sizes_attr", Attribute::IntArray(vec![0, 0]));
        ctx.op_mut(op).loc = Some("loc".into());
        op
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

    /// The V1 PYTORCH_HALF_PIXEL 2x form (the ConvertBilinearToStrided
    /// ConcatAndConv_V1 lit shape): the 4-stride concat pair, the
    /// boundary windows, one 4x4/2x2 depthwise GroupConvolution over
    /// the 0.25-splat weights.
    #[test]
    fn test_v1_pytorch_half_pixel() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let in_v = arg(&mut ctx, ty(vec![1, 20, 96, 176], ElemType::F16), body);
        let interp = interpolate(
            &mut ctx,
            in_v,
            ty(vec![1, 20, 192, 352], ElemType::F16),
            &interp_attr("LINEAR_ONNX", "PYTORCH_HALF_PIXEL", "FLOOR"),
            body,
        );
        let interp_result = ctx.op(interp).results[0];
        ret(&mut ctx, interp_result, body);
        let mut pass = ConvertBilinearToStridedConcatAndConvPass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();

        let ops = ctx.walk_block(body);
        assert!(ops.iter().all(|&o| ctx.op(o).name != INTERPOLATE()));
        let concats: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "Concat"))
            .collect();
        // wslices, hslices, pad_w, pad_wh — all four
        assert_eq!(concats.len(), 4);
        assert_eq!(
            per_axis(&ctx, concats[0]),
            Some("#IE.Concat<axis = 3 : i64, offset = 1 : i64, stride = 4 : i64>".into())
        );
        assert_eq!(
            per_axis(&ctx, concats[1]),
            Some("#IE.Concat<axis = 2 : i64, offset = 1 : i64, stride = 4 : i64>".into())
        );
        // the padded core: 386x706
        let pad_wh = concats[3];
        assert_eq!(
            ctx.value(ctx.op(pad_wh).results[0]).ty.shape.raw(),
            &[1, 20, 386, 706]
        );
        // the depthwise conv
        let conv = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name == OpName::new("IE", "GroupConvolution"))
            .expect("the dw conv exists");
        assert_eq!(
            ctx.get_attr(conv, "groups"),
            Some(&Attribute::Int {
                value: 20,
                width: 64
            })
        );
        assert_eq!(
            ctx.get_attr(conv, "strides").and_then(|a| a.as_int_array()),
            Some(&[2i64, 2][..])
        );
        let weight = ctx.op(conv).operands[1];
        assert_eq!(ctx.value(weight).ty.shape.raw(), &[20, 1, 4, 4]);
        // the conv's operand is the padded core; the output is the
        // interpolate's own output shape
        assert_eq!(ctx.op(conv).operands[0], ctx.op(pad_wh).results[0]);
        assert_eq!(
            ctx.value(ctx.op(conv).results[0]).ty.shape.raw(),
            &[1, 20, 192, 352]
        );
        // the weights const is the 0.25 f16 splat
        let wop = ctx.defining_op(weight).unwrap();
        assert_eq!(
            ctx.get_attr(wop, "lit_base_type"),
            Some(&Attribute::Opaque("tensor<20x1x4x4xf16>".into()))
        );
        assert!(ctx.get_attr(wop, "lit_transforms").is_none());
    }

    /// The V2 CMX arm (the EnableCMXConcat lit shape): the tiny
    /// 1x512x6x11 form fits — the center is the 1x1 depthwise conv and
    /// the W-joins get their own convs, no MaxPool.
    #[test]
    fn test_v2_cmx_arm() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let in_v = arg(&mut ctx, ty(vec![1, 512, 6, 11], ElemType::F16), body);
        let interp = interpolate(
            &mut ctx,
            in_v,
            ty(vec![1, 512, 12, 22], ElemType::F16),
            &interp_attr("LINEAR_ONNX", "ASYMMETRIC", "FLOOR"),
            body,
        );
        let interp_result = ctx.op(interp).results[0];
        ret(&mut ctx, interp_result, body);
        let mut pass = ConvertBilinearToStridedConcatAndConvPass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();

        let ops = ctx.walk_block(body);
        let convs = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "GroupConvolution"))
            .count();
        // center 1x1 + over_w + over_h + over_wh + the two W-join
        // convs = 6; NO MaxPool
        assert_eq!(convs, 6);
        assert!(
            !ops.iter()
                .any(|&o| ctx.op(o).name == OpName::new("IE", "MaxPool")),
            "the cmx arm has no MaxPool"
        );
        let ret_op = ops
            .iter()
            .find(|&&o| ctx.op(o).name == OpName::new("func", "return"))
            .unwrap();
        assert_eq!(
            ctx.value(ctx.op(*ret_op).operands[0]).ty.shape.raw(),
            &[1, 512, 12, 22]
        );
    }

    /// The V2 MaxPool arm (the V2 lit shape): the 1x32x96x176 form
    /// does not fit — the center is the 1x1 FLOOR MaxPool, four convs.
    #[test]
    fn test_v2_maxpool_arm() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let in_v = arg(&mut ctx, ty(vec![1, 32, 96, 176], ElemType::F16), body);
        let interp = interpolate(
            &mut ctx,
            in_v,
            ty(vec![1, 32, 192, 352], ElemType::F16),
            &interp_attr("LINEAR_ONNX", "ASYMMETRIC", "FLOOR"),
            body,
        );
        let interp_result = ctx.op(interp).results[0];
        ret(&mut ctx, interp_result, body);
        let mut pass = ConvertBilinearToStridedConcatAndConvPass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();

        let ops = ctx.walk_block(body);
        let pool = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name == OpName::new("IE", "MaxPool"))
            .expect("the MaxPool center");
        assert_eq!(
            ctx.get_attr(pool, "rounding_type"),
            Some(&Attribute::Opaque("#IE.rounding_type<FLOOR>".into()))
        );
        let convs = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "GroupConvolution"))
            .count();
        assert_eq!(convs, 3); // over_w, over_h, over_wh
                              // the final H join's result is the output
        let ret_op = ops
            .iter()
            .find(|&&o| ctx.op(o).name == OpName::new("func", "return"))
            .unwrap();
        assert_eq!(
            ctx.value(ctx.op(*ret_op).operands[0]).ty.shape.raw(),
            &[1, 32, 192, 352]
        );
    }

    /// The SmallChannel split (the ChannelNeedAlign lit shape): the
    /// NHWC reorder pair, the NHCW MemPermutes, the plain Convolutions
    /// and the NCHW exit.
    #[test]
    fn test_small_channel_split() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let in_v = arg(&mut ctx, ty(vec![1, 2, 160, 160], ElemType::F16), body);
        let interp = interpolate(
            &mut ctx,
            in_v,
            ty(vec![1, 2, 320, 320], ElemType::F16),
            &interp_attr("LINEAR_ONNX", "PYTORCH_HALF_PIXEL", "FLOOR"),
            body,
        );
        let interp_result = ctx.op(interp).results[0];
        ret(&mut ctx, interp_result, body);
        let mut pass = ConvertBilinearToStridedConcatAndConvPass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();

        let ops = ctx.walk_block(body);
        assert!(ops.iter().all(|&o| ctx.op(o).name != INTERPOLATE()));
        let reorders: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "Reorder"))
            .collect();
        assert_eq!(reorders.len(), 2);
        assert_eq!(
            ctx.get_attr(reorders[0], "dstOrder"),
            Some(&Attribute::Opaque("#NHWC".into()))
        );
        // the output reorder: dstOrder NCHW, result type bare (the
        // identity order elides)
        assert_eq!(
            ctx.get_attr(reorders[1], "dstOrder"),
            Some(&Attribute::Opaque("#NCHW".into()))
        );
        let out_ty = ctx.value(ctx.op(reorders[1]).results[0]).ty.clone();
        assert!(!out_ty.order_explicit);
        assert_eq!(out_ty.order, DimsOrder::from_num_dims(4));
        // the MemPermutes carry the NHCW exchange
        let perms: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "MemPermute"))
            .collect();
        assert_eq!(perms.len(), 2);
        for &p in &perms {
            assert_eq!(
                ctx.get_attr(p, "mem_perm"),
                Some(&Attribute::Opaque("#NHCW".into()))
            );
            assert_eq!(
                ctx.get_attr(p, "dst_order"),
                Some(&Attribute::Opaque("#NHWC".into()))
            );
        }
        // the first MemPermute swaps H/W: 1x2x320x160 -> 1x2x160x320
        assert_eq!(
            ctx.value(ctx.op(perms[0]).results[0]).ty.shape.raw(),
            &[1, 2, 160, 320]
        );
        // the plain Convolutions (not GroupConvolution)
        let convs = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "Convolution"))
            .count();
        assert_eq!(convs, 2);
        // the concats are on H (axis 2) with the boundary rows, in the
        // NHWC frame (order_explicit)
        let concat = ops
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
        assert!(ctx.value(ctx.op(concat).operands[0]).ty.order_explicit);
        let ret_op = ops
            .iter()
            .find(|&&o| ctx.op(o).name == OpName::new("func", "return"))
            .unwrap();
        assert_eq!(
            ctx.value(ctx.op(*ret_op).operands[0]).ty.shape.raw(),
            &[1, 2, 320, 320]
        );
    }

    /// The FQ-scaled depthwise weights (the WithFQ lit shape): the
    /// weights are the 1.0 splat under an FQ whose window folds the
    /// 1/(KY*KX) average into the output high.
    #[test]
    fn test_fq_scaled_weights() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let mut b = OpBuilder::new(&mut ctx);
        let lo = b.create(
            OpName::new("const", "Declare"),
            vec![],
            vec![ty(vec![], ElemType::F32)],
            body,
        );
        ctx.set_attr(lo, "content", Attribute::Bytes(vec![0u8, 0, 0, 0].into()));
        let lo_v = ctx.op(lo).results[0];
        let fq_input = arg(&mut ctx, ty(vec![1, 20, 80, 80], ElemType::F16), body);
        let fq_in = fake_quantize(
            &mut ctx,
            fq_input,
            ty(vec![1, 20, 80, 80], ElemType::F16),
            lo_v,
            lo_v,
            body,
        );
        let in_v = ctx.op(fq_in).results[0];
        let interp = interpolate(
            &mut ctx,
            in_v,
            ty(vec![1, 20, 160, 160], ElemType::F16),
            &interp_attr("LINEAR_ONNX", "PYTORCH_HALF_PIXEL", "FLOOR"),
            body,
        );
        let interp_result = ctx.op(interp).results[0];
        let fq_out = fake_quantize(
            &mut ctx,
            interp_result,
            ty(vec![1, 20, 160, 160], ElemType::F16),
            lo_v,
            lo_v,
            body,
        );
        let fq_out_result = ctx.op(fq_out).results[0];
        ret(&mut ctx, fq_out_result, body);
        let mut pass = ConvertBilinearToStridedConcatAndConvPass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();

        let ops = ctx.walk_block(body);
        // the weights FQ: the [0, 255, 63.75] window over the 1.0
        // splat weights
        let fqs: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == FAKE_QUANTIZE())
            .collect();
        // the input FQ, the weights FQ, the output FQ
        assert_eq!(fqs.len(), 3);
        let weights_fq = fqs
            .iter()
            .copied()
            .find(|&o| ctx.value(ctx.op(o).results[0]).ty.shape.raw() == [20, 1, 4, 4])
            .expect("the weights FQ");
        let operands = ctx.op(weights_fq).operands.clone();
        assert_eq!(ctx.value(operands[0]).ty.shape.raw(), &[20, 1, 4, 4]);
        // the scalar f16 bound consts
        for &v in &operands[1..] {
            assert_eq!(ctx.value(v).ty.shape.raw(), &[] as &[i64]);
            assert_eq!(ctx.value(v).ty.elem_type, ElemType::F16);
        }
        assert_eq!(
            ctx.get_attr(weights_fq, "levels_or_low_fp_type"),
            Some(&Attribute::Int {
                value: 256,
                width: 64
            })
        );
    }

    /// The declines: the executor model's 3-channel exactly-2x form,
    /// the 1x1 runtime fast path, the non-integer scaler, the
    /// small-channel >=8 form.
    #[test]
    fn test_declines() {
        // the executor gate: C=3 exactly 2x prefers SHAVE_ACT
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let in_v = arg(&mut ctx, ty(vec![1, 3, 80, 80], ElemType::F16), body);
        let interp = interpolate(
            &mut ctx,
            in_v,
            ty(vec![1, 3, 160, 160], ElemType::F16),
            &interp_attr("LINEAR_ONNX", "PYTORCH_HALF_PIXEL", "FLOOR"),
            body,
        );
        let interp_result = ctx.op(interp).results[0];
        ret(&mut ctx, interp_result, body);
        let mut pass = ConvertBilinearToStridedConcatAndConvPass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();
        assert!(ctx.walk_block(body).iter().any(|&o| o == interp));

        // the 1x1 runtime fast path
        let mut ctx2 = IrContext::default();
        let body2 = func_body(&mut ctx2);
        let in_v2 = arg(&mut ctx2, ty(vec![1, 256, 1, 1], ElemType::F16), body2);
        let interp2 = interpolate(
            &mut ctx2,
            in_v2,
            ty(vec![1, 256, 32, 32], ElemType::F16),
            &interp_attr("LINEAR_ONNX", "ASYMMETRIC", "SIMPLE"),
            body2,
        );
        let interp2_result = ctx2.op(interp2).results[0];
        ret(&mut ctx2, interp2_result, body2);
        let mut pass = ConvertBilinearToStridedConcatAndConvPass;
        pass.run(&mut ctx2, &PassContext::default()).unwrap();
        assert!(ctx2.walk_block(body2).iter().any(|&o| o == interp2));

        // the non-integer scaler (200/80): the SmallChannel gate's
        // accuracy decline
        let mut ctx3 = IrContext::default();
        let body3 = func_body(&mut ctx3);
        let in_v3 = arg(&mut ctx3, ty(vec![1, 1, 80, 80], ElemType::F16), body3);
        let interp3 = interpolate(
            &mut ctx3,
            in_v3,
            ty(vec![1, 1, 200, 200], ElemType::F16),
            &interp_attr("LINEAR_ONNX", "PYTORCH_HALF_PIXEL", "FLOOR"),
            body3,
        );
        let interp3_result = ctx3.op(interp3).results[0];
        ret(&mut ctx3, interp3_result, body3);
        let mut pass = ConvertBilinearToStridedConcatAndConvPass;
        pass.run(&mut ctx3, &PassContext::default()).unwrap();
        assert!(ctx3.walk_block(body3).iter().any(|&o| o == interp3));

        // channel >= 8 keeps the SEP-interp path in the SmallChannel
        // sweep (and the main sweep's alignment gate lets it through
        // only via V2/V1 — ASYMMETRIC 2x2 C=16 converts, so pin the
        // SMALL-CHANNEL-only decline with a HALF_PIXEL C=16 form)
        let mut ctx4 = IrContext::default();
        let body4 = func_body(&mut ctx4);
        let in_v4 = arg(&mut ctx4, ty(vec![1, 8, 80, 80], ElemType::F16), body4);
        let interp4 = interpolate(
            &mut ctx4,
            in_v4,
            ty(vec![1, 8, 160, 160], ElemType::F16),
            &interp_attr("LINEAR_ONNX", "HALF_PIXEL", "FLOOR"),
            body4,
        );
        let interp4_result = ctx4.op(interp4).results[0];
        ret(&mut ctx4, interp4_result, body4);
        let mut pass = ConvertBilinearToStridedConcatAndConvPass;
        pass.run(&mut ctx4, &PassContext::default()).unwrap();
        assert!(
            !ctx4
                .walk_block(body4)
                .iter()
                .any(|&o| ctx4.op(o).name == OpName::new("IE", "Reorder")),
            "C>=8 must not take the SmallChannel path"
        );
    }
}
