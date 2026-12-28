//! `IE::createLegalizeDilatedConvolutionPass` — dialect/IE/transforms/
//! passes/legalize_dilated_conv.cpp, 1:1.
//!
//! The pipeline position: the pass runs TWICE inside
//! `buildAdjustForVPUPipeline` (dialect/IE/transforms/pipelines.cpp) —
//! the FIRST run at :382 (legalize the pre-existing dilated
//! Conv/GroupConv ahead of the conversion members), the SECOND at :391
//! (legalize the dilated Convs/GroupConvs the two transposed-conv
//! conversion members above introduce, E#222712). One Pass impl is
//! pushed at both slots (the CanonicalizerPass precedent).
//!
//! ConvGeneralRewriter (:215-366, over IE::ConvolutionOp and
//! IE::GroupConvolutionOp): a dilated conv either EXPANDS its constant
//! filter through IE::ExpandDilatedOp when the dilated kernel fits the
//! NCE maxKernelSize (:262-271), or SPLITS into sub-kernels — the
//! balanced sub-kernel size that distributes the work evenly
//! (:274-288), the CMX fit check that can force a 1x1 split
//! (isExpandedSubKernelFitIntoCMX :178-210), the single-pixel
//! ADJUST_CONV_ALIGNMENT=4 fallback (:294-303), the per-sub-kernel
//! filter slices (:305-330), the activation slice/padding windows
//! (getActivationSliceAndPaddingParameters :100-160), and the Add
//! chain that folds the sub-convolutions back (:345-365).
//!
//! The driver (:368-402): mlir::applyPartialConversion with
//! Convolution/GroupConvolution DYNAMICALLY legal — a non-dilated conv
//! (dilations [1,1]) is legal; a dilated one converts unless the
//! SEP path claims a dilated GroupConv (isLegalGroupConvOpImpl :404-
//! 423: the experimental SEPtrs option plus
//! SEDilatedGroupConvOpModel::isSupported, IE/interfaces/
//! se_op_models.hpp:369-424, registered for every arch — NPU40XX's
//! interfaces_registry.cpp:36 calls the arch37xx registration).
//!
//! The platform model (maxKernelSize 11, the CMX workspace) rides the
//! substrate's NPU4000 pin; the pass is value-neutral on every gated
//! graph (no dilated conv exists on the corpus — the blob gates' own
//! record).

use crate::vpux::dialect::ie::{append_loc_str, take_op_loc};
use crate::vpux::ir::types::{ElemType, NdType, Shape};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::conversion::{
    ConversionDriver, ConversionPattern, ConversionTarget, TypeConverter,
};
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const CONVOLUTION: fn() -> OpName = || OpName::new("IE", "Convolution");
const GROUP_CONVOLUTION: fn() -> OpName = || OpName::new("IE", "GroupConvolution");
const SLICE: fn() -> OpName = || OpName::new("IE", "Slice");
const EXPAND_DILATED: fn() -> OpName = || OpName::new("IE", "ExpandDilated");
const ADD: fn() -> OpName = || OpName::new("IE", "Add");

/// legalize_dilated_conv.cpp:37 — ADJUST_CONV_ALIGNMENT.
const ADJUST_CONV_ALIGNMENT: i64 = 4;

/// int-array attr read (parseIntArrayAttr<int64_t>); the conv attrs are
/// required on the IE ops (a missing attr is the loud VPUX_THROW class).
fn int_array(ctx: &IrContext, op: OpId, key: &str) -> Result<Vec<i64>, String> {
    ctx.get_attr(op, key)
        .and_then(|a| a.as_int_array().map(|v| v.to_vec()))
        .ok_or_else(|| format!("operation does not have {key} attribute"))
}

/// VPU::NCEInvariant::getAlignment (VPU/utils/nce_invariant.cpp:135-
/// 138): max(128 / elem bit width, 16).
fn nce_alignment(elem: ElemType) -> i64 {
    (128 / i64::from(elem.bit_width())).max(16)
}

/// VPU::getTotalCMXSize at the lit default (no reservations): the
/// platform's compiler CMX workspace (utils/platform_resources.hpp:
/// 20-28 — the 1.5 MB class at NPU4000). The substrate's platform pin
/// is NPU4000 (PassContext::platform None).
fn total_cmx_size(platform: Option<&str>) -> i64 {
    match platform {
        Some("NPU3720") => 1936 * 1024,
        Some("NPU5010") | Some("NPU6010") => (2048 - 1) * 1024,
        // NPU4000 — the substrate's default platform
        _ => (1536 - 1) * 1024,
    }
}

/// vpux::calculateAlignedBuffersMemoryRequirement
/// (utils/swizzling_utils.cpp:47-89) at the arch's swizzling
/// alignments (VPU/utils/const_utils.cpp:475-483): NPU37XX takes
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

/// config::hasEnableExperimentalSEPtrsOperations
/// (config/utils/config_option_utils.cpp:75) on the lit-substrate
/// form: the config.PipelineOptions op's option attr (a parsed block
/// inside the .mlir, or the init-compiler stamp the lit runner carries
/// for the RUN-line flag form).
pub(crate) fn has_enable_experimental_se_ptrs_operations(ctx: &IrContext) -> bool {
    ctx.get_ops_by_name(ctx.module_block(), "config", "PipelineOptions")
        .into_iter()
        .any(|op| {
            ctx.get_attr(op, "EnableExperimentalSEPtrsOperations") == Some(&Attribute::Bool(true))
        })
}

/// VPU::isSupportedSEPDilatedConvPadding
/// (VPU/utils/conv_utils.hpp:73-87): all-zero pads, or a symmetric
/// dilation with the pads equal to it on both axes.
fn is_supported_sep_dilated_conv_padding(pads: &[i64; 4], dilations: &[i64]) -> bool {
    let (top, left, bottom, right) = (pads[0], pads[1], pads[2], pads[3]);
    let padding_zero = bottom == 0 && top == 0 && left == 0 && right == 0;
    let (dilation_y, dilation_x) = (dilations[0], dilations[1]);
    let symmetric_dilation = dilation_y == dilation_x;
    let padding_y_equal_dilation_y = top == dilation_y && bottom == dilation_y;
    let padding_x_equal_dilation_x = left == dilation_x && right == dilation_x;
    let padding_equal_dilation =
        symmetric_dilation && padding_y_equal_dilation_y && padding_x_equal_dilation_x;
    padding_zero || padding_equal_dilation
}

/// VPU::shrinkPadsForDilatedConvolution
/// (VPU/utils/conv_utils.cpp:179-199): max(pad - dilation + 1, 0) per
/// side.
fn shrink_pads_for_dilated_convolution(pads: &[i64; 4], dilations: &[i64]) -> [i64; 4] {
    let (dilation_y, dilation_x) = (dilations[0], dilations[1]);
    [
        (pads[0] - dilation_y + 1).max(0),
        (pads[1] - dilation_x + 1).max(0),
        (pads[2] - dilation_y + 1).max(0),
        (pads[3] - dilation_x + 1).max(0),
    ]
}

/// VPU::NCEInvariant::verifyPads (nce_invariant.cpp:40-60): every pad
/// in [0, kernel/2].
fn verify_pads(ky: i64, kx: i64, top: i64, bottom: i64, left: i64, right: i64) -> bool {
    (0..=ky / 2).contains(&top)
        && (0..=ky / 2).contains(&bottom)
        && (0..=kx / 2).contains(&left)
        && (0..=kx / 2).contains(&right)
}

/// VPU::NCEInvariant::isAttrsSupported (nce_invariant.cpp:82-109) at
/// the arch's maxKernelSize (11 at the NPU4000 pin): the kernel in
/// [1, maxKernelSize], the strides in [1, 8], verifyPads.
fn nce_is_attrs_supported(
    ky: i64,
    kx: i64,
    sy: i64,
    sx: i64,
    top: i64,
    bottom: i64,
    left: i64,
    right: i64,
    max_kernel_size: i64,
) -> bool {
    if max_kernel_size > 0 && (ky > max_kernel_size || ky <= 0) {
        return false;
    }
    if max_kernel_size > 0 && (kx > max_kernel_size || kx <= 0) {
        return false;
    }
    const NCE_MAX_STRIDE_SIZE: i64 = 8;
    if sy > NCE_MAX_STRIDE_SIZE || sy <= 0 || sx > NCE_MAX_STRIDE_SIZE || sx <= 0 {
        return false;
    }
    verify_pads(ky, kx, top, bottom, left, right)
}

/// SEDilatedGroupConvOpModel<IE::GroupConvolutionOp>::isSupported
/// (IE/interfaces/se_op_models.hpp:369-424) at the pass call's
/// three-false overload (checkLayout / checkChannelAlignment /
/// checkBatch): the experimental option, the dilated non-degenerate
/// form, the SEP pad window, and — through the shrunk pads — the NCE
/// conv support surface (VPU::isNCEConvSupported, VPU/utils/
/// conv_utils.cpp:43-92, with the layout/alignment arms off).
#[allow(clippy::too_many_arguments)]
fn se_dilated_group_conv_is_supported(
    ctx: &IrContext,
    op: OpId,
    _platform: Option<&str>,
    max_kernel_size: i64,
) -> bool {
    // (:376-379) — the model itself reads the module option
    if !has_enable_experimental_se_ptrs_operations(ctx) {
        return false;
    }
    // VPU::areConvInputOutputs4d (VPU/utils/conv_utils.hpp:54-71)
    let input_shape = ctx.value(ctx.op(op).operands[0]).ty.shape.raw().to_vec();
    let output_shape = ctx.value(ctx.op(op).results[0]).ty.shape.raw().to_vec();
    if input_shape.len() != 4 || output_shape.len() != 4 {
        return false;
    }
    let Ok(dilations) = int_array(ctx, op, "dilations") else {
        return false;
    };
    if dilations.len() < 2 {
        return false;
    }
    // (:384-387) — the model only claims the DILATED form
    if dilations[0] == 1 && dilations[1] == 1 {
        return false;
    }
    let Ok(pads_begin) = int_array(ctx, op, "pads_begin") else {
        return false;
    };
    let Ok(pads_end) = int_array(ctx, op, "pads_end") else {
        return false;
    };
    if pads_begin.len() < 2 || pads_end.len() < 2 {
        return false;
    }
    let pads = [pads_begin[0], pads_begin[1], pads_end[0], pads_end[1]];
    if !is_supported_sep_dilated_conv_padding(&pads, &dilations) {
        return false;
    }
    let filter_shape = ctx.value(ctx.op(op).operands[1]).ty.shape.raw().to_vec();
    if filter_shape.len() != 4 {
        return false;
    }
    let (ky, kx) = (filter_shape[2], filter_shape[3]);
    let Ok(strides) = int_array(ctx, op, "strides") else {
        return false;
    };
    if strides.len() < 2 {
        return false;
    }
    let (sy, sx) = (strides[0], strides[1]);
    let shrunk = shrink_pads_for_dilated_convolution(&pads, &dilations);
    // VPU::isNCEConvSupported at checkLayout=false /
    // checkChannelAlignment=false: rank 4 (checked above), the
    // dilations forced to [1,1] by the model, isAttrsSupported
    nce_is_attrs_supported(
        ky,
        kx,
        sy,
        sx,
        shrunk[0],
        shrunk[2],
        shrunk[1],
        shrunk[3],
        max_kernel_size,
    )
}

/// isLegalGroupConvOpImpl (:404-423): dilations [1,1] legal; the
/// experimental option off illegal; the SE model's claim legal.
fn is_legal_group_conv_op(
    ctx: &IrContext,
    op: OpId,
    enable_experimental_se_ptrs: bool,
    platform: Option<&str>,
    max_kernel_size: i64,
) -> bool {
    let Ok(dilations) = int_array(ctx, op, "dilations") else {
        return false;
    };
    if dilations.len() < 2 {
        return false;
    }
    if dilations[0] == 1 && dilations[1] == 1 {
        return true;
    }
    if !enable_experimental_se_ptrs {
        return false;
    }
    // (:413-422) — mlir::dyn_cast<IE::SEOpInterface> succeeds (the
    // interface is registered for IE::GroupConvolutionOp on every
    // arch) and delegates to the model
    se_dilated_group_conv_is_supported(ctx, op, platform, max_kernel_size)
}

/// isLegalConvOp (:425-429): dilations [1,1].
fn is_legal_conv_op(ctx: &IrContext, op: OpId) -> bool {
    let Ok(dilations) = int_array(ctx, op, "dilations") else {
        return false;
    };
    dilations.len() >= 2 && dilations[0] == 1 && dilations[1] == 1
}

/// The conv output window (ngraph op::v1::Convolution's spatial
/// formula — utils/infer_output_shape.cpp:443-478's engine): floor((in
/// + padBegin + padEnd - kernel) / stride) + 1 over the positive
/// domain the pass's windows produce.
fn conv_out_size(in_size: i64, pad_begin: i64, pad_end: i64, kernel: i64, stride: i64) -> i64 {
    (in_size + pad_begin + pad_end - kernel).div_euclid(stride) + 1
}

/// vpux::inferReturnTypes(newOp) for the created conv — the input's
/// frame with [N, filterOC, OH, OW] (the dilations are [1,1] by the
/// time the type is inferred; the kernel is the (possibly expanded)
/// filter's own shape).
fn infer_conv_result_type(
    ctx: &IrContext,
    name: &OpName,
    operands: &[ValueId],
    pads_begin: &[i64],
    pads_end: &[i64],
    strides: &[i64],
) -> Result<NdType, String> {
    let input_ty = ctx.value(operands[0]).ty.clone();
    let filter_shape = ctx.value(operands[1]).ty.shape.raw().to_vec();
    let in_shape = input_ty.shape.raw().to_vec();
    if in_shape.len() != 4 || filter_shape.len() != 4 {
        return Err(format!(
            "The pass currently can only support 4D input (got {}D input, {}D filter)",
            in_shape.len(),
            filter_shape.len()
        ));
    }
    let (ky, kx) = (filter_shape[2], filter_shape[3]);
    let (oh, ow) = (
        conv_out_size(in_shape[2], pads_begin[0], pads_end[0], ky, strides[0]),
        conv_out_size(in_shape[3], pads_begin[1], pads_end[1], kx, strides[1]),
    );
    let mut out_ty = input_ty;
    out_ty.shape = Shape(vec![in_shape[0], filter_shape[0], oh, ow]);
    let _ = name;
    Ok(out_ty)
}

/// createNewOp (:58-88): the clone with new operands, the pad update
/// arm, the clearPPE arm, the [1,1] dilations stamp, and the re-
/// inferred result type.
#[allow(clippy::too_many_arguments)]
fn create_new_op(
    rw: &mut ConversionDriver,
    orig_op: OpId,
    operands: Vec<ValueId>,
    pad_start: &[i64],
    pad_end: &[i64],
    update_pad: bool,
    clear_ppe: bool,
    loc_suffix: &str,
) -> Result<ValueId, String> {
    // (:60-63) — rewriter.clone(*origOp, mapper); the result type is
    // re-inferred at :85-86 AFTER the pad/dilations stamps below —
    // the reference's inferReturnTypes reads the op's CURRENT attrs,
    // so the updatePad arm's new pads drive the inference
    let pads_begin_eff: Vec<i64> = if update_pad {
        vec![pad_start[0], pad_start[1]]
    } else {
        int_array(rw.ctx, orig_op, "pads_begin")?
    };
    let pads_end_eff: Vec<i64> = if update_pad {
        vec![pad_end[0], pad_end[1]]
    } else {
        int_array(rw.ctx, orig_op, "pads_end")?
    };
    let strides = int_array(rw.ctx, orig_op, "strides")?;
    let result_ty = infer_conv_result_type(
        rw.ctx,
        &rw.ctx.op(orig_op).name,
        &operands,
        &pads_begin_eff,
        &pads_end_eff,
        &strides,
    )?;
    let new_op = rw.clone_op(orig_op, operands, vec![result_ty]);
    // (:64) — extendOpLoc(newOp, locSuffix)
    let orig_loc = rw.ctx.op(orig_op).loc.clone().unwrap_or_default();
    rw.ctx.op_mut(new_op).loc = Some(append_loc_str(&orig_loc, loc_suffix));
    // (:66-76) — the updatePad arm
    if update_pad {
        rw.ctx.set_attr(
            new_op,
            "pads_begin",
            Attribute::IntArray(vec![pad_start[0], pad_start[1]]),
        );
        rw.ctx.set_attr(
            new_op,
            "pads_end",
            Attribute::IntArray(vec![pad_end[0], pad_end[1]]),
        );
    }
    // (:78-84) — the clearPPE arm (IE::hasPPE: post_op or clamp)
    if clear_ppe {
        rw.ctx.remove_attr(new_op, "post_op");
        rw.ctx.remove_attr(new_op, "clamp");
    }
    // (:88-89) — the [1,1] dilations stamp (VPUX_THROW_UNLESS the attr
    // exists — the clone carries it)
    rw.ctx
        .set_attr(new_op, "dilations", Attribute::IntArray(vec![1, 1]));
    Ok(rw.ctx.op(new_op).results[0])
}

/// The SliceAndPaddingParameters struct (:50-58).
struct SliceAndPaddingParameters {
    index: i64,
    offset_x: i64,
    size_x: i64,
    offset_y: i64,
    size_y: i64,
    /// [top, left] — the Dims4D::PadsBegin layout of the 2-element
    /// pads window
    pad_start: Vec<i64>,
    /// [bottom, right]
    pad_end: Vec<i64>,
}

/// getActivationSliceAndPaddingParameters (:100-160): per sub-kernel
/// window, the activation slice offsets/sizes and the new conv's pads.
#[allow(clippy::too_many_arguments)]
fn get_activation_slice_and_padding_parameters(
    kernel_offsets_x: &[i64],
    kernel_sizes_x: &[i64],
    kernel_offsets_y: &[i64],
    kernel_sizes_y: &[i64],
    pad_start: &[i64],
    pad_end: &[i64],
    input_shape: &[i64],
    output_shape: &[i64],
    dilations: &[i64],
    strides: &[i64],
) -> Vec<SliceAndPaddingParameters> {
    // (:105-124) — the per-axis window arithmetic
    let get_parameters =
        |mut start: i64, mut end: i64, padding: i64, dimension: i64| -> (i64, i64, i64, i64) {
            start -= padding;
            let pad_start = if start < 0 {
                let p = -start;
                start = 0;
                p
            } else {
                0
            };
            end -= padding;
            let pad_end = if end > dimension {
                let p = end - dimension;
                end = dimension;
                p
            } else {
                0
            };
            (start, end - start, pad_start, pad_end)
        };
    let mut parameters = Vec::new();
    for (kx_index, (&kx, &kx_size)) in kernel_offsets_x.iter().zip(kernel_sizes_x).enumerate() {
        // (:126-129)
        let start_w = kx * dilations[1];
        let expanded_kernel_x = (kx_size - 1) * dilations[1] + 1;
        let end_w = output_shape[3] * strides[1] + start_w + expanded_kernel_x - 1;
        // (:131-137) — the in-padding windows skip
        if start_w >= input_shape[3] + pad_start[1] {
            continue;
        }
        if end_w <= pad_start[1] {
            continue;
        }
        // (:140-141) — the W window: the slice offsets/sizes + the
        // new pads' Left/Right entries
        let (offset_x, size_x, pad_start_left, pad_end_right) =
            get_parameters(start_w, end_w, pad_start[1], input_shape[3]);
        let mut new_pad_start_v = pad_start.to_vec();
        let mut new_pad_end_v = pad_end.to_vec();
        new_pad_start_v[1] = pad_start_left;
        new_pad_end_v[1] = pad_end_right;
        for (ky_index, (&ky, &ky_size)) in kernel_offsets_y.iter().zip(kernel_sizes_y).enumerate() {
            // (:143-146)
            let start_h = ky * dilations[0];
            let expanded_kernel_y = (ky_size - 1) * dilations[0] + 1;
            let end_h = output_shape[2] * strides[0] + start_h + expanded_kernel_y - 1;
            // (:148-154)
            if start_h >= input_shape[2] + pad_start[0] {
                continue;
            }
            if end_h <= pad_start[0] {
                continue;
            }
            // (:157-158)
            let (offset_y, size_y, pad_start_top, pad_end_bottom) =
                get_parameters(start_h, end_h, pad_start[0], input_shape[2]);
            new_pad_start_v[0] = pad_start_top;
            new_pad_end_v[0] = pad_end_bottom;
            // (:160-161)
            let index = (kx_index * kernel_offsets_y.len() + ky_index) as i64;
            parameters.push(SliceAndPaddingParameters {
                index,
                offset_x,
                size_x,
                offset_y,
                size_y,
                pad_start: new_pad_start_v.clone(),
                pad_end: new_pad_end_v.clone(),
            });
        }
    }
    parameters
}

/// Const::createZerosConst (const/ops.cpp) at the bias shape with the
/// INPUT's elem type (:322-327) — the materialized zero window; the
/// print reads content_bytes at the result type (the splat collapse
/// prints dense<0.000000e+00>, the reference's own form for a zeros
/// const created at its final elem type).
fn create_zeros_const(
    rw: &mut ConversionDriver,
    anchor: OpId,
    loc: &str,
    shape: &[i64],
    elem: ElemType,
) -> ValueId {
    let res_ty = NdType::new(
        Shape(shape.to_vec()),
        crate::vpux::ir::types::DimsOrder::from_num_dims(shape.len()),
        elem,
        crate::vpux::ir::types::MemoryKind::DDR,
    );
    let op = rw.create_before(
        anchor,
        OpName::new("const", "Declare"),
        vec![],
        vec![res_ty],
    );
    rw.ctx.op_mut(op).loc = Some(loc.to_string());
    let total: i64 = shape.iter().product::<i64>().max(0);
    let elem_size = (elem.bit_width() / 8).max(1) as usize;
    let zeros: Vec<u8> = vec![0; (total as usize) * elem_size];
    let shared: std::sync::Arc<[u8]> = zeros.into();
    rw.ctx
        .set_attr(op, "content", Attribute::Bytes(shared.clone()));
    rw.ctx
        .set_attr(op, "content_bytes", Attribute::Bytes(shared));
    rw.ctx.op(op).results[0]
}

/// IE::getConstParentOp (IE/utils/const_attributes.cpp:52-62): the
/// const producer through the view/FQ chain.
pub(crate) fn get_const_parent_op(ctx: &IrContext, input: ValueId) -> Option<OpId> {
    let mut parent = ctx.defining_op(input)?;
    loop {
        let name = &ctx.op(parent).name;
        let is_view = *name == OpName::new("IE", "FakeQuantize")
            || *name == OpName::new("IE", "Transpose")
            || *name == OpName::new("IE", "Negative")
            || *name == OpName::new("IE", "Reshape")
            || *name == OpName::new("IE", "Broadcast")
            || *name == OpName::new("IE", "AffineReshape");
        if is_view {
            let next = ctx.defining_op(ctx.op(parent).operands[0])?;
            parent = next;
            continue;
        }
        break;
    }
    if ctx.op(parent).name == OpName::new("const", "Declare") {
        Some(parent)
    } else {
        None
    }
}

/// isExpandedSubKernelFitIntoCMX (:178-210): the expanded sub-filter's
/// aligned memory requirement against the platform CMX (the OC tiled
/// to the NCE alignment, the groupconv IC grown by the groups).
#[allow(clippy::too_many_arguments)]
fn is_expanded_sub_kernel_fit_into_cmx(
    ctx: &IrContext,
    op: OpId,
    filter_shape: &[i64],
    dilations: &[i64],
    sub_kernel_size_x: i64,
    sub_kernel_size_y: i64,
    platform: Option<&str>,
) -> bool {
    // (:181-182)
    let expanded_sub_kernel_x = (sub_kernel_size_x - 1) * dilations[1] + 1;
    let expanded_sub_kernel_y = (sub_kernel_size_y - 1) * dilations[0] + 1;
    let mut expanded_filter_shape = filter_shape.to_vec();
    // (:186-187) — max kernel size after the split + ExpandDilatedOp
    expanded_filter_shape[3] = expanded_sub_kernel_x;
    expanded_filter_shape[2] = expanded_sub_kernel_y;
    // (:189) — min OC after being tiled
    let output_elem = ctx.value(ctx.op(op).results[0]).ty.elem_type;
    expanded_filter_shape[0] = nce_alignment(output_elem);
    // (:192-196) — max IC when groupconv converted to conv
    if ctx.op(op).name == GROUP_CONVOLUTION() {
        if let Some(Attribute::Int { value, .. }) = ctx.get_attr(op, "groups") {
            expanded_filter_shape[1] *= value;
        }
    }
    // (:198-204) — the memory requirement over the (dense) total
    // allocation size
    let filter_elem = ctx.value(ctx.op(op).operands[1]).ty.elem_type;
    let expanded_filter_size: i64 =
        expanded_filter_shape.iter().product::<i64>() * (filter_elem.bit_width() / 8).max(1) as i64;
    let requirement =
        calculate_aligned_buffers_memory_requirement(platform, &[expanded_filter_size]);
    let cmx_size = total_cmx_size(platform);
    requirement <= cmx_size
}

/// ConvGeneralRewriter (:215-366) — the template over
/// IE::ConvolutionOp / IE::GroupConvolutionOp instantiated once per
/// root.
struct ConvGeneralRewriter {
    root: OpName,
    platform: Option<&'static str>,
    max_kernel_size: i64,
}

impl ConversionPattern for ConvGeneralRewriter {
    fn name(&self) -> &'static str {
        "LegalizeDilatedConvolutionPass::ConvGeneralRewriter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/legalize_dilated_conv.cpp:215-366"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(self.root.clone())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut ConversionDriver) -> Result<bool, String> {
        if rw.ctx.op(op).name != self.root {
            return Ok(false);
        }
        // (:219-222) — the owned snapshots (the rewriter mutates below)
        let dilations = int_array(rw.ctx, op, "dilations")?;
        let od = rw.ctx.op(op);
        let operands = od.operands.clone();
        if operands.len() < 2 {
            return Err(format!(
                "ConvGeneralRewriter: {} with {} operands",
                od.name,
                operands.len()
            ));
        }
        let (input, filter) = (operands[0], operands[1]);
        let bias = operands.get(2).copied();
        let filter_shape = rw.ctx.value(filter).ty.shape.raw().to_vec();
        if filter_shape.len() != 4 {
            return Err(format!(
                "ConvGeneralRewriter: {}D filter (only 2D convolution is supported)",
                filter_shape.len()
            ));
        }
        let (kernel_y, kernel_x) = (filter_shape[2], filter_shape[3]);
        // (:223-225)
        let expanded_kernel_x = (kernel_x - 1) * dilations[1] + 1;
        let expanded_kernel_y = (kernel_y - 1) * dilations[0] + 1;
        let max_kernel_size = self.max_kernel_size;
        let is_kernel_supported_by_nce =
            expanded_kernel_x <= max_kernel_size && expanded_kernel_y <= max_kernel_size;
        let is_filter_constant = get_const_parent_op(rw.ctx, filter).is_some();
        // (:227-234) — the orig attrs
        let pad_start = int_array(rw.ctx, op, "pads_begin")?;
        let pad_end = int_array(rw.ctx, op, "pads_end")?;
        let strides = int_array(rw.ctx, op, "strides")?;
        let input_shape = rw.ctx.value(input).ty.shape.raw().to_vec();
        let output_shape = rw
            .ctx
            .value(rw.ctx.op(op).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        if input_shape.len() != 4 || output_shape.len() != 4 {
            return Err(format!(
                "ConvGeneralRewriter: {}D input / {}D output (only 2D is supported)",
                input_shape.len(),
                output_shape.len()
            ));
        }
        // (:237-248) — the EXPANDED arm: the dilated kernel fits the
        // hardware limit and the filter is constant
        if is_filter_constant && is_kernel_supported_by_nce {
            let dilated_filter = create_expand_dilated(
                rw,
                op,
                &take_op_loc(rw.ctx, op, "dilatedfilter_in"),
                filter,
                &dilations,
            );
            let mut new_operands = vec![input, dilated_filter];
            if let Some(b) = bias {
                new_operands.push(b);
            }
            // (:243-244) — the pads re-read (the createNewOp clone
            // carries the ORIG attrs; updatePad = false)
            let new_op = create_new_op(
                rw,
                op,
                new_operands,
                &pad_start,
                &pad_end,
                false,
                false,
                "expanded",
            )?;
            rw.replace_op(op, &[new_op]);
            return Ok(true);
        }
        // (:251-261) — the MAXIMUM sub-kernel that fits after dilation
        let mut max_sub_kernel_size_x = (max_kernel_size - 1) / dilations[1] + 1;
        let mut max_sub_kernel_size_y = (max_kernel_size - 1) / dilations[0] + 1;
        max_sub_kernel_size_x = max_sub_kernel_size_x.max(1);
        max_sub_kernel_size_y = max_sub_kernel_size_y.max(1);
        // (:264-270) — the BALANCED split
        let num_splits_x = (kernel_x + max_sub_kernel_size_x - 1) / max_sub_kernel_size_x;
        let num_splits_y = (kernel_y + max_sub_kernel_size_y - 1) / max_sub_kernel_size_y;
        let mut sub_kernel_size_x = (kernel_x + num_splits_x - 1) / num_splits_x;
        let mut sub_kernel_size_y = (kernel_y + num_splits_y - 1) / num_splits_y;
        // (:271-283) — the CMX fit check (the TODO(E#195803) note)
        let is_fit_into_cmx = is_expanded_sub_kernel_fit_into_cmx(
            rw.ctx,
            op,
            &filter_shape,
            &dilations,
            sub_kernel_size_x,
            sub_kernel_size_y,
            self.platform,
        );
        // (:285-290) — the non-constant / CMX-overflow fallback to 1x1
        if !is_filter_constant || !is_fit_into_cmx {
            sub_kernel_size_x = 1;
            sub_kernel_size_y = 1;
        }
        // (:292-303) — the H=1/W=1 ADJUST_CONV_ALIGNMENT fallback
        if input_shape[2] == 1 || input_shape[3] == 1 {
            let expanded_sub_kernel_x = (sub_kernel_size_x - 1) * dilations[1] + 1;
            if sub_kernel_size_x > 1 && expanded_sub_kernel_x % ADJUST_CONV_ALIGNMENT != 0 {
                sub_kernel_size_x = 1;
            }
            let expanded_sub_kernel_y = (sub_kernel_size_y - 1) * dilations[0] + 1;
            if sub_kernel_size_y > 1 && expanded_sub_kernel_y % ADJUST_CONV_ALIGNMENT != 0 {
                sub_kernel_size_y = 1;
            }
        }
        // (:305-311) — the sub-kernel windows
        let mut kernel_offsets_x = Vec::new();
        let mut kernel_sizes_x = Vec::new();
        let mut kx = 0;
        while kx < kernel_x {
            kernel_offsets_x.push(kx);
            kernel_sizes_x.push(sub_kernel_size_x.min(kernel_x - kx));
            kx += sub_kernel_size_x;
        }
        let mut kernel_offsets_y = Vec::new();
        let mut kernel_sizes_y = Vec::new();
        let mut ky = 0;
        while ky < kernel_y {
            kernel_offsets_y.push(ky);
            kernel_sizes_y.push(sub_kernel_size_y.min(kernel_y - ky));
            ky += sub_kernel_size_y;
        }
        // (:313-330) — the filter slices + the ExpandDilated
        let (ic, oc) = (filter_shape[1], filter_shape[0]);
        let mut sliced_filters: Vec<ValueId> = Vec::new();
        for (&kx, &size_x) in kernel_offsets_x.iter().zip(&kernel_sizes_x) {
            for (&ky, &size_y) in kernel_offsets_y.iter().zip(&kernel_sizes_y) {
                let offsets = vec![0, 0, ky, kx];
                let slice_shape = vec![oc, ic, size_y, size_x];
                let slice = create_slice(
                    rw,
                    op,
                    &take_op_loc(rw.ctx, op, &format!("filter_slice_{kx}_{ky}")),
                    filter,
                    &offsets,
                    &slice_shape,
                );
                if size_x == 1 && size_y == 1 {
                    sliced_filters.push(slice);
                } else {
                    sliced_filters.push(create_expand_dilated(
                        rw,
                        op,
                        &take_op_loc(rw.ctx, op, &format!("dilatedfilter_{kx}_{ky}")),
                        slice,
                        &dilations,
                    ));
                }
            }
        }
        // (:332-336) — the activation windows
        let parameters = get_activation_slice_and_padding_parameters(
            &kernel_offsets_x,
            &kernel_sizes_x,
            &kernel_offsets_y,
            &kernel_sizes_y,
            &pad_start,
            &pad_end,
            &input_shape,
            &output_shape,
            &dilations,
            &strides,
        );
        if parameters.is_empty() {
            // (:337) — VPUX_THROW_UNLESS
            return Err("no any activation slice".to_string());
        }
        // (:339-348) — the zero bias (the INPUT's elem type)
        let mut bias_added = false;
        let mut zero_bias: Option<ValueId> = None;
        if let Some(b) = bias {
            bias_added = true;
            let bias_shape = rw.ctx.value(b).ty.shape.raw().to_vec();
            let input_elem = rw.ctx.value(input).ty.elem_type;
            zero_bias = Some(create_zeros_const(
                rw,
                op,
                &rw.ctx.op(op).loc.clone().unwrap_or_default(),
                &bias_shape,
                input_elem,
            ));
        }
        // (:349-372) — the activation slices + the new convs
        let mut new_convs: Vec<ValueId> = Vec::new();
        for parameter in &parameters {
            let offsets = vec![0, 0, parameter.offset_y, parameter.offset_x];
            let slice_shape = vec![
                input_shape[0],
                input_shape[1],
                parameter.size_y,
                parameter.size_x,
            ];
            // (:354-356) — the locSuffixBase
            let loc_suffix_base = format!(
                "slice_in_{}_{}_{}_{}_{}",
                parameter.index,
                parameter.offset_y,
                parameter.offset_x,
                parameter.size_y,
                parameter.size_x
            );
            let sliced_activation = create_slice(
                rw,
                op,
                &take_op_loc(rw.ctx, op, &loc_suffix_base),
                input,
                &offsets,
                &slice_shape,
            );
            // (:358-365) — the operand set (the FIRST conv carries the
            // original bias, the rest the zero bias)
            let mut operands_new =
                vec![sliced_activation, sliced_filters[parameter.index as usize]];
            if let Some(orig_bias) = bias {
                operands_new.push(if bias_added {
                    bias_added = false;
                    orig_bias
                } else {
                    zero_bias.unwrap()
                });
            }
            // (:366-368)
            let conv = create_new_op(
                rw,
                op,
                operands_new,
                &parameter.pad_start,
                &parameter.pad_end,
                true,
                has_ppe(rw.ctx, op),
                &format!("conv_{loc_suffix_base}"),
            )?;
            new_convs.push(conv);
        }
        // (:374-377)
        if new_convs.is_empty() {
            return Err("no any new conv created.".to_string());
        }
        // (:379-399) — the Add chain
        if new_convs.len() > 1 {
            let mut add = new_convs[0];
            let last = new_convs.len() - 1;
            for i in 1..new_convs.len() {
                let is_last = i == last;
                add = create_add(
                    rw,
                    op,
                    &take_op_loc(rw.ctx, op, &format!("add_{i}")),
                    add,
                    new_convs[i],
                    is_last,
                )?;
            }
            rw.replace_op(op, &[add]);
        } else {
            // (:400-418) — the single-conv arm: post_op/clamp copied
            // back onto the conv (they were cleared by clearPPE)
            let conv_val = new_convs[0];
            let conv_op = rw
                .ctx
                .defining_op(conv_val)
                .ok_or("the new conv has no defining op")?;
            if let Some(a) = rw.ctx.get_attr(op, "post_op").cloned() {
                rw.ctx.set_attr(conv_op, "post_op", a);
            }
            if let Some(a) = rw.ctx.get_attr(op, "clamp").cloned() {
                rw.ctx.set_attr(conv_op, "clamp", a);
            }
            rw.replace_op(op, &[conv_val]);
        }
        Ok(true)
    }
}

/// IE::hasPPE (IE/IR/ops_interfaces.td:130-136): post_op or clamp.
fn has_ppe(ctx: &IrContext, op: OpId) -> bool {
    ctx.get_attr(op, "post_op").is_some() || ctx.get_attr(op, "clamp").is_some()
}

/// IE::SliceOp::create (:316-319) — the input's frame with the slice
/// sizes, the static_offsets/static_sizes attrs.
fn create_slice(
    rw: &mut ConversionDriver,
    anchor: OpId,
    loc: &str,
    input: ValueId,
    offsets: &[i64],
    sizes: &[i64],
) -> ValueId {
    let mut out_ty = rw.ctx.value(input).ty.clone();
    out_ty.shape = Shape(sizes.to_vec());
    let slice = rw.create_before(anchor, SLICE(), vec![input], vec![out_ty]);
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

/// IE::ExpandDilatedOp::create (:241-243 / :323-329) — the input's
/// frame with the dilated kernel window, the dilations attr.
fn create_expand_dilated(
    rw: &mut ConversionDriver,
    anchor: OpId,
    loc: &str,
    input: ValueId,
    dilations: &[i64],
) -> ValueId {
    let mut out_ty = rw.ctx.value(input).ty.clone();
    let in_shape = out_ty.shape.raw().to_vec();
    let mut out_shape = in_shape.clone();
    // IE::ExpandDilatedOp::inferReturnTypeComponents
    // (IE/IR/ops/expand_dilated.cpp): (K - 1) * dilation + 1 per
    // spatial axis
    if in_shape.len() == 4 {
        out_shape[2] = (in_shape[2] - 1) * dilations[0] + 1;
        out_shape[3] = (in_shape[3] - 1) * dilations[1] + 1;
    }
    out_ty.shape = Shape(out_shape);
    let expand = rw.create_before(anchor, EXPAND_DILATED(), vec![input], vec![out_ty]);
    rw.ctx.op_mut(expand).loc = Some(loc.to_string());
    rw.ctx
        .set_attr(expand, "dilations", Attribute::IntArray(dilations.to_vec()));
    rw.ctx.op(expand).results[0]
}

/// IE::AddOp::create (:382-389) — the NONE_OR_EXPLICIT broadcast, the
/// LAST add carrying post_op/clamp, every add carrying the orig
/// output/input padding.
fn create_add(
    rw: &mut ConversionDriver,
    orig_op: OpId,
    loc: &str,
    lhs: ValueId,
    rhs: ValueId,
    is_last: bool,
) -> Result<ValueId, String> {
    let mut out_ty = rw.ctx.value(lhs).ty.clone();
    out_ty.shape = rw.ctx.value(rhs).ty.shape.clone();
    let add = rw.create_before(orig_op, ADD(), vec![lhs, rhs], vec![out_ty]);
    rw.ctx.op_mut(add).loc = Some(loc.to_string());
    rw.ctx.set_attr(
        add,
        "auto_broadcast",
        Attribute::Opaque("#IE.auto_broadcast_type<NONE_OR_EXPLICIT>".into()),
    );
    if is_last {
        if let Some(a) = rw.ctx.get_attr(orig_op, "post_op").cloned() {
            rw.ctx.set_attr(add, "post_op", a);
        }
        if let Some(a) = rw.ctx.get_attr(orig_op, "clamp").cloned() {
            rw.ctx.set_attr(add, "clamp", a);
        }
    }
    for key in ["output_padding", "input_padding"] {
        if let Some(a) = rw.ctx.get_attr(orig_op, key).cloned() {
            rw.ctx.set_attr(add, key, a);
        }
    }
    Ok(rw.ctx.op(add).results[0])
}

/// LegalizeDilatedConvolutionPass (:432-460).
pub struct LegalizeDilatedConvolutionPass;

impl Pass for LegalizeDilatedConvolutionPass {
    fn name(&self) -> &'static str {
        "IE.legalize-dilated-conv"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/legalize_dilated_conv.cpp:368-464 + pipelines.cpp:382/:391"
    }
    fn run(&mut self, module: &mut IrContext, ctx: &PassContext) -> Result<(), PassError> {
        let platform = ctx.platform;
        // config::getNPUConstraints(ctx).maxKernelSize — 11 at the
        // NPU4000 pin (DPU_MAX_KERNEL_SIZE, NPU3720/NPU4000)
        let max_kernel_size = match platform {
            Some("NPU5010") | Some("NPU6010") => 15,
            _ => 11,
        };
        for body in func_bodies(module) {
            // (:425-436) — the experimental SEPtrs option off the
            // module's PipelineOptions
            let enable_experimental_se_ptrs = has_enable_experimental_se_ptrs_operations(module);
            // (:438-446) — the ConversionTarget
            let mut target = ConversionTarget::new();
            target.add_dynamic_op(
                GROUP_CONVOLUTION(),
                Box::new(move |c, op, _conv| {
                    is_legal_group_conv_op(
                        c,
                        op,
                        enable_experimental_se_ptrs,
                        platform,
                        max_kernel_size,
                    )
                }),
            );
            target.add_dynamic_op(
                CONVOLUTION(),
                Box::new(|c, op, _conv| is_legal_conv_op(c, op)),
            );
            target.add_legal_op(EXPAND_DILATED());
            target.add_legal_op(OpName::new("IE", "Concat"));
            target.add_legal_op(SLICE());
            target.add_legal_op(ADD());
            target.add_legal_op(OpName::new("const", "Declare"));
            // (:448-452) — the pattern set (groupconv first, conv
            // second — the .add order)
            let patterns: Vec<Box<dyn ConversionPattern>> = vec![
                Box::new(ConvGeneralRewriter {
                    root: GROUP_CONVOLUTION(),
                    platform,
                    max_kernel_size,
                }),
                Box::new(ConvGeneralRewriter {
                    root: CONVOLUTION(),
                    platform,
                    max_kernel_size,
                }),
            ];
            let mut driver = ConversionDriver::new(
                module,
                vec![TypeConverter::new(0, Box::new(|ty: &NdType| ty.clone()))],
            );
            driver
                .apply_partial_conversion(body, &target, patterns)
                .map_err(|e| PassError {
                    pass: "IE.legalize-dilated-conv",
                    message: e,
                })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind};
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

    fn ret(ctx: &mut IrContext, value: ValueId, body: BlockId) {
        let mut b = OpBuilder::new(ctx);
        b.create(OpName::new("func", "return"), vec![value], vec![], body);
    }

    fn ret_op(ctx: &mut IrContext, op: OpId, body: BlockId) {
        let v = ctx.op(op).results[0];
        ret(ctx, v, body);
    }

    fn build(
        ctx: &mut IrContext,
        name: OpName,
        operands: Vec<ValueId>,
        t: NdType,
        body: BlockId,
    ) -> OpId {
        let mut b = OpBuilder::new(ctx);
        b.create(name, operands, vec![t], body)
    }

    fn val(ctx: &IrContext, op: OpId) -> ValueId {
        ctx.op(op).results[0]
    }

    fn build_val(
        ctx: &mut IrContext,
        name: OpName,
        operands: Vec<ValueId>,
        t: NdType,
        body: BlockId,
    ) -> ValueId {
        let op = build(ctx, name, operands, t, body);
        ctx.op(op).results[0]
    }

    fn conv_attrs(ctx: &mut IrContext, op: OpId, extra: &[(&str, Attribute)]) {
        for (k, v) in [
            ("strides", Attribute::IntArray(vec![1, 1])),
            ("pads_begin", Attribute::IntArray(vec![0, 0])),
            ("pads_end", Attribute::IntArray(vec![0, 0])),
            ("dilations", Attribute::IntArray(vec![1, 1])),
        ] {
            ctx.set_attr(op, k, v);
        }
        for (k, v) in extra {
            ctx.set_attr(op, k, v.clone());
        }
    }

    /// @LegalizeDilatedConvolution1 — the 8x3x3x3 dil-8 conv: the
    /// balanced 2x2 split, the four filter slices + expands, the four
    /// activation slices, the three-Add chain.
    #[test]
    fn test_balanced_split_chain() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let input_op = build(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 3, 64, 64], ElemType::F16),
            body,
        );
        let input = val(&ctx, input_op);
        let filter_op = build(
            &mut ctx,
            OpName::new("const", "Declare"),
            vec![],
            ty(vec![8, 3, 3, 3], ElemType::F16),
            body,
        );
        let filter = val(&ctx, filter_op);
        let conv = build(
            &mut ctx,
            CONVOLUTION(),
            vec![input, filter],
            ty(vec![1, 8, 48, 48], ElemType::F16),
            body,
        );
        ctx.op_mut(conv).loc = Some("Conv1".into());
        conv_attrs(
            &mut ctx,
            conv,
            &[
                ("dilations", Attribute::IntArray(vec![8, 8])),
                ("pads_begin", Attribute::IntArray(vec![0, 0])),
                ("pads_end", Attribute::IntArray(vec![0, 0])),
            ],
        );
        ret_op(&mut ctx, conv, body);
        LegalizeDilatedConvolutionPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();

        let ops = ctx.walk_block(body);
        let slices: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == SLICE())
            .collect();
        let expands: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == EXPAND_DILATED())
            .collect();
        let adds: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == ADD())
            .collect();
        let convs: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == CONVOLUTION())
            .collect();
        assert_eq!(slices.len(), 8, "4 filter slices + 4 activation slices");
        assert_eq!(expands.len(), 3, "the 1x1 sub-kernel skips the expand");
        assert_eq!(convs.len(), 4);
        assert_eq!(adds.len(), 3);
        // every new conv carries dilations [1,1]
        for &c in &convs {
            assert_eq!(
                ctx.get_attr(c, "dilations").and_then(|a| a.as_int_array()),
                Some(vec![1, 1].as_slice())
            );
        }
        // the last add's result feeds the return
        let ret_op = ops
            .iter()
            .find(|&&o| ctx.op(o).name == OpName::new("func", "return"))
            .unwrap();
        let ret_operand = ctx.op(*ret_op).operands[0];
        assert_eq!(ctx.defining_op(ret_operand).unwrap(), adds[2]);
        // the chain order: add_2 consumes add_1, add_3 add_2
        assert_eq!(ctx.op(adds[0]).operands.len(), 2);
        assert_eq!(ctx.op(adds[1]).operands[0], val(&ctx, adds[0]));
        assert_eq!(ctx.op(adds[2]).operands[0], val(&ctx, adds[1]));
        // the locs: the take_op_loc suffixes ride through
        let locs: Vec<String> = adds
            .iter()
            .map(|&o| ctx.op(o).loc.clone().unwrap_or_default())
            .collect();
        for (i, l) in locs.iter().enumerate() {
            assert!(l.ends_with(&format!(".add_{}", i + 1)), "{l}");
        }
    }

    /// @LegalizeDilatedConvolution — the expanded arm: the constant
    /// filter + the fitting dilated kernel becomes ONE ExpandDilated +
    /// ONE conv at dilations [1,1].
    #[test]
    fn test_expand_arm() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let input = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 2, 16, 16], ElemType::F32),
            body,
        );
        let filter = build_val(
            &mut ctx,
            OpName::new("const", "Declare"),
            vec![],
            ty(vec![8, 2, 3, 3], ElemType::F32),
            body,
        );
        let conv = build(
            &mut ctx,
            CONVOLUTION(),
            vec![input, filter],
            ty(vec![1, 8, 16, 16], ElemType::F32),
            body,
        );
        ctx.op_mut(conv).loc = Some("Conv1".into());
        conv_attrs(
            &mut ctx,
            conv,
            &[
                ("dilations", Attribute::IntArray(vec![2, 2])),
                ("pads_begin", Attribute::IntArray(vec![2, 2])),
                ("pads_end", Attribute::IntArray(vec![2, 2])),
            ],
        );
        ret_op(&mut ctx, conv, body);
        LegalizeDilatedConvolutionPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();

        let ops = ctx.walk_block(body);
        let expands: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == EXPAND_DILATED())
            .collect();
        assert_eq!(expands.len(), 1);
        // the expanded filter: [8, 2, 5, 5]
        assert_eq!(
            ctx.value(val(&ctx, expands[0])).ty.shape.raw(),
            &[8, 2, 5, 5]
        );
        assert!(ctx
            .op(expands[0])
            .loc
            .clone()
            .unwrap_or_default()
            .ends_with(".dilatedfilter_in"));
        // the new conv consumes the expanded filter at [1,1] dilations
        let convs: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == CONVOLUTION())
            .collect();
        assert_eq!(convs.len(), 1);
        assert_eq!(ctx.op(convs[0]).operands[1], val(&ctx, expands[0]));
        assert_eq!(
            ctx.get_attr(convs[0], "dilations")
                .and_then(|a| a.as_int_array()),
            Some(vec![1, 1].as_slice())
        );
        // the re-inferred output keeps [1,8,16,16] (pad 2+2, kernel 5)
        assert_eq!(
            ctx.value(val(&ctx, convs[0])).ty.shape.raw(),
            &[1, 8, 16, 16]
        );
        assert!(ctx
            .op(convs[0])
            .loc
            .clone()
            .unwrap_or_default()
            .ends_with(".expanded"));
    }

    /// A NON-dilated conv is legal — the pass leaves it alone.
    #[test]
    fn test_legal_conv_untouched() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let input = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 4, 8, 8], ElemType::F16),
            body,
        );
        let filter = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![4, 4, 3, 3], ElemType::F16),
            body,
        );
        let conv = build(
            &mut ctx,
            CONVOLUTION(),
            vec![input, filter],
            ty(vec![1, 4, 6, 6], ElemType::F16),
            body,
        );
        conv_attrs(&mut ctx, conv, &[]);
        ret_op(&mut ctx, conv, body);
        LegalizeDilatedConvolutionPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert!(ctx.walk_block(body).iter().any(|&o| o == conv));
    }

    /// The bias partition: the FIRST sub-conv carries the original
    /// bias, the rest the zeros const (the @TwoDimension form); the
    /// clearPPE arm and the last-Add post_op carry.
    #[test]
    fn test_bias_partition() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let input = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 3, 30, 30], ElemType::F16),
            body,
        );
        let filter = build_val(
            &mut ctx,
            OpName::new("const", "Declare"),
            vec![],
            ty(vec![32, 3, 3, 3], ElemType::F16),
            body,
        );
        let bias = build_val(
            &mut ctx,
            OpName::new("const", "Declare"),
            vec![],
            ty(vec![1, 32, 1, 1], ElemType::F16),
            body,
        );
        let conv = build(
            &mut ctx,
            CONVOLUTION(),
            vec![input, filter, bias],
            ty(vec![1, 32, 18, 24], ElemType::F16),
            body,
        );
        conv_attrs(
            &mut ctx,
            conv,
            &[
                ("dilations", Attribute::IntArray(vec![8, 6])),
                ("pads_begin", Attribute::IntArray(vec![1, 2])),
                ("pads_end", Attribute::IntArray(vec![3, 4])),
                ("post_op", Attribute::Opaque("#IE.Relu<>".into())),
            ],
        );
        ret_op(&mut ctx, conv, body);
        LegalizeDilatedConvolutionPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();

        let ops = ctx.walk_block(body);
        let convs: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == CONVOLUTION())
            .collect();
        assert_eq!(convs.len(), 4);
        // conv0 keeps the original bias; the others the zero bias
        assert_eq!(ctx.op(convs[0]).operands[2], bias);
        let zero_bias = ctx.op(convs[1]).operands[2];
        assert_ne!(zero_bias, bias);
        assert_eq!(ctx.value(zero_bias).ty.shape.raw(), &[1, 32, 1, 1]);
        for &c in &convs[1..] {
            assert_eq!(ctx.op(c).operands[2], zero_bias);
        }
        // clearPPE: the sub-convs carry NO post_op; the LAST Add does
        for &c in &convs {
            assert!(ctx.get_attr(c, "post_op").is_none());
        }
        let adds: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == ADD())
            .collect();
        assert_eq!(adds.len(), 3);
        assert!(ctx.get_attr(adds[0], "post_op").is_none());
        assert!(ctx.get_attr(adds[1], "post_op").is_none());
        assert_eq!(
            ctx.get_attr(adds[2], "post_op"),
            Some(&Attribute::Opaque("#IE.Relu<>".into()))
        );
        // the per-axis pads on conv0: [1,2]/[0,0]
        assert_eq!(
            ctx.get_attr(convs[0], "pads_begin")
                .and_then(|a| a.as_int_array()),
            Some(vec![1, 2].as_slice())
        );
        assert_eq!(
            ctx.get_attr(convs[0], "pads_end")
                .and_then(|a| a.as_int_array()),
            Some(vec![0, 0].as_slice())
        );
    }

    /// The SEP claim: with the experimental option stamped on the
    /// module's PipelineOptions, a symmetric-dilated group conv the SE
    /// model supports stays UNCONVERTED; without it, it converts.
    #[test]
    fn test_sep_claim_keeps_group_conv() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        // the init-compiler stamp: config.PipelineOptions with the
        // experimental option (the lit RUN-line form)
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(&mut ctx);
        let options = b.create(OpName::new("config", "PipelineOptions"), vec![], vec![], mb);
        ctx.set_attr(
            options,
            "EnableExperimentalSEPtrsOperations",
            Attribute::Bool(true),
        );
        let input = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 3, 30, 30], ElemType::F16),
            body,
        );
        let filter = build_val(
            &mut ctx,
            OpName::new("const", "Declare"),
            vec![],
            ty(vec![3, 1, 3, 3], ElemType::F16),
            body,
        );
        let conv = build(
            &mut ctx,
            GROUP_CONVOLUTION(),
            vec![input, filter],
            ty(vec![1, 3, 30, 30], ElemType::F16),
            body,
        );
        conv_attrs(
            &mut ctx,
            conv,
            &[
                ("dilations", Attribute::IntArray(vec![2, 2])),
                ("pads_begin", Attribute::IntArray(vec![2, 2])),
                ("pads_end", Attribute::IntArray(vec![2, 2])),
                (
                    "groups",
                    Attribute::Int {
                        value: 3,
                        width: 64,
                    },
                ),
            ],
        );
        ret_op(&mut ctx, conv, body);
        LegalizeDilatedConvolutionPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        // the SE model claims it (the symmetric dilation/pad window,
        // the shrunk pads 1 <= KY/2) — the op stays
        assert!(ctx.walk_block(body).iter().any(|&o| o == conv));

        // WITHOUT the option the same op converts
        let mut ctx2 = IrContext::default();
        let body2 = func_body(&mut ctx2);
        let input2 = build_val(
            &mut ctx2,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 3, 30, 30], ElemType::F16),
            body2,
        );
        let filter2 = build_val(
            &mut ctx2,
            OpName::new("const", "Declare"),
            vec![],
            ty(vec![3, 1, 3, 3], ElemType::F16),
            body2,
        );
        let conv2 = build(
            &mut ctx2,
            GROUP_CONVOLUTION(),
            vec![input2, filter2],
            ty(vec![1, 3, 30, 30], ElemType::F16),
            body2,
        );
        conv_attrs(
            &mut ctx2,
            conv2,
            &[
                ("dilations", Attribute::IntArray(vec![2, 2])),
                ("pads_begin", Attribute::IntArray(vec![2, 2])),
                ("pads_end", Attribute::IntArray(vec![2, 2])),
                (
                    "groups",
                    Attribute::Int {
                        value: 3,
                        width: 64,
                    },
                ),
            ],
        );
        ret_op(&mut ctx2, conv2, body2);
        LegalizeDilatedConvolutionPass
            .run(&mut ctx2, &PassContext::default())
            .unwrap();
        assert!(!ctx2.walk_block(body2).iter().any(|&o| o == conv2));
    }

    /// The single-pixel W=1 alignment fallback: a 1-wide input forces
    /// the 1x1 split when the expanded sub-kernel is not 4-aligned.
    #[test]
    fn test_single_pixel_alignment_fallback() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let input = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 64, 20, 1], ElemType::F16),
            body,
        );
        let filter = build_val(
            &mut ctx,
            OpName::new("const", "Declare"),
            vec![],
            ty(vec![64, 64, 3, 3], ElemType::F16),
            body,
        );
        // dil X=9: maxSubX = (11-1)/9+1 = 2, numSplitsX = 2, subX = 2;
        // the expanded sub-kernel (2-1)*9+1 = 10 % 4 != 0 -> 1x1
        let conv = build(
            &mut ctx,
            CONVOLUTION(),
            vec![input, filter],
            ty(vec![1, 64, 18, 1], ElemType::F16),
            body,
        );
        conv_attrs(
            &mut ctx,
            conv,
            &[
                ("dilations", Attribute::IntArray(vec![1, 9])),
                ("pads_begin", Attribute::IntArray(vec![0, 0])),
                ("pads_end", Attribute::IntArray(vec![0, 0])),
            ],
        );
        ret_op(&mut ctx, conv, body);
        LegalizeDilatedConvolutionPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let slices: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == SLICE())
            .collect();
        // 1x1 split: every filter slice is 1x1 (no ExpandDilated at
        // all) — 9 filter slices (3x3), but only the kx=0 activation
        // windows survive the in-padding skip (the W=1 input): 9 + 3
        assert_eq!(slices.len(), 12);
        assert!(!ops.iter().any(|&o| ctx.op(o).name == EXPAND_DILATED()));
        let convs: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == CONVOLUTION())
            .collect();
        let adds: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == ADD())
            .collect();
        assert_eq!(convs.len(), 3);
        assert_eq!(adds.len(), 2);
    }
}
