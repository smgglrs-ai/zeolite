//! `IE::createConvertTransposedConv2DToConv2DPass` — dialect/IE/
//! transforms/passes/convert_transposedconv_to_conv.cpp, 1:1.
//!
//! The pipeline position: the 12th member of
//! `buildAdjustForVPUPipeline` (dialect/IE/transforms/pipelines.cpp
//! :388) — after ConvertScatter (:387), before
//! ConvertGroupTransposedConvToGroupConv (:389).
//!
//! TransposedConvolutionConversion (:63-137): an IE.TransposedConv
//! becomes the IE.Upsampling unwrap (createUpsampling,
//! IE/utils/transposed_convolution_utils.hpp:34-107 — the effective
//! kernel (K-1)*dilation pad windows, the stride upsample factors,
//! the output-padding absorption) feeding a stride-1
//! IE.Convolution that carries the ORIG dilations (E#222712: the
//! reference used to hard-code [1,1] and drop dilation). The
//! output_shape form (:84-101): the pads clamped at 0, the slice_out
//! crop at the pads_begin window, and the output FQ re-stamped over
//! the slice (IE::createFQ, quantization.cpp:854-861).
//!
//! The SEPtrs gate (:42-56): when config.EnableSEPtrsOperations is
//! on, a TransposedConv the Storage-Element path supports declines —
//! SETransposedConvOpModel<IE::TransposedConvolutionOp>::isSupported
//! (NPU37XX/dialect/IE/interfaces/se_op.cpp:44-147; NPU40XX registers
//! the same arch37xx model, interfaces_registry.cpp:36): the 4D/5D
//! filter gates, the dilated decline, the derived upsampling shape,
//! and the NCE conv support surface (VPU::isNCEConvSupported at the
//! three-false overload) with the ZERO pads the model passes.
//!
//! The driver (:157-166): mlir::walkAndApplyPatterns — the walk
//! driver (no worklist revisit, no folding), the substrate's
//! drivers::walk_and_apply_patterns.

use crate::vpux::dialect::ie::take_op_loc;
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::convert_nearest_to_broadcast_or_strided_concat::{
    create_fq, create_slice, has_enable_se_ptrs_operations,
};
use crate::vpux::passes::drivers::walk_and_apply_patterns;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const TRANSPOSED_CONVOLUTION: fn() -> OpName = || OpName::new("IE", "TransposedConvolution");

/// int-array attr read; the TransposedConvolution attrs are required.
fn int_array(ctx: &IrContext, op: OpId, key: &str) -> Result<Vec<i64>, String> {
    ctx.get_attr(op, key)
        .and_then(|a| a.as_int_array().map(|v| v.to_vec()))
        .ok_or_else(|| format!("operation does not have {key} attribute"))
}

/// The operand segments (`operandSegmentSizes`, the .td's
/// AttrSizedOperandSegments): [input, filter, output_shape, bias] —
/// the output_shape and bias are the optional trailing operands.
fn segments(ctx: &IrContext, op: OpId) -> Vec<i64> {
    match ctx.get_attr(op, "operandSegmentSizes") {
        Some(Attribute::IntArray(v)) => v.to_vec(),
        _ => Vec::new(),
    }
}

/// TransposedConvolutionOp::getOutputShape() — the optional
/// output_shape operand (segment 2).
fn output_shape_operand(ctx: &IrContext, op: OpId) -> Option<ValueId> {
    let seg = segments(ctx, op);
    let operands = &ctx.op(op).operands;
    if seg.len() == 4 {
        if seg[2] == 1 && operands.len() >= 3 {
            return Some(operands[2]);
        }
        return None;
    }
    // the created-op form (no segments attr): a rank-1 third operand
    // is the output_shape, anything else the bias
    operands
        .get(2)
        .copied()
        .filter(|&v| ctx.value(v).ty.shape.rank() == 1)
}

/// TransposedConvolutionOp::getBias() — the optional bias operand
/// (segment 3).
fn bias_operand(ctx: &IrContext, op: OpId) -> Option<ValueId> {
    let seg = segments(ctx, op);
    let operands = &ctx.op(op).operands;
    if seg.len() == 4 {
        if seg[3] == 1 && operands.len() >= 4 {
            return Some(operands[3]);
        }
        if seg[2] == 1 && seg[3] == 0 {
            return None;
        }
        if seg.len() == 4 && seg[2] == 0 && seg[3] == 1 && operands.len() >= 3 {
            return Some(operands[2]);
        }
        return None;
    }
    operands
        .get(2)
        .copied()
        .filter(|&v| ctx.value(v).ty.shape.rank() != 1)
}

/// VPU::NCEInvariant::isAttrsSupported (nce_invariant.cpp:82-109) at
/// the arch's maxKernelSize (11 at the NPU4000 pin): the kernel in
/// [1, maxKernelSize], the strides in [1, 8], verifyPads in
/// [0, kernel/2].
pub(crate) fn nce_is_attrs_supported(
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
    (0..=ky / 2).contains(&top)
        && (0..=ky / 2).contains(&bottom)
        && (0..=kx / 2).contains(&left)
        && (0..=kx / 2).contains(&right)
}

/// se_op.cpp:28-38 isFilterConst — the const producer through the
/// Reorder/FQ/Dequantize chain (the 5D-filter arm's const gate).
fn is_filter_const(ctx: &IrContext, filter: ValueId) -> bool {
    let mut cur = filter;
    loop {
        let Some(def) = ctx.defining_op(cur) else {
            return false;
        };
        let name = &ctx.op(def).name;
        if *name == OpName::new("IE", "Reorder") {
            cur = ctx.op(def).operands[0];
            continue;
        }
        if *name == OpName::new("IE", "FakeQuantize") || *name == OpName::new("IE", "Dequantize") {
            cur = ctx.op(def).operands[0];
            continue;
        }
        return *name == OpName::new("const", "Declare");
    }
}

/// SETransposedConvOpModel<MainOpType>::isSupported
/// (NPU37XX/dialect/IE/interfaces/se_op.cpp:44-147) at the pass call's
/// three-false overload (checkLayout / checkChannelAlignment /
/// checkBatch — SEOpInterface's extraClassDeclaration default,
/// IE/ops_interfaces.td:410-413): the rank gates, the 4D channel
/// consistency / 5D const-filter gates, the dilated decline, the
/// derived upsampling shape, and VPU::isNCEConvSupported
/// (VPU/utils/conv_utils.cpp:43-92) at the three-false overload —
/// the rank-4 gate, the dilations, isAttrsSupported over the ZERO
/// pads the model passes (the newPad* values only build
/// newInputShape, which the three-false overload ignores).
pub(crate) fn se_transposed_conv_is_supported(
    ctx: &IrContext,
    op: OpId,
    max_kernel_size: i64,
) -> bool {
    let operands = &ctx.op(op).operands;
    if operands.len() < 2 {
        return false;
    }
    let input_shape = ctx.value(operands[0]).ty.shape.raw().to_vec();
    let filter_shape = ctx.value(operands[1]).ty.shape.raw().to_vec();
    let output_shape = ctx.value(ctx.op(op).results[0]).ty.shape.raw().to_vec();
    // (:63-75) — the rank gates
    if input_shape.len() != 4 {
        return false;
    }
    let filter_rank = filter_shape.len();
    if filter_rank != 4 && filter_rank != 5 {
        return false;
    }
    if output_shape.len() != 4 {
        return false;
    }
    // (:68-71) — 4D: the channel consistency
    if filter_rank == 4 && input_shape[1] != filter_shape[1] {
        return false;
    }
    // (:73-75) — 5D: the const filter
    if filter_rank == 5 && !is_filter_const(ctx, operands[1]) {
        return false;
    }
    // (:76-81) — 2D pads
    let Ok(pads_begin) = int_array(ctx, op, "pads_begin") else {
        return false;
    };
    let Ok(pads_end) = int_array(ctx, op, "pads_end") else {
        return false;
    };
    if pads_begin.len() != 2 || pads_end.len() != 2 {
        return false;
    }
    // (:83-89) — the dilated decline
    let Ok(dilations) = int_array(ctx, op, "dilations") else {
        return false;
    };
    if dilations.len() < 2 || dilations[0] > 1 || dilations[1] > 1 {
        return false;
    }
    // (:91-94) — negative pads decline
    if pads_begin.iter().chain(&pads_end).any(|&p| p < 0) {
        return false;
    }
    // (:96-120) — the derived upsampling shape (the model's own
    // window arithmetic; the three-false NCE overload ignores the
    // built type, but the arithmetic must not overflow the gates)
    let (ky, kx) = (
        filter_shape[filter_shape.len() - 2],
        filter_shape[filter_shape.len() - 1],
    );
    let Ok(spatial_output_padding) = int_array(ctx, op, "spatial_output_padding") else {
        return false;
    };
    if spatial_output_padding.len() < 2 {
        return false;
    }
    let Ok(strides) = int_array(ctx, op, "strides") else {
        return false;
    };
    if strides.len() < 2 {
        return false;
    }
    let (zeros_y, zeros_x) = (strides[0] - 1, strides[1] - 1);
    let new_pad_top = ky - 1;
    let new_pad_bottom = ky - 1 + spatial_output_padding[0];
    let new_pad_left = kx - 1;
    let new_pad_right = kx - 1 + spatial_output_padding[1];
    let new_y = input_shape[2] + zeros_y * (input_shape[2] - 1) + new_pad_top + new_pad_bottom;
    let new_x = input_shape[3] + zeros_x * (input_shape[3] - 1) + new_pad_left + new_pad_right;
    if new_y <= 0 || new_x <= 0 {
        return false;
    }
    // VPU::isNCEConvSupported at checkLayout=false /
    // checkChannelAlignment=false: output rank 4 (checked), the
    // dilations ([1,1] here), isAttrsSupported over the ZERO pads
    nce_is_attrs_supported(ky, kx, 1, 1, 0, 0, 0, 0, max_kernel_size)
}

/// IE::canConvertTransposedConvToConv
/// (IE/utils/transposed_convolution_utils.cpp:10-24): the 4D input
/// gate + the input/filter channel consistency.
pub(crate) fn can_convert_transposed_conv_to_conv(ctx: &IrContext, op: OpId) -> bool {
    let operands = &ctx.op(op).operands;
    if operands.len() < 2 {
        return false;
    }
    let input_shape = ctx.value(operands[0]).ty.shape.raw().to_vec();
    if input_shape.len() != 4 {
        return false;
    }
    let filter_shape = ctx.value(operands[1]).ty.shape.raw().to_vec();
    if filter_shape.len() != 4 {
        return false;
    }
    input_shape[1] == filter_shape[1]
}

/// shouldConvertTransposedConvOp (:42-56): the SEPtrs-enabled decline
/// over the SE model, else the canConvert gate.
fn should_convert_transposed_conv_op(
    ctx: &IrContext,
    op: OpId,
    enable_sep_transposed_conv: bool,
    max_kernel_size: i64,
) -> bool {
    if enable_sep_transposed_conv && se_transposed_conv_is_supported(ctx, op, max_kernel_size) {
        return false;
    }
    can_convert_transposed_conv_to_conv(ctx, op)
}

/// IE::createUpsampling (IE/utils/transposed_convolution_utils.hpp:
/// 34-107) — the shared template over the transposed-conv forms; the
/// `pads_output` vector is INOUT (the output-padding absorption
/// zeroes the entries). The 4D (non-group) form takes the effective
/// kernel (K-1)*dilation minus the orig pads, clamps the negatives at
/// 0 when the output_shape operand is present, and errors on any
/// still-negative pad (errorAt — the caller's failure arm).
#[allow(clippy::too_many_arguments)]
pub(crate) fn create_upsampling(
    rw: &mut PatternRewriter,
    op: OpId,
    loc: &str,
    is_group_transposed_conv: bool,
    pads_output: &mut Vec<i64>,
    filter_shape_of: impl Fn(&IrContext, OpId) -> Result<Vec<i64>, String>,
    has_output_shape: bool,
) -> Result<ValueId, String> {
    let pads_begin = int_array(rw.ctx, op, "pads_begin")?;
    let pads_end = int_array(rw.ctx, op, "pads_end")?;
    let strides = int_array(rw.ctx, op, "strides")?;
    let dilations = int_array(rw.ctx, op, "dilations")?;
    if pads_begin.len() < 2 || pads_end.len() < 2 || strides.len() < 2 || dilations.len() < 2 {
        return Err("TransposedConvolution attr window under 2 elements".to_string());
    }
    let (dil_y, dil_x) = (dilations[0], dilations[1]);
    // (:47-49) — (K_eff - 1) = (K - 1) * dilation
    let filter_shape = filter_shape_of(rw.ctx, op)?;
    let (eff_kx_minus1, eff_ky_minus1): (i64, i64);
    if is_group_transposed_conv {
        // (:59-62) — the 5D filter: [G, OC, IC, KY, KX]
        if filter_shape.len() != 5 {
            return Err(format!(
                "Only 2D GroupTransposedConvolution is supported, expected 5D filter but got {}D",
                filter_shape.len()
            ));
        }
        eff_kx_minus1 = (filter_shape[4] - 1) * dil_x;
        eff_ky_minus1 = (filter_shape[3] - 1) * dil_y;
    } else {
        // (:76-80) — the 4D filter
        if filter_shape.len() != 4 {
            return Err(format!(
                "Only 2D TransposedConvolution is supported, expected 4D filter but got {}D",
                filter_shape.len()
            ));
        }
        eff_kx_minus1 = (filter_shape[3] - 1) * dil_x;
        eff_ky_minus1 = (filter_shape[2] - 1) * dil_y;
    }
    // (:63-66 / :81-88) — the pad windows minus the orig pads
    let mut pad_l = eff_kx_minus1 - pads_begin[1];
    let mut pad_r = eff_kx_minus1 - pads_end[1];
    let mut pad_t = eff_ky_minus1 - pads_begin[0];
    let mut pad_b = eff_ky_minus1 - pads_end[0];
    // (:89-94) — the output_shape form clamps the negatives at 0
    if !is_group_transposed_conv && has_output_shape {
        pad_l = pad_l.max(0);
        pad_r = pad_r.max(0);
        pad_t = pad_t.max(0);
        pad_b = pad_b.max(0);
    }
    // (:96-99) — the output-padding absorption (BOTH forms)
    if pads_output[0] > 0 {
        pad_b += pads_output[0];
        pads_output[0] = 0;
    }
    if pads_output[1] > 0 {
        pad_r += pads_output[1];
        pads_output[1] = 0;
    }
    // (:101-103) — negative pads are the loud error
    if pad_l < 0 || pad_r < 0 || pad_t < 0 || pad_b < 0 {
        return Err("Upsampling layer does not support negative paddings".to_string());
    }
    // (:105-107) — IE::UpsamplingOp::create: the factor vector
    // [stridesX, stridesY, 1] and the #IE.UpsamplingPad struct
    let input = rw.ctx.op(op).operands[0];
    let input_ty = rw.ctx.value(input).ty.clone();
    let input_shape = input_ty.shape.raw().to_vec();
    // IE_UpsamplingOp::inferReturnTypeComponents: out = in * factor +
    // pads - (factor - 1) per spatial axis
    let (factor_w, factor_h) = (strides[1], strides[0]);
    let mut out_shape = input_shape.clone();
    if input_shape.len() == 4 {
        out_shape[2] = input_shape[2] * factor_h + pad_t + pad_b - (factor_h - 1);
        out_shape[3] = input_shape[3] * factor_w + pad_l + pad_r - (factor_w - 1);
    }
    let mut out_ty = input_ty;
    out_ty.shape = crate::vpux::ir::types::Shape(out_shape);
    let upsampling = rw.create_before(
        op,
        OpName::new("IE", "Upsampling"),
        vec![input],
        vec![out_ty],
    );
    rw.ctx.op_mut(upsampling).loc = Some(loc.to_string());
    rw.ctx.set_attr(
        upsampling,
        "upsampling_factor",
        Attribute::IntArray(vec![factor_w, factor_h, 1]),
    );
    rw.ctx.set_attr(
        upsampling,
        "pad",
        Attribute::Opaque(format!(
            "#IE.UpsamplingPad<pads_channel = [0, 0], pads_height = [{pad_t}, {pad_b}], pads_width = [{pad_l}, {pad_r}]>"
        )),
    );
    for key in ["output_padding", "input_padding"] {
        if let Some(a) = rw.ctx.get_attr(op, key).cloned() {
            rw.ctx.set_attr(upsampling, key, a);
        }
    }
    Ok(rw.ctx.op(upsampling).results[0])
}

/// TransposedConvolutionConversion (:63-137).
struct TransposedConvolutionConversion {
    enable_sep_transposed_conv: bool,
    max_kernel_size: i64,
}

impl RewritePattern for TransposedConvolutionConversion {
    fn name(&self) -> &'static str {
        "ConvertTransposedConv2DToConv2DPass::TransposedConvolutionConversion"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_transposedconv_to_conv.cpp:63-137"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(TRANSPOSED_CONVOLUTION())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != TRANSPOSED_CONVOLUTION() {
            return Ok(false);
        }
        // (:65-70) — the SEPtrs decline + the canConvert gate
        if !should_convert_transposed_conv_op(
            rw.ctx,
            op,
            self.enable_sep_transposed_conv,
            self.max_kernel_size,
        ) {
            return Ok(false);
        }
        // (:72-85) — the owned snapshots
        let od = rw.ctx.op(op);
        let operands = od.operands.clone();
        if operands.len() < 2 {
            return Err(format!(
                "TransposedConvolution with {} operands",
                operands.len()
            ));
        }
        let (input, filter) = (operands[0], operands[1]);
        let bias = bias_operand(rw.ctx, op);
        let output_shape_op = output_shape_operand(rw.ctx, op);
        let output_shape = rw
            .ctx
            .value(rw.ctx.op(op).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        if output_shape.len() != 4 {
            return Err(format!(
                "Only 2D transposed convolution is supported ({}D output)",
                output_shape.len()
            ));
        }
        let filter_shape = rw.ctx.value(filter).ty.shape.raw().to_vec();
        if filter_shape.len() != 4 {
            return Err(format!(
                "Only 2D transposed convolution is supported ({}D filter)",
                filter_shape.len()
            ));
        }
        let mut pads_output = int_array(rw.ctx, op, "spatial_output_padding")?;
        let dilations = int_array(rw.ctx, op, "dilations")?;
        let dil_y = dilations[0];
        let dil_x = dilations[1];
        // (:86-88) — createUpsampling (the 4D form, the output_shape
        // clamp when the operand is present)
        let padding_output = create_upsampling(
            rw,
            op,
            &take_op_loc(rw.ctx, op, "upscale_in"),
            false,
            &mut pads_output,
            |_ctx, _op| Ok(filter_shape.clone()),
            output_shape_op.is_some(),
        )?;
        // (:90-94) — the stride-1 Convolution carrying the ORIG
        // dilations (E#222712) and the orig post-op/padding attrs
        let mut conv_operands = vec![padding_output, filter];
        if let Some(b) = bias {
            conv_operands.push(b);
        }
        let mut conv_ty = rw.ctx.value(input).ty.clone();
        // the dilated effective kernel (kernel + (kernel-1)*(dil-1))
        let eff_ky = (filter_shape[2] - 1) * dil_y + 1;
        let eff_kx = (filter_shape[3] - 1) * dil_x + 1;
        let upsampled_shape = rw.ctx.value(padding_output).ty.shape.raw().to_vec();
        conv_ty.shape = crate::vpux::ir::types::Shape(vec![
            upsampled_shape[0],
            filter_shape[0],
            (upsampled_shape[2] - eff_ky) + 1,
            (upsampled_shape[3] - eff_kx) + 1,
        ]);
        let conv = rw.create_before(
            op,
            OpName::new("IE", "Convolution"),
            conv_operands,
            vec![conv_ty],
        );
        rw.ctx.op_mut(conv).loc = rw.ctx.op(op).loc.clone();
        for (k, v) in [
            ("strides", Attribute::IntArray(vec![1, 1])),
            ("pads_begin", Attribute::IntArray(vec![0, 0])),
            ("pads_end", Attribute::IntArray(vec![0, 0])),
            ("dilations", Attribute::IntArray(dilations.clone())),
        ] {
            rw.ctx.set_attr(conv, k, v);
        }
        for key in ["post_op", "clamp", "output_padding", "input_padding"] {
            if let Some(a) = rw.ctx.get_attr(op, key).cloned() {
                rw.ctx.set_attr(conv, key, a);
            }
        }
        let mut result_op = rw.ctx.op(conv).results[0];
        // (:96-116) — the output_shape crop: the slice_out at the
        // pads_begin window minus the (possibly clamped) reduced pads
        if output_shape_op.is_some() {
            let upsampling_op = rw
                .ctx
                .defining_op(padding_output)
                .ok_or("the upsampling has no defining op")?;
            let pad_attr = rw
                .ctx
                .get_attr(upsampling_op, "pad")
                .and_then(|a| match a {
                    Attribute::Opaque(s) => Some(s.clone()),
                    _ => None,
                })
                .ok_or("the upsampling carries no pad attr")?;
            let pads_height = parse_upsampling_pad_field(&pad_attr, "pads_height")
                .ok_or("the upsampling pad has no pads_height")?;
            let pads_width = parse_upsampling_pad_field(&pad_attr, "pads_width")
                .ok_or("the upsampling pad has no pads_width")?;
            let pads_begin = int_array(rw.ctx, op, "pads_begin")?;
            let orig_pad_left = (filter_shape[3] - 1) * dil_x;
            let orig_pad_top = (filter_shape[2] - 1) * dil_y;
            let reduced_pad_left = orig_pad_left - pads_width[0];
            let reduced_pad_top = orig_pad_top - pads_height[0];
            let mut offsets = vec![0i64; output_shape.len()];
            offsets[2] = pads_begin[0] - reduced_pad_top;
            offsets[3] = pads_begin[1] - reduced_pad_left;
            result_op = create_slice(
                rw,
                op,
                &take_op_loc(rw.ctx, op, "slice_out"),
                result_op,
                &offsets,
                &output_shape,
            );
            // (:108-112) — the output FQ re-stamped over the slice
            // (the FIRST user of the orig output)
            let out_val = rw.ctx.op(op).results[0];
            if let Some(&user_op) = rw.ctx.users(out_val).first() {
                if rw.ctx.op(user_op).name == OpName::new("IE", "FakeQuantize") {
                    if let Some(fq_out) = create_fq(
                        rw,
                        op,
                        result_op,
                        user_op,
                        &take_op_loc(rw.ctx, user_op, "fq_out"),
                    ) {
                        result_op = fq_out;
                    }
                }
            }
        }
        // (:118-121)
        rw.replace_op(op, &[result_op]);
        Ok(true)
    }
}

/// The #IE.UpsamplingPad struct's per-field pair (the [begin, end]
/// window of one axis).
fn parse_upsampling_pad_field(attr: &str, field: &str) -> Option<Vec<i64>> {
    let body = attr
        .trim()
        .strip_prefix("#IE.UpsamplingPad<")?
        .strip_suffix('>')?;
    for part in
        crate::vpux::passes::convert_nearest_to_broadcast_or_strided_concat::split_depth0_commas(
            body,
        )
    {
        let part = part.trim();
        if let Some(rest) = part.strip_prefix(&format!("{field} = ")) {
            let inner = rest.trim().strip_prefix('[')?.strip_suffix(']')?;
            return Some(
                inner
                    .split(',')
                    .map(|e| e.trim().parse::<i64>().ok())
                    .collect::<Option<Vec<i64>>>()?,
            );
        }
    }
    None
}

/// ConvertTransposedConv2DToConv2DPass (:140-166).
pub struct ConvertTransposedConv2DToConv2DPass;

impl Pass for ConvertTransposedConv2DToConv2DPass {
    fn name(&self) -> &'static str {
        "IE.convert-transposed-conv-to-conv"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_transposedconv_to_conv.cpp:140-173 + pipelines.cpp:388"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        // config::hasEnableSEPtrsOperations(moduleOp)
        let enable_se_ptrs = has_enable_se_ptrs_operations(module);
        // config::getNPUConstraints(ctx).maxKernelSize — 11 at the
        // NPU4000 pin
        let max_kernel_size = match _ctx.platform {
            Some("NPU5010") | Some("NPU6010") => 15,
            _ => 11,
        };
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(TransposedConvolutionConversion {
                enable_sep_transposed_conv: enable_se_ptrs,
                max_kernel_size,
            }));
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

    fn tconv(
        ctx: &mut IrContext,
        input: ValueId,
        filter: ValueId,
        extra_operands: &[ValueId],
        out_t: NdType,
        segments: Option<Vec<i64>>,
        body: BlockId,
    ) -> OpId {
        let mut operands = vec![input, filter];
        operands.extend_from_slice(extra_operands);
        let mut b = OpBuilder::new(ctx);
        let op = b.create(TRANSPOSED_CONVOLUTION(), operands, vec![out_t], body);
        for (k, v) in [
            ("strides", Attribute::IntArray(vec![2, 2])),
            ("pads_begin", Attribute::IntArray(vec![0, 0])),
            ("pads_end", Attribute::IntArray(vec![0, 0])),
            ("dilations", Attribute::IntArray(vec![1, 1])),
            ("spatial_output_padding", Attribute::IntArray(vec![0, 0])),
        ] {
            ctx.set_attr(op, k, v);
        }
        if let Some(seg) = segments {
            ctx.set_attr(op, "operandSegmentSizes", Attribute::IntArray(seg));
        }
        op
    }

    /// @ConvertTransposedConv2DToConv2D — the base form: the
    /// Upsampling pad window (K-1 per side), the factor [2,2,1], the
    /// stride-1 Convolution.
    #[test]
    fn test_base_conversion() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let input = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 32, 23, 30], ElemType::F16),
            body,
        );
        let weights = build_val(
            &mut ctx,
            OpName::new("const", "Declare"),
            vec![],
            ty(vec![16, 32, 2, 2], ElemType::F16),
            body,
        );
        let op = tconv(
            &mut ctx,
            input,
            weights,
            &[],
            ty(vec![1, 16, 46, 60], ElemType::F16),
            Some(vec![1, 1, 0, 0]),
            body,
        );
        let out = ctx.op(op).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ConvertTransposedConv2DToConv2DPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();

        let ops = ctx.walk_block(body);
        assert!(!ops
            .iter()
            .any(|&o| ctx.op(o).name == TRANSPOSED_CONVOLUTION()));
        let ups: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "Upsampling"))
            .collect();
        assert_eq!(ups.len(), 1);
        // the pad window: [1,1] per spatial side; factor [2,2,1]
        assert_eq!(
            ctx.get_attr(ups[0], "pad"),
            Some(&Attribute::Opaque(
                "#IE.UpsamplingPad<pads_channel = [0, 0], pads_height = [1, 1], pads_width = [1, 1]>"
                    .into()
            ))
        );
        assert_eq!(
            ctx.get_attr(ups[0], "upsampling_factor")
                .and_then(|a| a.as_int_array()),
            Some(vec![2, 2, 1].as_slice())
        );
        assert_eq!(
            ctx.value(ctx.op(ups[0]).results[0]).ty.shape.raw(),
            &[1, 32, 47, 61]
        );
        // the conv: stride-1, the ORIG dilations
        let convs: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "Convolution"))
            .collect();
        assert_eq!(convs.len(), 1);
        assert_eq!(
            ctx.get_attr(convs[0], "strides")
                .and_then(|a| a.as_int_array()),
            Some(vec![1, 1].as_slice())
        );
        assert_eq!(
            ctx.get_attr(convs[0], "dilations")
                .and_then(|a| a.as_int_array()),
            Some(vec![1, 1].as_slice())
        );
        assert_eq!(
            ctx.value(ctx.op(convs[0]).results[0]).ty.shape.raw(),
            &[1, 16, 46, 60]
        );
    }

    /// @ConvertTransposedConv2DWithBiasToConv2D — the bias operand
    /// (segments [1,1,0,1]) rides the conv.
    #[test]
    fn test_bias_form() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let input = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 32, 23, 30], ElemType::F16),
            body,
        );
        let weights = build_val(
            &mut ctx,
            OpName::new("const", "Declare"),
            vec![],
            ty(vec![16, 32, 2, 2], ElemType::F16),
            body,
        );
        let bias = build_val(
            &mut ctx,
            OpName::new("const", "Declare"),
            vec![],
            ty(vec![1, 16, 1, 1], ElemType::F16),
            body,
        );
        let op = tconv(
            &mut ctx,
            input,
            weights,
            &[bias],
            ty(vec![1, 16, 46, 60], ElemType::F16),
            Some(vec![1, 1, 0, 1]),
            body,
        );
        let out = ctx.op(op).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ConvertTransposedConv2DToConv2DPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let convs: Vec<OpId> = ctx
            .walk_block(body)
            .into_iter()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "Convolution"))
            .collect();
        assert_eq!(convs.len(), 1);
        assert_eq!(ctx.op(convs[0]).operands.len(), 3);
        assert_eq!(ctx.op(convs[0]).operands[2], bias);
    }

    /// @ConvertTransposedConv2DWithOutputShapeToConv2D — the pads
    /// clamp at 0, the slice_out crop at [63,63], the FQ re-stamp.
    #[test]
    fn test_output_shape_crop_and_fq() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let input = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 32, 128, 128], ElemType::F16),
            body,
        );
        let weights = build_val(
            &mut ctx,
            OpName::new("const", "Declare"),
            vec![],
            ty(vec![64, 32, 2, 2], ElemType::F16),
            body,
        );
        let output_shape = build_val(
            &mut ctx,
            OpName::new("const", "Declare"),
            vec![],
            ty(vec![2], ElemType::I32),
            body,
        );
        let op = tconv(
            &mut ctx,
            input,
            weights,
            &[output_shape],
            ty(vec![1, 64, 128, 128], ElemType::F16),
            Some(vec![1, 1, 1, 0]),
            body,
        );
        for (k, v) in [
            ("pads_begin", Attribute::IntArray(vec![64, 64])),
            ("pads_end", Attribute::IntArray(vec![64, 64])),
        ] {
            ctx.set_attr(op, k, v);
        }
        let out = ctx.op(op).results[0];
        // the output FQ over the transposed conv's result
        let fq_low = build_val(
            &mut ctx,
            OpName::new("const", "Declare"),
            vec![],
            ty(vec![1], ElemType::F16),
            body,
        );
        let fq = build_val(
            &mut ctx,
            OpName::new("IE", "FakeQuantize"),
            vec![out, fq_low, fq_low, fq_low, fq_low],
            ty(vec![1, 64, 128, 128], ElemType::F16),
            body,
        );
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![fq], vec![], body);
        ConvertTransposedConv2DToConv2DPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();

        let ops = ctx.walk_block(body);
        let slices: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "Slice"))
            .collect();
        assert_eq!(slices.len(), 1);
        assert_eq!(
            ctx.get_attr(slices[0], "static_offsets")
                .and_then(|a| a.as_int_array()),
            Some(vec![0, 0, 63, 63].as_slice())
        );
        assert_eq!(
            ctx.get_attr(slices[0], "static_sizes")
                .and_then(|a| a.as_int_array()),
            Some(vec![1, 64, 128, 128].as_slice())
        );
        // the FQ re-stamp over the slice: a NEW FQ over the slice, the
        // ORIG output FQ re-pointed at it (the reference's own form —
        // the FQ-over-FQ pair collapses only in a later fold pass)
        let fqs: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "FakeQuantize"))
            .collect();
        assert_eq!(fqs.len(), 2);
        let new_fq = fqs
            .iter()
            .copied()
            .find(|&o| ctx.op(o).operands[0] == ctx.op(slices[0]).results[0])
            .expect("the re-stamped FQ over the slice");
        let orig_fq = fqs
            .iter()
            .copied()
            .find(|&o| ctx.op(o).operands[0] == ctx.op(new_fq).results[0])
            .expect("the orig output FQ now reads the re-stamped one");
        assert_ne!(new_fq, orig_fq);
        // the conv output: [1,64,254,254] (the clamped-pad upsample
        // window), no pads on the conv
        let convs: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "Convolution"))
            .collect();
        assert_eq!(
            ctx.value(ctx.op(convs[0]).results[0]).ty.shape.raw(),
            &[1, 64, 254, 254]
        );
        // the upsampling: zero pads (the -63 clamp)
        let ups: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "Upsampling"))
            .collect();
        assert_eq!(
            ctx.get_attr(ups[0], "pad"),
            Some(&Attribute::Opaque(
                "#IE.UpsamplingPad<pads_channel = [0, 0], pads_height = [0, 0], pads_width = [0, 0]>"
                    .into()
            ))
        );
        assert_eq!(
            ctx.value(ctx.op(ups[0]).results[0]).ty.shape.raw(),
            &[1, 32, 255, 255]
        );
    }

    /// @ConvertDilatedTransposedConvToConv — E#222712: the conv keeps
    /// the ORIG dilations and the upsample window uses (K-1)*dil.
    #[test]
    fn test_dilated_form() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let input = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 1, 3, 3], ElemType::F16),
            body,
        );
        let weights = build_val(
            &mut ctx,
            OpName::new("const", "Declare"),
            vec![],
            ty(vec![1, 1, 2, 2], ElemType::F16),
            body,
        );
        let op = tconv(
            &mut ctx,
            input,
            weights,
            &[],
            ty(vec![1, 1, 5, 5], ElemType::F16),
            Some(vec![1, 1, 0, 0]),
            body,
        );
        ctx.set_attr(op, "dilations", Attribute::IntArray(vec![2, 2]));
        ctx.set_attr(op, "strides", Attribute::IntArray(vec![1, 1]));
        let out = ctx.op(op).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ConvertTransposedConv2DToConv2DPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let convs: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "Convolution"))
            .collect();
        assert_eq!(
            ctx.get_attr(convs[0], "dilations")
                .and_then(|a| a.as_int_array()),
            Some(vec![2, 2].as_slice()),
            "E#222712: the conv preserves the orig dilations"
        );
        assert_eq!(
            ctx.value(ctx.op(convs[0]).results[0]).ty.shape.raw(),
            &[1, 1, 5, 5]
        );
        let ups: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "Upsampling"))
            .collect();
        assert_eq!(
            ctx.get_attr(ups[0], "pad"),
            Some(&Attribute::Opaque(
                "#IE.UpsamplingPad<pads_channel = [0, 0], pads_height = [2, 2], pads_width = [2, 2]>"
                    .into()
            ))
        );
    }

    /// The SEPtrs decline: with the option on and a conv the SE model
    /// claims (the 2x2 kernel form), the op stays.
    #[test]
    fn test_sep_decline() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        // the config.PipelineOptions block (the module-wrapped lit
        // form)
        let mb = ctx.module_block();
        {
            let mut b = OpBuilder::new(&mut ctx);
            let options = b.create(OpName::new("config", "PipelineOptions"), vec![], vec![], mb);
            ctx.set_attr(options, "EnableSEPtrsOperations", Attribute::Bool(true));
        }
        let input = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 32, 23, 30], ElemType::F16),
            body,
        );
        let weights = build_val(
            &mut ctx,
            OpName::new("const", "Declare"),
            vec![],
            ty(vec![16, 32, 2, 2], ElemType::F16),
            body,
        );
        let op = tconv(
            &mut ctx,
            input,
            weights,
            &[],
            ty(vec![1, 16, 46, 60], ElemType::F16),
            Some(vec![1, 1, 0, 0]),
            body,
        );
        let out = ctx.op(op).results[0];
        {
            let mut b = OpBuilder::new(&mut ctx);
            b.create(OpName::new("func", "return"), vec![out], vec![], body);
        }
        ConvertTransposedConv2DToConv2DPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        // the SE model claims it — the op stays
        assert!(ctx.walk_block(body).iter().any(|&o| o == op));
    }

    /// The canConvert decline: a channel-mismatched filter (the
    /// non-const lit form) leaves the op alone even with SEPtrs off.
    #[test]
    fn test_can_convert_decline() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let input = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 16, 30, 30], ElemType::F16),
            body,
        );
        let weights = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![16, 1, 16, 16], ElemType::F16),
            body,
        );
        let op = tconv(
            &mut ctx,
            input,
            weights,
            &[],
            ty(vec![1, 16, 74, 74], ElemType::F16),
            Some(vec![1, 1, 0, 0]),
            body,
        );
        let out = ctx.op(op).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ConvertTransposedConv2DToConv2DPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert!(ctx.walk_block(body).iter().any(|&o| o == op));
    }
}
