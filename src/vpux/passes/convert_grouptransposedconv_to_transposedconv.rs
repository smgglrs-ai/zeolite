//! `IE::createConvertGroupTransposedConvToTransposedConvPass` —
//! dialect/IE/transforms/passes/
//! convert_grouptransposedconv_to_transposedconv.cpp (369 l), 1:1.
//!
//! The pipeline position: the 15th member of
//! `buildAdjustForVPUPipeline` (dialect/IE/transforms/pipelines.cpp
//! :392) — after the second LegalizeDilatedConvolution (:391),
//! before ConvertGroupConvToConv (:393).
//!
//! The SEPtrs GATE (:38-61): the pass ONLY converts a
//! GroupTransposedConv the Storage-Element path CLAIMS —
//! `enableSEPTransposedConv` (config.EnableSEPtrsOperations) must be
//! on AND SETransposedConvOpModel<IE::GroupTransposedConvolutionOp>::
//! isSupported must return true (the same arch37xx model NPU40XX
//! registers; the 5D-filter arm requires a const filter). With the
//! option off (the corpus form) the pass is a no-op.
//!
//! GroupTransposedConvConverter (:75-197): the NON-depthwise form
//! (groups != inputC) splits into per-group IE.Slice pairs — the
//! input's channel window, the weights' group window — a per-group
//! IE.TransposedConvolution carrying the orig attrs, and the
//! channel-axis IE.Concat. The FQ-wrapped weights arm
//! (sliceFqConstInput :135-155): the FQ's INPUT const sliced per
//! group, the per-axis FQ params sliced on the group dim (the
//! numElems == numElemsGroupDim gate — per-group scalars only), and
//! the FQ re-stamped over the group weights; the reference's own
//! DOUBLE slice (`weights_{0}` then `slice_in_{0}` at the same
//! window) transcribed verbatim — the second is an identity the
//! chain's canonicalizer folds away.
//!
//! DepthwiseGroupTransposedConvConverter (:203-330): the depthwise
//! form (groups == inputC) becomes ONE IE.TransposedConvolution over
//! the block-diagonal weights const — findWeightsConstant (through
//! the FQ), createNewWeightsConst's [G, G, KY, KX] window (each
//! group's [1, IC, KY, KX] block at [g, g]), the FQ params reshaped
//! to the 4D form, and the FQ re-stamped over the new weights (the
//! reference's own swapped loc labels — weights_in_low_resh on
//! outputLow and weights_in_high_resh on inputHigh — carried as
//! written).
//!
//! The driver (:333-352): mlir::walkAndApplyPatterns — the walk
//! driver, the substrate's drivers::walk_and_apply_patterns. The
//! lit chain runs --canonicalize after the pass (the reference's own
//! RUN line): the const-backed Slice/Reshape products fold into the
//! consts' transform lists there.

use crate::vpux::dialect::ie::{append_loc_str, take_op_loc};
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::NdType;
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::convert_nearest_to_broadcast_or_strided_concat::has_enable_se_ptrs_operations;
use crate::vpux::passes::convert_transposedconv_to_conv::se_transposed_conv_is_supported;
use crate::vpux::passes::drivers::walk_and_apply_patterns;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const GROUP_TRANSPOSED_CONVOLUTION: fn() -> OpName =
    || OpName::new("IE", "GroupTransposedConvolution");

/// The GROUP_TRANSPOSED_CONV filter dim indices
/// (transposed_convolution_utils.hpp:30-34): [G, C_OUT, C_IN, KY, KX].
const GROUPS_DIM: usize = 0;
const C_IN_DIM: usize = 2;
const KY_DIM: usize = 3;
const KX_DIM: usize = 4;

/// int-array attr read; the op's attrs are required.
fn int_array(ctx: &IrContext, op: OpId, key: &str) -> Result<Vec<i64>, String> {
    ctx.get_attr(op, key)
        .and_then(|a| a.as_int_array().map(|v| v.to_vec()))
        .ok_or_else(|| format!("operation does not have {key} attribute"))
}

/// shouldConvertGroupTransposedConvToTransposedConv (:38-61): the
/// SEPtrs option must be ON and the SE model must CLAIM the op (the
/// REVERSE gate of the :388/:389 members — this pass exists to serve
/// the SE path).
fn should_convert_group_transposed_conv_to_transposed_conv(
    ctx: &IrContext,
    op: OpId,
    enable_sep_transposed_conv: bool,
    max_kernel_size: i64,
) -> bool {
    if !enable_sep_transposed_conv {
        return false;
    }
    se_transposed_conv_is_supported(ctx, op, max_kernel_size)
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
    out_ty.shape = crate::vpux::ir::types::Shape(sizes.to_vec());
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

/// rewriter.createOrFold<IE::ReshapeOp> — the plain op form (the
/// const-backed fold rides the chain's canonicalizer, the reference's
/// own createOrFold semantics at the same end state).
fn create_reshape_op(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    input: ValueId,
    shape: &[i64],
) -> ValueId {
    // the INFERRED frame (IE::ReshapeOp::inferReturnTypeComponents —
    // the order from the NEW shape's rank, not the input's frame: a
    // 5D->4D reshape drops the NCDHW order)
    let in_ty = rw.ctx.value(input).ty.clone();
    let out_ty = NdType::new(
        crate::vpux::ir::types::Shape(shape.to_vec()),
        crate::vpux::ir::types::DimsOrder::from_num_dims(shape.len()),
        in_ty.elem_type,
        in_ty.mem_kind,
    );
    let reshape = rw.create_before(
        anchor,
        OpName::new("IE", "Reshape"),
        vec![input],
        vec![out_ty],
    );
    rw.ctx.op_mut(reshape).loc = Some(loc.to_string());
    rw.ctx
        .set_attr(reshape, "shape", Attribute::IntArray(shape.to_vec()));
    rw.ctx.op(reshape).results[0]
}

/// IE::FakeQuantizeOp::create — the same low/high operands and attrs,
/// the output type reshaped to the input's shape (IE::createFQ's form
/// without the FQ-over-value carry).
fn create_fq_op(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    input: ValueId,
    params: [ValueId; 4],
    fq_op: OpId,
) -> Option<ValueId> {
    let mut out_ty = rw.ctx.value(input).ty.clone();
    out_ty.shape = rw.ctx.value(input).ty.shape.clone();
    let od = rw.ctx.op(fq_op);
    if od.operands.len() < 5 {
        return None;
    }
    let operands = vec![input, params[0], params[1], params[2], params[3]];
    let new_fq = rw.create_before(
        anchor,
        OpName::new("IE", "FakeQuantize"),
        operands,
        vec![out_ty],
    );
    rw.ctx.op_mut(new_fq).loc = Some(loc.to_string());
    for key in ["levels_or_low_fp_type", "auto_broadcast"] {
        if let Some(a) = rw.ctx.get_attr(fq_op, key).cloned() {
            rw.ctx.set_attr(new_fq, key, a);
        }
    }
    Some(rw.ctx.op(new_fq).results[0])
}

/// IE::TransposedConvolutionOp::create's inferred result type:
/// (in - 1) * stride + effK - pads + 1 + outputPadding over the
/// spatial axes, the filter's OC as C (the per-group form keeps the
/// group's own OC).
#[allow(clippy::too_many_arguments)]
fn transposed_conv_out_type(
    ctx: &IrContext,
    input: ValueId,
    filter: ValueId,
    strides: &[i64],
    pads_begin: &[i64],
    pads_end: &[i64],
    dilations: &[i64],
    spatial_output_padding: &[i64],
) -> Result<NdType, String> {
    let input_shape = ctx.value(input).ty.shape.raw().to_vec();
    let filter_shape = ctx.value(filter).ty.shape.raw().to_vec();
    if input_shape.len() != 4 || filter_shape.len() != 4 {
        return Err(format!(
            "Only 4D inputs and filters are supported, got {}D and {}D",
            input_shape.len(),
            filter_shape.len()
        ));
    }
    if input_shape[1] != filter_shape[1] {
        return Err(format!(
            "The filter channels are inconsistent with activation channels"
        ));
    }
    let eff_ky = (filter_shape[2] - 1) * dilations[0] + 1;
    let eff_kx = (filter_shape[3] - 1) * dilations[1] + 1;
    // ngraph op::v1::ConvolutionBackpropData's spatial formula (no
    // +1): (in - 1) * stride + effK - pads + outputPadding
    let oh = (input_shape[2] - 1) * strides[0] + eff_ky - pads_begin[0] - pads_end[0]
        + spatial_output_padding[0];
    let ow = (input_shape[3] - 1) * strides[1] + eff_kx - pads_begin[1] - pads_end[1]
        + spatial_output_padding[1];
    let mut out_ty = ctx.value(input).ty.clone();
    out_ty.shape = crate::vpux::ir::types::Shape(vec![input_shape[0], filter_shape[0], oh, ow]);
    Ok(out_ty)
}

/// GroupTransposedConvConverter (:75-197) — the NON-depthwise form.
struct GroupTransposedConvConverter {
    enable_sep_transposed_conv: bool,
    max_kernel_size: i64,
}

impl RewritePattern for GroupTransposedConvConverter {
    fn name(&self) -> &'static str {
        "ConvertGroupTransposedConvToTransposedConvPass::GroupTransposedConvConverter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_grouptransposedconv_to_transposedconv.cpp:75-197"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(GROUP_TRANSPOSED_CONVOLUTION())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != GROUP_TRANSPOSED_CONVOLUTION() {
            return Ok(false);
        }
        if !should_convert_group_transposed_conv_to_transposed_conv(
            rw.ctx,
            op,
            self.enable_sep_transposed_conv,
            self.max_kernel_size,
        ) {
            return Ok(false);
        }
        // (:63-73) — the shape gates
        let od = rw.ctx.op(op);
        let (input, weights) = (od.operands[0], od.operands[1]);
        let input_shape = rw.ctx.value(input).ty.shape.raw().to_vec();
        let weights_shape = rw.ctx.value(weights).ty.shape.raw().to_vec();
        if input_shape.len() != 4 || weights_shape.len() != 5 {
            return Ok(false);
        }
        // (:75-78) — the depthwise form is the OTHER pattern's arm
        let groups = weights_shape[GROUPS_DIM];
        if groups == input_shape[1] {
            return Ok(false);
        }
        // (:80-86) — the slice shapes
        let mut new_in_shape = input_shape.clone();
        new_in_shape[1] /= groups;
        let mut new_weights_shape = weights_shape.clone();
        new_weights_shape[GROUPS_DIM] = 1;
        let new_weights_shape_squeezed: Vec<i64> = new_weights_shape[1..].to_vec();
        // (:88-197) — the per-group loop
        let mut slices: Vec<ValueId> = Vec::new();
        let weights_fq_op = {
            let def = rw.ctx.defining_op(weights);
            def.filter(|&d| rw.ctx.op(d).name == OpName::new("IE", "FakeQuantize"))
        };
        let output_shape_op = match rw.ctx.get_attr(op, "operandSegmentSizes") {
            Some(Attribute::IntArray(seg)) if seg.len() == 3 && seg[2] == 1 => {
                rw.ctx.op(op).operands.get(2).copied()
            }
            _ => None,
        };
        for slice_idx in 0..groups {
            // (:91-95) — the input channel window
            let mut input_offsets = vec![0i64; input_shape.len()];
            input_offsets[1] = input_shape[1] / groups * slice_idx;
            let input_slice = create_slice_op(
                rw,
                op,
                &take_op_loc(rw.ctx, op, &format!("slice_{slice_idx}")),
                input,
                &input_offsets,
                &new_in_shape,
            );
            // (:98-116) — the weights window (the FQ arm slices the
            // FQ's INPUT and re-stamps the FQ over the group's
            // weights)
            let mut weights_offsets = vec![0i64; weights_shape.len()];
            weights_offsets[GROUPS_DIM] = slice_idx;
            let weights_slice: ValueId;
            if let Some(fq_op) = weights_fq_op {
                // (:131-155) — sliceFqConstInput: the per-group window
                // + the 4D reshape of every FQ param (the per-axis
                // arm's group-dim slice)
                let slice_fq_const_input = |rw: &mut PatternRewriter,
                                            fq_input: ValueId,
                                            loc_suffix: &str|
                 -> Result<ValueId, String> {
                    let fq_input_shape = rw.ctx.value(fq_input).ty.shape.raw().to_vec();
                    let mut new_fq_input_shape = fq_input_shape.clone();
                    new_fq_input_shape[GROUPS_DIM] = 1;
                    let num_elems: i64 = fq_input_shape.iter().product();
                    let num_elems_group_dim = fq_input_shape[GROUPS_DIM];
                    if num_elems != num_elems_group_dim {
                        return Err(format!(
                            "Per-axis quantization for GroupTransposedConvolution only works on \
                             the group dimension, got dimensions {fq_input_shape:?}"
                        ));
                    }
                    let mut fq_input = fq_input;
                    if num_elems != 1 {
                        fq_input = create_slice_op(
                            rw,
                            op,
                            &take_op_loc(
                                rw.ctx,
                                fq_op,
                                &format!("fq_weights_{loc_suffix}_{slice_idx}"),
                            ),
                            fq_input,
                            &weights_offsets,
                            &new_fq_input_shape,
                        );
                    }
                    let new_fq_input_shape_squeezed: Vec<i64> = new_fq_input_shape[1..].to_vec();
                    Ok(create_reshape_op(
                        rw,
                        op,
                        &take_op_loc(
                            rw.ctx,
                            fq_op,
                            &format!("reshape_weights_{loc_suffix}_{slice_idx}"),
                        ),
                        fq_input,
                        &new_fq_input_shape_squeezed,
                    ))
                };
                let fq_od = rw.ctx.op(fq_op);
                let fq_operands = fq_od.operands.clone();
                let new_input = create_slice_op(
                    rw,
                    op,
                    &take_op_loc(rw.ctx, fq_op, &format!("slice_in_{slice_idx}")),
                    fq_operands[0],
                    &weights_offsets,
                    &new_weights_shape,
                );
                let new_input = create_reshape_op(
                    rw,
                    op,
                    &take_op_loc(rw.ctx, fq_op, &format!("reshape_in_{slice_idx}")),
                    new_input,
                    &new_weights_shape_squeezed,
                );
                let input_low = slice_fq_const_input(rw, fq_operands[1], "in_low")?;
                let input_high = slice_fq_const_input(rw, fq_operands[2], "in_high")?;
                let output_low = slice_fq_const_input(rw, fq_operands[3], "out_low")?;
                let output_high = slice_fq_const_input(rw, fq_operands[4], "out_high")?;
                let Some(fq_val) = create_fq_op(
                    rw,
                    op,
                    &take_op_loc(rw.ctx, fq_op, &format!("fq_in_{slice_idx}")),
                    new_input,
                    [input_low, input_high, output_low, output_high],
                    fq_op,
                ) else {
                    return Err("the weights FQ is malformed".to_string());
                };
                weights_slice = fq_val;
            } else {
                // (:158-166) — the plain arm: the reference's own
                // DOUBLE slice (the same window twice — the second is
                // the identity the canonicalizer folds) + the reshape
                let ws = create_slice_op(
                    rw,
                    op,
                    &take_op_loc(rw.ctx, op, &format!("weights_{slice_idx}")),
                    weights,
                    &weights_offsets,
                    &new_weights_shape,
                );
                let ws2 = create_slice_op(
                    rw,
                    op,
                    &take_op_loc(rw.ctx, op, &format!("slice_in_{slice_idx}")),
                    weights,
                    &weights_offsets,
                    &new_weights_shape,
                );
                weights_slice = create_reshape_op(
                    rw,
                    op,
                    &take_op_loc(rw.ctx, op, &format!("reshape_in_{slice_idx}")),
                    ws2,
                    &new_weights_shape_squeezed,
                );
                let _ = ws;
            }
            // (:168-178) — the per-group TransposedConvolution
            let transposed_conv_out_ty = transposed_conv_out_type(
                rw.ctx,
                input_slice,
                weights_slice,
                &int_array(rw.ctx, op, "strides")?,
                &int_array(rw.ctx, op, "pads_begin")?,
                &int_array(rw.ctx, op, "pads_end")?,
                &int_array(rw.ctx, op, "dilations")?,
                &int_array(rw.ctx, op, "spatial_output_padding")?,
            )?;
            let mut tc_operands = vec![input_slice, weights_slice];
            let mut segments = vec![1i64, 1, 0, 0];
            if let Some(os) = output_shape_op {
                tc_operands.push(os);
                segments[2] = 1;
            }
            let new_transposed_conv_loc = append_loc_str(
                &rw.ctx.op(op).loc.clone().unwrap_or_default(),
                &format!("as_gconv_{slice_idx}"),
            );
            let tc = rw.create_before(
                op,
                OpName::new("IE", "TransposedConvolution"),
                tc_operands,
                vec![transposed_conv_out_ty],
            );
            rw.ctx.op_mut(tc).loc = Some(new_transposed_conv_loc);
            for key in [
                "strides",
                "pads_begin",
                "pads_end",
                "dilations",
                "spatial_output_padding",
                "post_op",
                "clamp",
                "output_padding",
                "input_padding",
            ] {
                if let Some(a) = rw.ctx.get_attr(op, key).cloned() {
                    rw.ctx.set_attr(tc, key, a);
                }
            }
            rw.ctx
                .set_attr(tc, "operandSegmentSizes", Attribute::IntArray(segments));
            slices.push(rw.ctx.op(tc).results[0]);
        }
        // (:180-182) — the channel-axis Concat (the PLAIN form: the
        // inferred static_offsets rows, no per_axis)
        let concat_out_ty =
            crate::vpux::passes::convert_pad_to_concat::infer_concat_out_type(rw.ctx, &slices, 1)?;
        let row = concat_out_ty.shape.rank();
        let concat = rw.create_before(
            op,
            OpName::new("IE", "Concat"),
            slices.clone(),
            vec![concat_out_ty],
        );
        rw.ctx.op_mut(concat).loc = rw.ctx.op(op).loc.clone();
        let mut offsets: Vec<i64> = Vec::new();
        let mut acc = 0i64;
        for (i, &s) in slices.iter().enumerate() {
            for d in 0..row {
                let v = if d == 1 {
                    if i == 0 {
                        0
                    } else {
                        acc
                    }
                } else {
                    0
                };
                offsets.push(v);
            }
            acc += rw.ctx.value(s).ty.shape.raw()[1];
        }
        rw.ctx
            .set_attr(concat, "static_offsets", Attribute::IntArray(offsets));
        // (:183) — takeOpLoc(concatOp, "concat_out")
        let concat_loc = take_op_loc(rw.ctx, concat, "concat_out");
        rw.ctx.op_mut(concat).loc = Some(concat_loc);
        let concat_result = rw.ctx.op(concat).results[0];
        rw.replace_op(op, &[concat_result]);
        Ok(true)
    }
}

/// findWeightsConstant (:217-227) — the const producer through the FQ.
fn find_weights_constant(ctx: &IrContext, weights: ValueId) -> Option<OpId> {
    let def = ctx.defining_op(weights)?;
    if ctx.op(def).name == OpName::new("IE", "FakeQuantize") {
        let inner = ctx.defining_op(ctx.op(def).operands[0])?;
        if ctx.op(inner).name == OpName::new("const", "Declare") {
            return Some(inner);
        }
        return None;
    }
    if ctx.op(def).name == OpName::new("const", "Declare") {
        return Some(def);
    }
    None
}

/// createNewWeightsConst (:229-262) — the [G, G, KY, KX]
/// block-diagonal weights const at the materialized f16 values.
fn create_new_weights_const(
    rw: &mut PatternRewriter,
    anchor: OpId,
    weights_op: OpId,
) -> Result<ValueId, String> {
    let weights_ty = rw.ctx.value(rw.ctx.op(weights_op).results[0]).ty.clone();
    let weights_shape = weights_ty.shape.raw().to_vec();
    let (new_ic, new_oc) = (weights_shape[GROUPS_DIM], weights_shape[GROUPS_DIM]);
    let (new_ky, new_kx) = (weights_shape[KY_DIM], weights_shape[KX_DIM]);
    let new_weights_shape = vec![new_ic, new_oc, new_ky, new_kx];
    let new_weights_size: i64 = new_weights_shape.iter().product();
    let groups = weights_shape[GROUPS_DIM];
    let group_size: i64 = weights_shape[1..].iter().product();
    // the f16 content window (const/ops.cpp getContent().getValues)
    let bytes = rw
        .ctx
        .get_attr(weights_op, "content_bytes")
        .and_then(|a| a.as_byte_slice().map(|b| b.to_vec()))
        .or_else(|| {
            rw.ctx
                .get_attr(weights_op, "content")
                .and_then(|a| a.as_byte_slice().map(|b| b.to_vec()))
        })
        .ok_or_else(|| "the weights const carries no content".to_string())?;
    let width = (weights_ty.elem_type.bit_width() / 8).max(1) as usize;
    if width == 0 || bytes.len() % width != 0 {
        return Err("the weights window is not element-aligned".to_string());
    }
    let n_elems = bytes.len() / width;
    // the lit grammar's SYMBOLIC splat window (one element standing
    // for lit_splat_count) — every element reads the same window
    let splat_count = match rw.ctx.get_attr(weights_op, "lit_splat_count") {
        Some(Attribute::Int { value, .. }) => Some(value),
        _ => None,
    };
    let elem_at = |i: usize| -> Vec<u8> {
        if let Some(count) = splat_count {
            if n_elems == 1 && (i as i64) < (*count).max(1) {
                return bytes[..width].to_vec();
            }
        }
        if i < n_elems {
            bytes[i * width..(i + 1) * width].to_vec()
        } else {
            vec![0; width]
        }
    };
    // (:244-245) — the zero-initialized f16 window
    let mut new_values: Vec<u8> = vec![0; (new_weights_size as usize) * width];
    for group in 0..groups {
        let input_start = (group * group_size) as usize;
        let output_start =
            ((group * new_oc * new_ky * new_kx + group * new_ky * new_kx) as usize) * width;
        for i in 0..(group_size as usize) {
            let src = elem_at(input_start + i);
            new_values[output_start + i * width..output_start + (i + 1) * width]
                .copy_from_slice(&src);
        }
    }
    // (:248-250) — Const::createConst at the plain f16 type (the
    // materialized window IS the print — dense<...> at the final
    // type, no transforms)
    let res_ty = NdType::new(
        crate::vpux::ir::types::Shape(new_weights_shape),
        crate::vpux::ir::types::DimsOrder::from_num_dims(4),
        weights_ty.elem_type,
        crate::vpux::ir::types::MemoryKind::DDR,
    );
    let new_const = rw.create_before(
        anchor,
        OpName::new("const", "Declare"),
        vec![],
        vec![res_ty],
    );
    rw.ctx.op_mut(new_const).loc = rw.ctx.op(weights_op).loc.clone();
    let shared: std::sync::Arc<[u8]> = new_values.into();
    rw.ctx
        .set_attr(new_const, "content", Attribute::Bytes(shared.clone()));
    rw.ctx
        .set_attr(new_const, "content_bytes", Attribute::Bytes(shared));
    Ok(rw.ctx.op(new_const).results[0])
}

/// DepthwiseGroupTransposedConvConverter (:203-330).
struct DepthwiseGroupTransposedConvConverter {
    enable_sep_transposed_conv: bool,
    max_kernel_size: i64,
}

impl RewritePattern for DepthwiseGroupTransposedConvConverter {
    fn name(&self) -> &'static str {
        "ConvertGroupTransposedConvToTransposedConvPass::DepthwiseGroupTransposedConvConverter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_grouptransposedconv_to_transposedconv.cpp:203-330"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(GROUP_TRANSPOSED_CONVOLUTION())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != GROUP_TRANSPOSED_CONVOLUTION() {
            return Ok(false);
        }
        if !should_convert_group_transposed_conv_to_transposed_conv(
            rw.ctx,
            op,
            self.enable_sep_transposed_conv,
            self.max_kernel_size,
        ) {
            return Ok(false);
        }
        // (:268-281) — the shape gates
        let od = rw.ctx.op(op);
        let (input, weights) = (od.operands[0], od.operands[1]);
        let input_shape = rw.ctx.value(input).ty.shape.raw().to_vec();
        let weights_shape = rw.ctx.value(weights).ty.shape.raw().to_vec();
        if input_shape.len() != 4 || weights_shape.len() != 5 {
            return Ok(false);
        }
        // (:283-285) — the DEPTHWISE form
        let groups = weights_shape[GROUPS_DIM];
        if groups != input_shape[1] {
            return Ok(false);
        }
        // (:287-291) — the weights const through the FQ chain
        let Some(weights_op) = find_weights_constant(rw.ctx, weights) else {
            return Ok(false);
        };
        // (:293-295)
        let mut new_weights = create_new_weights_const(rw, op, weights_op)?;
        // (:296-316) — the FQ re-wrap: every param reshaped to the 4D
        // squeezed form (the reference's own swapped loc labels —
        // weights_in_low_resh on outputLow, weights_in_high_resh on
        // inputHigh — carried as written)
        let weights_fq_op = {
            let def = rw.ctx.defining_op(weights);
            def.filter(|&d| {
                rw.ctx.op(d).name == OpName::new("IE", "FakeQuantize")
                    && rw.ctx.op(d).operands.len() >= 5
            })
        };
        if let Some(fq_op) = weights_fq_op {
            let fq_od = rw.ctx.op(fq_op);
            let fq_operands = fq_od.operands.clone();
            let fq_param_shape = rw.ctx.value(fq_operands[1]).ty.shape.raw().to_vec();
            let new_fq_param_shape_squeezed = vec![
                fq_param_shape[GROUPS_DIM],
                fq_param_shape[C_IN_DIM],
                fq_param_shape[KY_DIM],
                fq_param_shape[KX_DIM],
            ];
            let reshape_param = |rw: &mut PatternRewriter, v: ValueId, suffix: &str| {
                create_reshape_op(
                    rw,
                    op,
                    &take_op_loc(rw.ctx, op, suffix),
                    v,
                    &new_fq_param_shape_squeezed,
                )
            };
            // (:305-315) — outputLow at weights_in_low_resh,
            // inputHigh at weights_in_high_resh, inputLow at
            // weights_out_low_resh, outputHigh at
            // weights_out_high_resh (the reference's own labels)
            let input_low = reshape_param(rw, fq_operands[1], "weights_out_low_resh");
            let input_high = reshape_param(rw, fq_operands[2], "weights_in_high_resh");
            let output_low = reshape_param(rw, fq_operands[3], "weights_in_low_resh");
            let output_high = reshape_param(rw, fq_operands[4], "weights_out_high_resh");
            let Some(fq_val) = create_fq_op(
                rw,
                op,
                &take_op_loc(rw.ctx, op, "weights_fq"),
                new_weights,
                [input_low, input_high, output_low, output_high],
                fq_op,
            ) else {
                return Err("the weights FQ is malformed".to_string());
            };
            new_weights = fq_val;
        }
        // (:318-329) — the single IE.TransposedConvolution over the
        // orig input
        let out_ty = transposed_conv_out_type(
            rw.ctx,
            input,
            new_weights,
            &int_array(rw.ctx, op, "strides")?,
            &int_array(rw.ctx, op, "pads_begin")?,
            &int_array(rw.ctx, op, "pads_end")?,
            &int_array(rw.ctx, op, "dilations")?,
            &int_array(rw.ctx, op, "spatial_output_padding")?,
        )?;
        let output_shape_op = match rw.ctx.get_attr(op, "operandSegmentSizes") {
            Some(Attribute::IntArray(seg)) if seg.len() == 3 && seg[2] == 1 => {
                rw.ctx.op(op).operands.get(2).copied()
            }
            _ => None,
        };
        let mut tc_operands = vec![input, new_weights];
        let mut segments = vec![1i64, 1, 0, 0];
        if let Some(os) = output_shape_op {
            tc_operands.push(os);
            segments[2] = 1;
        }
        let tc = rw.create_before(
            op,
            OpName::new("IE", "TransposedConvolution"),
            tc_operands,
            vec![out_ty],
        );
        rw.ctx.op_mut(tc).loc = rw.ctx.op(op).loc.clone();
        for key in [
            "strides",
            "pads_begin",
            "pads_end",
            "dilations",
            "spatial_output_padding",
            "post_op",
            "clamp",
            "output_padding",
            "input_padding",
        ] {
            if let Some(a) = rw.ctx.get_attr(op, key).cloned() {
                rw.ctx.set_attr(tc, key, a);
            }
        }
        rw.ctx
            .set_attr(tc, "operandSegmentSizes", Attribute::IntArray(segments));
        let tc_result = rw.ctx.op(tc).results[0];
        rw.replace_op(op, &[tc_result]);
        Ok(true)
    }
}

/// ConvertGroupTransposedConvToTransposedConvPass (:333-352).
pub struct ConvertGroupTransposedConvToTransposedConvPass;

impl Pass for ConvertGroupTransposedConvToTransposedConvPass {
    fn name(&self) -> &'static str {
        "IE.convert-group-transposed-conv-to-transposed-conv"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_grouptransposedconv_to_transposedconv.cpp:333-358 + pipelines.cpp:392"
    }
    fn run(&mut self, module: &mut IrContext, ctx: &PassContext) -> Result<(), PassError> {
        let enable_se_ptrs = has_enable_se_ptrs_operations(module);
        let max_kernel_size = match ctx.platform {
            Some("NPU5010") | Some("NPU6010") => 15,
            _ => 11,
        };
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(GroupTransposedConvConverter {
                enable_sep_transposed_conv: enable_se_ptrs,
                max_kernel_size,
            }));
            set.add(Box::new(DepthwiseGroupTransposedConvConverter {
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
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, Shape};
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

    /// The SEPtrs stamp (the lit RUN-line form).
    fn stamp_se_ptrs(ctx: &mut IrContext) {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let options = b.create(OpName::new("config", "PipelineOptions"), vec![], vec![], mb);
        ctx.set_attr(options, "EnableSEPtrsOperations", Attribute::Bool(true));
    }

    fn gtconv(
        ctx: &mut IrContext,
        input: ValueId,
        filter: ValueId,
        out_t: NdType,
        body: BlockId,
    ) -> OpId {
        let mut b = OpBuilder::new(ctx);
        let op = b.create(
            GROUP_TRANSPOSED_CONVOLUTION(),
            vec![input, filter],
            vec![out_t],
            body,
        );
        for (k, v) in [
            ("strides", Attribute::IntArray(vec![2, 2])),
            ("pads_begin", Attribute::IntArray(vec![0, 0])),
            ("pads_end", Attribute::IntArray(vec![0, 0])),
            ("dilations", Attribute::IntArray(vec![1, 1])),
            ("spatial_output_padding", Attribute::IntArray(vec![0, 0])),
        ] {
            ctx.set_attr(op, k, v);
        }
        op
    }

    /// @ConvertGroupTransposedConvToTransposedConv — the non-depthwise
    /// SE path: 2 groups -> 2 per-group TransposedConvs + the C-axis
    /// Concat; the option off -> a no-op.
    #[test]
    fn test_non_depthwise_split() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        stamp_se_ptrs(&mut ctx);
        let input = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 64, 64, 64], ElemType::F16),
            body,
        );
        let weights = build_val(
            &mut ctx,
            OpName::new("const", "Declare"),
            vec![],
            ty(vec![2, 32, 32, 4, 4], ElemType::F16),
            body,
        );
        let op = gtconv(
            &mut ctx,
            input,
            weights,
            ty(vec![1, 64, 130, 130], ElemType::F16),
            body,
        );
        ctx.op_mut(op).loc = Some("GTC".into());
        let out = ctx.op(op).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ConvertGroupTransposedConvToTransposedConvPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();

        let ops = ctx.walk_block(body);
        assert!(!ops
            .iter()
            .any(|&o| ctx.op(o).name == GROUP_TRANSPOSED_CONVOLUTION()));
        let tcs: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "TransposedConvolution"))
            .collect();
        assert_eq!(tcs.len(), 2);
        for (i, &t) in tcs.iter().enumerate() {
            assert!(ctx
                .op(t)
                .loc
                .clone()
                .unwrap_or_default()
                .ends_with(&format!(".as_gconv_{i}")));
            assert_eq!(
                ctx.get_attr(t, "operandSegmentSizes")
                    .and_then(|a| a.as_int_array()),
                Some(vec![1, 1, 0, 0].as_slice())
            );
            assert_eq!(
                ctx.value(ctx.op(t).results[0]).ty.shape.raw(),
                &[1, 32, 130, 130]
            );
        }
        let concat: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "Concat"))
            .collect();
        assert_eq!(concat.len(), 1);
        assert_eq!(
            ctx.get_attr(concat[0], "static_offsets")
                .and_then(|a| a.as_int_array()),
            Some(vec![0, 0, 0, 0, 0, 32, 0, 0].as_slice())
        );
        assert_eq!(
            ctx.value(ctx.op(concat[0]).results[0]).ty.shape.raw(),
            &[1, 64, 130, 130]
        );

        // the option OFF: the pass is a no-op
        let mut ctx2 = IrContext::default();
        let body2 = func_body(&mut ctx2);
        let input2 = build_val(
            &mut ctx2,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 64, 64, 64], ElemType::F16),
            body2,
        );
        let weights2 = build_val(
            &mut ctx2,
            OpName::new("const", "Declare"),
            vec![],
            ty(vec![2, 32, 32, 4, 4], ElemType::F16),
            body2,
        );
        let op2 = gtconv(
            &mut ctx2,
            input2,
            weights2,
            ty(vec![1, 64, 130, 130], ElemType::F16),
            body2,
        );
        let out2 = ctx2.op(op2).results[0];
        let mut b2 = OpBuilder::new(&mut ctx2);
        b2.create(OpName::new("func", "return"), vec![out2], vec![], body2);
        ConvertGroupTransposedConvToTransposedConvPass
            .run(&mut ctx2, &PassContext::default())
            .unwrap();
        assert!(ctx2.walk_block(body2).iter().any(|&o| o == op2));
    }

    /// @ConvertGroupTransposedConvToTransposedConvDepthwise — the
    /// block-diagonal weights const + the single TransposedConv.
    #[test]
    fn test_depthwise_form() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        stamp_se_ptrs(&mut ctx);
        let input = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 64, 64, 64], ElemType::F16),
            body,
        );
        let weights = build_val(
            &mut ctx,
            OpName::new("const", "Declare"),
            vec![],
            ty(vec![64, 1, 1, 4, 4], ElemType::F16),
            body,
        );
        // the content: all-ones f16 window (dense<1.0>)
        let n: i64 = 64 * 1 * 1 * 4 * 4;
        let bytes: Vec<u8> = (0..n).flat_map(|_| 0x3C00u16.to_le_bytes()).collect();
        let weights_op = ctx.defining_op(weights).unwrap();
        let shared: std::sync::Arc<[u8]> = bytes.into();
        ctx.set_attr(weights_op, "content", Attribute::Bytes(shared.clone()));
        ctx.set_attr(weights_op, "content_bytes", Attribute::Bytes(shared));
        let op = gtconv(
            &mut ctx,
            input,
            weights,
            ty(vec![1, 64, 130, 130], ElemType::F16),
            body,
        );
        let out = ctx.op(op).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ConvertGroupTransposedConvToTransposedConvPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();

        let ops = ctx.walk_block(body);
        assert!(!ops
            .iter()
            .any(|&o| ctx.op(o).name == GROUP_TRANSPOSED_CONVOLUTION()));
        let tcs: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "TransposedConvolution"))
            .collect();
        assert_eq!(tcs.len(), 1);
        // the block-diagonal weights const: [64, 64, 4, 4]
        let new_weights = ctx.op(tcs[0]).operands[1];
        assert_eq!(ctx.value(new_weights).ty.shape.raw(), &[64, 64, 4, 4]);
        // the new const's content: ones at [g, g, :, :], zeros
        // elsewhere
        let new_const = ctx.defining_op(new_weights).unwrap();
        let new_bytes = ctx
            .get_attr(new_const, "content_bytes")
            .and_then(|a| a.as_byte_slice().map(|b| b.to_vec()))
            .unwrap();
        let read = |g: usize, oc: usize, ky: usize, kx: usize| -> u16 {
            let idx = (((g * 64 + oc) * 4 + ky) * 4 + kx) * 2;
            u16::from_le_bytes([new_bytes[idx], new_bytes[idx + 1]])
        };
        assert_eq!(read(3, 3, 0, 0), 0x3C00);
        assert_eq!(read(3, 3, 3, 3), 0x3C00);
        assert_eq!(read(3, 4, 0, 0), 0);
        assert_eq!(read(4, 3, 0, 0), 0);
        assert_eq!(read(0, 0, 0, 0), 0x3C00);
        // the transposed conv reads the ORIG input
        assert_eq!(ctx.op(tcs[0]).operands[0], input);
        assert_eq!(
            ctx.value(ctx.op(tcs[0]).results[0]).ty.shape.raw(),
            &[1, 64, 130, 130]
        );
    }
}
