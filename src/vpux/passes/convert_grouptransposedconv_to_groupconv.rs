//! `IE::createConvertGroupTransposedConvToGroupConvPass` — dialect/
//! IE/transforms/passes/convert_grouptransposedconv_to_groupconv.cpp
//! (250 l), 1:1.
//!
//! The pipeline position: the 13th member of
//! `buildAdjustForVPUPipeline` (dialect/IE/transforms/pipelines.cpp
//! :389) — after ConvertTransposedConv2DToConv2D (:388), before the
//! second LegalizeDilatedConvolution (:391).
//!
//! GroupTransposedConvConverter (:91-193): an
//! IE.GroupTransposedConvolution becomes the IE.Upsampling unwrap
//! (createUpsampling's GROUP form — the 5D filter's (K-1)*dilation
//! window, no output-shape clamp) feeding the reshaped 4D filter
//! (`rewriter.createOrFold<IE::ReshapeOp>` over the filter's defining
//! op — a const filter folds into the #const.Reshape transform) and a
//! stride-1 IE.GroupConvolution carrying the ORIG dilations and the
//! groups attr.
//!
//! The DIRECT DEPTHWISE path (:131-160, E#222712): a stride-1,
//! dilated, depthwise form with no output padding and no
//! output_shape skips the upsampling entirely — the equivalent
//! padding ((K-1)*dil - orig pads per side, all non-negative) on a
//! GroupConv over an ExpandDilated filter at dilations [1,1]
//! ("LegalizeDilatedConvolution runs before this pass, so we must
//! expand dilation here explicitly").
//!
//! The SEPtrs gate (:39-61): when config.EnableSEPtrsOperations is
//! on, a GroupTransposedConv the Storage-Element path supports
//! declines — SETransposedConvOpModel<IE::GroupTransposedConvolution
//! Op>::isSupported (the SAME arch37xx model NPU40XX registers; the
//! 5D-filter arm requires a const filter).
//!
//! The driver (:196-215): mlir::walkAndApplyPatterns — the walk
//! driver, the substrate's drivers::walk_and_apply_patterns.

use crate::vpux::dialect::ie::{create_or_fold_reshape, take_op_loc};
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::NdType;
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::convert_nearest_to_broadcast_or_strided_concat::has_enable_se_ptrs_operations;
use crate::vpux::passes::convert_transposedconv_to_conv::{
    create_upsampling, nce_is_attrs_supported, se_transposed_conv_is_supported,
};
use crate::vpux::passes::drivers::walk_and_apply_patterns;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const GROUP_TRANSPOSED_CONVOLUTION: fn() -> OpName =
    || OpName::new("IE", "GroupTransposedConvolution");

/// The GROUP_TRANSPOSED_CONV filter dim indices
/// (transposed_convolution_utils.hpp:30-34): [G, C_OUT, C_IN, KY, KX].
const GROUPS_DIM: usize = 0;
const C_OUT_DIM: usize = 1;
const KY_DIM: usize = 3;
const KX_DIM: usize = 4;

/// int-array attr read; the op's attrs are required.
fn int_array(ctx: &IrContext, op: OpId, key: &str) -> Result<Vec<i64>, String> {
    ctx.get_attr(op, key)
        .and_then(|a| a.as_int_array().map(|v| v.to_vec()))
        .ok_or_else(|| format!("operation does not have {key} attribute"))
}

/// GroupTransposedConvolutionOp::getOutputShape() — the optional
/// output_shape operand (segment 2).
fn output_shape_operand(ctx: &IrContext, op: OpId) -> Option<ValueId> {
    match ctx.get_attr(op, "operandSegmentSizes") {
        Some(Attribute::IntArray(seg)) if seg.len() == 3 && seg[2] == 1 => {
            ctx.op(op).operands.get(2).copied()
        }
        _ => ctx
            .op(op)
            .operands
            .get(2)
            .copied()
            .filter(|&v| ctx.value(v).ty.shape.rank() == 1),
    }
}

/// IE::canConvertGroupTransposedConvToGroupConv
/// (IE/utils/transposed_convolution_utils.cpp:26-32): the 4D input.
fn can_convert_group_transposed_conv_to_group_conv(ctx: &IrContext, op: OpId) -> bool {
    ctx.op(op)
        .operands
        .first()
        .map(|&v| ctx.value(v).ty.shape.raw().len() == 4)
        .unwrap_or(false)
}

/// shouldConvertGroupTransposedConvToGroupConv (:39-61): the
/// SEPtrs-enabled decline over the SE model, else the canConvert gate.
fn should_convert_group_transposed_conv_to_group_conv(
    ctx: &IrContext,
    op: OpId,
    enable_sep_transposed_conv: bool,
    max_kernel_size: i64,
) -> bool {
    if enable_sep_transposed_conv && se_transposed_conv_is_supported(ctx, op, max_kernel_size) {
        return false;
    }
    can_convert_group_transposed_conv_to_group_conv(ctx, op)
}

/// IE::ExpandDilatedOp::create — the input's frame with the dilated
/// kernel window (the direct-depthwise arm's explicit expansion).
fn create_expand_dilated(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    input: ValueId,
    dilations: &[i64],
) -> ValueId {
    let mut out_ty = rw.ctx.value(input).ty.clone();
    let in_shape = out_ty.shape.raw().to_vec();
    let mut out_shape = in_shape.clone();
    if in_shape.len() == 4 {
        out_shape[2] = (in_shape[2] - 1) * dilations[0] + 1;
        out_shape[3] = (in_shape[3] - 1) * dilations[1] + 1;
    }
    out_ty.shape = crate::vpux::ir::types::Shape(out_shape);
    let expand = rw.create_before(
        anchor,
        OpName::new("IE", "ExpandDilated"),
        vec![input],
        vec![out_ty],
    );
    rw.ctx.op_mut(expand).loc = Some(loc.to_string());
    rw.ctx
        .set_attr(expand, "dilations", Attribute::IntArray(dilations.to_vec()));
    rw.ctx.op(expand).results[0]
}

/// IE::GroupConvolutionOp::create — the inferred result type
/// ([N, filterOC, OH, OW] at the input's frame) + the attr set.
#[allow(clippy::too_many_arguments)]
fn create_group_convolution(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    input: ValueId,
    filter: ValueId,
    groups: i64,
    strides: Vec<i64>,
    pads_begin: Vec<i64>,
    pads_end: Vec<i64>,
    dilations: Vec<i64>,
) -> Result<ValueId, String> {
    let input_shape = rw.ctx.value(input).ty.shape.raw().to_vec();
    let filter_shape = rw.ctx.value(filter).ty.shape.raw().to_vec();
    if input_shape.len() != 4 || filter_shape.len() != 4 {
        return Err(format!(
            "GroupConvolution needs the 4D forms (got {}D input, {}D filter)",
            input_shape.len(),
            filter_shape.len()
        ));
    }
    let (ky, kx) = (filter_shape[2], filter_shape[3]);
    let (eff_ky, eff_kx) = ((ky - 1) * dilations[0] + 1, (kx - 1) * dilations[1] + 1);
    let mut conv_ty = rw.ctx.value(input).ty.clone();
    conv_ty.shape = crate::vpux::ir::types::Shape(vec![
        input_shape[0],
        filter_shape[0],
        (input_shape[2] + pads_begin[0] + pads_end[0] - eff_ky).div_euclid(strides[0]) + 1,
        (input_shape[3] + pads_begin[1] + pads_end[1] - eff_kx).div_euclid(strides[1]) + 1,
    ]);
    let conv = rw.create_before(
        anchor,
        OpName::new("IE", "GroupConvolution"),
        vec![input, filter],
        vec![conv_ty],
    );
    rw.ctx.op_mut(conv).loc = Some(loc.to_string());
    for (k, v) in [
        ("strides", Attribute::IntArray(strides)),
        ("pads_begin", Attribute::IntArray(pads_begin)),
        ("pads_end", Attribute::IntArray(pads_end)),
        ("dilations", Attribute::IntArray(dilations)),
        (
            "groups",
            Attribute::Int {
                value: groups,
                width: 64,
            },
        ),
    ] {
        rw.ctx.set_attr(conv, k, v);
    }
    Ok(rw.ctx.op(conv).results[0])
}

/// GroupTransposedConvConverter (:91-193).
struct GroupTransposedConvConverter {
    enable_sep_transposed_conv: bool,
    max_kernel_size: i64,
}

impl RewritePattern for GroupTransposedConvConverter {
    fn name(&self) -> &'static str {
        "ConvertGroupTransposedConvToGroupConvPass::GroupTransposedConvConverter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_grouptransposedconv_to_groupconv.cpp:91-193"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(GROUP_TRANSPOSED_CONVOLUTION())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != GROUP_TRANSPOSED_CONVOLUTION() {
            return Ok(false);
        }
        // (:63-66) — the SEPtrs decline + the canConvert gate
        if !should_convert_group_transposed_conv_to_group_conv(
            rw.ctx,
            op,
            self.enable_sep_transposed_conv,
            self.max_kernel_size,
        ) {
            return Ok(false);
        }
        // (:68-71) — the owned snapshots
        let od = rw.ctx.op(op);
        let operands = od.operands.clone();
        if operands.len() < 2 {
            return Err(format!(
                "GroupTransposedConvolution with {} operands",
                operands.len()
            ));
        }
        let (input, filter) = (operands[0], operands[1]);
        let feature_shape = rw.ctx.value(input).ty.shape.raw().to_vec();
        if feature_shape.len() != 4 {
            return Ok(false);
        }
        let output_shape = rw
            .ctx
            .value(rw.ctx.op(op).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        if output_shape.len() != 4 {
            return Ok(false);
        }
        let filter_ty = rw.ctx.value(filter).ty.clone();
        let mut orig_filter_shape = filter_ty.shape.raw().to_vec();
        if orig_filter_shape.len() != 5 {
            return Ok(false);
        }
        // (:100-101) — the filter's defining op (matchFailed when null)
        let Some(dw_conv_filter) = rw.ctx.defining_op(filter) else {
            return Ok(false);
        };
        // (:104-106) — the 5D -> 4D reshape shape: C_OUT *= groups,
        // the group dim erased
        let groups = orig_filter_shape[GROUPS_DIM];
        orig_filter_shape[C_OUT_DIM] *= groups;
        orig_filter_shape.remove(0);
        let filter4d_shape = orig_filter_shape.clone();
        // (:112-120) — the attrs
        let post_op = rw.ctx.get_attr(op, "post_op").cloned();
        let clamp = rw.ctx.get_attr(op, "clamp").cloned();
        let output_channels = rw.ctx.get_attr(op, "output_padding").cloned();
        let input_channels = rw.ctx.get_attr(op, "input_padding").cloned();
        let dilations = int_array(rw.ctx, op, "dilations")?;
        let strides_vector = int_array(rw.ctx, op, "strides")?;
        let pads_begin_vec = int_array(rw.ctx, op, "pads_begin")?;
        let pads_end_vec = int_array(rw.ctx, op, "pads_end")?;
        let mut pads_output = int_array(rw.ctx, op, "spatial_output_padding")?;
        // (:121-127) — the direct-depthwise predicate
        let (input_c, output_c) = (feature_shape[1], output_shape[1]);
        let is_stride1 = strides_vector[0] == 1 && strides_vector[1] == 1;
        let is_dilated = dilations[0] > 1 || dilations[1] > 1;
        let is_depthwise = groups == input_c && groups == output_c;
        let no_output_padding = pads_output[0] == 0 && pads_output[1] == 0;
        let use_direct_depthwise_path = is_stride1
            && is_dilated
            && is_depthwise
            && no_output_padding
            && output_shape_operand(rw.ctx, op).is_none();
        // (:128-160) — the direct path: the equivalent-padding
        // GroupConv over the ExpandDilated filter (E#222712)
        if use_direct_depthwise_path {
            let (dil_y, dil_x) = (dilations[0], dilations[1]);
            let (ky, kx) = (filter4d_shape[2], filter4d_shape[3]);
            let eff_ky_minus1 = (ky - 1) * dil_y;
            let eff_kx_minus1 = (kx - 1) * dil_x;
            let new_pad_top = eff_ky_minus1 - pads_begin_vec[0];
            let new_pad_left = eff_kx_minus1 - pads_begin_vec[1];
            let new_pad_bottom = eff_ky_minus1 - pads_end_vec[0];
            let new_pad_right = eff_kx_minus1 - pads_end_vec[1];
            if new_pad_top >= 0 && new_pad_left >= 0 && new_pad_bottom >= 0 && new_pad_right >= 0 {
                // (:146-148) — the 4D reshape over the filter's
                // defining op (a const filter folds into the
                // #const.Reshape transform)
                let reshape_loc = take_op_loc(rw.ctx, op, "reshape_filter");
                let reshaped4d_filter = create_or_fold_reshape(
                    rw.ctx,
                    crate::vpux::ir::InsertPos::Before(op),
                    &reshape_loc,
                    rw.ctx.op(dw_conv_filter).results[0],
                    filter4d_shape.clone(),
                );
                // (:150-154) — the explicit expansion
                let expanded_filter = create_expand_dilated(
                    rw,
                    op,
                    &take_op_loc(rw.ctx, op, "expand_dilated_filter"),
                    reshaped4d_filter,
                    &dilations,
                );
                // (:155-160) — the GroupConv at [1,1] dilations
                let direct_result = create_group_convolution(
                    rw,
                    op,
                    &rw.ctx.op(op).loc.clone().unwrap_or_default(),
                    input,
                    expanded_filter,
                    groups,
                    vec![1, 1],
                    vec![new_pad_top, new_pad_left],
                    vec![new_pad_bottom, new_pad_right],
                    vec![1, 1],
                )?;
                let conv_op = rw.ctx.defining_op(direct_result).unwrap();
                if let Some(a) = post_op {
                    rw.ctx.set_attr(conv_op, "post_op", a);
                }
                if let Some(a) = clamp {
                    rw.ctx.set_attr(conv_op, "clamp", a);
                }
                if let Some(a) = output_channels {
                    rw.ctx.set_attr(conv_op, "output_padding", a);
                }
                if let Some(a) = input_channels {
                    rw.ctx.set_attr(conv_op, "input_padding", a);
                }
                rw.replace_op(op, &[direct_result]);
                return Ok(true);
            }
            // (:141-143) — a negative equivalent pad falls back to the
            // generic path
        }
        // (:162-166) — the generic path's upsampling (the GROUP form)
        let mut padding_output = create_upsampling(
            rw,
            op,
            &take_op_loc(rw.ctx, op, "upscale_in"),
            true,
            &mut pads_output,
            |ctx, op| Ok(ctx.value(ctx.op(op).operands[1]).ty.shape.raw().to_vec()),
            false,
        )?;
        // (:167-172) — the output-padding recovery (createPadding) —
        // DEAD in the reference's own form (createUpsampling absorbs
        // the output padding into the upsample pads and zeroes the
        // entries); transcribed 1:1
        // (transposed_convolution_utils.cpp:26-51)
        // (:174-175) — the 4D filter reshape
        let reshape_loc = take_op_loc(rw.ctx, op, "reshape_filter");
        let reshaped4d_filter = create_or_fold_reshape(
            rw.ctx,
            crate::vpux::ir::InsertPos::Before(op),
            &reshape_loc,
            rw.ctx.op(dw_conv_filter).results[0],
            filter4d_shape.clone(),
        );
        // (:177-180) — the GroupConv: stride-1, zero pads, the ORIG
        // dilations, the groups
        let result = create_group_convolution(
            rw,
            op,
            &rw.ctx.op(op).loc.clone().unwrap_or_default(),
            padding_output,
            reshaped4d_filter,
            groups,
            vec![1, 1],
            vec![0, 0],
            vec![0, 0],
            dilations.clone(),
        )?;
        let conv_op = rw.ctx.defining_op(result).unwrap();
        if let Some(a) = post_op {
            rw.ctx.set_attr(conv_op, "post_op", a);
        }
        if let Some(a) = clamp {
            rw.ctx.set_attr(conv_op, "clamp", a);
        }
        if let Some(a) = output_channels {
            rw.ctx.set_attr(conv_op, "output_padding", a);
        }
        if let Some(a) = input_channels {
            rw.ctx.set_attr(conv_op, "input_padding", a);
        }
        // (:182-184)
        rw.replace_op(op, &[result]);
        Ok(true)
    }
}

/// ConvertGroupTransposedConvToGroupConvPass (:166-215).
pub struct ConvertGroupTransposedConvToGroupConvPass;

impl Pass for ConvertGroupTransposedConvToGroupConvPass {
    fn name(&self) -> &'static str {
        "IE.convert-group-transposed-conv-to-groupconv"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_grouptransposedconv_to_groupconv.cpp:166-219 + pipelines.cpp:389"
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

    fn ret(ctx: &mut IrContext, value: ValueId, body: BlockId) {
        let mut b = OpBuilder::new(ctx);
        b.create(OpName::new("func", "return"), vec![value], vec![], body);
    }

    /// @ConvertGroupTransposedConvToGroupConv — the generic path: the
    /// upsampling pad window, the const filter's folded 4D reshape,
    /// the stride-1 GroupConv.
    #[test]
    fn test_generic_path_const_filter() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let input = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 64, 64, 64], ElemType::F16),
            body,
        );
        let filters = build_val(
            &mut ctx,
            OpName::new("const", "Declare"),
            vec![],
            ty(vec![64, 1, 1, 4, 4], ElemType::F16),
            body,
        );
        let op = gtconv(
            &mut ctx,
            input,
            filters,
            ty(vec![1, 64, 130, 130], ElemType::F16),
            body,
        );
        let out = ctx.op(op).results[0];
        ret(&mut ctx, out, body);
        ConvertGroupTransposedConvToGroupConvPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();

        let ops = ctx.walk_block(body);
        assert!(!ops
            .iter()
            .any(|&o| ctx.op(o).name == GROUP_TRANSPOSED_CONVOLUTION()));
        let ups: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "Upsampling"))
            .collect();
        assert_eq!(ups.len(), 1);
        assert_eq!(
            ctx.get_attr(ups[0], "pad"),
            Some(&Attribute::Opaque(
                "#IE.UpsamplingPad<pads_channel = [0, 0], pads_height = [3, 3], pads_width = [3, 3]>"
                    .into()
            ))
        );
        assert_eq!(
            ctx.value(ctx.op(ups[0]).results[0]).ty.shape.raw(),
            &[1, 64, 133, 133]
        );
        // the const filter folded the 4D reshape
        let convs: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "GroupConvolution"))
            .collect();
        assert_eq!(convs.len(), 1);
        let conv_filter = ctx.op(convs[0]).operands[1];
        assert_eq!(
            ctx.value(conv_filter).ty.shape.raw(),
            &[64, 1, 4, 4],
            "the folded 4D const"
        );
        assert_eq!(
            ctx.get_attr(convs[0], "groups").and_then(|a| a.as_int()),
            Some(64)
        );
        assert_eq!(
            ctx.get_attr(convs[0], "strides")
                .and_then(|a| a.as_int_array()),
            Some(vec![1, 1].as_slice())
        );
        assert_eq!(
            ctx.value(ctx.op(convs[0]).results[0]).ty.shape.raw(),
            &[1, 64, 130, 130]
        );
        // no residual Reshape op (the const fold)
        assert!(!ops
            .iter()
            .any(|&o| ctx.op(o).name == OpName::new("IE", "Reshape")));
    }

    /// @ConvertGroupTransposedConvToGroupConvWithMultiplyAsFilter — a
    /// non-const filter keeps the IE.Reshape op.
    #[test]
    fn test_generic_path_non_const_filter() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let input = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 64, 64, 64], ElemType::F16),
            body,
        );
        let filters = build_val(
            &mut ctx,
            OpName::new("IE", "Multiply"),
            vec![],
            ty(vec![64, 1, 1, 4, 4], ElemType::F16),
            body,
        );
        let op = gtconv(
            &mut ctx,
            input,
            filters,
            ty(vec![1, 64, 130, 130], ElemType::F16),
            body,
        );
        ctx.op_mut(op).loc = Some("GTC1".into());
        let out = ctx.op(op).results[0];
        ret(&mut ctx, out, body);
        ConvertGroupTransposedConvToGroupConvPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let reshapes: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "Reshape"))
            .collect();
        assert_eq!(reshapes.len(), 1);
        assert!(ctx
            .op(reshapes[0])
            .loc
            .clone()
            .unwrap_or_default()
            .ends_with(".reshape_filter"));
        let convs: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "GroupConvolution"))
            .collect();
        assert_eq!(convs.len(), 1);
        assert_eq!(ctx.op(convs[0]).operands[1], ctx.op(reshapes[0]).results[0]);
    }

    /// @ConvertDilatedGroupTransposedConvToGroupConv — the DIRECT
    /// depthwise path (E#222712): ExpandDilated + the
    /// equivalent-padding GroupConv, no upsampling.
    #[test]
    fn test_direct_depthwise_path() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let input = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 64, 3, 3], ElemType::F16),
            body,
        );
        let filters = build_val(
            &mut ctx,
            OpName::new("const", "Declare"),
            vec![],
            ty(vec![64, 1, 1, 2, 2], ElemType::F16),
            body,
        );
        let op = gtconv(
            &mut ctx,
            input,
            filters,
            ty(vec![1, 64, 5, 5], ElemType::F16),
            body,
        );
        ctx.set_attr(op, "dilations", Attribute::IntArray(vec![2, 2]));
        ctx.set_attr(op, "strides", Attribute::IntArray(vec![1, 1]));
        ctx.op_mut(op).loc = Some("GTC2".into());
        let out = ctx.op(op).results[0];
        ret(&mut ctx, out, body);
        ConvertGroupTransposedConvToGroupConvPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();

        let ops = ctx.walk_block(body);
        // no upsampling on the direct path
        assert!(!ops
            .iter()
            .any(|&o| ctx.op(o).name == OpName::new("IE", "Upsampling")));
        let expands: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "ExpandDilated"))
            .collect();
        assert_eq!(expands.len(), 1);
        assert!(ctx
            .op(expands[0])
            .loc
            .clone()
            .unwrap_or_default()
            .ends_with(".expand_dilated_filter"));
        assert_eq!(
            ctx.get_attr(expands[0], "dilations")
                .and_then(|a| a.as_int_array()),
            Some(vec![2, 2].as_slice())
        );
        assert_eq!(
            ctx.value(ctx.op(expands[0]).results[0]).ty.shape.raw(),
            &[64, 1, 3, 3]
        );
        let convs: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "GroupConvolution"))
            .collect();
        assert_eq!(convs.len(), 1);
        // the conv: the ORIG input directly, dilations [1,1], the
        // equivalent pads [2,2]
        assert_eq!(ctx.op(convs[0]).operands[0], input);
        assert_eq!(
            ctx.get_attr(convs[0], "dilations")
                .and_then(|a| a.as_int_array()),
            Some(vec![1, 1].as_slice())
        );
        assert_eq!(
            ctx.get_attr(convs[0], "pads_begin")
                .and_then(|a| a.as_int_array()),
            Some(vec![2, 2].as_slice())
        );
        assert_eq!(
            ctx.get_attr(convs[0], "pads_end")
                .and_then(|a| a.as_int_array()),
            Some(vec![2, 2].as_slice())
        );
        assert_eq!(
            ctx.value(ctx.op(convs[0]).results[0]).ty.shape.raw(),
            &[1, 64, 5, 5]
        );
    }

    /// The SEPtrs decline: with the option on and the SE model's claim
    /// (the const 5D filter, the 4x4 kernel), the op stays.
    #[test]
    fn test_sep_decline() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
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
            ty(vec![1, 64, 64, 64], ElemType::F16),
            body,
        );
        let filters = build_val(
            &mut ctx,
            OpName::new("const", "Declare"),
            vec![],
            ty(vec![64, 1, 1, 4, 4], ElemType::F16),
            body,
        );
        let op = gtconv(
            &mut ctx,
            input,
            filters,
            ty(vec![1, 64, 130, 130], ElemType::F16),
            body,
        );
        let out = ctx.op(op).results[0];
        ret(&mut ctx, out, body);
        ConvertGroupTransposedConvToGroupConvPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert!(ctx.walk_block(body).iter().any(|&o| o == op));
    }

    /// The negative-equivalent-pad fallback: the direct path declines
    /// (a pad beyond the effective kernel) and the generic path takes
    /// over.
    #[test]
    fn test_direct_path_negative_pad_fallback() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let input = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 64, 3, 3], ElemType::F16),
            body,
        );
        let filters = build_val(
            &mut ctx,
            OpName::new("const", "Declare"),
            vec![],
            ty(vec![64, 1, 1, 2, 2], ElemType::F16),
            body,
        );
        let op = gtconv(
            &mut ctx,
            input,
            filters,
            ty(vec![1, 64, 5, 5], ElemType::F16),
            body,
        );
        // pads [3,3] > (K-1)*dil = 2: the equivalent pads go negative
        ctx.set_attr(op, "dilations", Attribute::IntArray(vec![2, 2]));
        ctx.set_attr(op, "strides", Attribute::IntArray(vec![1, 1]));
        ctx.set_attr(op, "pads_begin", Attribute::IntArray(vec![3, 3]));
        ctx.set_attr(op, "pads_end", Attribute::IntArray(vec![3, 3]));
        let out = ctx.op(op).results[0];
        ret(&mut ctx, out, body);
        // the generic path errors on the negative upsample pads — the
        // reference's errorAt arm
        let err = ConvertGroupTransposedConvToGroupConvPass
            .run(&mut ctx, &PassContext::default())
            .unwrap_err();
        assert!(err.message.contains("negative paddings"), "{err:?}");
    }
}
