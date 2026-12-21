//! `IE::createConvertUpsamplingToStridedConcatPass` — dialect/IE/
//! transforms/passes/convert_upsampling_to_strided_concat.cpp (225 l),
//! 1:1 — the third member of the AdjustForVU resize family.
//!
//! The pipeline position: the 12th member of
//! `buildAdjustForVPUpipeline` (dialect/IE/transforms/pipelines.cpp
//! :394) — after ConvertGroupConvToConv (:393), before
//! ConvertNegativePadToSlice (:395).
//!
//! UpsamplingOpConverter (:107-203): an IE.Upsampling whose pad form
//! is not the DMA-able `padL == 0 && padR == factor-1` layout
//! (:30-58) unwraps into the per-axis strided concat + zero consts —
//! [input, zeros x (factor-1)] concatenated at offset 1 / stride
//! factor (:65-81) — the oversampled window sliced back
//! (`slice_in`, :166-172) and the residual pads recovered by a
//! CONSTANT IE.Pad (:180-190). The DMA-able form keeps the op,
//! re-stamping its pads to the factor-1 right layout (:173-178). The
//! axis order: upsampling_factor is [width, height, channel]; the
//! per-axis vectors are [N, C, H, W] (:128-133).
//!
//! The lit coverage: the reference tree carries the pass under the
//! platform-variant name convert_upsampling_to_strided_concat_37XX
//! .mlir (REQUIRES: platform-NPU3720) — the pass itself reads no
//! platform/config state (no getArch/getNPUConstraints/executor
//! surface), so the family runs it under the substrate's NPU4000 pin
//! unchanged.
//!
//! The driver (:207-214): mlir::walkAndApplyPatterns — the substrate's
//! drivers::walk_and_apply_patterns.
//!
//! The substrate form of the attrs (data_movement.td:853-872
//! IE_UpsamplingOp): `upsampling_factor` IntArray, `pad` the
//! #IE.UpsamplingPad<...> struct print verbatim (parsed here), and
//! the Pad creation carries its own .td storage keys
//! (data_movement.td:415-441 IE_PadOp).

use crate::vpux::dialect::ie::take_op_loc;
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{NdType, Shape};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::convert_nearest_to_broadcast_or_strided_concat as nearest;
use crate::vpux::passes::drivers::walk_and_apply_patterns;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const UPSAMPLING: fn() -> OpName = || OpName::new("IE", "Upsampling");

/// The `pad` attr's per-axis pairs: pads_channel / pads_height /
/// pads_width, each [begin, end] (attributes.td IE_UpsamplingPad's
/// struct(params) body).
fn parse_upsampling_pad(ctx: &IrContext, op: OpId) -> Option<([[i64; 2]; 3], String)> {
    let raw = match ctx.get_attr(op, "pad") {
        Some(Attribute::Opaque(t)) => t.clone(),
        _ => return None,
    };
    let body = raw
        .trim()
        .strip_prefix("#IE.UpsamplingPad<")?
        .strip_suffix('>')?;
    let mut out = [[0i64; 2]; 3];
    for part in nearest::split_depth0_commas(body) {
        let Some((k, v)) = part.split_once('=') else {
            continue;
        };
        let v = v.trim();
        let inner = v.strip_prefix('[')?.strip_suffix(']')?;
        let mut pair = [0i64; 2];
        for (i, e) in inner.split(',').enumerate() {
            *pair.get_mut(i)? = e.trim().parse::<i64>().ok()?;
        }
        match k.trim() {
            "pads_channel" => out[0] = pair,
            "pads_height" => out[1] = pair,
            "pads_width" => out[2] = pair,
            _ => {}
        }
    }
    Some((out, raw))
}

/// shouldConvertUpsamplingOp (:30-58): the DMA-able form — zero left
/// pads and the factor-1 right pads on all three axes — declines.
fn should_convert_upsampling_op(
    pad: &[[i64; 2]; 3],
    upsampling_factor: &[i64],
    input_rank: usize,
) -> bool {
    // (:37-43) — 4D input, 3-element pads and factors
    if input_rank != 4 || pad.len() != 3 || upsampling_factor.len() != 3 {
        return false;
    }
    let pad_l: Vec<i64> = pad.iter().map(|p| p[0]).collect();
    let pad_r: Vec<i64> = pad.iter().map(|p| p[1]).collect();
    // (:54-58) — padR == factor - 1 per axis (the factor vector is
    // [width, height, channel] against the pads' [channel, height,
    // width] order)
    let sum_pad_l: i64 = pad_l.iter().sum();
    let has_expected_right_padding = 1 == upsampling_factor[0] - pad_r[2]
        && 1 == upsampling_factor[1] - pad_r[1]
        && 1 == upsampling_factor[2] - pad_r[0];
    !(sum_pad_l == 0 && has_expected_right_padding)
}

/// Const::createZerosConst (const/utils/utils.cpp): the zero splat at
/// the given type.
fn create_zeros_const(rw: &mut PatternRewriter, anchor: OpId, loc: &str, ty: &NdType) -> ValueId {
    let op = rw.create_before(
        anchor,
        OpName::new("const", "Declare"),
        vec![],
        vec![ty.clone()],
    );
    rw.ctx.op_mut(op).loc = Some(loc.to_string());
    let bytes =
        crate::vpux::lit::mlir::f64_to_elem_bytes(0.0, ty.elem_type).unwrap_or_else(|| vec![0]);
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

/// getConcatResult (:65-81): the [input, zeros x (factor-1)]
/// strided concat.
fn get_concat_result(
    rw: &mut PatternRewriter,
    anchor: OpId,
    axis: usize,
    factor: i64,
    input: ValueId,
    orig_op: OpId,
) -> Result<ValueId, String> {
    let const_shape = rw.ctx.value(input).ty.shape.raw().to_vec();
    let mut zero_ty = rw.ctx.value(input).ty.clone();
    zero_ty.shape = Shape(const_shape);
    let const_zeros = create_zeros_const(
        rw,
        anchor,
        &rw.ctx.op(orig_op).loc.clone().unwrap_or_default(),
        &zero_ty,
    );
    let mut concat_inputs = vec![input];
    for _ in 0..factor - 1 {
        concat_inputs.push(const_zeros);
    }
    nearest::create_concat(
        rw,
        anchor,
        &take_op_loc(rw.ctx, orig_op, &format!("concat_cst_d{axis}")),
        concat_inputs,
        axis,
        1,
        factor,
    )
}

struct UpsamplingOpConverter;

impl RewritePattern for UpsamplingOpConverter {
    fn name(&self) -> &'static str {
        "ConvertUpsamplingToStridedConcatPass::UpsamplingOpConverter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_upsampling_to_strided_concat.cpp:107-203"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(UPSAMPLING())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != UPSAMPLING() {
            return Ok(false);
        }
        // the owned snapshots (the rewriter mutates below)
        let input = rw.ctx.op(op).operands[0];
        let input_shape = rw.ctx.value(input).ty.shape.raw().to_vec();
        let input_ty = rw.ctx.value(input).ty.clone();
        let Some(upsampling_factor_tmp) = rw
            .ctx
            .get_attr(op, "upsampling_factor")
            .and_then(|a| a.as_int_array().map(|v| v.to_vec()))
        else {
            return Ok(false);
        };
        let Some((pad, _)) = parse_upsampling_pad(rw.ctx, op) else {
            return Ok(false);
        };
        // (:101-103)
        if !should_convert_upsampling_op(&pad, &upsampling_factor_tmp, input_shape.len()) {
            return Ok(false);
        }
        // (:128-133) — the per-axis vectors: factor [N, C, H, W] from
        // the [width, height, channel] attr; pads likewise
        let upsampling_factor_vector: Vec<i64> = vec![
            1,
            upsampling_factor_tmp[2],
            upsampling_factor_tmp[1],
            upsampling_factor_tmp[0],
        ];
        let mut pading_l_att: Vec<i64> = vec![0, pad[0][0], pad[1][0], pad[2][0]];
        let mut pading_r_att: Vec<i64> = vec![0, pad[0][1], pad[1][1], pad[2][1]];
        let mut convert_now = upsampling_factor_tmp[2] != 1;
        let mut need_slicing = false;
        let mut slice_shape = input_shape.clone();
        // (:141-160) — the DMA window arithmetic per upscaled axis
        let mut calculate_padding_end = |ch: usize, factor: i64| {
            let delta = factor - 1;
            if pading_r_att[ch] < delta {
                convert_now = true;
                need_slicing = true;
                slice_shape[ch] = slice_shape[ch] * factor - (delta - pading_r_att[ch]);
                pading_r_att[ch] = 0;
            } else {
                pading_r_att[ch] -= delta;
                slice_shape[ch] *= factor;
            }
        };
        for (i, &f) in upsampling_factor_vector.iter().enumerate() {
            if f > 1 {
                calculate_padding_end(i, f);
            }
        }
        let mut upsampling_result = input;
        if convert_now {
            // (:162-165) — the strided-concat core (the size-1 axes
            // leave the concat to the pads)
            for (i, &f) in upsampling_factor_vector.iter().enumerate() {
                if f > 1 && input_shape[i] > 1 {
                    upsampling_result = get_concat_result(rw, op, i, f, upsampling_result, op)?;
                }
            }
            // (:166-172) — the oversampled window slice
            if need_slicing && slice_shape != input_shape {
                upsampling_result = nearest::create_slice(
                    rw,
                    op,
                    &take_op_loc(rw.ctx, op, "slice_in"),
                    upsampling_result,
                    &[0, 0, 0, 0],
                    &slice_shape,
                );
            }
        } else {
            // (:173-178) — the DMA-able re-stamp: pads become the
            // factor-1 right layout
            let pad_text = format!(
                "#IE.UpsamplingPad<pads_channel = [0, {}], pads_height = [0, {}], pads_width = [0, {}]>",
                upsampling_factor_tmp[2] - 1,
                upsampling_factor_tmp[1] - 1,
                upsampling_factor_tmp[0] - 1
            );
            let mut out_shape = input_shape.clone();
            for i in 0..4 {
                if upsampling_factor_vector[i] > 1 {
                    out_shape[i] = input_shape[i] * upsampling_factor_vector[i]
                        - (upsampling_factor_vector[i] - 1)
                        + pading_l_att[i]
                        + pading_r_att[i];
                }
            }
            let mut out_ty = input_ty;
            out_ty.shape = Shape(out_shape);
            let new_upsample =
                rw.create_before(op, UPSAMPLING(), vec![upsampling_result], vec![out_ty]);
            rw.ctx.op_mut(new_upsample).loc = rw.ctx.op(op).loc.clone();
            rw.ctx
                .set_attr(new_upsample, "pad", Attribute::Opaque(pad_text));
            rw.ctx.set_attr(
                new_upsample,
                "upsampling_factor",
                Attribute::IntArray(upsampling_factor_tmp.clone()),
            );
            for key in ["output_padding", "input_padding"] {
                if let Some(a) = rw.ctx.get_attr(op, key).cloned() {
                    rw.ctx.set_attr(new_upsample, key, a);
                }
            }
            upsampling_result = rw.ctx.op(new_upsample).results[0];
        }
        // (:180-190) — the residual pads
        let is_zero = |v: &Vec<i64>| v.iter().all(|&x| x == 0);
        if !is_zero(&pading_l_att) || !is_zero(&pading_r_att) {
            let mut pad_ty = rw.ctx.value(upsampling_result).ty.clone();
            let mut padded_shape = pad_ty.shape.raw().to_vec();
            for i in 0..padded_shape.len() {
                padded_shape[i] += pading_l_att[i] + pading_r_att[i];
            }
            pad_ty.shape = Shape(padded_shape);
            let pad_op = rw.create_before(
                op,
                OpName::new("IE", "Pad"),
                vec![upsampling_result],
                vec![pad_ty],
            );
            rw.ctx.op_mut(pad_op).loc = Some(take_op_loc(rw.ctx, op, "pad_out"));
            rw.ctx.set_attr(
                pad_op,
                "mode",
                Attribute::Opaque("#IE.pad_mode<CONSTANT>".into()),
            );
            rw.ctx.set_attr(
                pad_op,
                "pad_value_attr",
                Attribute::Opaque("0.000000e+00 : f64".into()),
            );
            rw.ctx
                .set_attr(pad_op, "pads_begin_attr", Attribute::IntArray(pading_l_att));
            rw.ctx
                .set_attr(pad_op, "pads_end_attr", Attribute::IntArray(pading_r_att));
            for key in ["output_padding", "input_padding"] {
                if let Some(a) = rw.ctx.get_attr(op, key).cloned() {
                    rw.ctx.set_attr(pad_op, key, a);
                }
            }
            upsampling_result = rw.ctx.op(pad_op).results[0];
        }
        // (:192)
        rw.replace_op(op, &[upsampling_result]);
        Ok(true)
    }
}

pub struct ConvertUpsamplingToStridedConcatPass;

impl Pass for ConvertUpsamplingToStridedConcatPass {
    fn name(&self) -> &'static str {
        "IE.convert-upsampling-to-strided-concat"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_upsampling_to_strided_concat.cpp:84-225 + pipelines.cpp:394"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(UpsamplingOpConverter));
            // (:212-213) — walkAndApplyPatterns (the walk driver)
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

    fn arg(ctx: &mut IrContext, t: NdType, body: BlockId) -> ValueId {
        let mut b = OpBuilder::new(ctx);
        let src = b.create(OpName::new("IE", "Identity"), vec![], vec![t], body);
        ctx.op(src).results[0]
    }

    fn ret(ctx: &mut IrContext, value: ValueId, body: BlockId) -> OpId {
        let mut b = OpBuilder::new(ctx);
        b.create(OpName::new("func", "return"), vec![value], vec![], body)
    }

    fn upsampling(
        ctx: &mut IrContext,
        in_v: ValueId,
        out_t: NdType,
        factor: Vec<i64>,
        pads: &str,
        body: BlockId,
    ) -> OpId {
        let mut b = OpBuilder::new(ctx);
        let op = b.create(UPSAMPLING(), vec![in_v], vec![out_t], body);
        ctx.set_attr(op, "pad", Attribute::Opaque(pads.into()));
        ctx.set_attr(op, "upsampling_factor", Attribute::IntArray(factor));
        ctx.op_mut(op).loc = Some("loc".into());
        op
    }

    fn per_axis(op: &IrContext, o: OpId) -> Option<String> {
        match op.get_attr(o, "per_axis") {
            Some(Attribute::Int { value, .. }) => Some(format!("#IE.Concat<axis = {value} : i64>")),
            Some(Attribute::Opaque(s)) => Some(s.clone()),
            _ => None,
        }
    }

    /// The W-axis lit shape: the [input, zeros] stride-2 concat, the
    /// oversample slice back to the output, no residual pad.
    #[test]
    fn test_w_axis_strided_concat() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let in_v = arg(&mut ctx, ty(vec![1, 1, 2, 2], ElemType::F16), body);
        let op = upsampling(
            &mut ctx,
            in_v,
            ty(vec![1, 1, 2, 3], ElemType::F16),
            vec![2, 1, 1],
            "#IE.UpsamplingPad<pads_channel = [0, 0], pads_height = [0, 0], pads_width = [0, 0]>",
            body,
        );
        let op_result = ctx.op(op).results[0];
        ret(&mut ctx, op_result, body);
        let mut pass = ConvertUpsamplingToStridedConcatPass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();

        let ops = ctx.walk_block(body);
        assert!(ops.iter().all(|&o| ctx.op(o).name != UPSAMPLING()));
        let consts: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == OpName::new("const", "Declare"))
            .collect();
        assert_eq!(consts.len(), 1);
        assert_eq!(
            ctx.value(ctx.op(consts[0]).results[0]).ty.shape.raw(),
            &[1, 1, 2, 2]
        );
        let concat = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name == OpName::new("IE", "Concat"))
            .unwrap();
        assert_eq!(
            per_axis(&ctx, concat),
            Some("#IE.Concat<axis = 3 : i64, offset = 1 : i64, stride = 2 : i64>".into())
        );
        assert_eq!(
            ctx.op(concat).operands,
            vec![in_v, ctx.op(consts[0]).results[0]]
        );
        assert_eq!(
            ctx.value(ctx.op(concat).results[0]).ty.shape.raw(),
            &[1, 1, 2, 4]
        );
        // the slice back to the output shape
        let slice = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name == OpName::new("IE", "Slice"))
            .unwrap();
        assert_eq!(
            ctx.get_attr(slice, "static_sizes")
                .and_then(|a| a.as_int_array()),
            Some(&[1i64, 1, 2, 3][..])
        );
        assert_eq!(ctx.op(slice).loc.as_deref(), Some("loc.slice_in"));
        // no residual pad
        assert!(!ops
            .iter()
            .any(|&o| ctx.op(o).name == OpName::new("IE", "Pad")));
        let ret_op = ops
            .iter()
            .find(|&&o| ctx.op(o).name == OpName::new("func", "return"))
            .unwrap();
        assert_eq!(ctx.op(*ret_op).operands[0], ctx.op(slice).results[0]);
    }

    /// The HWC lit shape: three chained concats, each with its own
    /// zeros const at the RUNNING shape, the slice, no pad.
    #[test]
    fn test_hwc_chain() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let in_v = arg(&mut ctx, ty(vec![1, 2, 2, 2], ElemType::F32), body);
        let op = upsampling(
            &mut ctx,
            in_v,
            ty(vec![1, 4, 4, 4], ElemType::F32),
            vec![3, 3, 3],
            "#IE.UpsamplingPad<pads_channel = [0, 0], pads_height = [0, 0], pads_width = [0, 0]>",
            body,
        );
        let op_result = ctx.op(op).results[0];
        ret(&mut ctx, op_result, body);
        let mut pass = ConvertUpsamplingToStridedConcatPass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();

        let ops = ctx.walk_block(body);
        let concats: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "Concat"))
            .collect();
        assert_eq!(concats.len(), 3);
        // C, H, W order with per-axis stride 3
        assert_eq!(
            per_axis(&ctx, concats[0]),
            Some("#IE.Concat<axis = 1 : i64, offset = 1 : i64, stride = 3 : i64>".into())
        );
        assert_eq!(
            per_axis(&ctx, concats[1]),
            Some("#IE.Concat<axis = 2 : i64, offset = 1 : i64, stride = 3 : i64>".into())
        );
        assert_eq!(
            per_axis(&ctx, concats[2]),
            Some("#IE.Concat<axis = 3 : i64, offset = 1 : i64, stride = 3 : i64>".into())
        );
        // three operands each: the running input + 2 zeros
        for &c in &concats {
            assert_eq!(ctx.op(c).operands.len(), 3);
        }
        // the shapes: 1x6x2x2, 1x6x6x2, 1x6x6x6
        assert_eq!(
            ctx.value(ctx.op(concats[0]).results[0]).ty.shape.raw(),
            &[1, 6, 2, 2]
        );
        assert_eq!(
            ctx.value(ctx.op(concats[1]).results[0]).ty.shape.raw(),
            &[1, 6, 6, 2]
        );
        assert_eq!(
            ctx.value(ctx.op(concats[2]).results[0]).ty.shape.raw(),
            &[1, 6, 6, 6]
        );
        // the H/W concats consume the previous concat
        assert_eq!(
            ctx.op(concats[1]).operands[0],
            ctx.op(concats[0]).results[0]
        );
        assert_eq!(
            ctx.op(concats[2]).operands[0],
            ctx.op(concats[1]).results[0]
        );
        // the slice [1,4,4,4]
        let slice = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name == OpName::new("IE", "Slice"))
            .unwrap();
        assert_eq!(
            ctx.get_attr(slice, "static_sizes")
                .and_then(|a| a.as_int_array()),
            Some(&[1i64, 4, 4, 4][..])
        );
    }

    /// The PadWH lit shape: the slice to [1,1,3,3] and the residual
    /// CONSTANT pad recovering [1,1,4,4].
    #[test]
    fn test_pad_wh() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let in_v = arg(&mut ctx, ty(vec![1, 1, 2, 2], ElemType::F16), body);
        let op = upsampling(
            &mut ctx,
            in_v,
            ty(vec![1, 1, 4, 4], ElemType::F16),
            vec![2, 2, 1],
            "#IE.UpsamplingPad<pads_channel = [0, 0], pads_height = [1, 0], pads_width = [1, 0]>",
            body,
        );
        let op_result = ctx.op(op).results[0];
        ret(&mut ctx, op_result, body);
        let mut pass = ConvertUpsamplingToStridedConcatPass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();

        let ops = ctx.walk_block(body);
        let pad = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name == OpName::new("IE", "Pad"))
            .expect("the residual pad");
        assert_eq!(
            ctx.get_attr(pad, "pads_begin_attr")
                .and_then(|a| a.as_int_array()),
            Some(&[0i64, 0, 1, 1][..])
        );
        assert_eq!(
            ctx.get_attr(pad, "pads_end_attr")
                .and_then(|a| a.as_int_array()),
            Some(&[0i64, 0, 0, 0][..])
        );
        assert_eq!(
            ctx.get_attr(pad, "mode"),
            Some(&Attribute::Opaque("#IE.pad_mode<CONSTANT>".into()))
        );
        assert_eq!(
            ctx.value(ctx.op(pad).results[0]).ty.shape.raw(),
            &[1, 1, 4, 4]
        );
        // the pad's input is the slice [1,1,3,3]
        let slice = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name == OpName::new("IE", "Slice"))
            .unwrap();
        assert_eq!(
            ctx.value(ctx.op(slice).results[0]).ty.shape.raw(),
            &[1, 1, 3, 3]
        );
        assert_eq!(ctx.op(pad).operands[0], ctx.op(slice).results[0]);
    }

    /// The DMA-able form (the ConvertDMAbleUpsampling lit shape): the
    /// Upsampling survives with the factor-1 right pads and the
    /// left-pad recovered by a Pad.
    #[test]
    fn test_dmaable_restamp() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let in_v = arg(&mut ctx, ty(vec![1, 1, 2, 2], ElemType::F16), body);
        let op = upsampling(
            &mut ctx,
            in_v,
            ty(vec![1, 1, 5, 5], ElemType::F16),
            vec![2, 2, 1],
            "#IE.UpsamplingPad<pads_channel = [0, 0], pads_height = [1, 1], pads_width = [1, 1]>",
            body,
        );
        let op_result = ctx.op(op).results[0];
        ret(&mut ctx, op_result, body);
        let mut pass = ConvertUpsamplingToStridedConcatPass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();

        let ops = ctx.walk_block(body);
        // the ORIGINAL upsampling is replaced; the re-stamped one
        // survives
        let new_up = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name == UPSAMPLING())
            .expect("the re-stamped upsampling");
        assert_eq!(
            ctx.get_attr(new_up, "pad"),
            Some(&Attribute::Opaque(
                "#IE.UpsamplingPad<pads_channel = [0, 0], pads_height = [0, 1], pads_width = [0, 1]>"
                    .into()
            ))
        );
        assert_eq!(
            ctx.value(ctx.op(new_up).results[0]).ty.shape.raw(),
            &[1, 1, 4, 4]
        );
        // the left pads ride a CONSTANT pad
        let pad = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name == OpName::new("IE", "Pad"))
            .unwrap();
        assert_eq!(ctx.op(pad).operands[0], ctx.op(new_up).results[0]);
        assert_eq!(
            ctx.value(ctx.op(pad).results[0]).ty.shape.raw(),
            &[1, 1, 5, 5]
        );
    }

    /// The no-factor size-1 form (the PadNoFactor lit shape): no
    /// concat, no slice — the bare pads.
    #[test]
    fn test_no_factor_pad_only() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let in_v = arg(&mut ctx, ty(vec![1, 1, 1, 1], ElemType::F16), body);
        let op = upsampling(
            &mut ctx,
            in_v,
            ty(vec![1, 2, 2, 1], ElemType::F16),
            vec![2, 1, 1],
            "#IE.UpsamplingPad<pads_channel = [0, 1], pads_height = [1, 0], pads_width = [0, 0]>",
            body,
        );
        let op_result = ctx.op(op).results[0];
        ret(&mut ctx, op_result, body);
        let mut pass = ConvertUpsamplingToStridedConcatPass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();

        let ops = ctx.walk_block(body);
        assert!(ops.iter().all(|&o| ctx.op(o).name != UPSAMPLING()));
        assert!(
            !ops.iter()
                .any(|&o| ctx.op(o).name == OpName::new("IE", "Concat")),
            "the size-1 axis leaves no concat"
        );
        assert!(!ops
            .iter()
            .any(|&o| ctx.op(o).name == OpName::new("IE", "Slice")));
        let pad = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name == OpName::new("IE", "Pad"))
            .unwrap();
        assert_eq!(ctx.op(pad).operands[0], in_v);
        assert_eq!(
            ctx.get_attr(pad, "pads_begin_attr")
                .and_then(|a| a.as_int_array()),
            Some(&[0i64, 0, 1, 0][..])
        );
        assert_eq!(
            ctx.get_attr(pad, "pads_end_attr")
                .and_then(|a| a.as_int_array()),
            Some(&[0i64, 1, 0, 0][..])
        );
    }

    /// The decline: the DMA-able form with zero left pads keeps the
    /// op untouched.
    #[test]
    fn test_dmaable_decline() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let in_v = arg(&mut ctx, ty(vec![1, 1, 2, 2], ElemType::F16), body);
        let op = upsampling(
            &mut ctx,
            in_v,
            ty(vec![1, 1, 3, 3], ElemType::F16),
            vec![2, 1, 1],
            "#IE.UpsamplingPad<pads_channel = [0, 0], pads_height = [0, 0], pads_width = [0, 1]>",
            body,
        );
        let op_result = ctx.op(op).results[0];
        ret(&mut ctx, op_result, body);
        let mut pass = ConvertUpsamplingToStridedConcatPass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();
        assert!(ctx.walk_block(body).iter().any(|&o| o == op));
    }
}
