//! ProcessAsymmetricZeroPointsForMatmul — 1:1 from
//! `dialect/IE/transforms/passes/process_asymmetric_zero_points_for_matmul.cpp`
//! (the LowPrecision member at NPU40XX pipelines.cpp:38-40, between
//! adjust-non-zero-fake-quant and split-fake-quant).
//!
//! THE MILE-15 lm_head ±1-CLASS OWNER (dump-pinned, probe-ds15-lp): the
//! reference runs this pass on the DeepSeek graph and it is the ONLY
//! member between the {Add 196 / Multiply 84 / ReduceSum 0} state at
//! ProcessAsymmetricZeroPointsForMatmul-entry and the {Add 197 /
//! Multiply 85 / ReduceSum 1} state at SplitFakeQuant-entry (the +1
//! const rides it too). The (j.19) "the reference declines these FQs
//! (hasRangeWithoutZero)" model is REFUTED by the true-zp payloads —
//! the reference's lm_head K-SPLIT is THIS pass's product.
//!
//! A 1x1 Convolution (a matmul mapped to a conv) whose filter traces
//! back through optional AffineReshape/Transpose chains to a
//! levels-256 unsigned-u8 FQ with any zero-point != 128 gets its
//! asymmetric zp COMPENSATED OUT: the FQ's out bounds are shifted by
//! (zp - 128) * scale (making the FQ effectively symmetric zp=128) and
//! the removed contribution is re-added as a small side chain —
//! Transpose(HCNW) -> [optional AR] -> ReduceSum(C) -> Multiply(-diff)
//! -> Convert(f16) — summed into the conv output by an Add that
//! inherits the conv's post_op. Beneficial when the filter exceeds
//! LARGE_FILTER_THRESHOLD (100 MB — the lm_head vocabulary filter is
//! ~466 MB in f16) or the new-ops overhead ratio clears the
//! decomposition ratio.

use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers::collect_ops_and_apply_patterns;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::split_fake_quant::get_quantized_type;
use crate::vpux::passes::{Pass, PassContext, PassError};

const CONVOLUTION: fn() -> OpName = || OpName::new("IE", "Convolution");
const AFFINE_RESHAPE: fn() -> OpName = || OpName::new("IE", "AffineReshape");
const TRANSPOSE: fn() -> OpName = || OpName::new("IE", "Transpose");
const REDUCE_SUM: fn() -> OpName = || OpName::new("IE", "ReduceSum");
const MULTIPLY: fn() -> OpName = || OpName::new("IE", "Multiply");
const ADD: fn() -> OpName = || OpName::new("IE", "Add");
const CONVERT: fn() -> OpName = || OpName::new("IE", "Convert");
const FAKE_QUANTIZE: fn() -> OpName = || OpName::new("IE", "FakeQuantize");
const DECLARE: fn() -> OpName = || OpName::new("const", "Declare");

/// :81 — the empirical large-filter threshold (LLM vocabulary filters
/// exceed 100MB even at 0.5B params in f16).
const LARGE_FILTER_THRESHOLD_BYTES: i64 = 100 * 1024 * 1024;

fn result_of(ctx: &IrContext, op: OpId) -> ValueId {
    ctx.op(op).results[0]
}

/// IE::broadcastEltwiseShape — the NUMPY elementwise broadcast the
/// AddOp::create return-type inference carries (identical shapes are
/// the band form, the 1-or-equal dims the general NUMPY arm).
fn broadcast_eltwise_shape(a: &[i64], b: &[i64]) -> Option<Vec<i64>> {
    if a.len() != b.len() {
        return None;
    }
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            if x == y {
                Some(x)
            } else if x == 1 {
                Some(y)
            } else if y == 1 {
                Some(x)
            } else {
                None
            }
        })
        .collect()
}

/// :87-103 `checkOp` — the op defining `val` (if any) must match
/// `want` and pass `op_checker`. Three typed arms (the C++ template).
fn check_op_of(
    ctx: &IrContext,
    val: ValueId,
    want: OpName,
    op_checker: impl Fn(&IrContext, OpId) -> bool,
) -> Option<OpId> {
    let def = ctx.defining_op(val)?;
    if ctx.op(def).name != want {
        return None;
    }
    if !op_checker(ctx, def) {
        return None;
    }
    Some(def)
}

fn check_op_fq(
    ctx: &IrContext,
    val: ValueId,
    checker: impl Fn(&IrContext, OpId) -> bool,
) -> Option<OpId> {
    check_op_of(ctx, val, FAKE_QUANTIZE(), checker)
}

fn check_op_ar(
    ctx: &IrContext,
    val: ValueId,
    checker: impl Fn(&IrContext, OpId) -> bool,
) -> Option<OpId> {
    check_op_of(ctx, val, AFFINE_RESHAPE(), checker)
}

fn check_op_transpose(
    ctx: &IrContext,
    val: ValueId,
    checker: impl Fn(&IrContext, OpId) -> bool,
) -> Option<OpId> {
    check_op_of(ctx, val, TRANSPOSE(), checker)
}

/// :105-108 `getConvWeights` — the filter operand (operand 1).
fn conv_filter(ctx: &IrContext, conv: OpId) -> ValueId {
    ctx.op(conv).operands[1]
}

/// :110-124 `checkReshapeToNxCx1x1` — a rank-4 AR whose output is
/// {H, W, 1, 1} or {C, W, 1, 1} of its rank-4 input. NOTE: the
/// reference composes the weights' 4D reshape into the const transform
/// chain (the IE import's [1,N,1,K] MatMul weight form — e.g. the
/// lm_head const `tensor<151936x1536xui8>, [#const.Reshape<[1, 151936,
/// 1, 1536]>, #const.CastElemType<f16>]`), so its FQ outputs are rank
/// 4; OUR substrate carries the same weights at rank 2 and the fc-to-
/// conv AR lifts [N,K] -> [N,K,1,1] — the {C,W}-arm's rank-2
/// equivalent is accepted alongside the faithful rank-4 form.
fn check_reshape_to_nxcx1x1(ctx: &IrContext, ar: OpId) -> bool {
    let in_ty = ctx.value(ctx.op(ar).operands[0]).ty.clone();
    let out_ty = ctx.value(result_of(ctx, ar)).ty.clone();
    if out_ty.shape.rank() != 4 {
        return false;
    }
    if in_ty.shape.rank() == 4 {
        let (_n, c, h, w) = (
            in_ty.shape.raw()[0],
            in_ty.shape.raw()[1],
            in_ty.shape.raw()[2],
            in_ty.shape.raw()[3],
        );
        let out = out_ty.shape.raw();
        return out == [h, w, 1, 1] || out == [c, w, 1, 1];
    }
    if in_ty.shape.rank() == 2 {
        // the substrate's rank-2 equivalent: [N, K] -> [N, K, 1, 1]
        // (the {C, W, 1, 1} arm with the leading 1 dropped)
        let out = out_ty.shape.raw();
        return out == [in_ty.shape.raw()[0], in_ty.shape.raw()[1], 1, 1];
    }
    false
}

/// :126-138 `checkReshapeTo1xHx1xW` — a rank-4 AR whose output is
/// {1, H, 1, W} of its rank-4 input.
fn check_reshape_to_1xhx1xw(ctx: &IrContext, ar: OpId) -> bool {
    let in_ty = ctx.value(ctx.op(ar).operands[0]).ty.clone();
    let out_ty = ctx.value(result_of(ctx, ar)).ty.clone();
    if in_ty.shape.rank() != 4 || out_ty.shape.rank() != 4 {
        return false;
    }
    let (_, _, h, w) = (
        in_ty.shape.raw()[0],
        in_ty.shape.raw()[1],
        in_ty.shape.raw()[2],
        in_ty.shape.raw()[3],
    );
    out_ty.shape.raw() == [1, h, 1, w]
}

/// :140-155 `checkTranspose` — single-use, rank-4 in/out, the
/// NCWH/NWHC orders on the {1,1,W,H} / {1,W,1,C} shapes.
fn check_transpose(ctx: &IrContext, transpose: OpId) -> bool {
    let out = result_of(ctx, transpose);
    if ctx.value(out).uses.len() != 1 {
        return false;
    }
    let in_ty = ctx.value(ctx.op(transpose).operands[0]).ty.clone();
    let out_ty = ctx.value(out).ty.clone();
    if in_ty.shape.rank() != 4 || out_ty.shape.rank() != 4 {
        return false;
    }
    let (n, c, _h, w) = (
        in_ty.shape.raw()[0],
        in_ty.shape.raw()[1],
        in_ty.shape.raw()[2],
        in_ty.shape.raw()[3],
    );
    let out = out_ty.shape.raw();
    // order_value = the result dim i takes input dim order[i] — the
    // DimsOrder::NCWH / NWHC permutations
    let order: Vec<i64> = ctx
        .get_attr(transpose, "order")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    (out == [1, 1, w, n] && order == [0, 3, 1, 2]) || // NCWH
        (out == [1, w, 1, c] && order == [0, 3, 2, 1]) // NWHC
}

/// :157-176 `getQuantizedElementTypeFromFakeQuantize` — the quantized
/// type from the FQ's OUT bounds (isSigned=false, ignoreZPCheck=true).
fn quantized_elem_type_from_fq(
    ctx: &IrContext,
    fq: OpId,
) -> Option<crate::vpux::ir::types::QuantizedType> {
    let od = ctx.op(fq);
    let out_low = od.operands[3];
    let out_high = od.operands[4];
    let real_elem = ctx.value(od.operands[0]).ty.elem_type;
    let levels = match ctx.get_attr(fq, "levels_or_low_fp_type") {
        Some(Attribute::Int { value, .. }) => *value,
        _ => return None,
    };
    let low_vals = read_const_doubles(ctx, out_low)?;
    let high_vals = read_const_doubles(ctx, out_high)?;
    let low_shape = ctx.value(out_low).ty.shape.raw().to_vec();
    let high_shape = ctx.value(out_high).ty.shape.raw().to_vec();
    get_quantized_type(
        &low_vals,
        &high_vals,
        &low_shape,
        &high_shape,
        levels,
        real_elem,
        false,
        true,
        true,
    )
}

/// The folded const values (f64 domain) of an FQ bound operand.
fn read_const_doubles(ctx: &IrContext, v: ValueId) -> Option<Vec<f64>> {
    crate::vpux::passes::convert_const_dynamic_dequantize_to_dequantize::read_const_as_doubles(
        ctx, v,
    )
    .ok()
    .flatten()
}

/// :178-204 `checkFQ` — levels 256, single-use out bounds, the
/// unsigned-u8 quantized type, and any zp != 128.
fn check_fq(ctx: &IrContext, fq: OpId) -> bool {
    let levels = match ctx.get_attr(fq, "levels_or_low_fp_type") {
        Some(Attribute::Int { value, .. }) => *value,
        _ => return false,
    };
    let od = ctx.op(fq);
    if levels != 256 {
        return false;
    }
    if ctx.value(od.operands[3]).uses.len() != 1 || ctx.value(od.operands[4]).uses.len() != 1 {
        return false;
    }
    // in bounds must be consts
    if ctx
        .defining_op(od.operands[1])
        .map(|d| ctx.op(d).name != DECLARE())
        .unwrap_or(true)
    {
        return false;
    }
    if ctx
        .defining_op(od.operands[2])
        .map(|d| ctx.op(d).name != DECLARE())
        .unwrap_or(true)
    {
        return false;
    }
    let Some(qt) = quantized_elem_type_from_fq(ctx, fq) else {
        return false;
    };
    use crate::vpux::ir::types::QuantizedType;
    match &qt {
        QuantizedType::Uniform {
            flags, zero_point, ..
        } => *flags & crate::vpux::ir::types::QUANT_FLAG_SIGNED == 0 && *zero_point != 128,
        QuantizedType::Quantile { .. } => false,
        QuantizedType::UniformPerAxis {
            flags, zero_points, ..
        } => {
            *flags & crate::vpux::ir::types::QUANT_FLAG_SIGNED == 0
                && zero_points.iter().any(|&zp| zp != 128)
        }
    }
}

/// :206-267 `getMatchingFakeQuantizeOp` — the filter chain:
/// FQ | AR(NxCx1x1)→FQ | AR→Transpose→FQ | Transpose→AR(1xHx1xW)→FQ.
fn get_matching_fq(ctx: &IrContext, conv: OpId) -> Option<OpId> {
    let filter = conv_filter(ctx, conv);
    if std::env::var("ZEOLITE_DS15_PAZP_DEBUG").is_ok() {
        if let Some(ar) = ctx.defining_op(filter) {
            if ctx.op(ar).name == AFFINE_RESHAPE() {
                println!(
                    "pazp: filter AR — in={:?} out={:?} nxcx1x1={}",
                    ctx.value(ctx.op(ar).operands[0]).ty.shape.raw(),
                    ctx.value(result_of(ctx, ar)).ty.shape.raw(),
                    check_reshape_to_nxcx1x1(ctx, ar)
                );
            }
        }
    }
    // the filter IS the FQ
    if let Some(fq) = check_op_fq(ctx, filter, check_fq) {
        return Some(fq);
    }
    // AR(NxCx1x1) -> FQ
    let ar = check_op_ar(ctx, filter, check_reshape_to_nxcx1x1)?;
    let ar_input = ctx.op(ar).operands[0];
    if let Some(fq) = check_op_fq(ctx, ar_input, check_fq) {
        return Some(fq);
    }
    if std::env::var("ZEOLITE_DS15_PAZP_DEBUG").is_ok() {
        println!(
            "pazp: AR arm — check_reshape_to_nxcx1x1={} ar_input_def={:?} in={:?} out={:?}",
            check_reshape_to_nxcx1x1(ctx, ar),
            ctx.defining_op(ar_input)
                .map(|d| ctx.op(d).name.to_string()),
            ctx.value(ctx.op(ar).operands[0]).ty.shape.raw(),
            ctx.value(result_of(ctx, ar)).ty.shape.raw()
        );
    }
    // AR -> Transpose -> FQ
    let transpose = check_op_transpose(ctx, ar_input, check_transpose)?;
    let t_input = ctx.op(transpose).operands[0];
    if let Some(fq) = check_op_fq(ctx, t_input, check_fq) {
        return Some(fq);
    }
    // Transpose -> AR(1xHx1xW) -> FQ
    let ar2 = check_op_ar(ctx, t_input, check_reshape_to_1xhx1xw)?;
    let ar2_input = ctx.op(ar2).operands[0];
    check_op_fq(ctx, ar2_input, check_fq)
}

/// :269-289 `inferReduceSumOutputType` — the C dim collapses to 1.
fn reduce_sum_out_ty(in_ty: &NdType) -> NdType {
    let mut shape = in_ty.shape.raw().to_vec();
    if shape.len() > 1 {
        shape[1] = 1;
    }
    NdType::new(Shape(shape), in_ty.order, in_ty.elem_type, in_ty.mem_kind)
}

/// :291-316 `estimateNewOpsSize` — the side chain's byte footprint.
fn estimate_new_ops_size(ctx: &IrContext, conv: OpId) -> i64 {
    let conv_out = ctx.value(result_of(ctx, conv)).ty.clone();
    let conv_in = ctx.value(ctx.op(conv).operands[0]).ty.clone();
    let conv_filter_ty = ctx.value(conv_filter(ctx, conv)).ty.clone();
    // the transposed ReduceSum input: same element count, HCNW order
    let reduce_sum_input_size = elem_bytes(&conv_in);
    let _ = conv_out;
    let oc = conv_filter_ty.shape.raw()[0];
    let multiply_size = elem_bytes(&reduce_sum_out_ty(&conv_in)) + oc * 2;
    let add_size = elem_bytes(&conv_out_ty_of(&conv_in, &conv_filter_ty)) * 2;
    reduce_sum_input_size + multiply_size + add_size
}

fn elem_bytes(ty: &NdType) -> i64 {
    ty.shape.raw().iter().product::<i64>() * (ty.elem_type.bit_width() as i64 / 8)
}

/// The conv's own output type over a (possibly transposed) input.
fn conv_out_ty_of(in_ty: &NdType, filter_ty: &NdType) -> NdType {
    let oc = filter_ty.shape.raw()[0];
    let mut shape = in_ty.shape.raw().to_vec();
    shape[1] = oc;
    NdType::new(Shape(shape), in_ty.order, in_ty.elem_type, in_ty.mem_kind)
}

/// :318-354 `isConversionBeneficial` — the 100MB large-filter strategy
/// or the size-ratio strategy.
fn is_conversion_beneficial(ctx: &IrContext, conv: OpId, ratio: f64) -> bool {
    let conv_in = ctx.value(ctx.op(conv).operands[0]).ty.clone();
    let conv_filter_ty = ctx.value(conv_filter(ctx, conv)).ty.clone();
    let total_conv_size = elem_bytes(&conv_filter_ty) + elem_bytes(&conv_in);
    let new_ops_size = estimate_new_ops_size(ctx, conv);
    let is_large_filter = elem_bytes(&conv_filter_ty) > LARGE_FILTER_THRESHOLD_BYTES;
    let size_ratio = total_conv_size as f64 / new_ops_size.max(1) as f64;
    is_large_filter || size_ratio >= ratio
}

/// :356-365 `isOneByOneConvolution`.
fn is_one_by_one_convolution(ctx: &IrContext, conv: OpId) -> bool {
    let filter_shape = ctx.value(conv_filter(ctx, conv)).ty.shape.raw().to_vec();
    filter_shape.len() == 4 && filter_shape[2] == 1 && filter_shape[3] == 1
}

/// f16 rounding helpers over the bit domain.
fn f16_round(v: f64) -> f64 {
    crate::vpux::dialect::ie::f16_bits_to_f32_pub(f16_bits(v)) as f64
}

fn f16_bits(v: f64) -> u16 {
    crate::vpux::passes::convert_precision_to_fp::f32_to_f16_bits(v as f32)
}

/// :367-437 `rewriteFQOutputParams` — shift the FQ's out bounds by
/// (zp - 128) * scale (the FQ becomes effectively zp-128 symmetric),
/// replacing the two bound consts; clear the precise-params attrs (the
/// cached scales/zps describe the PRE-shift limits). Returns the diff.
fn rewrite_fq_output_params(rw: &mut PatternRewriter, fq: OpId) -> Result<Vec<f64>, String> {
    let qt = quantized_elem_type_from_fq(rw.ctx, fq)
        .ok_or_else(|| "ProcessAsymmetric: the FQ quantized type vanished".to_string())?;
    use crate::vpux::ir::types::QuantizedType;
    let (scales, zps): (Vec<f64>, Vec<i64>) = match &qt {
        QuantizedType::Quantile { .. } => (Vec::new(), Vec::new()),
        QuantizedType::Uniform {
            scale, zero_point, ..
        } => (vec![*scale], vec![*zero_point]),
        QuantizedType::UniformPerAxis {
            scales,
            zero_points,
            ..
        } => (scales.clone(), zero_points.clone()),
    };
    let diff: Vec<f64> = scales
        .iter()
        .zip(zps.iter())
        .map(|(&s, &zp)| (zp as f64 - 128.0) * s)
        .collect();

    for (bound_idx, tag) in [(3usize, "out_low"), (4usize, "out_high")] {
        let bound_val = rw.ctx.op(fq).operands[bound_idx];
        let old_const = rw
            .ctx
            .defining_op(bound_val)
            .filter(|&d| rw.ctx.op(d).name == DECLARE())
            .ok_or_else(|| format!("ProcessAsymmetric: the FQ {tag} is not a const"))?;
        let old_vals = read_const_doubles(rw.ctx, bound_val)
            .ok_or_else(|| format!("ProcessAsymmetric: the FQ {tag} const is unreadable"))?;
        if old_vals.len() != diff.len() {
            return Err(format!(
                "ProcessAsymmetric: size mismatch — the FQ {tag} has {} values but the diff has {}",
                old_vals.len(),
                diff.len()
            ));
        }
        // the f16 arithmetic of :397-421 (getValues<float16> reads +
        // the float16(diff) casts + the float16 additions)
        let new_vals: Vec<f64> = old_vals
            .iter()
            .zip(diff.iter())
            .map(|(&v, &d)| f16_round(f16_round(v) + f16_round(d)))
            .collect();
        let ty = rw.ctx.value(bound_val).ty.clone();
        let storage = crate::vpux::dialect::ie::storage_elem_of(rw.ctx, old_const);
        let bytes: Vec<u8> = match storage.unwrap_or(ty.elem_type) {
            ElemType::F16 => new_vals
                .iter()
                .flat_map(|&v| f16_bits(v).to_le_bytes())
                .collect(),
            _ => new_vals
                .iter()
                .flat_map(|&v| (v as f32).to_le_bytes())
                .collect(),
        };
        let new_const = rw.create_before(fq, DECLARE(), vec![], vec![ty.clone()]);
        let loc = rw.ctx.op(old_const).loc.clone().unwrap_or_default();
        rw.ctx.op_mut(new_const).loc = Some(format!("{loc}.{tag}"));
        rw.ctx.set_attr(
            new_const,
            "content",
            Attribute::Opaque(format!("Content({} bytes)", bytes.len())),
        );
        rw.ctx
            .set_attr(new_const, "content_bytes", Attribute::Bytes(bytes.into()));
        if let Some(s) = storage {
            if s != ty.elem_type {
                rw.ctx.set_attr(
                    new_const,
                    "storage_elem",
                    Attribute::Str(s.name().to_string()),
                );
            }
        }
        let new_val = result_of(rw.ctx, new_const);
        rw.ctx.replace_all_uses_with(bound_val, new_val);
        rw.ctx.erase_op(old_const);
    }

    // :431 — clearPreciseScalesZeroPoints: the cached scales/zps
    // describe the pre-shift limits (SplitFakeQuant recomputes)
    rw.ctx.remove_attr(fq, "vpux.fq_precise_scales");
    rw.ctx.remove_attr(fq, "vpux.fq_precise_zero_points");
    Ok(diff)
}

/// :339-360 `applyReshapeFromAdjustConvolutionInputShape` — the H%4==0
/// [N, C, H/4, W*4] reshape over the transposed input (returns None
/// when H is not 4-aligned).
fn apply_reshape_from_adjust_convolution_input_shape(
    rw: &mut PatternRewriter,
    anchor: OpId,
    transposed: ValueId,
) -> Option<(OpId, ValueId)> {
    let transposed_shape = rw.ctx.value(transposed).ty.shape.raw().to_vec();
    if transposed_shape[2] % 4 != 0 {
        return None;
    }
    let new_shape = vec![
        transposed_shape[0],
        transposed_shape[1],
        transposed_shape[2] / 4,
        transposed_shape[3] * 4,
    ];
    let dim_mapping: Vec<Vec<i64>> = vec![vec![0], vec![1], vec![2, 3], vec![3]];
    let in_ty = rw.ctx.value(transposed).ty.clone();
    let out_order = crate::vpux::passes::canonicalizer::infer_affine_reshape_output_layout(
        &in_ty.order.to_permutation(),
        &dim_mapping,
    )?;
    let out_ty = NdType::new(Shape(new_shape), out_order, in_ty.elem_type, in_ty.mem_kind);
    let out_shape = out_ty.shape.raw().to_vec();
    let ar = rw.create_before(anchor, AFFINE_RESHAPE(), vec![transposed], vec![out_ty]);
    let loc = rw.ctx.op(anchor).loc.clone().unwrap_or_default();
    rw.ctx.op_mut(ar).loc = Some(format!("{loc}.reshape_out"));
    rw.ctx.set_attr(
        ar,
        "dim_mapping",
        Attribute::StrArray(dim_mapping.iter().map(|g| join_group(g)).collect()),
    );
    rw.ctx
        .set_attr(ar, "shape_value", Attribute::IntArray(out_shape));
    Some((ar, result_of(rw.ctx, ar)))
}

/// The dim_mapping groups' serialized form ("a,b" per group — the
/// substrate's I64ArrayOfArraysAttr spelling).
fn join_group(g: &[i64]) -> String {
    g.iter()
        .map(|&v| v.to_string())
        .collect::<Vec<_>>()
        .join(",")
}

/// :362-415 `createOpsToCalculateFix` — the side chain: [Convert(f32)]
/// -> ReduceSum(C) -> Multiply(-diff) -> Convert(f16). The f32 arm runs
/// only under a static_scale conv (none on this corpus — the f16 arm
/// is the translated path; the f32 arm is a loud gap).
fn create_ops_to_calculate_fix(
    rw: &mut PatternRewriter,
    conv: OpId,
    reduce_sum_input: ValueId,
    diff: &[f64],
) -> Result<ValueId, String> {
    let has_static_scale = rw.ctx.get_attr(conv, "static_scale").is_some();
    if has_static_scale {
        return Err("ProcessAsymmetric: the static_scale f32 side-chain arm \
             (process_asymmetric_zero_points_for_matmul.cpp:368-379) is not \
             translated — no corpus conv carries static_scale"
            .into());
    }
    // the ReduceSum (axes = [1], keep_dims)
    let in_ty = rw.ctx.value(reduce_sum_input).ty.clone();
    let out_ty = reduce_sum_out_ty(&in_ty);
    let reduce = rw.create_before(conv, REDUCE_SUM(), vec![reduce_sum_input], vec![out_ty]);
    let loc = rw.ctx.op(conv).loc.clone().unwrap_or_default();
    rw.ctx.op_mut(reduce).loc = Some(format!("{loc}.reduce_in"));
    rw.ctx
        .set_attr(reduce, "axes_value", Attribute::IntArray(vec![1]));
    rw.ctx.set_attr(reduce, "keep_dims", Attribute::Unit);
    let reduced = result_of(rw.ctx, reduce);

    // the -diff scales const [1, OC, 1, 1] at f16
    let filter_ty = rw.ctx.value(conv_filter(rw.ctx, conv)).ty.clone();
    let oc = filter_ty.shape.raw()[0];
    let scales_shape = vec![1i64, oc, 1, 1];
    let scales_ty = NdType::new(
        Shape(scales_shape),
        DimsOrder::from_num_dims(4),
        ElemType::F16,
        MemoryKind::DDR,
    );
    let new_scales: Vec<u8> = diff
        .iter()
        .flat_map(|&d| f16_bits(-d).to_le_bytes())
        .collect();
    let scales_const = rw.create_before(conv, DECLARE(), vec![], vec![scales_ty]);
    rw.ctx.op_mut(scales_const).loc = Some(format!("{loc}.scales_f16"));
    rw.ctx.set_attr(
        scales_const,
        "content",
        Attribute::Opaque(format!("Content({} bytes)", new_scales.len())),
    );
    rw.ctx.set_attr(
        scales_const,
        "content_bytes",
        Attribute::Bytes(new_scales.into()),
    );
    let scales_val = result_of(rw.ctx, scales_const);

    // Multiply(reduced, scales)
    let mul_ty = conv_out_ty_of(&in_ty, &filter_ty);
    let rescale = rw.create_before(conv, MULTIPLY(), vec![reduced, scales_val], vec![mul_ty]);
    rw.ctx.op_mut(rescale).loc = Some(format!("{loc}.multiply_scales"));
    rw.ctx
        .set_attr(rescale, "auto_broadcast", Attribute::Str("NUMPY".into()));
    let rescaled = result_of(rw.ctx, rescale);

    // Convert to f16 (identity-typed when the rescale is already f16 —
    // created unconditionally, :412-414)
    let conv_out_elem = rw.ctx.value(result_of(rw.ctx, conv)).ty.elem_type;
    let mut convert_ty = rw.ctx.value(rescaled).ty.clone();
    convert_ty.elem_type = conv_out_elem;
    let convert = rw.create_before(conv, CONVERT(), vec![rescaled], vec![convert_ty]);
    rw.ctx.op_mut(convert).loc = Some(format!("{loc}.convert_out_f16"));
    rw.ctx.set_attr(
        convert,
        "dstElemType",
        Attribute::Str(conv_out_elem.name().to_string()),
    );
    Ok(result_of(rw.ctx, convert))
}

/// :417-437 `rollbackAdjustConvolutionInputShapeReshape` — the
/// [N, C, H*4, W/4] rollback over the Add output.
fn rollback_reshape(
    rw: &mut PatternRewriter,
    anchor: OpId,
    add_out: ValueId,
) -> Result<ValueId, String> {
    let add_shape = rw.ctx.value(add_out).ty.shape.raw().to_vec();
    let new_shape = vec![
        add_shape[0],
        add_shape[1],
        add_shape[2] * 4,
        add_shape[3] / 4,
    ];
    let dim_mapping: Vec<Vec<i64>> = vec![vec![0], vec![1], vec![2], vec![2, 3]];
    let in_ty = rw.ctx.value(add_out).ty.clone();
    let out_order = crate::vpux::passes::canonicalizer::infer_affine_reshape_output_layout(
        &in_ty.order.to_permutation(),
        &dim_mapping,
    )
    .ok_or_else(|| "ProcessAsymmetric: the rollback AR layout inference failed".to_string())?;
    let out_ty = NdType::new(Shape(new_shape), out_order, in_ty.elem_type, in_ty.mem_kind);
    let out_shape = out_ty.shape.raw().to_vec();
    let ar = rw.create_before(anchor, AFFINE_RESHAPE(), vec![add_out], vec![out_ty]);
    let loc = rw.ctx.op(anchor).loc.clone().unwrap_or_default();
    rw.ctx.op_mut(ar).loc = Some(format!("{loc}.reshape_out"));
    rw.ctx.set_attr(
        ar,
        "dim_mapping",
        Attribute::StrArray(dim_mapping.iter().map(|g| join_group(g)).collect()),
    );
    rw.ctx
        .set_attr(ar, "shape_value", Attribute::IntArray(out_shape));
    Ok(result_of(rw.ctx, ar))
}

/// A Transpose with the HCNW order (the result dim i takes the input
/// dim perm[i]; HCNW over NCHW = [2, 1, 0, 3] — an involution).
fn make_hcnw_transpose(
    rw: &mut PatternRewriter,
    anchor: OpId,
    input: ValueId,
    tag: &str,
) -> ValueId {
    let in_ty = rw.ctx.value(input).ty.clone();
    let perm = [2i64, 1, 0, 3];
    let out_shape: Vec<i64> = perm
        .iter()
        .map(|&i| in_ty.shape.raw()[i as usize])
        .collect();
    let out_ty = NdType::new(
        Shape(out_shape),
        // TransposeOp::create's inferred result type keeps the INPUT's
        // order (transpose.cpp inferReturnTypeComponents: outDesc =
        // getTensorAttr(inDataType, getOrder(inDataType)))
        in_ty.order,
        in_ty.elem_type,
        in_ty.mem_kind,
    );
    let t = rw.create_before(anchor, TRANSPOSE(), vec![input], vec![out_ty]);
    let loc = rw.ctx.op(anchor).loc.clone().unwrap_or_default();
    rw.ctx.op_mut(t).loc = Some(format!("{loc}.{tag}"));
    rw.ctx
        .set_attr(t, "order", Attribute::IntArray(perm.to_vec()));
    result_of(rw.ctx, t)
}

/// :458-577 `FixMatmulZeroPointRewriter::matchAndRewrite`.
struct FixMatmulZeroPointRewriter {
    decomposition_enablement_ratio: f64,
}

impl RewritePattern for FixMatmulZeroPointRewriter {
    fn name(&self) -> &'static str {
        "FixMatmulZeroPointRewriter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/process_asymmetric_zero_points_for_matmul.cpp:439-577"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(CONVOLUTION())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != CONVOLUTION() {
            return Ok(false);
        }
        let dbg = std::env::var("ZEOLITE_DS15_PAZP_DEBUG").is_ok();
        if !is_one_by_one_convolution(rw.ctx, op) {
            if dbg {
                println!("pazp: decline 1x1 (loc {:?})", rw.ctx.op(op).loc);
            }
            return Ok(false);
        }
        let Some(fq) = get_matching_fq(rw.ctx, op) else {
            if dbg {
                println!(
                    "pazp: no matching FQ (loc {:?}, filter def {:?})",
                    rw.ctx.op(op).loc,
                    rw.ctx.defining_op(conv_filter(rw.ctx, op)).map(|d| rw
                        .ctx
                        .op(d)
                        .name
                        .to_string())
                );
            }
            return Ok(false);
        };
        if !is_conversion_beneficial(rw.ctx, op, self.decomposition_enablement_ratio) {
            if dbg {
                println!("pazp: not beneficial (loc {:?})", rw.ctx.op(op).loc);
            }
            return Ok(false);
        }

        // shift the FQ's out bounds (zp -> 128 effective)
        let diff = rewrite_fq_output_params(rw, fq)?;

        let matmul_input = rw.ctx.op(op).operands[0];

        // ConvertBatchedLayerTo1N's transpose, applied here
        let transpose_in = make_hcnw_transpose(rw, op, matmul_input, "transpose_in");

        // AdjustConvolutionInputShape's reshape when H % 4 == 0
        let (reshape, reduce_sum_input) =
            match apply_reshape_from_adjust_convolution_input_shape(rw, op, transpose_in) {
                Some((ar, v)) => (Some(ar), v),
                None => (None, transpose_in),
            };

        // the fix chain
        let rescale = create_ops_to_calculate_fix(rw, op, reduce_sum_input, &diff)?;

        // the new conv over the (reshaped) transposed input — post_op
        // REMOVED, every other attr kept
        let conv_input = reshape
            .map(|ar| result_of(rw.ctx, ar))
            .unwrap_or(transpose_in);
        let mut operands = rw.ctx.op(op).operands.clone();
        operands[0] = conv_input;
        let in_ty = rw.ctx.value(conv_input).ty.clone();
        let filter_ty = rw.ctx.value(conv_filter(rw.ctx, op)).ty.clone();
        let new_conv_ty = conv_out_ty_of(&in_ty, &filter_ty);
        let new_conv = rw.create_before(op, CONVOLUTION(), operands, vec![new_conv_ty]);
        let loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
        rw.ctx.op_mut(new_conv).loc = Some(format!("{loc}.conv_in"));
        for key in [
            "strides",
            "pads_begin",
            "pads_end",
            "dilations",
            "clamp",
            "static_scale",
            "output_padding",
            "input_padding",
        ] {
            if let Some(v) = rw.ctx.get_attr(op, key).cloned() {
                rw.ctx.set_attr(new_conv, key, v);
            }
        }
        let new_conv_out = result_of(rw.ctx, new_conv);

        // Add(conv, rescale) — the conv's post_op MOVES here. The
        // builder INFERS the result type (the NUMPY broadcast of the
        // two [1, OC, H, W] operands, :547-556 — AddOp::create carries
        // no explicit type) — NOT the replaced conv's output type
        // (whose pre-band form [16, OC, 1, 1] would degenerate the
        // rollback reshape's W/4 to zero).
        let conv_out_ty = rw.ctx.value(new_conv_out).ty.clone();
        let rescale_ty = rw.ctx.value(rescale).ty.clone();
        let bc = broadcast_eltwise_shape(conv_out_ty.shape.raw(), rescale_ty.shape.raw())
            .ok_or_else(|| {
                format!(
                    "ProcessAsymmetric: incompatible Add shapes {:?} vs {:?} at {:?}",
                    conv_out_ty.shape.raw(),
                    rescale_ty.shape.raw(),
                    rw.ctx.op(op).loc
                )
            })?;
        let mut add_ty = conv_out_ty;
        add_ty.shape = Shape(bc);
        let add = rw.create_before(op, ADD(), vec![new_conv_out, rescale], vec![add_ty]);
        rw.ctx.op_mut(add).loc = Some(format!("{loc}.subtract_reduction"));
        rw.ctx
            .set_attr(add, "auto_broadcast", Attribute::Str("NUMPY".into()));
        if let Some(post_op) = rw.ctx.get_attr(op, "post_op").cloned() {
            rw.ctx.set_attr(add, "post_op", post_op);
        }
        let mut end_input = result_of(rw.ctx, add);

        // roll back the reshape, then the transpose
        if reshape.is_some() {
            end_input = rollback_reshape(rw, op, end_input)?;
        }
        let transpose_out = make_hcnw_transpose(rw, op, end_input, "out_to_NCHW");
        rw.replace_op(op, &[transpose_out]);
        Ok(true)
    }
}

pub struct ProcessAsymmetricZeroPointsForMatmulPass;

impl Pass for ProcessAsymmetricZeroPointsForMatmulPass {
    fn name(&self) -> &'static str {
        "IE.process-asymmetric-zero-points-for-matmul"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/process_asymmetric_zero_points_for_matmul.cpp (NPU40XX pipelines.cpp:38-40)"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            // matmulMixedPrecisionDecompositionRatio default 250.0
            // (passes.hpp:380-383)
            set.add(Box::new(FixMatmulZeroPointRewriter {
                decomposition_enablement_ratio: 250.0,
            }));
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
    use crate::vpux::ir::{OpBuilder, OpName};

    fn f32_const(
        b: &mut OpBuilder,
        body: crate::vpux::ir::BlockId,
        shape: Vec<i64>,
        vals: &[f32],
        loc: &str,
    ) -> OpId {
        let ty = NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(2),
            ElemType::F32,
            MemoryKind::DDR,
        );
        let c = b.create(DECLARE(), vec![], vec![ty], body);
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        b.ctx()
            .set_attr(c, "content_bytes", Attribute::Bytes(bytes.into()));
        b.ctx().op_mut(c).loc = Some(loc.to_string());
        c
    }

    /// The lm_head form: a conv [OC,K,1,1] whose filter is an
    /// AR({C,W,1,1}) of a levels-256 FQ with per-channel zps.
    fn fixture(zps: &[i64]) -> (IrContext, crate::vpux::ir::BlockId, OpId, OpId) {
        let mut ctx = IrContext::default();
        let module = ctx.module_block();
        let mut b = OpBuilder::new(&mut ctx);
        let (_func, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], module);
        let oc = zps.len() as i64;
        let k = 8i64;
        let s = 1.0f64 / 255.0;
        let in_low = f32_const(&mut b, body, vec![1, 1], &[0.0], "in_low");
        let in_high = f32_const(&mut b, body, vec![1, 1], &[255.0], "in_high");
        let low: Vec<f32> = zps.iter().map(|&z| ((0 - z) as f64 * s) as f32).collect();
        let high: Vec<f32> = zps.iter().map(|&z| ((255 - z) as f64 * s) as f32).collect();
        let ol = f32_const(&mut b, body, vec![oc, 1], &low, "out_low");
        let oh = f32_const(&mut b, body, vec![oc, 1], &high, "out_high");
        let weights = b.create(
            DECLARE(),
            vec![],
            vec![NdType::new(
                Shape(vec![1, oc, 1, k]),
                DimsOrder::from_num_dims(4),
                ElemType::F16,
                MemoryKind::DDR,
            )],
            body,
        );
        let res = |b: &mut OpBuilder, o: OpId| b.ctx().op(o).results[0];
        let (w_v, il_v, ih_v, ol_v, oh_v) = (
            res(&mut b, weights),
            res(&mut b, in_low),
            res(&mut b, in_high),
            res(&mut b, ol),
            res(&mut b, oh),
        );
        let fq = b.create(
            FAKE_QUANTIZE(),
            vec![w_v, il_v, ih_v, ol_v, oh_v],
            vec![NdType::new(
                Shape(vec![1, oc, 1, k]),
                DimsOrder::from_num_dims(4),
                ElemType::F16,
                MemoryKind::DDR,
            )],
            body,
        );
        b.ctx().set_attr(
            fq,
            "levels_or_low_fp_type",
            Attribute::Int {
                value: 256,
                width: 64,
            },
        );
        b.ctx()
            .set_attr(fq, "auto_broadcast", Attribute::Str("NUMPY".into()));
        // the AR {C,W,1,1}: [1,oc,1,k] -> [oc,k,1,1]
        let fq_v = res(&mut b, fq);
        let ar = b.create(
            AFFINE_RESHAPE(),
            vec![fq_v],
            vec![NdType::new(
                Shape(vec![oc, k, 1, 1]),
                DimsOrder::from_num_dims(4),
                ElemType::F16,
                MemoryKind::DDR,
            )],
            body,
        );
        b.ctx().set_attr(
            ar,
            "dim_mapping",
            Attribute::StrArray(vec!["0".into(), "1,2,3".into(), "3".into(), "3".into()]),
        );
        b.ctx()
            .set_attr(ar, "shape_value", Attribute::IntArray(vec![oc, k, 1, 1]));
        // the conv [1,k,1,1] x [oc,k,1,1] -> [1,oc,1,1]
        let input = b.create(
            DECLARE(),
            vec![],
            vec![NdType::new(
                Shape(vec![1, k, 1, 1]),
                DimsOrder::from_num_dims(4),
                ElemType::F16,
                MemoryKind::DDR,
            )],
            body,
        );
        let (in_v, ar_v) = (res(&mut b, input), res(&mut b, ar));
        let conv = b.create(
            CONVOLUTION(),
            vec![in_v, ar_v],
            vec![NdType::new(
                Shape(vec![1, oc, 1, 1]),
                DimsOrder::from_num_dims(4),
                ElemType::F16,
                MemoryKind::DDR,
            )],
            body,
        );
        for key in ["strides", "pads_begin", "pads_end", "dilations"] {
            b.ctx().set_attr(conv, key, Attribute::IntArray(vec![1, 1]));
        }
        (ctx, body, conv, fq)
    }

    /// The prefill (1x16-token) lm_head form: the conv's input is the
    /// 16-batch [16,K,1,1] and its result the pre-band [16,OC,1,1] —
    /// the form the HCNW transpose + the H%4==0 forward reshape
    /// decompose (the r18 Add-type regression's fixture).
    fn fixture_batch16(zps: &[i64]) -> (IrContext, crate::vpux::ir::BlockId, OpId, OpId) {
        let (mut ctx, body, conv, fq) = fixture(zps);
        // retype the conv's input/result to the 16-batch form
        let input = ctx.op(conv).operands[0];
        let in_ty = ctx.value(input).ty.clone();
        ctx.values[input.0 as usize].ty = NdType::new(
            Shape(vec![16, in_ty.shape.raw()[1], 1, 1]),
            in_ty.order,
            in_ty.elem_type,
            in_ty.mem_kind,
        );
        let conv_res = ctx.op(conv).results[0];
        let res_ty = ctx.value(conv_res).ty.clone();
        ctx.values[conv_res.0 as usize].ty = NdType::new(
            Shape(vec![16, res_ty.shape.raw()[1], 1, 1]),
            res_ty.order,
            res_ty.elem_type,
            res_ty.mem_kind,
        );
        ctx.op_mut(conv).loc = Some("loc".into());
        (ctx, body, conv, fq)
    }

    #[test]
    fn fires_on_asymmetric_lm_head_form() {
        let (mut ctx, body, conv, fq) = fixture(&[126, 129, 121]);
        assert!(get_matching_fq(&ctx, conv) == Some(fq));
        assert!(is_one_by_one_convolution(&ctx, conv));
        // the filter [3,8,1,1] f16 = 48 bytes — NOT large; the ratio
        // arm: total 48+16 vs new ops ~... the fixture is small, so
        // assert the matcher only
        let mut set = PatternSet::new();
        set.add(Box::new(FixMatmulZeroPointRewriter {
            decomposition_enablement_ratio: 0.0,
        }));
        let mut rw = crate::vpux::ir::rewriter::PatternRewriter::new(&mut ctx);
        let fired = FixMatmulZeroPointRewriter {
            decomposition_enablement_ratio: 0.0,
        }
        .match_and_rewrite(conv, &mut rw)
        .unwrap();
        assert!(fired);
        // the product: ReduceSum + Multiply + Add + 2 Transposes
        let mut names = std::collections::BTreeMap::new();
        for op in ctx.walk_block(body) {
            *names.entry(ctx.op(op).name.to_string()).or_insert(0) += 1;
        }
        assert_eq!(names.get("IE.ReduceSum"), Some(&1));
        assert_eq!(names.get("IE.Multiply"), Some(&1));
        assert_eq!(names.get("IE.Add"), Some(&1));
        assert_eq!(names.get("IE.Transpose"), Some(&2));
        assert_eq!(names.get("IE.Convolution"), Some(&1));
        // the FQ's out bounds shifted: out_low'[0] = f16(f16(-126/255) + f16((126-128)/255))
        let s = 1.0f64 / 255.0;
        let want = f16_round(f16_round(-126.0 * s) + f16_round(-2.0 * s));
        let new_low = ctx
            .walk_block(body)
            .into_iter()
            .find(|&o| {
                ctx.op(o).loc.as_deref() == Some("out_low.out_low") && ctx.op(o).name == DECLARE()
            })
            .expect("the shifted out_low const");
        let bytes = ctx
            .get_attr(new_low, "content_bytes")
            .and_then(|a| a.as_byte_arc())
            .expect("no payload");
        let v = f32::from_le_bytes(bytes[0..4].try_into().unwrap());
        assert!((v as f64 - want).abs() < 1e-9, "{v} vs {want}");
        // the precise attrs cleared
        assert!(ctx.get_attr(fq, "vpux.fq_precise_scales").is_none());
    }

    #[test]
    fn declines_symmetric_128() {
        let (ctx, _body, conv, fq) = fixture(&[128, 128]);
        // the FQ matches the chain but checkFQ declines (all zps 128)
        assert!(!check_fq(&ctx, fq));
        assert_eq!(get_matching_fq(&ctx, conv), None);
    }

    /// The prefill lm_head form: a 16-batch conv whose input takes the
    /// H%4==0 forward reshape ([16,K,1,1] -> HCNW [1,K,16,1] ->
    /// [1,K,4,4]) — the Add's result is the builder-INFERRED broadcast
    /// [1,OC,4,4] (AddOp::create, :547-556), NOT the replaced conv's
    /// pre-band [16,OC,1,1] (whose W/4 would degenerate the rollback
    /// reshape to a zero dim — the r18 walk's pinned divergence).
    #[test]
    fn infers_the_add_type_on_the_1n_form() {
        let (mut ctx, body, conv, _fq) = fixture_batch16(&[126, 129, 121]);
        let mut rw = crate::vpux::ir::rewriter::PatternRewriter::new(&mut ctx);
        assert!(FixMatmulZeroPointRewriter {
            decomposition_enablement_ratio: 0.0,
        }
        .match_and_rewrite(conv, &mut rw)
        .unwrap());
        // the Add: [1,3,4,4] + [1,3,4,4] -> [1,3,4,4] (inferred)
        let add = ctx
            .walk_block(body)
            .into_iter()
            .find(|&o| {
                ctx.op(o).name == ADD()
                    && ctx.op(o).loc.as_deref() == Some("loc.subtract_reduction")
            })
            .expect("the subtract_reduction Add");
        let add_ty = ctx.value(ctx.op(add).results[0]).ty.clone();
        assert_eq!(add_ty.shape.raw(), &[1, 3, 4, 4]);
        // no degenerate zero dims anywhere in the product
        for op in ctx.walk_block(body) {
            for &r in &ctx.op(op).results {
                assert!(
                    !ctx.value(r).ty.shape.raw().contains(&0),
                    "no degenerate zero dims at {:?}",
                    ctx.op(op).loc
                );
            }
        }
        // the rollback reshape: [1,3,4,4] -> [1,3,16,1] (H*4, W/4)
        let rollback = ctx
            .walk_block(body)
            .into_iter()
            .find(|&o| {
                ctx.op(o).name == AFFINE_RESHAPE()
                    && ctx
                        .get_attr(o, "shape_value")
                        .and_then(|a| a.as_int_array().map(<[i64]>::to_vec))
                        .is_some_and(|sv| sv == vec![1, 3, 16, 1])
            })
            .expect("the [1,3,16,1] rollback");
        // the out transpose: [1,3,16,1] -> [16,3,1,1] (HCNW)
        let out_t = ctx
            .walk_block(body)
            .into_iter()
            .find(|&o| {
                ctx.op(o).name == TRANSPOSE()
                    && ctx.value(ctx.op(o).results[0]).ty.shape.raw() == [16, 3, 1, 1]
            })
            .expect("the [16,3,1,1] out_to_NCHW");
        // the rollback feeds the out transpose (the reference chain)
        assert_eq!(ctx.op(out_t).operands[0], ctx.op(rollback).results[0]);
    }
}
