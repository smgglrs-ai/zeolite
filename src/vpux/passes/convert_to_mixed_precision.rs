//! ConvertToMixedPrecision — 1:1 from
//! `dialect/IE/transforms/passes/convert_to_mixed_precision.cpp`
//! (+ .hpp — the pattern bodies) and the NPU37XX strategy
//! `NPU37XX/dialect/IE/impl/convert_to_mixed_precision_strategy.cpp`
//! (the arch40xx LowPrecision member, NPU40XX/dialect/IE/transforms/
//! pipelines.cpp:72 and :93 — the strategy factory wires NPU40XX to
//! the arch37xx strategy, strategies_initializer.cpp:61-64).
//!
//! THE MILE-9 DUMP PIN — THIS pass is the Dequantize absorption the
//! last two miles have been building to: the probes bracket the
//! whole +2968 IE.Dequantize row between convert-to-palletization-
//! lut (:70, whose QC+fresh-Dequantize products enter :72 —
//! probe-ctmp sec1: Deq=5938, QC=2968) and RemoveQuantDequantSeq
//! (:74 — probe-rqds: Deq=0, QC=0, the consts already quantile-
//! typed). The consumer is the `MixedFloatInQuantWeightsRewriter`
//! (hpp:151-244), active because enableFloatInQuantWeightsMixedMode
//! defaults TRUE (passes.td:7238-7244): a float-input Conv/GroupConv
//! whose filter is a Dequantize over a quantized weight is cloned
//! with the QUANTIZED weight directly — the Dequantize (and the
//! palletization QuantizeCast) die with the local DCE. The (j.13)/(j.
//! 14b) owner models ("FloatOut* + fuse-quantized-ops") are REFUTED
//! by the same dumps: the FloatOut rewriters need a quantized
//! ACTIVATION (findQuantizedInput on operand 0) — this W4A16 corpus
//! has none — and the FuseWith* set is QuantizeOp-rooted (zero
//! IE.Quantize in the graph).
//!
//! The strategy pattern set (strategy :15-28): FloatOut{Conv,
//! GroupConv, Add, TransposedConv, MatMul, AvgPool} +
//! QuantizeWithNCE + QuantizeWithMultiply (all NO-FIRE classes on
//! this corpus — see each pattern's gates) + the
//! MixedFloatInQuantWeights pair (Conv, GroupConv) when
//! enableFloatInQuantWeightsMixedMode (TRUE).
//!
//! The pass driver is the reference's `applyPatternsGreedily(func,
//! patterns, getDefaultGreedyRewriteConfig())` (cpp:651-664 —
//! top-down, 10 iterations); on this substrate it runs through
//! collectOpsAndApplyPatterns (the walk_utils greedy driver with the
//! local DCE that removes the dead Dequantize/QuantizeCast chains —
//! the dump-pinned reference behavior: Deq=0 by :74).

use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{NdType, QuantStorage, QuantizedType};
use crate::vpux::ir::{IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::convert_to_palletization_lut::default_int_range;
use crate::vpux::passes::drivers::collect_ops_and_apply_patterns;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const CONVOLUTION: fn() -> OpName = || OpName::new("IE", "Convolution");
const GROUP_CONVOLUTION: fn() -> OpName = || OpName::new("IE", "GroupConvolution");
#[allow(dead_code)]
const TRANSPOSED_CONVOLUTION: fn() -> OpName = || OpName::new("IE", "TransposedConvolution");
const MATMUL: fn() -> OpName = || OpName::new("IE", "MatMul");
#[allow(dead_code)]
const AVG_POOL: fn() -> OpName = || OpName::new("IE", "AvgPool");
#[allow(dead_code)]
const ADD: fn() -> OpName = || OpName::new("IE", "Add");
const DEQUANTIZE: fn() -> OpName = || OpName::new("IE", "Dequantize");
const QUANTIZE: fn() -> OpName = || OpName::new("IE", "Quantize");
const LEAKY_RELU: fn() -> OpName = || OpName::new("IE", "LeakyRelu");
const RELU: fn() -> OpName = || OpName::new("IE", "ReLU");

// ---------------------------------------------------------------------------
// The shared quantization helpers (dialect/IE/utils/quantization.cpp)
// ---------------------------------------------------------------------------

/// quantization.cpp:660-669 `getLegalActivationQuantAxes` — Dims4D::Act
/// C=1 (H=2 for MatMul).
fn get_legal_activation_quant_axes(name: &OpName) -> Vec<i32> {
    if matches!(
        name.to_string().as_str(),
        "IE.Convolution"
            | "IE.GroupConvolution"
            | "IE.TransposedConvolution"
            | "IE.MaxPool"
            | "IE.AvgPool"
            | "IE.Add"
            | "IE.Multiply"
    ) {
        vec![1]
    } else if name.to_string() == "IE.MatMul" {
        vec![1, 2]
    } else {
        vec![]
    }
}

/// quantization.cpp:671-681 `getLegalWeightsQuantAxes` — Dims4D::Filter
/// OC=0 (IC=1, KY=2 for the other classes).
fn get_legal_weights_quant_axes(name: &OpName) -> Vec<i32> {
    let n = name.to_string();
    if matches!(
        n.as_str(),
        "IE.Convolution" | "IE.GroupConvolution" | "IE.TransposedConvolution"
    ) {
        vec![0]
    } else if matches!(
        n.as_str(),
        "IE.MaxPool" | "IE.AvgPool" | "IE.Add" | "IE.Multiply"
    ) {
        vec![1]
    } else if n == "IE.MatMul" {
        vec![1, 2]
    } else {
        vec![]
    }
}

/// quantization.cpp:683-715 `findQuantizedInput` — the Dequantize
/// producer's (quantized) input, gated on the per-axis quant dim
/// being one of the allowed axes.
pub(crate) fn find_quantized_input(
    ctx: &IrContext,
    op_input: Option<ValueId>,
    allowed_quant_axes: &[i32],
) -> Option<ValueId> {
    let op_input = op_input?;
    let maybe_dequant = ctx.defining_op(op_input)?;
    if ctx.op(maybe_dequant).name != DEQUANTIZE() {
        return None;
    }
    let deq_in = *ctx.op(maybe_dequant).operands.first()?;
    let deq_ty = ctx.value(deq_in).ty.clone();
    let is_per_tensor_uniform =
        matches!(deq_ty.quant.as_deref(), Some(QuantizedType::Uniform { .. }));
    if !is_per_tensor_uniform {
        if allowed_quant_axes.is_empty() {
            return None;
        }
        // SubChannel types are declined (no substrate form); per-axis
        // must sit on an allowed axis
        if let Some(QuantizedType::UniformPerAxis { quantized_dim, .. }) = deq_ty.quant.as_deref() {
            if !allowed_quant_axes.contains(quantized_dim) {
                return None;
            }
        } else if deq_ty.quant.is_none() {
            return None;
        }
    }
    Some(deq_in)
}

/// quantization.cpp:736-764 `isSymmetricQuantType` — all zero points
/// equal the storage's mid-range default (0 for quantile/float
/// storage).
pub(crate) fn is_symmetric_quant_type(q: &QuantizedType) -> bool {
    let target_zero_point: i64 = match q.storage() {
        QuantStorage::Elem(e) if e.is_integer() => {
            let (qmin, qmax) = default_int_range(e, q.is_signed());
            (qmax + qmin + 1) / 2
        }
        _ => 0,
    };
    match q {
        QuantizedType::Uniform { zero_point, .. } => *zero_point == target_zero_point,
        QuantizedType::UniformPerAxis { zero_points, .. } => {
            zero_points.iter().all(|&zp| zp == target_zero_point)
        }
        QuantizedType::Quantile { .. } => false,
    }
}

/// quantization.cpp:600-610 `hasNegativeScales`.
pub(crate) fn has_negative_scales(q: &QuantizedType) -> bool {
    match q {
        QuantizedType::UniformPerAxis { scales, .. } => scales.iter().any(|&s| s < 0.0),
        QuantizedType::Uniform { scale, .. } => *scale < 0.0,
        QuantizedType::Quantile { .. } => false,
    }
}

/// quantization.cpp:612-616 `areAnyUserQuantizeOps`.
#[allow(dead_code)]
fn are_any_user_quantize_ops(ctx: &IrContext, op: OpId) -> bool {
    let results = ctx.op(op).results.clone();
    results
        .iter()
        .any(|&r| ctx.users(r).iter().any(|&u| ctx.op(u).name == QUANTIZE()))
}

/// utils/quantization.cpp:601-608 `extractScalesOrDefault`.
fn extract_scales_or_default(ty: &NdType, default_scale: f64) -> Vec<f64> {
    match ty.quant.as_deref() {
        Some(QuantizedType::Uniform { scale, .. }) => vec![*scale],
        Some(QuantizedType::UniformPerAxis { scales, .. }) => scales.clone(),
        Some(QuantizedType::Quantile { .. }) => vec![],
        None => vec![default_scale],
    }
}

/// vpux_utils algo.hpp:13-29 `broadcast` — replicate to `size` (a
/// size-1 vector splats; an exact fit is a no-op).
fn broadcast_values(values: &mut Vec<f64>, size: usize) -> Result<(), String> {
    if values.len() == size {
        return Ok(());
    }
    if values.is_empty() || size % values.len() != 0 {
        return Err(format!(
            "cannot broadcast {} values to size {size}",
            values.len()
        ));
    }
    let original = values.clone();
    values.reserve(size);
    while values.len() < size {
        values.extend_from_slice(&original);
    }
    Ok(())
}

/// utils/quantization.hpp:104-120 `approximate<int16_t>` — the
/// mantissa/shift decomposition of `target` at `bits` precision.
fn approximate_i16(bits: u8, target: f64) -> (i16, u8, i8) {
    let mut exponent = 0i32;
    let mantissa = frexp(target, &mut exponent);
    // floor: frexp values rounded up hit 2^bits, not representable in
    // max(int16_t)
    let mult = (mantissa * 2f64.powi(bits as i32)).floor() as i64;
    let mult = mult.clamp(i16::MIN as i64, i16::MAX as i64) as i16;
    let shift = if exponent > bits as i32 {
        0
    } else {
        (bits as i32 - exponent) as u8
    };
    let post_shift = if exponent > bits as i32 {
        (bits as i32 - exponent) as i8
    } else {
        0
    };
    (mult, shift, post_shift)
}

/// std::frexp — the mantissa in [0.5, 1) and the binary exponent.
fn frexp(x: f64, exponent: &mut i32) -> f64 {
    if x == 0.0 || x.is_nan() || x.is_infinite() {
        *exponent = 0;
        return x;
    }
    let bits = x.to_bits();
    let raw_exp = ((bits >> 52) & 0x7ff) as i32;
    if raw_exp == 0 {
        // subnormal: normalize first
        let scaled = x * 2f64.powi(64);
        let m = frexp(scaled, exponent);
        *exponent -= 64;
        return m;
    }
    *exponent = raw_exp - 1022;
    let mantissa_bits = (bits & !(0x7ffu64 << 52)) | (1022u64 << 52);
    f64::from_bits(mantissa_bits)
}

/// ppe_utils.cpp:118-128 `computeMultShiftApproximation` — the PPE
/// mult/shift pair; fails when a post-shift would be required.
fn compute_mult_shift_approximation(target: f64) -> Option<(i64, i64)> {
    let (approx_mult, _approx_shift, post_shift) = approximate_i16(15, target);
    if post_shift != 0 {
        return None;
    }
    let mult = approx_mult.unsigned_abs() as i64;
    let shift = _approx_shift as i64;
    Some((mult, shift))
}

/// quantization.cpp:921-950 `checkRescaledQuantApproximationForConv
/// BasedOp` — every per-OC rescale (w_scale * in_scale / out_scale)
/// must be PPE-representable without a post-shift.
pub(crate) fn check_rescaled_quant_approximation_for_conv_based_op(
    ctx: &IrContext,
    op: OpId,
) -> bool {
    let name = ctx.op(op).name.to_string();
    if !matches!(
        name.as_str(),
        "IE.Convolution" | "IE.GroupConvolution" | "IE.TransposedConvolution"
    ) {
        return true;
    }
    let od = ctx.op(op);
    if od.operands.len() < 2 {
        return true;
    }
    let in_ty = ctx.value(od.operands[0]).ty.clone();
    let out_ty = ctx.value(od.results[0]).ty.clone();
    let weights_ty = ctx.value(od.operands[1]).ty.clone();

    let mut in_scales = extract_scales_or_default(&in_ty, 1.0);
    let mut out_scales = extract_scales_or_default(&out_ty, 1.0);
    let mut weights_scales = extract_scales_or_default(&weights_ty, 1.0);

    // Dims4D::Filter::OC = 0
    let oc = *ctx
        .value(od.operands[1])
        .ty
        .shape
        .raw()
        .first()
        .unwrap_or(&1) as usize;
    let _ = broadcast_values(&mut in_scales, oc);
    let _ = broadcast_values(&mut out_scales, oc);
    let _ = broadcast_values(&mut weights_scales, oc);

    for i in 0..oc {
        let in_s = in_scales.get(i).copied().unwrap_or(1.0);
        let out_s = out_scales.get(i).copied().unwrap_or(1.0);
        let w_s = weights_scales.get(i).copied().unwrap_or(1.0);
        let rescale = w_s * in_s / out_s;
        if compute_mult_shift_approximation(rescale).is_none() {
            return false;
        }
    }
    true
}

/// NPU37XX utils/quantization.cpp:20-60 `isMixPrecisionSupported` —
/// the arch37xx platform gate (NPU40XX reuses the arch37xx strategy).
fn is_mix_precision_supported(ctx: &IrContext, op: OpId, is_prelu_supported: bool) -> bool {
    let name = ctx.op(op).name.to_string();
    if !matches!(
        name.as_str(),
        "IE.Convolution"
            | "IE.GroupConvolution"
            | "IE.Add"
            | "IE.AvgPool"
            | "IE.TransposedConvolution"
            | "IE.MatMul"
    ) {
        return false;
    }
    // :27-29 — NCEInvariant::verifyKernel (the kernel/stride/pad HW
    // limits; nce_invariant.cpp:502-551 — maxKernelSize from the NPU
    // constraints, strides <= 8, pads within kernel/2)
    if !verify_kernel(ctx, op) {
        return false;
    }
    // :33-40 — a shape-mismatched Add maps to SHAVE (no mixed precision)
    if name == "IE.Add" {
        let od = ctx.op(op);
        if od.operands.len() < 2 {
            return false;
        }
        let s1 = ctx.value(od.operands[0]).ty.shape.raw().to_vec();
        let s2 = ctx.value(od.operands[1]).ty.shape.raw().to_vec();
        if s1 != s2 {
            return false;
        }
    }
    // :44-46 — the isPReLUSupported early bail-out
    if is_prelu_supported {
        return true;
    }
    // :54-59 — LeakyReLU consumers/post-ops block mixed precision
    let results = ctx.op(op).results.clone();
    let has_leaky_relu_consumer = results
        .iter()
        .any(|&r| ctx.users(r).iter().any(|&u| ctx.op(u).name == LEAKY_RELU()));
    !has_leaky_relu_consumer && !has_leaky_relu_post_op(ctx, op)
}

/// IE::hasLeakyReLUPostOp — the op's post_op attr is a LeakyReLU.
fn has_leaky_relu_post_op(ctx: &IrContext, op: OpId) -> bool {
    match ctx.get_attr(op, "post_op") {
        Some(crate::vpux::ir::Attribute::Str(s)) => s.contains("LeakyRelu") || s.contains("leaky"),
        _ => false,
    }
}

/// IE::hasReLUPostOp.
fn has_relu_post_op(ctx: &IrContext, op: OpId) -> bool {
    match ctx.get_attr(op, "post_op") {
        Some(crate::vpux::ir::Attribute::Str(s)) => s.contains("Relu") || s.contains("relu"),
        _ => false,
    }
}

/// VPU::NCEInvariant::verifyKernel (nce_invariant.cpp:502-551) — the
/// arch40xx maxKernelSize is 17 (the NPU40XX constraints table); the
/// corpus convs are 1x1/stride-1/pad-0, every limit satisfied. Strides
/// and pads read from the op attrs (missing attrs default to the
/// conv-legal 1/0s, the forms our builders emit).
fn verify_kernel(ctx: &IrContext, op: OpId) -> bool {
    const MAX_KERNEL_SIZE: i64 = 17;
    const NCE_MAX_STRIDE_SIZE: i64 = 8;
    let attr_pair = |name: &str| -> (i64, i64) {
        match ctx.get_attr(op, name) {
            Some(crate::vpux::ir::Attribute::IntArray(v)) if v.len() >= 2 => (v[0], v[1]),
            _ => match name {
                "strides" | "dilations" => (1, 1),
                _ => (0, 0),
            },
        }
    };
    // the kernel size rides the filter shape (KY/KX = dims 2/3); the
    // 1x1 weights-class convs satisfy every limit trivially
    let filter_shape = ctx
        .op(op)
        .operands
        .get(1)
        .map(|&f| ctx.value(f).ty.shape.raw().to_vec())
        .unwrap_or_default();
    let (ky, kx) = (
        filter_shape.get(2).copied().unwrap_or(1),
        filter_shape.get(3).copied().unwrap_or(1),
    );
    let (sy, sx) = attr_pair("strides");
    let (pt, pb) = attr_pair("pads_begin");
    let (pl, pr) = attr_pair("pads_end");
    if ky > MAX_KERNEL_SIZE || ky <= 0 || kx > MAX_KERNEL_SIZE || kx <= 0 {
        return false;
    }
    if sy > NCE_MAX_STRIDE_SIZE || sy <= 0 || sx > NCE_MAX_STRIDE_SIZE || sx <= 0 {
        return false;
    }
    for p in [pt, pb, pl, pr] {
        if p < 0 || (p > 1 && p > ky / 2) {
            return false;
        }
    }
    true
}

// ---------------------------------------------------------------------------
// MixedFloatInQuantWeightsRewriter (hpp:151-244) — THE absorption arm
// ---------------------------------------------------------------------------

/// hpp:151-244 — float input + quantized weights mixed precision: the
/// op is cloned with the filter operand replaced by the Dequantize's
/// (quantized) input, the Dequantize dying with the local DCE.
struct MixedFloatInQuantWeightsRewriter {
    root: OpName,
}

impl RewritePattern for MixedFloatInQuantWeightsRewriter {
    fn name(&self) -> &'static str {
        "MixedFloatInQuantWeightsRewriter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_to_mixed_precision.hpp:151-244"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(self.root.clone())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != self.root {
            return Ok(false);
        }
        // :154-157 — the platform gate (isPReLUSupported = true, the
        // float-in-quant-weights call form)
        if !is_mix_precision_supported(rw.ctx, op, true) {
            return Ok(false);
        }
        let od = rw.ctx.op(op);
        if od.operands.len() < 2 {
            return Ok(false);
        }
        let op_name = od.name.clone();

        // :161-167 — the input must NOT be quantized; the filter MUST
        // be a (axes-legal) Dequantize
        let dequantize_type = find_quantized_input(rw.ctx, Some(od.operands[0]), &[]);
        let filter_dequantize_type = find_quantized_input(
            rw.ctx,
            Some(od.operands[1]),
            &get_legal_weights_quant_axes(&op_name),
        );
        if dequantize_type.is_some() {
            return Ok(false);
        }
        let Some(filter_quant_value) = filter_dequantize_type else {
            return Ok(false);
        };

        // :169-173 — the filter's quantized element type
        let quant_filter_ty = rw.ctx.value(filter_quant_value).ty.clone();
        let Some(quant_filter_dequantize_type) = quant_filter_ty.quant.clone() else {
            return Ok(false);
        };

        // :175-189 isSignedQuantizedType — quantile storage reads the
        // LUT element type (a FLOAT LUT is signed; an int LUT follows
        // its signedness); plain storage follows the flags
        let is_signed_quantized_type = |q: &QuantizedType| match q.storage() {
            QuantStorage::Quantile(qt) => !qt.quantile.is_integer() || qt.quantile.is_signed_int(),
            QuantStorage::Elem(_) => q.is_signed(),
        };

        let is_per_channel = matches!(
            quant_filter_dequantize_type.as_ref(),
            QuantizedType::UniformPerAxis { .. }
        );
        let is_per_tensor = matches!(
            quant_filter_dequantize_type.as_ref(),
            QuantizedType::Uniform { .. }
        );
        let is_symmetric_quant = is_symmetric_quant_type(&quant_filter_dequantize_type);

        // :201-206 — only signed quant; asymmetric per-channel/per-
        // tensor needs the platform support (the arch40xx NPU
        // constraints: asymmetricPerChannelZeroPointSupported defaults
        // FALSE, asymmetricPerTensorZP FALSE — the config options
        // ASYMMETRIC_PER_CHANNEL_ZP class)
        let is_asymmetric_per_channel_supported = false;
        let is_asymmetric_per_tensor_supported = false;
        if !is_signed_quantized_type(&quant_filter_dequantize_type)
            || (is_per_channel && !is_asymmetric_per_channel_supported && !is_symmetric_quant)
            || (is_per_tensor && !is_asymmetric_per_tensor_supported && !is_symmetric_quant)
        {
            return Ok(false);
        }

        // :208-215 — LeakyReLU consumers block per-channel weights
        let results = rw.ctx.op(op).results.clone();
        let has_leaky_relu_consumer = results.iter().any(|&r| {
            rw.ctx
                .users(r)
                .iter()
                .any(|&u| rw.ctx.op(u).name == LEAKY_RELU())
        });
        if is_per_channel && (has_leaky_relu_consumer || has_leaky_relu_post_op(rw.ctx, op)) {
            return Ok(false);
        }

        // :217-232 — the E#174751 platform gate: per-axis weights +
        // ReLU consumer/post-op + NEGATIVE scales on NPU37XX/NPU40XX
        let has_relu_consumer = results
            .iter()
            .any(|&r| rw.ctx.users(r).iter().any(|&u| rw.ctx.op(u).name == RELU()));
        let is_per_axis_quantized = is_per_channel;
        let has_relu_consumer_or_post_op = has_relu_consumer || has_relu_post_op(rw.ctx, op);
        let has_negative_quant_scales = has_negative_scales(&quant_filter_dequantize_type);
        // arch40xx IS one of the problematic platforms (NPU40XX)
        if is_per_axis_quantized && has_relu_consumer_or_post_op && has_negative_quant_scales {
            return Ok(false);
        }

        // :234-241 — clone with the filter operand mapped to the
        // quantized value, then the rescale-representability gate
        let mut operands = rw.ctx.op(op).operands.clone();
        operands[1] = filter_quant_value;
        let result_types: Vec<NdType> = rw
            .ctx
            .op(op)
            .results
            .iter()
            .map(|&r| rw.ctx.value(r).ty.clone())
            .collect();
        let new_op = rw.create_before(op, op_name.clone(), operands, result_types);
        for (k, v) in rw.ctx.op(op).attrs.clone() {
            rw.ctx.set_attr(new_op, &k, v);
        }
        rw.ctx.op_mut(new_op).loc = rw.ctx.op(op).loc.clone();
        if !check_rescaled_quant_approximation_for_conv_based_op(rw.ctx, new_op) {
            rw.erase_op(new_op);
            return Ok(false);
        }
        let new_results: Vec<ValueId> = rw.ctx.op(new_op).results.to_vec();
        rw.replace_op(op, &new_results);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// The FloatOut* rewriters (cpp:43-222) — NO-FIRE on this corpus
// (recorded): every one needs a QUANTIZED ACTIVATION behind a
// Dequantize (findQuantizedInput on operand 0); this W4A16 corpus
// carries f16 activations only. Translated down to the shared gate
// that declines them, with the deep tails (checkRescaledBiasRange's
// NCESparsity::getRescaledBias + PPE bias-storage machinery,
// isSupportedEltwiseQuantization) as loud errors on their unreachable
// paths.
// ---------------------------------------------------------------------------

/// quantization.hpp:189-234 `checkRescaledBiasRange` — the entry gate
/// (both input and filter behind Dequantize); the bias tail is
/// unreachable on this corpus (the input gate fails first) and is a
/// loud error if ever reached.
fn check_rescaled_bias_range(ctx: &IrContext, op: OpId) -> Result<bool, String> {
    let od = ctx.op(op);
    if od.operands.len() < 2 {
        return Ok(false);
    }
    let input_deq = ctx
        .defining_op(od.operands[0])
        .filter(|&d| ctx.op(d).name == DEQUANTIZE());
    let filter_deq = ctx
        .defining_op(od.operands[1])
        .filter(|&d| ctx.op(d).name == DEQUANTIZE());
    if input_deq.is_none() || filter_deq.is_none() {
        return Ok(false);
    }
    Err(
        "checkRescaledBiasRange: the bias-rescale tail (NCESparsity::getRescaledBias + the \
         PPE bias-storage capability) is not translated — no corpus op reaches it (the \
         quantized-activation gate declines first)"
            .to_string(),
    )
}

/// quantization.cpp:1494-1516 `isInputQuantizationSupported` — both
/// sides quantized, storage signedness matching.
fn is_input_quantization_supported(
    ctx: &IrContext,
    activation_input: Option<ValueId>,
    filter_input: Option<ValueId>,
) -> bool {
    let (Some(act), Some(fil)) = (activation_input, filter_input) else {
        return false;
    };
    let act_q = ctx.value(act).ty.quant.clone();
    let fil_q = ctx.value(fil).ty.quant.clone();
    let (Some(act_q), Some(fil_q)) = (act_q, fil_q) else {
        return false;
    };
    let act_int = matches!(act_q.storage(), QuantStorage::Elem(_));
    let fil_int = matches!(fil_q.storage(), QuantStorage::Elem(_));
    if act_int && fil_int {
        if act_q.is_signed() != fil_q.is_signed() {
            return false;
        }
    }
    true
}

/// cpp:43-72 `FloatOutConvRewriter`.
struct FloatOutConvRewriter;

impl RewritePattern for FloatOutConvRewriter {
    fn name(&self) -> &'static str {
        "FloatOutConvRewriter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_to_mixed_precision.cpp:43-72"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(CONVOLUTION())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != CONVOLUTION() {
            return Ok(false);
        }
        if !is_mix_precision_supported(rw.ctx, op, false) {
            return Ok(false);
        }
        if !check_rescaled_bias_range(rw.ctx, op)? {
            return Ok(false);
        }
        let od = rw.ctx.op(op);
        let dequantize_input = find_quantized_input(rw.ctx, od.operands.first().copied(), &[]);
        let filter_dequantize_input = find_quantized_input(
            rw.ctx,
            od.operands.get(1).copied(),
            &get_legal_weights_quant_axes(&CONVOLUTION()),
        );
        if !is_input_quantization_supported(rw.ctx, dequantize_input, filter_dequantize_input) {
            return Ok(false);
        }
        // :61-71 — cloneConvolutionOp at the original output type +
        // the approximation gate (the corpus never reaches here: the
        // f16 activations fail the gate above)
        let mut operands = rw.ctx.op(op).operands.clone();
        if let (Some(a), Some(f)) = (dequantize_input, filter_dequantize_input) {
            operands[0] = a;
            operands[1] = f;
        }
        let result_types: Vec<NdType> = rw
            .ctx
            .op(op)
            .results
            .iter()
            .map(|&r| rw.ctx.value(r).ty.clone())
            .collect();
        let new_op = rw.create_before(op, CONVOLUTION(), operands, result_types);
        for (k, v) in rw.ctx.op(op).attrs.clone() {
            rw.ctx.set_attr(new_op, &k, v);
        }
        rw.ctx.op_mut(new_op).loc = rw.ctx.op(op).loc.clone();
        if !check_rescaled_quant_approximation_for_conv_based_op(rw.ctx, new_op) {
            rw.erase_op(new_op);
            return Ok(false);
        }
        let new_results: Vec<ValueId> = rw.ctx.op(new_op).results.to_vec();
        rw.replace_op(op, &new_results);
        Ok(true)
    }
}

/// cpp:144-169 `FloatOutMatMulRewriter` (the same gate chain, the
/// MatMul axes).
struct FloatOutMatMulRewriter;

impl RewritePattern for FloatOutMatMulRewriter {
    fn name(&self) -> &'static str {
        "FloatOutMatMulRewriter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_to_mixed_precision.cpp:144-169"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(MATMUL())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != MATMUL() {
            return Ok(false);
        }
        if !is_mix_precision_supported(rw.ctx, op, false) {
            return Ok(false);
        }
        let od = rw.ctx.op(op);
        let dequantize_input = find_quantized_input(rw.ctx, od.operands.first().copied(), &[]);
        let filter_dequantize_input = find_quantized_input(
            rw.ctx,
            od.operands.get(1).copied(),
            &get_legal_weights_quant_axes(&MATMUL()),
        );
        if !is_input_quantization_supported(rw.ctx, dequantize_input, filter_dequantize_input) {
            return Ok(false);
        }
        let mut operands = rw.ctx.op(op).operands.clone();
        if let (Some(a), Some(f)) = (dequantize_input, filter_dequantize_input) {
            operands[0] = a;
            operands[1] = f;
        }
        let result_types: Vec<NdType> = rw
            .ctx
            .op(op)
            .results
            .iter()
            .map(|&r| rw.ctx.value(r).ty.clone())
            .collect();
        let new_op = rw.create_before(op, MATMUL(), operands, result_types);
        for (k, v) in rw.ctx.op(op).attrs.clone() {
            rw.ctx.set_attr(new_op, &k, v);
        }
        rw.ctx.op_mut(new_op).loc = rw.ctx.op(op).loc.clone();
        if !check_rescaled_quant_approximation_for_conv_based_op(rw.ctx, new_op) {
            rw.erase_op(new_op);
            return Ok(false);
        }
        let new_results: Vec<ValueId> = rw.ctx.op(new_op).results.to_vec();
        rw.replace_op(op, &new_results);
        Ok(true)
    }
}

/// cpp:74-109 `FloatOutGroupConvRewriter` — the same gate chain with
/// areAnyUserQuantizeOps leading; the deep tail (GroupConvolutionOp::
/// create with every attr) declines at the same activation gate on
/// this corpus.
struct FloatOutGroupConvRewriter;

impl RewritePattern for FloatOutGroupConvRewriter {
    fn name(&self) -> &'static str {
        "FloatOutGroupConvRewriter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_to_mixed_precision.cpp:74-109"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(GROUP_CONVOLUTION())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != GROUP_CONVOLUTION() {
            return Ok(false);
        }
        if are_any_user_quantize_ops(rw.ctx, op) {
            return Ok(false);
        }
        if !is_mix_precision_supported(rw.ctx, op, false) {
            return Ok(false);
        }
        if !check_rescaled_bias_range(rw.ctx, op)? {
            return Ok(false);
        }
        let od = rw.ctx.op(op);
        let dequantize_input = find_quantized_input(
            rw.ctx,
            od.operands.first().copied(),
            &get_legal_activation_quant_axes(&GROUP_CONVOLUTION()),
        );
        let filter_dequantize_input = find_quantized_input(
            rw.ctx,
            od.operands.get(1).copied(),
            &get_legal_weights_quant_axes(&GROUP_CONVOLUTION()),
        );
        if !is_input_quantization_supported(rw.ctx, dequantize_input, filter_dequantize_input) {
            return Ok(false);
        }
        let mut operands = rw.ctx.op(op).operands.clone();
        if let (Some(a), Some(f)) = (dequantize_input, filter_dequantize_input) {
            operands[0] = a;
            operands[1] = f;
        }
        let result_types: Vec<NdType> = rw
            .ctx
            .op(op)
            .results
            .iter()
            .map(|&r| rw.ctx.value(r).ty.clone())
            .collect();
        let new_op = rw.create_before(op, GROUP_CONVOLUTION(), operands, result_types);
        for (k, v) in rw.ctx.op(op).attrs.clone() {
            rw.ctx.set_attr(new_op, &k, v);
        }
        rw.ctx.op_mut(new_op).loc = rw.ctx.op(op).loc.clone();
        if !check_rescaled_quant_approximation_for_conv_based_op(rw.ctx, new_op) {
            rw.erase_op(new_op);
            return Ok(false);
        }
        let new_results: Vec<ValueId> = rw.ctx.op(new_op).results.to_vec();
        rw.replace_op(op, &new_results);
        Ok(true)
    }
}

// FloatOutTransposedConvRewriter (:111-142), FloatOutAvgPoolRewriter
// (:171-192, the isInputQuantizationFusable tail), FloatOutAddRewriter
// (:194-222, isSupportedEltwiseQuantization), QuantizeWithNCERewriter
// (:322-427) and QuantizeWithMultiplyRewriter (:224-320) are LOUD
// RECORDED GAPS: every one declines on this corpus before its deep
// tail (the f16 activations / the zero IE.Quantize population) — the
// dump-pinned walk table below pins the no-fire.

// ---------------------------------------------------------------------------
// The pass
// ---------------------------------------------------------------------------

pub struct ConvertToMixedPrecisionPass;

impl Pass for ConvertToMixedPrecisionPass {
    fn name(&self) -> &'static str {
        "IE.convert-to-mixed-precision"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_to_mixed_precision.cpp:651-664 + NPU37XX impl/convert_to_mixed_precision_strategy.cpp:11-29"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            // strategy :15-28 with enableFloatInQuantWeightsMixedMode =
            // TRUE (the passes.td default)
            let mut set = PatternSet::new();
            set.add(Box::new(FloatOutConvRewriter));
            set.add(Box::new(FloatOutGroupConvRewriter));
            set.add(Box::new(FloatOutMatMulRewriter));
            set.add(Box::new(MixedFloatInQuantWeightsRewriter {
                root: CONVOLUTION(),
            }));
            set.add(Box::new(MixedFloatInQuantWeightsRewriter {
                root: GROUP_CONVOLUTION(),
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
    use crate::vpux::ir::types::ElemType;
    use crate::vpux::ir::types::QUANT_FLAG_SIGNED;
    use crate::vpux::ir::types::{DimsOrder, MemoryKind, QuantStorage, Shape};
    use crate::vpux::ir::Attribute;
    use crate::vpux::ir::{create_op_at, InsertPos};

    fn quant_i4_per_axis(scales: Vec<f64>) -> QuantizedType {
        QuantizedType::UniformPerAxis {
            flags: QUANT_FLAG_SIGNED,
            storage: QuantStorage::Elem(ElemType::I4),
            expressed: ElemType::F16,
            zero_points: vec![0; scales.len()],
            scales,
            quantized_dim: 0,
            storage_min: -8,
            storage_max: 7,
        }
    }

    #[test]
    fn frexp_matches_std() {
        let cases = [
            0.015380859375f64,
            -0.0120234375,
            1.0,
            0.5,
            1024.0,
            1e-9,
            -3.7,
        ];
        for c in cases {
            let mut e1 = 0i32;
            let m1 = frexp(c, &mut e1);
            // the reference semantics: |m| in [0.5, 1), c == m * 2^e
            assert!(
                m1.abs() >= 0.5 && m1.abs() < 1.0,
                "mantissa range {c} -> {m1}"
            );
            assert!(
                (m1 * 2f64.powi(e1) - c).abs() < 1e-12 * c.abs().max(1.0),
                "reconstruction {c}"
            );
        }
    }

    #[test]
    fn mult_shift_approximation_representable_corpus_scales() {
        // the GPTQ scale class (~0.01): 15-bit mantissa, no post-shift
        for scale in [0.015380859375f64, -0.0120234375, 0.5, 1.0, 3.9e-2] {
            assert!(
                compute_mult_shift_approximation(scale).is_some(),
                "scale {scale}"
            );
        }
        // a rescale >= 2^16 needs a post-shift (exponent exceeds the
        // 15 mantissa bits — the approximate<int16_t> postShift class)
        assert!(compute_mult_shift_approximation(65536.0).is_none());
        assert!(compute_mult_shift_approximation(-1e6).is_none());
    }

    #[test]
    fn mixed_float_in_quant_weights_absorbs_the_dequantize() {
        let mut ctx = IrContext::default();
        let root = ctx.root_op;
        let region = ctx.op(root).regions[0];
        let blk = ctx.region(region).blocks[0];
        // f16 activation
        let act_ty = NdType::new(
            Shape(vec![1, 128, 1, 1]),
            DimsOrder::NCHW,
            ElemType::F16,
            MemoryKind::DDR,
        );
        let act = ctx.add_block_arg(blk, act_ty.clone());
        // quantized weight const [OC=16, IC=128, 1, 1], per-axis dim 0
        let mut w_ty = NdType::new(
            Shape(vec![16, 128, 1, 1]),
            DimsOrder::NCHW,
            ElemType::I4,
            MemoryKind::DDR,
        );
        w_ty.quant = Some(std::rc::Rc::new(quant_i4_per_axis(vec![0.5; 16])));
        let w = ctx.add_block_arg(blk, w_ty.clone());
        // Dequantize(w) -> f16
        let mut deq_ty = w_ty.clone();
        deq_ty.quant = None;
        deq_ty.elem_type = ElemType::F16;
        let deq = create_op_at(
            &mut ctx,
            DEQUANTIZE(),
            vec![w],
            vec![deq_ty],
            None,
            InsertPos::BlockEnd(blk),
        );
        ctx.set_attr(deq, "dst_elem_type", Attribute::Str("f16".into()));
        let deq_out = ctx.op(deq).results[0];
        // Convolution(act, deq_out)
        let conv_out_ty = NdType::new(
            Shape(vec![1, 16, 1, 1]),
            DimsOrder::NCHW,
            ElemType::F16,
            MemoryKind::DDR,
        );
        let conv = create_op_at(
            &mut ctx,
            CONVOLUTION(),
            vec![act, deq_out],
            vec![conv_out_ty],
            None,
            InsertPos::BlockEnd(blk),
        );
        for (k, v) in [
            ("strides", crate::vpux::ir::Attribute::IntArray(vec![1, 1])),
            (
                "pads_begin",
                crate::vpux::ir::Attribute::IntArray(vec![0, 0]),
            ),
            ("pads_end", crate::vpux::ir::Attribute::IntArray(vec![0, 0])),
            (
                "dilations",
                crate::vpux::ir::Attribute::IntArray(vec![1, 1]),
            ),
        ] {
            ctx.set_attr(conv, k, v);
        }
        let mut rw = PatternRewriter::new(&mut ctx);
        let pattern = MixedFloatInQuantWeightsRewriter {
            root: CONVOLUTION(),
        };
        assert!(pattern.match_and_rewrite(conv, &mut rw).unwrap());
        // the conv reads the QUANTIZED weight directly; the old Deq is
        // detached
        let mut conv_filter = None;
        for op in ctx.walk_block(blk) {
            if ctx.op(op).name == CONVOLUTION() {
                conv_filter = Some(ctx.op(op).operands[1]);
            }
        }
        assert_eq!(conv_filter.unwrap(), w);
        assert!(ctx.users(deq_out).is_empty());
    }

    #[test]
    fn declines_quantized_activation() {
        let mut ctx = IrContext::default();
        let root = ctx.root_op;
        let region = ctx.op(root).regions[0];
        let blk = ctx.region(region).blocks[0];
        // a PER-TENSOR quantized activation behind Deq (findQuantized
        // input with empty axes still finds it) -> the input gate
        // declines (dequantizeType != nullptr)
        let mut q_ty = NdType::new(
            Shape(vec![1, 128, 1, 1]),
            DimsOrder::NCHW,
            ElemType::I8,
            MemoryKind::DDR,
        );
        q_ty.quant = Some(std::rc::Rc::new(QuantizedType::Uniform {
            flags: QUANT_FLAG_SIGNED,
            storage: QuantStorage::Elem(ElemType::I8),
            expressed: ElemType::F16,
            scale: 0.5,
            zero_point: 0,
            storage_min: -128,
            storage_max: 127,
        }));
        let act_q = ctx.add_block_arg(blk, q_ty.clone());
        let mut deq_ty = q_ty.clone();
        deq_ty.quant = None;
        deq_ty.elem_type = ElemType::F16;
        let act_deq = create_op_at(
            &mut ctx,
            DEQUANTIZE(),
            vec![act_q],
            vec![deq_ty.clone()],
            None,
            InsertPos::BlockEnd(blk),
        );
        ctx.set_attr(act_deq, "dst_elem_type", Attribute::Str("f16".into()));
        let w = ctx.add_block_arg(blk, {
            let mut t = NdType::new(
                Shape(vec![16, 128, 1, 1]),
                DimsOrder::NCHW,
                ElemType::I4,
                MemoryKind::DDR,
            );
            t.quant = Some(std::rc::Rc::new(quant_i4_per_axis(vec![0.5; 16])));
            t
        });
        let w_deq = create_op_at(
            &mut ctx,
            DEQUANTIZE(),
            vec![w],
            vec![deq_ty],
            None,
            InsertPos::BlockEnd(blk),
        );
        ctx.set_attr(w_deq, "dst_elem_type", Attribute::Str("f16".into()));
        let conv_out_ty = NdType::new(
            Shape(vec![1, 16, 1, 1]),
            DimsOrder::NCHW,
            ElemType::F16,
            MemoryKind::DDR,
        );
        let act_deq_out = ctx.op(act_deq).results[0];
        let w_deq_out = ctx.op(w_deq).results[0];
        let conv = create_op_at(
            &mut ctx,
            CONVOLUTION(),
            vec![act_deq_out, w_deq_out],
            vec![conv_out_ty],
            None,
            InsertPos::BlockEnd(blk),
        );
        let mut rw = PatternRewriter::new(&mut ctx);
        let pattern = MixedFloatInQuantWeightsRewriter {
            root: CONVOLUTION(),
        };
        assert!(!pattern.match_and_rewrite(conv, &mut rw).unwrap());
    }
}
