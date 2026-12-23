//! SplitFakeQuant — 1:1 from
//! `dialect/IE/transforms/passes/split_fake_quant.cpp`
//! (the arch40xx LowPrecision member, NPU40XX/dialect/IE/transforms/
//! pipelines.cpp:56 — after the block head, before the :54
//! canonicalizer; THE B MEMBER of the (j.14) G chain).
//!
//! SplitFakeQuant converts the weights FakeQuantize ops back into the
//! quantize/dequantize forms the rest of the pipeline consumes:
//! - `UseQuantDequant` (:240-356) — non-const input →
//!   Quantize [QuantizeCast] Dequantize
//! - `UseConstDequant` (:358-706) — CONST input → the raw-storage
//!   weight const + `IE.DynamicDequantize{vpux.synthetic_dyn_dequant}`
//!   (the ccdd state: raw si4 consts + f32 scale + integer zp)
//!
//! THIS TRANSLATION covers the UseConstDequant arm — the corpus path
//! (the (j.14) A member's FQ products: integer storage bases, so the
//! numeric Content::quantize arm is skipped by the reference's own
//! `inputAlreadyInStorageForm` gate). The UseQuantDequant arm and the
//! float-weights workaround (:425-461, the rescale/identity const
//! rebuild for non-integer bases with non-splat in-bounds) are loud
//! recorded gaps — no corpus FQ matches them.
//!
//! The getScalesAndZeroPointsFromContentAttr recompute fallback
//! (:618-637) is also a recorded gap: the A member always stamps the
//! `vpux.fq_precise_scales`/`vpux.fq_precise_zero_points` attrs the
//! primary path reads.

use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{
    DimsOrder, ElemType, NdType, QuantStorage, QuantizedType, QUANT_FLAG_SIGNED,
};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::convert_const_dynamic_dequantize_to_dequantize::read_const_as_doubles;
use crate::vpux::passes::drivers::collect_ops_and_apply_patterns;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const FAKE_QUANTIZE: fn() -> OpName = || OpName::new("IE", "FakeQuantize");
const DYNAMIC_DEQUANTIZE: fn() -> OpName = || OpName::new("IE", "DynamicDequantize");
const DECLARE: fn() -> OpName = || OpName::new("const", "Declare");

fn result_of(ctx: &IrContext, op: OpId) -> ValueId {
    ctx.op(op).results[0]
}

/// Content::getValues over a sub-byte/byte integer storage — the flat
/// element unpack (little-endian nibble packing for the 4-bit classes:
/// element 2i in the low nibble of byte i, 2i+1 in the high).
pub(crate) fn unpack_storage_values(bytes: &[u8], elem: ElemType) -> Option<Vec<i64>> {
    let bits = elem.bit_width();
    let n = bytes.len() * 8 / bits as usize;
    let signed = elem.is_signed_int();
    let mut out = Vec::with_capacity(n);
    match bits {
        8 => {
            for &b in bytes {
                out.push(if signed { b as i8 as i64 } else { b as i64 });
            }
        }
        16 => {
            for w in bytes.chunks_exact(2) {
                let v = u16::from_le_bytes([w[0], w[1]]);
                out.push(if signed { v as i16 as i64 } else { v as i64 });
            }
        }
        4 => {
            for &b in bytes {
                for shift in [0u8, 4] {
                    let v = (b >> shift) & 0xF;
                    out.push(if signed {
                        (((v as i8) << 4) >> 4) as i64
                    } else {
                        v as i64
                    });
                }
            }
        }
        2 => {
            for &b in bytes {
                for shift in [0u8, 2, 4, 6] {
                    let v = (b >> shift) & 0x3;
                    out.push(if signed {
                        (((v as i8) << 6) >> 6) as i64
                    } else {
                        v as i64
                    });
                }
            }
        }
        _ => return None,
    }
    Some(out)
}

/// Content::dequantize — real = (storage - zp) * scale, the zp/scale
/// per the quantized dimension (per-axis) or per-tensor; the product
/// bytes at the expressed element (f16/f32).
pub(crate) fn dequantize_values(
    storage: &[i64],
    shape: &[i64],
    scales: &[f64],
    zps: &[i64],
    quant_dim: usize,
    expressed: ElemType,
) -> Vec<u8> {
    let post: i64 = shape
        .get(quant_dim + 1..)
        .map(|s| s.iter().product())
        .unwrap_or(1);
    let dim_size = *shape.get(quant_dim).unwrap_or(&1);
    let mut out = Vec::with_capacity(storage.len() * (expressed.bit_width() as usize / 8));
    for (i, &s) in storage.iter().enumerate() {
        let ch = ((i as i64) / post).rem_euclid(dim_size.max(1)) as usize;
        let scale = scales[ch.min(scales.len() - 1)];
        let zp = zps[ch.min(zps.len() - 1)];
        let real = (s as f64 - zp as f64) * scale;
        match expressed {
            ElemType::F16 => out.extend_from_slice(
                &crate::vpux::passes::convert_precision_to_fp::f32_to_f16_bits(real as f32)
                    .to_le_bytes(),
            ),
            ElemType::F32 => out.extend_from_slice(&(real as f32).to_le_bytes()),
            _ => out.extend_from_slice(&(real as f64).to_le_bytes()),
        }
    }
    out
}

fn const_def(ctx: &IrContext, v: ValueId) -> Option<OpId> {
    let def = ctx.defining_op(v)?;
    if ctx.op(def).name == DECLARE() {
        Some(def)
    } else {
        None
    }
}

/// The const's EFFECTIVE base element — the storage element a folded
/// CastElemType left behind, or the declared element
/// (getEffectiveBaseElemType :66-93).
fn effective_base_elem(ctx: &IrContext, def: OpId) -> ElemType {
    crate::vpux::dialect::ie::storage_elem_of(ctx, def)
        .unwrap_or_else(|| ctx.value(result_of(ctx, def)).ty.elem_type)
}

/// isStorageFormElemType (:95-97) — integer / quantile / low-fp bases
/// are already in storage form (this substrate: the integer classes).
fn is_storage_form_elem(elem: ElemType) -> bool {
    elem.is_integer()
}

/// getStorageParams(ctx, levels, isSigned) — the (min, max, storage)
/// triple for a levels count (utils/quantization.cpp:929-963): levels
/// 4/16/256/65536 -> i2/i4/i8/i16 at the signedness.
fn storage_params_for_levels(levels: i64, is_signed: bool) -> Option<(i64, i64, ElemType)> {
    // utils/quantization.cpp:900-975 getStorageParams — the levels
    // switch (255's signed arm is [-127, 127], NOT the storage type's
    // [-128, 127]; 2 rides u8/i8 per E#24341)
    let (bits, mn, mx) = match levels {
        4 => (2u32, -2i64, 1i64),
        16 => (4, -8, 7),
        15 => (4, -7, 7),
        255 => (8, -127, 127),
        256 => (8, -128, 127),
        65536 => (16, -32768, 32767),
        2 => (8, 0, 1),
        _ => return None,
    };
    let (elem, mn, mx) = if is_signed {
        (ElemType::from_name(&format!("i{bits}"))?, mn, mx)
    } else {
        (
            ElemType::from_name(&format!("u{bits}"))?,
            0,
            (levels - 1).max(0),
        )
    };
    Some((mn, mx, elem))
}

/// isLowPrecisionTypeRange — the FQ input interval equals the natural
/// range of the target storage type (the A member's [-8, 7] @ 16 form).
fn is_low_precision_type_range(low: f64, high: f64, levels: i64, is_signed: bool) -> bool {
    match storage_params_for_levels(levels, is_signed) {
        Some((mn, mx, _)) => (low as i64) == mn && (high as i64) == mx,
        None => false,
    }
}

/// utils/quantization.cpp:724-795 `vpux::calcScaleAndZeroPoint` — the
/// scale/zp derivation for ONE (rMin, rMax) range at a (qMin, qMax)
/// storage interval. The failure arms are LOAD-BEARING here (they are
/// the reference's decline path for the lm_head/embed class): the
/// degenerate single-scalar range (scale=rMin, zp 0 / the negative
/// scalar's zp=2 LLVM workaround), the range-without-zero failure
/// (negative zps are unsupported in the DPU PPE), the tiny-scale
/// epsilon clamps, and the qMin-offset zp `round(qMin - rMin/scale)`
/// (NOT `-rMin/scale` — the offset matters for signed storages).
fn calc_scale_and_zero_point(q_min: f64, q_max: f64, r_min: f64, r_max: f64) -> Option<(f64, i64)> {
    let eps = f64::EPSILON;
    // :733-747 — the single-scalar range [r, r]
    if (r_max - r_min).abs() < eps {
        let scale = r_min;
        if scale.abs() < eps {
            return Some((1.0, 0));
        }
        if scale >= eps {
            return Some((scale, 0));
        }
        if scale <= -eps {
            return Some((scale * -1.0, 2));
        }
        return None; // "Unhandled scale value"
    }
    // :749-756 — ranges without value zero generate a negative
    // zero-point which is not supported in the DPU PPE pipeline
    let contains_zero = (r_min <= 0.0 && r_max >= 0.0) || (r_min >= 0.0 && r_max <= 0.0);
    if !contains_zero {
        return None;
    }
    // :758-772 — the scale + the tiny-scale epsilon clamps
    let scale = (r_max - r_min) / (q_max - q_min);
    let min_scale = eps;
    if scale.abs() < min_scale {
        return Some(if scale < 0.0 {
            (-min_scale, 0)
        } else {
            (min_scale, 0)
        });
    }
    // :774-777 — the (|scale| <= eps) arm is dead after the clamp arm
    // above (kept for line parity with :774)
    if scale.abs() <= eps {
        return None;
    }
    // :784-788 — the zero point, WITH the qMin offset
    let x = q_min - r_min / scale;
    Some((scale, x.round() as i64))
}

/// IE::broadcastRange (dialect/IE/utils/quantization.hpp:28-51) over
/// the folded bounds VALUES: equal sizes pass through; NUMPY
/// replicates the size-1 side (any other size mismatch is a throw in
/// the reference — a failure here); NONE_OR_EXPLICIT leaves both
/// unchanged (the caller's zip then truncates at the shorter side,
/// std::zip semantics).
fn broadcast_range_vals(
    low: &mut Vec<f64>,
    high: &mut Vec<f64>,
    numpy: bool,
) -> Result<(), String> {
    if low.len() == high.len() {
        return Ok(());
    }
    if !numpy {
        return Ok(());
    }
    let n = low.len().max(high.len());
    let (replicate_low, splat) = if low.len() < high.len() {
        (true, *low.first().ok_or("empty low bounds")?)
    } else {
        (false, *high.first().ok_or("empty high bounds")?)
    };
    let src = if replicate_low { &high } else { &low };
    if src.len() == 1 {
        // degenerate: both sides size-1 vs size-1 cannot reach here
        return Err("broadcastRange: both sides are size 1".into());
    }
    let out = vec![splat; n];
    if replicate_low {
        *low = out;
    } else {
        *high = out;
    }
    Ok(())
}

/// `getScalesAndZeroPointsFromContentAttr` (dialect/IE/utils/
/// quantization.cpp:337-408) over the folded bounds values: the
/// storage interval from (levels, isSigned), the value broadcast,
/// then per-element calcScaleAndZeroPoint — ANY element failure fails
/// the whole derivation.
pub(crate) fn get_scales_and_zero_points(
    low_vals: &[f64],
    high_vals: &[f64],
    levels: i64,
    is_signed: bool,
    numpy: bool,
) -> Option<(Vec<f64>, Vec<i64>)> {
    let (mn, mx, _) = storage_params_for_levels(levels, is_signed)?;
    let mut lows = low_vals.to_vec();
    let mut highs = high_vals.to_vec();
    broadcast_range_vals(&mut lows, &mut highs, numpy).ok()?;
    if lows.len() != highs.len() {
        return None; // "Low values size should equal high values size"
    }
    let mut scales = Vec::with_capacity(lows.len());
    let mut zps = Vec::with_capacity(lows.len());
    for (&l, &h) in lows.iter().zip(highs.iter()) {
        let (s, z) = calc_scale_and_zero_point(mn as f64, mx as f64, l, h)?;
        scales.push(s);
        zps.push(z);
    }
    Some((scales, zps))
}

/// `IE::broadcastEltwiseShape` over two shapes (the numpy
/// right-aligned form): pad the shorter with leading 1s, then the
/// per-dim broadcast; a mismatch on two non-1 dims fails.
fn broadcast_shapes(a: &[i64], b: &[i64]) -> Option<Vec<i64>> {
    let (long, short) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    let mut out = Vec::with_capacity(long.len());
    for i in 0..long.len() {
        let s = if i + short.len() >= long.len() {
            short[i + short.len() - long.len()]
        } else {
            1
        };
        let l = long[i];
        out.push(if l == s {
            l
        } else if l == 1 {
            s
        } else if s == 1 {
            l
        } else {
            return None;
        });
    }
    Some(out)
}

/// `IE::getQuantizedDimension` (quantization.cpp:246-263): the single
/// non-1 dim of the broadcast shape.
fn get_quantized_dimension(low_shape: &[i64], high_shape: &[i64]) -> Option<usize> {
    let bc = broadcast_shapes(low_shape, high_shape)?;
    let mut dim: Option<usize> = None;
    for (i, &d) in bc.iter().enumerate() {
        if d != 1 {
            if dim.is_some() {
                return None;
            }
            dim = Some(i);
        }
    }
    dim
}

/// `containsValueZero` (split_fake_quant.cpp:127-137) — every
/// broadcast (low, high) pair's range contains zero (the rMin > rMax
/// negative-scale signaling ranges count as containing zero).
fn contains_value_zero(low_vals: &[f64], high_vals: &[f64], numpy: bool) -> bool {
    let contains_zero =
        |low: f64, high: f64| (low <= 0.0 && high >= 0.0) || (low >= 0.0 && high <= 0.0);
    let mut lows = low_vals.to_vec();
    let mut highs = high_vals.to_vec();
    if broadcast_range_vals(&mut lows, &mut highs, numpy).is_err() {
        return false;
    }
    lows.iter().zip(&highs).all(|(&l, &h)| contains_zero(l, h))
}

/// `isScalar` (split_fake_quant.cpp:156-162) — every broadcast IN
/// (low, high) pair is a single scalar (|high - low| < eps): handled
/// separately, zero value not required (ZP=0, scale=scalar).
fn fq_is_scalar(low_vals: &[f64], high_vals: &[f64], numpy: bool) -> bool {
    let mut lows = low_vals.to_vec();
    let mut highs = high_vals.to_vec();
    if broadcast_range_vals(&mut lows, &mut highs, numpy).is_err() {
        return false;
    }
    lows.iter()
        .zip(&highs)
        .all(|(&l, &h)| (h - l).abs() < f64::EPSILON)
}

/// The minimal getQuantizedType (fake_quantize_utils.cpp:262-341 →
/// quantization.cpp:109-200) — the MILE-15 FAITHFUL FORM: the
/// scale/zp pairs come from getScalesAndZeroPointsFromContentAttr
/// (calcScaleAndZeroPoint per element — the qMin-offset zp and the
/// failure arms), per-axis iff either bound is non-splat, the
/// equal-zp gate under !ignoreZPCheck, and the quantized dim from the
/// broadcast shape (getQuantizedDimension). NOTE the reference's
/// levels arm carries NO zp-in-storage-range check — the without-zero
/// declines surface as calcScaleAndZeroPoint failures here.
#[allow(clippy::too_many_arguments)]
pub(crate) fn get_quantized_type(
    low_vals: &[f64],
    high_vals: &[f64],
    low_shape: &[i64],
    high_shape: &[i64],
    levels: i64,
    expressed: ElemType,
    is_signed: bool,
    ignore_zp_check: bool,
    numpy: bool,
) -> Option<QuantizedType> {
    let flags = if is_signed { QUANT_FLAG_SIGNED } else { 0 };
    let (mn, mx, storage) = storage_params_for_levels(levels, is_signed)?;
    let storage = QuantStorage::Elem(storage);
    let (scales, zps) = get_scales_and_zero_points(low_vals, high_vals, levels, is_signed, numpy)?;
    let splat_low = low_vals.windows(2).all(|w| w[0] == w[1]);
    let splat_high = high_vals.windows(2).all(|w| w[0] == w[1]);
    let is_per_axis = !splat_low || !splat_high;
    if !is_per_axis {
        return Some(QuantizedType::Uniform {
            flags,
            storage,
            expressed,
            scale: scales[0],
            zero_point: zps[0],
            storage_min: mn,
            storage_max: mx,
        });
    }
    // per-axis: the equal-zp gate (only under !ignoreZPCheck) + the
    // quantized dim from the broadcast shape
    if !ignore_zp_check && !zps.windows(2).all(|w| w[0] == w[1]) {
        return None;
    }
    let quant_dim = get_quantized_dimension(low_shape, high_shape)? as i32;
    Some(QuantizedType::UniformPerAxis {
        flags,
        storage,
        expressed,
        scales,
        zero_points: zps,
        quantized_dim: quant_dim,
        storage_min: mn,
        storage_max: mx,
    })
}

/// hasFQSameZeroPoint (quantization.cpp:952-989) — the MILE-15
/// FAITHFUL FORM: the zps from getScalesAndZeroPointsFromContentAttr
/// with isSigned=false on the IN and the OUT bounds separately; both
/// must be all-equal. A failure of either derivation (the
/// range-without-zero class) is `false` — MULTI-zero-point, the
/// const_dequantized arm's gate.
#[allow(clippy::too_many_arguments)]
fn has_fq_same_zero_point(
    in_low_vals: &[f64],
    in_high_vals: &[f64],
    _in_low_shape: &[i64],
    _in_high_shape: &[i64],
    out_low_vals: &[f64],
    out_high_vals: &[f64],
    _out_low_shape: &[i64],
    _out_high_shape: &[i64],
    levels: i64,
    expressed: ElemType,
    numpy: bool,
) -> bool {
    let _ = expressed;
    let Some((_, in_zps)) =
        get_scales_and_zero_points(in_low_vals, in_high_vals, levels, false, numpy)
    else {
        return false;
    };
    if !in_zps.windows(2).all(|w| w[0] == w[1]) {
        return false;
    }
    let Some((_, out_zps)) =
        get_scales_and_zero_points(out_low_vals, out_high_vals, levels, false, numpy)
    else {
        return false;
    };
    out_zps.windows(2).all(|w| w[0] == w[1])
}

/// The UseConstDequant pattern (:358-706 — the const-weights arm).
struct UseConstDequant;

impl RewritePattern for UseConstDequant {
    fn name(&self) -> &'static str {
        "split-fake-quant-use-const-dequant"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/split_fake_quant.cpp:358-706"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(FAKE_QUANTIZE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != FAKE_QUANTIZE() {
            return Ok(false);
        }
        let operands = rw.ctx.op(op).operands.clone();
        if operands.len() != 5 {
            return Err(format!(
                "SplitFakeQuant: IE.FakeQuantize with {} operands (expected 5)",
                operands.len()
            ));
        }
        // shouldConvertFakeQuantizeOpForSplit (:164-201): the four
        // bounds must be consts; the without-zero-range + non-scalar
        // decline; both quantized types derivable (ignoreZPCheck —
        // const input)
        let (Some(in_const), Some(_in_low), Some(_in_high), Some(_out_low), Some(_out_high)) = (
            const_def(rw.ctx, operands[0]),
            const_def(rw.ctx, operands[1]),
            const_def(rw.ctx, operands[2]),
            const_def(rw.ctx, operands[3]),
            const_def(rw.ctx, operands[4]),
        ) else {
            return Ok(false);
        };
        let real_ty = rw.ctx.value(operands[0]).ty.clone();
        let real_elem = real_ty.elem_type;
        let levels = match rw.ctx.get_attr(op, "levels_or_low_fp_type") {
            Some(Attribute::Int { value, .. }) => *value,
            _ => return Ok(false), // the low-fp TypeAttr form — future surface
        };
        let in_low_vals = read_const_as_doubles(rw.ctx, operands[1])?.unwrap_or_default();
        let in_high_vals = read_const_as_doubles(rw.ctx, operands[2])?.unwrap_or_default();
        let out_low_vals = read_const_as_doubles(rw.ctx, operands[3])?.unwrap_or_default();
        let out_high_vals = read_const_as_doubles(rw.ctx, operands[4])?.unwrap_or_default();
        let in_low_shape = rw.ctx.value(operands[1]).ty.shape.raw().to_vec();
        let out_low_shape = rw.ctx.value(operands[3]).ty.shape.raw().to_vec();
        let in_high_shape = rw.ctx.value(operands[2]).ty.shape.raw().to_vec();
        let out_high_shape = rw.ctx.value(operands[4]).ty.shape.raw().to_vec();
        // the FQ's auto_broadcast (getAutoBroadcast — every FQ on this
        // corpus is NUMPY, stamped by the A member)
        let numpy = matches!(rw.ctx.get_attr(op, "auto_broadcast"), Some(Attribute::Str(s)) if s == "NUMPY");
        // :175 — hasRangeWithoutZero && !isScalar: the #E-122320
        // decline (per-channel quantization whose ranges lack value
        // zero produce negative zps, unsupported on the DPU PPE) — the
        // FQ stays legal and is consumed by later members (the
        // lm_head/embed class). THE MILE-15 DECLINE: faithful now that
        // the zp/scale consts carry their true payloads.
        let has_range_without_zero = !contains_value_zero(&in_low_vals, &in_high_vals, numpy)
            || !contains_value_zero(&out_low_vals, &out_high_vals, numpy);
        if has_range_without_zero && !fq_is_scalar(&in_low_vals, &in_high_vals, numpy) {
            return Ok(false);
        }
        // hasNegativeValues(inLowContent) — the signedness from the
        // input bounds
        let is_signed = in_low_vals.iter().any(|&v| v < 0.0);
        if get_quantized_type(
            &in_low_vals,
            &in_high_vals,
            &in_low_shape,
            &in_high_shape,
            levels,
            real_elem,
            is_signed,
            true,
            numpy,
        )
        .is_none()
        {
            return Ok(false);
        }
        if get_quantized_type(
            &out_low_vals,
            &out_high_vals,
            &out_low_shape,
            &out_high_shape,
            levels,
            real_elem,
            is_signed,
            true,
            numpy,
        )
        .is_none()
        {
            return Ok(false);
        }

        // :412-461 — the float-weights workaround (non-integer base +
        // non-splat in-bounds): the rescale/identity const rebuild —
        // LOUD GAP (no corpus FQ: the A member's bases are integer
        // storage)
        let base_elem = effective_base_elem(rw.ctx, in_const);
        let in_bounds_splat = (in_low_vals.len() == 1
            || in_low_vals.windows(2).all(|w| w[0] == w[1]))
            && (in_high_vals.len() == 1 || in_high_vals.windows(2).all(|w| w[0] == w[1]));
        if !base_elem.is_integer() && !in_bounds_splat {
            return Err(
                "SplitFakeQuant: the float-weights workaround arm (rescale/identity \
                 const for a non-integer base with non-splat in-bounds) is not \
                 translated — split_fake_quant.cpp:425-461"
                    .to_string(),
            );
        }

        // :473-541 — inputAlreadyInStorageForm: the range-matches gate
        // over the (integer-base) const — the A member's products
        // always take the storage-form path
        let input_already_in_storage_form = in_bounds_splat
            && is_low_precision_type_range(
                in_low_vals.first().copied().unwrap_or(0.0),
                in_high_vals.first().copied().unwrap_or(0.0),
                levels,
                is_signed,
            )
            && is_storage_form_elem(base_elem);
        if !input_already_in_storage_form {
            // the numeric Content::quantize arm (:522-541) — the const
            // re-quantized at the input quant type. LOUD GAP: no corpus
            // FQ needs it (the weights arrive in storage form).
            return Err("SplitFakeQuant: the numeric Content::quantize arm is not \
                 translated (the FQ input const is not in storage form) — \
                 split_fake_quant.cpp:522-541"
                .to_string());
        }

        let loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
        // :543-560 — shouldDequantize (the multi-ZP legacy-weights arm):
        // asymmetricPerChannelZeroPointSupported defaults FALSE
        // (config_option_utils.cpp:37-39; SetTargetIndependentPassOptions
        // runs AFTER the IE pipeline, so the module option is unset
        // here); multiZeroPoint from the bounds-derived zps
        let multi_zero_point = !has_fq_same_zero_point(
            &in_low_vals,
            &in_high_vals,
            &in_low_shape,
            &in_high_shape,
            &out_low_vals,
            &out_high_vals,
            &out_low_shape,
            &out_high_shape,
            levels,
            real_elem,
            numpy,
        );
        // mile-14 debug: the lm_head/embed arm decision (the reference's
        // lm_head goes the DynDeq arm — its bounds-derived zps are
        // all-equal where ours currently are not)
        if std::env::var("ZEOLITE_DS14_FQ_DEBUG").is_ok() {
            let zps_of = |lo: &[f64], hi: &[f64]| -> Vec<i64> {
                lo.iter()
                    .zip(hi)
                    .map(|(&l, &h)| (-l / ((h - l) / (levels - 1) as f64)).round() as i64)
                    .collect()
            };
            let iz = zps_of(&in_low_vals, &in_high_vals);
            let oz = zps_of(&out_low_vals, &out_high_vals);
            let d = |v: &[i64]| {
                let uniq: std::collections::BTreeSet<i64> = v.iter().copied().collect();
                format!(
                    "n={} uniq={} first={:?}",
                    v.len(),
                    uniq.len(),
                    &v[..v.len().min(3)]
                )
            };
            println!(
                "ds14-fq: loc={loc} levels={levels} signed={is_signed} multi_zp={multi_zero_point} in_zp[{}] out_zp[{}]",
                d(&iz),
                d(&oz)
            );
        }
        if multi_zero_point {
            // :547-560 — the const_dequantized arm:
            // `inConstAttr.transform().castElemType(qElemType).dequantize()`
            // — the weights fully materialized at the expressed type.
            // qElemType from the OUT bounds (keepZeroScaleForConstDequant:
            // zero-scale channels keep scale 0).
            let q_elem_type = get_quantized_type(
                &out_low_vals,
                &out_high_vals,
                &out_low_shape,
                &out_high_shape,
                levels,
                real_elem,
                is_signed,
                true,
                numpy,
            )
            .ok_or_else(|| {
                "SplitFakeQuant: the const_dequantized arm's qElemType derivation \
                 failed (the out bounds form is outside the translated subset)"
                    .to_string()
            })?;
            let (_scales_q, _zps_q, _quant_dim) = match &q_elem_type {
                QuantizedType::Quantile { .. } => {
                    return Err("SplitFakeQuant: a standalone quantile dst".into())
                }
                QuantizedType::Uniform {
                    scale, zero_point, ..
                } => (vec![*scale], vec![*zero_point], 0usize),
                QuantizedType::UniformPerAxis {
                    scales,
                    zero_points,
                    quantized_dim,
                    ..
                } => (scales.clone(), zero_points.clone(), *quantized_dim as usize),
            };
            // the raw storage values (the const's byte window at the
            // storage element — sub-byte unpacking included)
            let base_bytes = [
                rw.ctx.get_attr(in_const, "content"),
                rw.ctx.get_attr(in_const, "content_bytes"),
            ]
            .into_iter()
            .flatten()
            .find_map(crate::vpux::ir::Attribute::as_byte_arc)
            .ok_or_else(|| "SplitFakeQuant: no byte window on the FQ input const".to_string())?;
            let storage_vals = None::<Vec<i64>>; // symbolic form — see below
            let _ = storage_vals;
            // THE SYMBOLIC FORM (the reference's own product is
            // UNMATERIALIZED: `castElemType<qElemType>.dequantize()` is
            // a transform chain, never a folded window — materializing
            // the [151936,1536] lm_head/embed products costs ~466 MB
            // each and OOMs the 8-GB walk cap). The const carries the
            // RAW window (one clone) at the expressed type, the raw
            // storage element, and the dequantize stamp (the quant
            // spelling) — value readers materialize on demand (the
            // `const_dequantize` attr is the future reader surface;
            // today the census walk and the layout legality checks
            // read only shapes/types).
            let out_ty2 = rw.ctx.value(result_of(rw.ctx, op)).ty.clone();
            let new_const = rw.create_before(op, DECLARE(), vec![], vec![out_ty2.clone()]);
            rw.ctx.op_mut(new_const).loc = Some(format!("{loc}.const_dequantized"));
            rw.ctx.set_attr(
                new_const,
                "content_bytes",
                Attribute::Bytes(base_bytes.clone()),
            );
            if base_elem != real_elem {
                rw.ctx.set_attr(
                    new_const,
                    "storage_elem",
                    Attribute::Str(base_elem.name().to_string()),
                );
            }
            rw.ctx.set_attr(
                new_const,
                "const_dequantize",
                Attribute::Str(q_elem_type.to_mlir_string()),
            );
            // the quant axis's SHAPE AT STAMP TIME: the per-axis
            // quantized_dim indexes the stamp-time type (the [1,OC,1,K]
            // 4-D form here); the downstream AR/Reshape folds change
            // the shape without touching the linear element order, so
            // the reader indexes the channel over THIS shape, never
            // the final reshaped type (whose dim-1 names a different
            // axis).
            rw.ctx.set_attr(
                new_const,
                "const_dequantize_shape",
                Attribute::IntArray(out_ty2.shape.raw().to_vec()),
            );
            let new_out = result_of(rw.ctx, new_const);
            rw.ctx.replace_all_uses_with(result_of(rw.ctx, op), new_out);
            rw.ctx.erase_op(op);
            return Ok(true);
        }

        // :562-577 — the raw storage type from levels + signedness
        let (_, _, raw_storage) = storage_params_for_levels(levels, is_signed)
            .ok_or_else(|| format!("unsupported levels {levels} for the raw storage type"))?;

        // :609-616 — the raw-storage weight const: baseNeedsQuantize is
        // FALSE (the storage-form gate above), so only the cast rides:
        // `inConstAttr.transform().castElemType(rawStorageType)` — on
        // this substrate the fq_weights const's window IS the storage
        // bytes (storage_elem), so the raw const is the same window
        // typed at the storage element.
        let bytes = [
            rw.ctx.get_attr(in_const, "content"),
            rw.ctx.get_attr(in_const, "content_bytes"),
        ]
        .into_iter()
        .flatten()
        .find_map(crate::vpux::ir::Attribute::as_byte_arc)
        .ok_or_else(|| "SplitFakeQuant: the FQ input const has no byte window".to_string())?;
        let raw_ty = NdType::new(
            real_ty.shape.clone(),
            real_ty.order,
            raw_storage,
            real_ty.mem_kind,
        );
        let raw_const = rw.create_before(op, DECLARE(), vec![], vec![raw_ty]);
        rw.ctx.op_mut(raw_const).loc = Some(format!("{loc}.const_quantized"));
        rw.ctx
            .set_attr(raw_const, "content", Attribute::Bytes(bytes.clone()));
        rw.ctx
            .set_attr(raw_const, "content_bytes", Attribute::Bytes(bytes));

        // :618-637 — the scales/zero-points: the precise attrs the A
        // member stamped, with the MILE-15 recompute fallback
        // (getScalesAndZeroPointsFromContentAttr over the OUT bounds,
        // isSigned from the IN low bounds — the path the reference
        // takes after ProcessAsymmetricZeroPointsForMatmul clears the
        // precise attrs of the shifted lm_head/embed FQs)
        let (scales, zero_points): (Vec<f32>, Vec<i32>) = {
            let precise = match rw.ctx.get_attr(op, "vpux.fq_precise_scales") {
                Some(Attribute::FloatArray(v)) => Some(v.clone()),
                _ => None,
            };
            match precise {
                Some(s) => {
                    let z = match rw.ctx.get_attr(op, "vpux.fq_precise_zero_points") {
                        Some(Attribute::IntArray(v)) => v.iter().map(|&v| v as i32).collect(),
                        _ => vec![0; s.len()],
                    };
                    (s.iter().map(|&v| v as f32).collect(), z)
                }
                None => {
                    let fallback_signed = in_low_vals.iter().any(|&v| v < 0.0);
                    let Some((d_scales, d_zps)) = get_scales_and_zero_points(
                        &out_low_vals,
                        &out_high_vals,
                        levels,
                        fallback_signed,
                        numpy,
                    ) else {
                        return Err("SplitFakeQuant: the getScalesAndZeroPointsFromContentAttr \
                             recompute over the out bounds failed (a range-without-zero or \
                             degenerate out bound) — split_fake_quant.cpp:618-637"
                            .to_string());
                    };
                    (
                        d_scales.iter().map(|&s| s as f32).collect(),
                        d_zps.iter().map(|&z| z as i32).collect(),
                    )
                }
            }
        };
        if scales.len() != zero_points.len() {
            return Ok(false);
        }

        // :639-662 — zero scales for dead channels (outLow == outHigh
        // == 0) + the splat case
        let mut scales = scales;
        let out_bounds_splat = (out_low_vals.len() == 1
            || out_low_vals.windows(2).all(|w| w[0] == w[1]))
            && (out_high_vals.len() == 1 || out_high_vals.windows(2).all(|w| w[0] == w[1]));
        if out_bounds_splat {
            let lo = out_low_vals.first().copied().unwrap_or(0.0);
            let hi = out_high_vals.first().copied().unwrap_or(0.0);
            if lo == 0.0 && hi == 0.0 {
                scales.iter_mut().for_each(|s| *s = 0.0);
            }
        } else if out_low_vals.len() == scales.len() && out_high_vals.len() == scales.len() {
            for i in 0..scales.len() {
                if out_low_vals[i] == 0.0 && out_high_vals[i] == 0.0 {
                    scales[i] = 0.0;
                }
            }
        }

        // :664-690 — the scale/ZP shapes: per-tensor (all dims 1) or
        // per-axis (the quantized dim from the outLow shape)
        let input_rank = real_ty.shape.raw().len();
        let mut scale_shape = vec![1i64; input_rank];
        let mut zp_shape = vec![1i64; input_rank];
        if scales.len() > 1 {
            let quant_dim = out_low_shape.iter().position(|&d| d != 1).ok_or_else(|| {
                "SplitFakeQuant: no quantized dim in the outLow shape".to_string()
            })?;
            let quant_dim_size = real_ty.shape.raw()[quant_dim];
            if scales.len() as i64 != quant_dim_size {
                return Ok(false);
            }
            scale_shape[quant_dim] = scales.len() as i64;
            zp_shape[quant_dim] = zero_points.len() as i64;
        }

        // :692-693 — buildDynamicDequantizeScaleZpConsts
        // (quantization.cpp:466-503): the f32 scale const; the ZP const
        // ONLY when any zp != 0, at the raw storage element
        let scale_bytes: Vec<u8> = scales.iter().flat_map(|s| s.to_le_bytes()).collect();
        let scale_ty = NdType::new(
            crate::vpux::ir::types::Shape(scale_shape),
            DimsOrder::from_num_dims(input_rank.max(1)),
            ElemType::F32,
            real_ty.mem_kind,
        );
        let scale_const = rw.create_before(op, DECLARE(), vec![], vec![scale_ty]);
        rw.ctx.op_mut(scale_const).loc = Some(format!("{loc}.scale_out"));
        rw.ctx.set_attr(
            scale_const,
            "content",
            Attribute::Bytes(scale_bytes.clone().into()),
        );
        rw.ctx.set_attr(
            scale_const,
            "content_bytes",
            Attribute::Bytes(scale_bytes.into()),
        );

        let mut ddq_operands = vec![result_of(rw.ctx, raw_const), result_of(rw.ctx, scale_const)];
        if zero_points.iter().any(|&zp| zp != 0) {
            let zp_bits = raw_storage.bit_width();
            if zp_bits % 8 != 0 {
                return Err(format!(
                    "SplitFakeQuant: sub-byte ZP const packing not translated (storage {raw_storage:?})"
                ));
            }
            let w = (zp_bits / 8) as usize;
            let mut zp_bytes = Vec::with_capacity(zero_points.len() * w);
            for zp in &zero_points {
                let v = *zp as i64;
                zp_bytes.extend_from_slice(&v.to_le_bytes()[..w]);
            }
            let zp_ty = NdType::new(
                crate::vpux::ir::types::Shape(zp_shape),
                DimsOrder::from_num_dims(input_rank.max(1)),
                raw_storage,
                real_ty.mem_kind,
            );
            let zp_const = rw.create_before(op, DECLARE(), vec![], vec![zp_ty]);
            rw.ctx.op_mut(zp_const).loc = Some(format!("{loc}.zp_out"));
            rw.ctx.set_attr(
                zp_const,
                "content",
                Attribute::Bytes(zp_bytes.clone().into()),
            );
            rw.ctx
                .set_attr(zp_const, "content_bytes", Attribute::Bytes(zp_bytes.into()));
            ddq_operands.push(result_of(rw.ctx, zp_const));
        }

        // :695-705 — the synthetic DynamicDequantize
        let out_ty = rw.ctx.value(result_of(rw.ctx, op)).ty.clone();
        let ddq = rw.create_before(op, DYNAMIC_DEQUANTIZE(), ddq_operands, vec![out_ty]);
        rw.ctx.op_mut(ddq).loc = Some(format!("{loc}.dequant_out"));
        rw.ctx.set_attr(
            ddq,
            "dst_elem_type",
            Attribute::Str(real_elem.name().to_string()),
        );
        rw.ctx
            .set_attr(ddq, "vpux.synthetic_dyn_dequant", Attribute::Unit);
        let ddq_out = result_of(rw.ctx, ddq);
        rw.ctx.replace_all_uses_with(result_of(rw.ctx, op), ddq_out);
        rw.ctx.erase_op(op);
        Ok(true)
    }
}

pub struct SplitFakeQuantPass;

impl Pass for SplitFakeQuantPass {
    fn name(&self) -> &'static str {
        "IE.split-fake-quant"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/split_fake_quant.cpp:712-735"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        // :712-735 safeRunOnFunc — the two patterns (the
        // UseQuantDequant arm is the recorded gap; only the
        // const-weights arm is registered — its benefit ordering rides
        // the pattern set's insertion order, the reference's own 10-vs-
        // default arrangement)
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(UseConstDequant));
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
    use crate::vpux::ir::types::MemoryKind;
    use crate::vpux::ir::{create_op_at, InsertPos};

    fn const_f32(
        ctx: &mut IrContext,
        block: crate::vpux::ir::BlockId,
        shape: Vec<i64>,
        vals: &[f32],
    ) -> ValueId {
        let ty = NdType::new(
            crate::vpux::ir::types::Shape(shape),
            DimsOrder::C,
            ElemType::F32,
            MemoryKind::DDR,
        );
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let op = create_op_at(
            ctx,
            DECLARE(),
            vec![],
            vec![ty],
            None,
            InsertPos::BlockEnd(block),
        );
        ctx.set_attr(op, "content", Attribute::Bytes(bytes.clone().into()));
        ctx.set_attr(op, "content_bytes", Attribute::Bytes(bytes.into()));
        ctx.op(op).results[0]
    }

    fn fq(
        ctx: &mut IrContext,
        block: crate::vpux::ir::BlockId,
        input: ValueId,
        il: ValueId,
        ih: ValueId,
        ol: ValueId,
        oh: ValueId,
    ) -> OpId {
        let out_ty = NdType::new(
            crate::vpux::ir::types::Shape(vec![2, 4]),
            DimsOrder::NC,
            ElemType::F16,
            MemoryKind::DDR,
        );
        let op = create_op_at(
            ctx,
            FAKE_QUANTIZE(),
            vec![input, il, ih, ol, oh],
            vec![out_ty],
            None,
            InsertPos::BlockEnd(block),
        );
        ctx.set_attr(
            op,
            "levels_or_low_fp_type",
            Attribute::Int {
                value: 16,
                width: 64,
            },
        );
        ctx.set_attr(op, "auto_broadcast", Attribute::Str("NUMPY".into()));
        ctx.set_attr(
            op,
            "vpux.fq_precise_scales",
            Attribute::FloatArray(vec![0.5, 0.25]),
        );
        ctx.set_attr(
            op,
            "vpux.fq_precise_zero_points",
            Attribute::IntArray(vec![0, 0]),
        );
        op
    }

    #[test]
    fn splits_const_weights_fq_into_synthetic_dyn_deq() {
        let mut ctx = IrContext::default();
        let root = ctx.root_op;
        let region = ctx.op(root).regions[0];
        let blk = ctx.region(region).blocks[0];
        // the fq_weights const: si4 storage bytes under an f16 type
        // (shape [2,4]: the per-axis dim-0 size matches the 2-channel
        // out bounds — the quantDimSize gate :683-689)
        let w_ty = NdType::new(
            crate::vpux::ir::types::Shape(vec![2, 4]),
            DimsOrder::NC,
            ElemType::F16,
            MemoryKind::DDR,
        );
        let w = create_op_at(
            &mut ctx,
            DECLARE(),
            vec![],
            vec![w_ty],
            None,
            InsertPos::BlockEnd(blk),
        );
        ctx.set_attr(w, "content", Attribute::Bytes(vec![0u8; 4].into()));
        ctx.set_attr(w, "content_bytes", Attribute::Bytes(vec![0u8; 4].into()));
        ctx.set_attr(w, "storage_elem", Attribute::Str("i4".into()));
        let w_val = ctx.op(w).results[0];
        // in bounds [-8, 7] splat; out bounds per-channel (2 channels)
        let il = const_f32(&mut ctx, blk, vec![1], &[-8.0]);
        let ih = const_f32(&mut ctx, blk, vec![1], &[7.0]);
        let ol = const_f32(&mut ctx, blk, vec![2], &[-4.0, -2.0]);
        let oh = const_f32(&mut ctx, blk, vec![2], &[3.5, 1.75]);
        let fq_op = fq(&mut ctx, blk, w_val, il, ih, ol, oh);
        let mut rw = PatternRewriter::new(&mut ctx);
        assert!(UseConstDequant.match_and_rewrite(fq_op, &mut rw).unwrap());
        // the DynDeq{synthetic} exists with the raw i4 const + f32 scale
        let mut ddq = None;
        for op in ctx.walk_block(blk) {
            if ctx.op(op).name == DYNAMIC_DEQUANTIZE() {
                ddq = Some(op);
            }
        }
        let ddq = ddq.expect("DynamicDequantize exists");
        assert!(ctx.get_attr(ddq, "vpux.synthetic_dyn_dequant").is_some());
        // no zp operand (all zps zero)
        assert_eq!(ctx.op(ddq).operands.len(), 2);
        // the raw const is typed i4
        let raw = ctx.op(ddq).operands[0];
        assert_eq!(ctx.value(raw).ty.elem_type, ElemType::I4);
        // the scale const reads back the precise scales
        let scale = ctx.op(ddq).operands[1];
        let s = read_const_as_doubles(&ctx, scale).unwrap().unwrap();
        assert_eq!(s, vec![0.5, 0.25]);
    }

    #[test]
    fn nonzero_zps_get_a_zp_const() {
        let mut ctx = IrContext::default();
        let root = ctx.root_op;
        let region = ctx.op(root).regions[0];
        let blk = ctx.region(region).blocks[0];
        let w_ty = NdType::new(
            crate::vpux::ir::types::Shape(vec![8, 4]),
            DimsOrder::NC,
            ElemType::F16,
            MemoryKind::DDR,
        );
        let w = create_op_at(
            &mut ctx,
            DECLARE(),
            vec![],
            vec![w_ty],
            None,
            InsertPos::BlockEnd(blk),
        );
        ctx.set_attr(w, "content", Attribute::Bytes(vec![0u8; 8].into()));
        ctx.set_attr(w, "storage_elem", Attribute::Str("i8".into()));
        let w_val = ctx.op(w).results[0];
        let il = const_f32(&mut ctx, blk, vec![1], &[0.0]);
        let ih = const_f32(&mut ctx, blk, vec![1], &[255.0]);
        let ol = const_f32(&mut ctx, blk, vec![1], &[-128.0]);
        let oh = const_f32(&mut ctx, blk, vec![1], &[127.0]);
        let fq_op = fq(&mut ctx, blk, w_val, il, ih, ol, oh);
        ctx.set_attr(
            fq_op,
            "levels_or_low_fp_type",
            Attribute::Int {
                value: 256,
                width: 64,
            },
        );
        ctx.set_attr(
            fq_op,
            "vpux.fq_precise_scales",
            Attribute::FloatArray(vec![1.0]),
        );
        ctx.set_attr(
            fq_op,
            "vpux.fq_precise_zero_points",
            Attribute::IntArray(vec![3]),
        );
        let mut rw = PatternRewriter::new(&mut ctx);
        assert!(UseConstDequant.match_and_rewrite(fq_op, &mut rw).unwrap());
        let mut ddq = None;
        for op in ctx.walk_block(blk) {
            if ctx.op(op).name == DYNAMIC_DEQUANTIZE() {
                ddq = Some(op);
            }
        }
        let ddq = ddq.expect("DynamicDequantize exists");
        // the zp operand exists (zp 3 != 0), typed u8
        assert_eq!(ctx.op(ddq).operands.len(), 3);
        let zp = ctx.op(ddq).operands[2];
        assert_eq!(ctx.value(zp).ty.elem_type, ElemType::U8);
    }

    #[test]
    fn unpack_and_dequantize_helpers() {
        // si4 nibbles: byte 0x21 -> elements [1, 2] (low nibble first)
        let vals = unpack_storage_values(&[0x21], ElemType::I4).unwrap();
        assert_eq!(vals, vec![1, 2]);
        // signed: 0xFF -> [-1, -1]
        assert_eq!(
            unpack_storage_values(&[0xFF], ElemType::I4).unwrap(),
            vec![-1, -1]
        );
        // u8
        assert_eq!(
            unpack_storage_values(&[200], ElemType::U8).unwrap(),
            vec![200]
        );
        // dequantize: per-tensor scale 0.5 zp 8 -> (1-8)*0.5 = -3.5 (f16)
        let bytes = dequantize_values(&[1], &[1], &[0.5], &[8], 0, ElemType::F16);
        let h = u16::from_le_bytes([bytes[0], bytes[1]]);
        let v = crate::vpux::dialect::ie::f16_bits_to_f32_pub(h);
        assert!((v - (-3.5f32)).abs() < 1e-3);
        // per-axis along dim 0 of [2,1]: channel = index
        let bytes = dequantize_values(&[2, 3], &[2, 1], &[1.0, 0.5], &[0, 1], 0, ElemType::F16);
        let h0 = u16::from_le_bytes([bytes[0], bytes[1]]);
        let h1 = u16::from_le_bytes([bytes[2], bytes[3]]);
        assert!((crate::vpux::dialect::ie::f16_bits_to_f32_pub(h0) - 2.0).abs() < 1e-3);
        assert!((crate::vpux::dialect::ie::f16_bits_to_f32_pub(h1) - 1.0).abs() < 1e-3);
    }

    #[test]
    fn declines_non_const_input() {
        let mut ctx = IrContext::default();
        let root = ctx.root_op;
        let region = ctx.op(root).regions[0];
        let blk = ctx.region(region).blocks[0];
        let arg_ty = NdType::new(
            crate::vpux::ir::types::Shape(vec![8, 4]),
            DimsOrder::NC,
            ElemType::F16,
            MemoryKind::DDR,
        );
        let arg = ctx.add_block_arg(blk, arg_ty);
        let il = const_f32(&mut ctx, blk, vec![1], &[-8.0]);
        let ih = const_f32(&mut ctx, blk, vec![1], &[7.0]);
        let ol = const_f32(&mut ctx, blk, vec![1], &[-4.0]);
        let oh = const_f32(&mut ctx, blk, vec![1], &[3.5]);
        let fq_op = fq(&mut ctx, blk, arg, il, ih, ol, oh);
        let mut rw = PatternRewriter::new(&mut ctx);
        assert!(!UseConstDequant.match_and_rewrite(fq_op, &mut rw).unwrap());
    }
}
