//! ConvertToPalletizationLUT — 1:1 from
//! `dialect/IE/transforms/passes/convert_to_palletization_lut.cpp`
//! (the arch40xx LowPrecision member, NPU40XX/dialect/IE/transforms/
//! pipelines.cpp:70 — after convert-weights-to-i8 :67, before
//! convert-to-mixed-precision :72; gated on
//! enableConvertToPalletizationLUT, default TRUE).
//!
//! THE MILE-9 DUMP PIN: the reference's own exit IR carries
//! `!quant.uniform<!quant.quantile<ui4:f16, {0..7,-8..-1}>>` weight
//! tables — the ui4 palletization LUT with the zero point fully
//! subtracted into the table — PROVING this pass ran on the corpus
//! (probe-ctmp: +2968 IE.QuantizeCast + 2969 fresh Dequantize enter
//! :72, exactly this pass's product chain; probe-ctpl: Deq=2970,
//! QC=0 BEFORE it).
//!
//! The pass is an applyPartialConversion pass (the .cpp :35-56): the
//! Conv/GroupConv/MatMul legality = the arch40xx `isLegalOp`
//! (strategy :112-146), the patterns =
//! `ConvolutionLUTRewriter<ConcreteOp>` over the three op classes
//! with the arch40xx `isLegalTensorElem40XX` legality functor and
//! `changeWeightTypeToLUT` (:23-96 — the shifted-LUT construction,
//! common_rewriters/convert_to_palletization_lut.hpp:60-152).

use crate::vpux::ir::types::{ElemType, NdType, QuantStorage, QuantileType, QuantizedType};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::conversion::{
    ConversionDriver, ConversionPattern, ConversionTarget, TypeConverter,
};
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const CONVOLUTION: fn() -> OpName = || OpName::new("IE", "Convolution");
const GROUP_CONVOLUTION: fn() -> OpName = || OpName::new("IE", "GroupConvolution");
const MATMUL: fn() -> OpName = || OpName::new("IE", "MatMul");
const DEQUANTIZE: fn() -> OpName = || OpName::new("IE", "Dequantize");
const DYNAMIC_DEQUANTIZE: fn() -> OpName = || OpName::new("IE", "DynamicDequantize");
const QUANTIZE_CAST: fn() -> OpName = || OpName::new("IE", "QuantizeCast");
const DECLARE: fn() -> OpName = || OpName::new("const", "Declare");

/// utils/quantization.cpp:843-869 `getDefaultQuantizedZeroPoint` — the
/// mid-range storage zero point ((qMax + qMin + 1) / 2) for integer
/// storage, 0 for float/quantile storage (the reference's own TODO
/// #E-164790 notes the quantile signedness is NOT consulted).
fn get_default_quantized_zero_point(q: &QuantizedType) -> i64 {
    if let QuantStorage::Elem(e) = q.storage() {
        if e.is_integer() {
            let (qmin, qmax) = default_int_range(e, q.is_signed());
            return (qmax + qmin + 1) / 2;
        }
    }
    0
}

/// The mlir getDefaultMinimum/MaximumForInteger pair for an element
/// width/signedness.
pub(crate) fn default_int_range(e: &ElemType, signed: bool) -> (i64, i64) {
    let w = e.bit_width();
    if w >= 64 {
        if signed {
            (i64::MIN, i64::MAX)
        } else {
            (0, i64::MAX)
        }
    } else {
        let max = (1i64 << (w - 1)) - 1;
        if signed {
            (-max - 1, max)
        } else {
            (0, max + 1)
        }
    }
}

/// utils/quantization.cpp:873 `getQuantizedTypeZeroPoints`.
fn quantized_type_zero_points(q: &QuantizedType) -> Vec<i64> {
    match q {
        QuantizedType::Uniform { zero_point, .. } => vec![*zero_point],
        QuantizedType::UniformPerAxis { zero_points, .. } => zero_points.clone(),
        QuantizedType::Quantile { .. } => Vec::new(),
    }
}

/// utils/quantization.cpp:890-899 `isSymmetricZeroPoint`.
fn is_symmetric_zero_point(q: &QuantizedType) -> bool {
    let target = get_default_quantized_zero_point(q);
    quantized_type_zero_points(q).iter().all(|&zp| zp == target)
}

/// utils/quantization.cpp:819-841 `getSingleZeroPointOrFail` — a
/// per-axis type with all-equal zero points collapses to that value.
fn get_single_zero_point_or_fail(q: &QuantizedType) -> Option<i64> {
    match q {
        QuantizedType::Quantile { .. } => None,
        QuantizedType::Uniform { zero_point, .. } => Some(*zero_point),
        QuantizedType::UniformPerAxis { zero_points, .. } => {
            let front = *zero_points.first()?;
            if zero_points.iter().all(|&zp| zp == front) {
                Some(front)
            } else {
                None
            }
        }
    }
}

/// common_rewriters/convert_to_palletization_lut.cpp:12-40
/// `isLegalTensorElemForPalletization` — returns FALSE when the
/// conversion is REQUIRED (the caller's sense: legal = leave alone).
pub(crate) fn is_legal_tensor_elem_for_palletization(
    q: &QuantizedType,
    convert_only_asymmetric_zp: bool,
    allow_per_channel_zp: bool,
) -> bool {
    // Types with QuantileType storage are already palletized
    if matches!(q.storage(), QuantStorage::Quantile(_)) {
        return true;
    }
    let symmetry_convert_condition = !convert_only_asymmetric_zp || !is_symmetric_zero_point(q);
    let is_quantization_scheme_allowed =
        allow_per_channel_zp || get_single_zero_point_or_fail(q).is_some();
    let is_conversion_required = symmetry_convert_condition
        && matches!(q.storage(), QuantStorage::Elem(_))
        && q.storage().bit_width() <= 4
        && is_quantization_scheme_allowed;
    !is_conversion_required
}

/// NPU40XX strategy :17-20 `isLegalTensorElem40XX`.
fn is_legal_tensor_elem_40xx(q: &QuantizedType) -> bool {
    is_legal_tensor_elem_for_palletization(q, false, false)
}

/// NPU40XX strategy :23-96 `changeWeightTypeToLUT` — change the
/// quantized weight type to a quantile quantized type with the zero
/// point fully subtracted into the LUT entries. Returns None on the
/// decline arms (activation not f16/i8, bit width out of (0, 4]).
pub(crate) fn change_weight_type_to_lut(
    origin: &QuantizedType,
    act_type: &ElemType,
) -> Option<QuantizedType> {
    let is_act_fp16 = *act_type == ElemType::F16;
    let is_act_i8 = *act_type == ElemType::I8;
    if !(is_act_fp16 || is_act_i8) {
        return None;
    }

    // :34-36 — the reference casts the storage to IntegerType (a
    // quantile-storage weight is already legal and never reaches here)
    let storage_elem = match origin.storage() {
        QuantStorage::Elem(e) => *e,
        QuantStorage::Quantile(_) => return None,
    };
    let bit_width = storage_elem.bit_width();
    if bit_width == 0 || bit_width > 4 {
        return None;
    }

    // :38-63 getShiftedLUTUniformType — the LUT indexed by the
    // UNSIGNED encoding of the stored weight, entries = wgtVal - zp
    let zero_point = get_single_zero_point_or_fail(origin)?;
    let is_signed = origin.is_signed();
    let (storage_min, storage_max) = default_int_range(&storage_elem, is_signed);
    let lut_elem_num = 1i64 << bit_width;
    if lut_elem_num != storage_max - storage_min + 1 {
        return None;
    }
    let bit_mask = (1i64 << bit_width) - 1;
    let mut lut = vec![0f64; lut_elem_num as usize];
    let mut wgt_val = storage_min;
    while wgt_val <= storage_max {
        let idx = (wgt_val & bit_mask) as usize;
        lut[idx] = (wgt_val - zero_point) as f64;
        wgt_val += 1;
    }

    // :66-76 — the new storage is UNSIGNED at the same width; the LUT
    // entry type follows the activation class (f16 for float acts,
    // i8 for quantized acts)
    let new_quantile_elem = if is_act_fp16 {
        ElemType::F16
    } else {
        ElemType::I8
    };
    let new_storage_elem = match bit_width {
        1 => ElemType::I1,
        4 => ElemType::U4,
        // the u2/i2 storage classes have no substrate ElemType form —
        // decline loudly (no corpus weight is 2-bit; the reference's
        // conversion rule names u2/i2 explicitly)
        _ => {
            return None;
        }
    };
    let new_storage = QuantileType {
        storage: new_storage_elem,
        quantile: new_quantile_elem,
        quantiles: lut,
        storage_min: Some(0),
        storage_max: Some(lut_elem_num - 1),
    };

    let new_min = 0i64;
    let new_max = lut_elem_num - 1;
    match origin {
        // a standalone quantile dst has no uniform form to rebuild
        QuantizedType::Quantile { .. } => None,
        QuantizedType::Uniform {
            expressed, scale, ..
        } => Some(QuantizedType::Uniform {
            // :82 — flags = 0 (the new storage is unsigned)
            flags: 0,
            storage: QuantStorage::Quantile(new_storage),
            expressed: *expressed,
            scale: *scale,
            zero_point: 0,
            storage_min: new_min,
            storage_max: new_max,
        }),
        QuantizedType::UniformPerAxis {
            expressed,
            scales,
            zero_points,
            quantized_dim,
            ..
        } => Some(QuantizedType::UniformPerAxis {
            // :90-92 — all zero points reset to 0 (the zp lives in the
            // shifted LUT now)
            flags: 0,
            storage: QuantStorage::Quantile(new_storage),
            expressed: *expressed,
            scales: scales.clone(),
            zero_points: vec![0; zero_points.len()],
            quantized_dim: *quantized_dim,
            storage_min: new_min,
            storage_max: new_max,
        }),
    }
}

/// common_rewriters/convert_to_palletization_lut.hpp:60-152
/// `ConvolutionLUTRewriter<ConcreteOp>` — rewrites the weighted op's
/// filter path: a QuantizeCast(quant -> LUT-quant) inserted between
/// the quantized weight and its (dynamic) Dequantize, the op cloned
/// onto the new chain.
struct ConvolutionLutRewriter {
    root: OpName,
}

impl ConvolutionLutRewriter {
    /// hpp:60-82 `getPalletizedFilter` — build the QuantizeCast onto
    /// the LUT type; declines when the weight type is already legal
    /// or not quantized.
    fn get_palletized_filter(
        &self,
        anchor: OpId,
        quantized_filter: ValueId,
        act_type: &ElemType,
        rw: &mut ConversionDriver,
    ) -> Result<Option<ValueId>, String> {
        let (filter_ty, loc) = {
            let ctx = &*rw.ctx;
            let filter_ty = ctx.value(quantized_filter).ty.clone();
            let loc = ctx
                .defining_op(quantized_filter)
                .map(|d| ctx.op(d).loc.clone().unwrap_or_default())
                .unwrap_or_default();
            (filter_ty, loc)
        };
        let Some(orig_quant) = filter_ty.quant.clone() else {
            return Ok(None);
        };
        if is_legal_tensor_elem_40xx(&orig_quant) {
            return Ok(None);
        }
        let Some(new_quant) = change_weight_type_to_lut(&orig_quant, act_type) else {
            return Ok(None);
        };

        // the rewriter's insertion point inside the pattern is the
        // root op — the cast lands with the rebuilt chain, before it
        let cast_ty = filter_ty.with_quant(std::rc::Rc::new(new_quant));
        let cast = rw.create_before(
            anchor,
            QUANTIZE_CAST(),
            vec![quantized_filter],
            vec![cast_ty],
        );
        rw.ctx.op_mut(cast).loc = Some(format!("{loc}.quantize_cast_filter"));
        rw.ctx.set_attr(
            cast,
            "dst_elem_type",
            Attribute::Str(
                rw.ctx
                    .value(rw.ctx.op(cast).results[0])
                    .ty
                    .quant
                    .as_ref()
                    .unwrap()
                    .to_mlir_string(),
            ),
        );
        Ok(Some(rw.ctx.op(cast).results[0]))
    }
}

impl ConversionPattern for ConvolutionLutRewriter {
    fn name(&self) -> &'static str {
        "ConvolutionLUTRewriter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/interfaces/common_rewriters/convert_to_palletization_lut.hpp:60-152"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(self.root.clone())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut ConversionDriver) -> Result<bool, String> {
        if rw.ctx.op(op).name != self.root {
            return Ok(false);
        }
        let od = rw.ctx.op(op);
        if od.operands.len() < 2 {
            return Ok(false);
        }
        let act_value = od.operands[0];
        let weight_value = od.operands[1];

        // hpp:110-116 — the activation type, looking through a
        // Dequantize producer (the reference reads the DEQUANTIZED
        // input's storage element type)
        let act_type = match rw.ctx.defining_op(act_value) {
            Some(d) if rw.ctx.op(d).name == DEQUANTIZE() && !rw.ctx.op(d).operands.is_empty() => {
                rw.ctx.value(rw.ctx.op(d).operands[0]).ty.elem_type
            }
            _ => rw.ctx.value(act_value).ty.elem_type,
        };

        // hpp:118-127 — the quantized weight: behind a (Dynamic)
        // Dequantize or direct
        let weight_def = rw.ctx.defining_op(weight_value);
        let filter_dequant = match weight_def {
            Some(d) if rw.ctx.op(d).name == DEQUANTIZE() => Some(d),
            _ => None,
        };
        let filter_dyn_dequant = match weight_def {
            Some(d) if rw.ctx.op(d).name == DYNAMIC_DEQUANTIZE() => Some(d),
            _ => None,
        };
        let quantized_weight = if filter_dequant.is_some() || filter_dyn_dequant.is_some() {
            rw.ctx.op(weight_def.unwrap()).operands[0]
        } else {
            weight_value
        };

        let Some(palletized) = self.get_palletized_filter(op, quantized_weight, &act_type, rw)?
        else {
            return Ok(false);
        };

        // hpp:129-140 — rebuild the (dynamic) dequantize over the
        // palletized weight
        let mut mapped = palletized;
        if let Some(d) = filter_dequant {
            let out_ty = rw.ctx.value(rw.ctx.op(d).results[0]).ty.clone();
            let deq = rw.create_before(op, DEQUANTIZE(), vec![palletized], vec![out_ty]);
            if let Some(dst) = rw
                .ctx
                .get_attr(d, "dst_elem_type")
                .and_then(|a| a.as_str().map(|s| s.to_string()))
            {
                rw.ctx.set_attr(deq, "dst_elem_type", Attribute::Str(dst));
            }
            let orig_loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
            rw.ctx.op_mut(deq).loc = Some(format!("{orig_loc}.dequantize_filter"));
            mapped = rw.ctx.op(deq).results[0];
        } else if let Some(d) = filter_dyn_dequant {
            // the dynamic arm carries scale/zp/dst operands verbatim
            let d_operands = rw.ctx.op(d).operands.clone();
            let out_ty = rw.ctx.value(rw.ctx.op(d).results[0]).ty.clone();
            let dd = rw.create_before(op, DYNAMIC_DEQUANTIZE(), d_operands, vec![out_ty]);
            for (k, v) in rw.ctx.op(d).attrs.clone() {
                rw.ctx.set_attr(dd, &k, v);
            }
            let orig_loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
            rw.ctx.op_mut(dd).loc = Some(format!("{orig_loc}.dynamic_dequantize_filter"));
            mapped = rw.ctx.op(dd).results[0];
        }

        // hpp:142-147 — clone the op with the filter operand mapped
        let mut operands = rw.ctx.op(op).operands.clone();
        operands[1] = mapped;
        let result_types: Vec<NdType> = rw
            .ctx
            .op(op)
            .results
            .iter()
            .map(|&r| rw.ctx.value(r).ty.clone())
            .collect();
        let new_op = rw.clone_op(op, operands, result_types);
        let new_results: Vec<ValueId> = rw.ctx.op(new_op).results.to_vec();
        rw.replace_op(op, &new_results);
        Ok(true)
    }
}

/// NPU40XX strategy :112-146 `isLegalOp` — the Conv/GroupConv/MatMul
/// legality: only f16/i8 activations WITHOUT a FQ/Deq producer and a
/// sub-byte quantized weight behind (or as) the filter are ILLEGAL
/// (need the LUT conversion).
fn is_legal_weighted_op(ctx: &IrContext, op: OpId) -> bool {
    let od = ctx.op(op);
    if od.operands.len() < 2 {
        return true;
    }
    let act = od.operands[0];
    let input_dequant = ctx
        .defining_op(act)
        .filter(|&d| ctx.op(d).name == DEQUANTIZE());
    let act_type = match input_dequant {
        Some(d) => ctx.value(ctx.op(d).operands[0]).ty.elem_type,
        None => ctx.value(act).ty.elem_type,
    };
    let is_act_fp16 = act_type == ElemType::F16;
    let is_act_i8 = act_type == ElemType::I8;
    if !(is_act_fp16 || is_act_i8) {
        return true;
    }
    // :127-134 — for fp16 activations a FQ/Dequantize on the input
    // path means a later pass quantizes the activation: skip
    if is_act_fp16 {
        if let Some(d) = ctx.defining_op(act) {
            let n = ctx.op(d).name.to_string();
            if n == "IE.FakeQuantize" || n == "IE.Dequantize" {
                return true;
            }
        }
    }
    let weight = od.operands[1];
    let filter_dequant = ctx
        .defining_op(weight)
        .filter(|&d| ctx.op(d).name == DEQUANTIZE());
    let weight_type = match filter_dequant {
        Some(d) => ctx.value(ctx.op(d).operands[0]).ty.clone(),
        None => ctx.value(weight).ty.clone(),
    };
    if let Some(q) = weight_type.quant.clone() {
        return is_legal_tensor_elem_40xx(&q);
    }
    true
}

pub struct ConvertToPalletizationLutPass;

impl Pass for ConvertToPalletizationLutPass {
    fn name(&self) -> &'static str {
        "IE.convert-to-palletization-lut"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_to_palletization_lut.cpp:35-56 + NPU40XX impl/convert_to_palletization_lut_strategy.cpp:102-155"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            // strategy :148-155 markOpLegality
            let mut target = ConversionTarget::new();
            target.add_dynamic_op(
                CONVOLUTION(),
                Box::new(|ctx, op, _| is_legal_weighted_op(ctx, op)),
            );
            target.add_dynamic_op(
                GROUP_CONVOLUTION(),
                Box::new(|ctx, op, _| is_legal_weighted_op(ctx, op)),
            );
            target.add_dynamic_op(
                MATMUL(),
                Box::new(|ctx, op, _| is_legal_weighted_op(ctx, op)),
            );
            target.add_legal_op(DECLARE());
            target.add_legal_op(DEQUANTIZE());
            target.add_legal_op(QUANTIZE_CAST());
            let mut driver = ConversionDriver::new(
                module,
                vec![TypeConverter::new(0, Box::new(|ty: &NdType| ty.clone()))],
            );
            let patterns: Vec<Box<dyn ConversionPattern>> = vec![
                Box::new(ConvolutionLutRewriter {
                    root: CONVOLUTION(),
                }),
                Box::new(ConvolutionLutRewriter {
                    root: GROUP_CONVOLUTION(),
                }),
                Box::new(ConvolutionLutRewriter { root: MATMUL() }),
            ];
            driver
                .apply_partial_conversion(body, &target, patterns)
                .map_err(|e| PassError {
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
    use crate::vpux::ir::types::QUANT_FLAG_SIGNED;
    use crate::vpux::ir::types::{DimsOrder, MemoryKind, Shape};
    use crate::vpux::ir::{create_op_at, InsertPos};

    fn quant_i4_per_axis(scales: Vec<f64>) -> QuantizedType {
        QuantizedType::UniformPerAxis {
            flags: QUANT_FLAG_SIGNED,
            storage: QuantStorage::Elem(ElemType::I4),
            expressed: ElemType::F16,
            zero_points: vec![0; scales.len()],
            scales,
            quantized_dim: 1,
            storage_min: -8,
            storage_max: 7,
        }
    }

    #[test]
    fn lut_construction_matches_the_reference_exit_form() {
        // the corpus weight form: per-axis i4 zp=0, f16 expressed
        let q = quant_i4_per_axis(vec![0.015380859375, -0.0120234375]);
        let lut = change_weight_type_to_lut(&q, &ElemType::F16).expect("converts");
        match &lut {
            QuantizedType::UniformPerAxis {
                storage,
                scales,
                zero_points,
                storage_min,
                storage_max,
                flags,
                ..
            } => {
                let QuantStorage::Quantile(qt) = storage else {
                    panic!("quantile storage")
                };
                assert_eq!(qt.storage, ElemType::U4);
                assert_eq!(qt.quantile, ElemType::F16);
                // THE EXIT DUMP'S OWN TABLE: {0..7,-8..-1} (zp=0 fully
                // subtracted; the u4 index is the raw encoding)
                let expect: Vec<f64> = (0..8i64).chain(-8..0i64).map(|v| v as f64).collect();
                assert_eq!(qt.quantiles, expect);
                assert_eq!(*flags, 0);
                assert_eq!(scales, &vec![0.015380859375, -0.0120234375]);
                assert!(zero_points.iter().all(|&zp| zp == 0));
                assert_eq!((*storage_min, *storage_max), (0, 15));
            }
            _ => panic!("per-axis form"),
        }
    }

    #[test]
    fn legality_requires_subbyte_uniform_zp() {
        let q = quant_i4_per_axis(vec![0.5]);
        assert!(!is_legal_tensor_elem_40xx(&q)); // conversion REQUIRED
                                                 // already palletized -> legal
        let lut = change_weight_type_to_lut(&q, &ElemType::F16).unwrap();
        assert!(is_legal_tensor_elem_40xx(&lut));
        // per-axis with DIFFERING zps -> scheme not allowed -> legal
        let mixed = QuantizedType::UniformPerAxis {
            flags: QUANT_FLAG_SIGNED,
            storage: QuantStorage::Elem(ElemType::I4),
            expressed: ElemType::F16,
            scales: vec![0.5, 0.25],
            zero_points: vec![0, 1],
            quantized_dim: 1,
            storage_min: -8,
            storage_max: 7,
        };
        assert!(is_legal_tensor_elem_40xx(&mixed));
        // 8-bit storage -> too wide -> legal
        let wide = QuantizedType::Uniform {
            flags: QUANT_FLAG_SIGNED,
            storage: QuantStorage::Elem(ElemType::I8),
            expressed: ElemType::F16,
            scale: 0.5,
            zero_point: 0,
            storage_min: -128,
            storage_max: 127,
        };
        assert!(is_legal_tensor_elem_40xx(&wide));
    }

    #[test]
    fn rewrites_conv_with_dequantized_quant_filter() {
        let mut ctx = IrContext::default();
        let root = ctx.root_op;
        let region = ctx.op(root).regions[0];
        let blk = ctx.region(region).blocks[0];
        // the f16 activation (block arg)
        let act_ty = NdType::new(
            Shape(vec![1, 128, 1, 1]),
            DimsOrder::NCHW,
            ElemType::F16,
            MemoryKind::DDR,
        );
        let act = ctx.add_block_arg(blk, act_ty.clone());
        // the quantized weight (block arg — a const.Declare works too)
        let mut w_ty = NdType::new(
            Shape(vec![16, 128, 1, 1]),
            DimsOrder::NCHW,
            ElemType::I4,
            MemoryKind::DDR,
        );
        w_ty.quant = Some(std::rc::Rc::new(quant_i4_per_axis(vec![0.5; 16])));
        let w = ctx.add_block_arg(blk, w_ty.clone());
        // Dequantize(w) -> f16
        let deq_ty = NdType::new(
            Shape(vec![16, 128, 1, 1]),
            DimsOrder::NCHW,
            ElemType::F16,
            MemoryKind::DDR,
        );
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
        let _conv = create_op_at(
            &mut ctx,
            CONVOLUTION(),
            vec![act, deq_out],
            vec![conv_out_ty],
            None,
            InsertPos::BlockEnd(blk),
        );
        // run the full conversion (target + pattern, as the pass does)
        let mut target = ConversionTarget::new();
        target.add_dynamic_op(
            CONVOLUTION(),
            Box::new(|ctx, op, _| is_legal_weighted_op(ctx, op)),
        );
        target.add_legal_op(DECLARE());
        target.add_legal_op(DEQUANTIZE());
        target.add_legal_op(QUANTIZE_CAST());
        let mut driver = ConversionDriver::new(
            &mut ctx,
            vec![TypeConverter::new(0, Box::new(|ty: &NdType| ty.clone()))],
        );
        driver
            .apply_partial_conversion(
                blk,
                &target,
                vec![Box::new(ConvolutionLutRewriter {
                    root: CONVOLUTION(),
                })],
            )
            .unwrap();
        // the conv now reads a Dequantize over a QuantizeCast whose
        // type is the LUT form
        let mut found_cast = false;
        let mut conv_filter = None;
        for op in ctx.walk_block(blk) {
            if ctx.op(op).name == CONVOLUTION() {
                conv_filter = Some(ctx.op(op).operands[1]);
            }
            if ctx.op(op).name == QUANTIZE_CAST() {
                found_cast = true;
                let ty = ctx.value(ctx.op(op).results[0]).ty.clone();
                match ty.quant.as_deref().unwrap() {
                    QuantizedType::UniformPerAxis { storage, .. } => {
                        assert!(matches!(storage, QuantStorage::Quantile(_)));
                    }
                    _ => panic!("per-axis LUT form"),
                }
            }
        }
        assert!(found_cast, "QuantizeCast inserted");
        // the conv filter is the NEW Dequantize (over the QC), not the old
        let f = conv_filter.expect("conv survives");
        let fd = ctx.defining_op(f).unwrap();
        assert_eq!(ctx.op(fd).name, DEQUANTIZE());
        assert_eq!(
            ctx.op(fd).operands[0],
            {
                let mut r = None;
                for op in ctx.walk_block(blk) {
                    if ctx.op(op).name == QUANTIZE_CAST() {
                        r = Some(ctx.op(op).results[0]);
                    }
                }
                r
            }
            .unwrap()
        );
    }
}
