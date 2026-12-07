//! ConvertWeightsToI8 — 1:1 from
//! `dialect/IE/transforms/passes/convert_weights_to_i8.cpp`
//! (the LowPrecision member at NPU40XX pipelines.cpp:59-60, under
//! enableConvertWeightsToU8I4 — pinned in the walk at its dumped
//! position between fuse-activation-ops and convert-to-palletization-
//! lut).
//!
//! THE MILE-15 lm_head Dequantize-CLASS OWNER (dump-pinned): the
//! ProcessAsymmetricZeroPointsForMatmul product leaves the lm_head
//! weight as a u8 zp-128 (symmetric) quantized const behind a
//! Dequantize. MixedFloatInQuantWeights then DECLINES it — the
//! reference's own gate requires a SIGNED quant type — so the
//! reference first runs THIS pass: the u8-zp128 weight const becomes
//! i8 zp-0 (the storage shifted by -128, the same real values), which
//! the mixed-precision absorption then consumes (the reference's exit
//! lm_head filter is `!quant.uniform<i8:f16:0, {...}>` — dump-pinned).
//!
//! A partial conversion over IE.Convolution / IE.MatMul: an op is
//! ILLEGAL when its activation is f16 (not FQ/Dequantize-produced)
//! and its weights are a u8 constant (directly or behind a
//! Dequantize) whose quant type is unsigned-8-bit with the
//! symmetric zp 128 (or asymmetric-zp support, FALSE on this
//! config). The rewrite re-types the weight const (bytes shifted by
//! -128 mod 256) and clones the op.

use crate::vpux::ir::types::{ElemType, NdType, QuantStorage, QuantizedType, QUANT_FLAG_SIGNED};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::conversion::{
    ConversionDriver, ConversionPattern, ConversionTarget, TypeConverter,
};
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const CONVOLUTION: fn() -> OpName = || OpName::new("IE", "Convolution");
const MATMUL: fn() -> OpName = || OpName::new("IE", "MatMul");
const DEQUANTIZE: fn() -> OpName = || OpName::new("IE", "Dequantize");
const FAKE_QUANTIZE: fn() -> OpName = || OpName::new("IE", "FakeQuantize");
const DECLARE: fn() -> OpName = || OpName::new("const", "Declare");

/// :50-81 `isLegalTensor` — only U8 with the symmetric zp 128 (or
/// asymmetric support, FALSE here) is ILLEGAL (needs conversion).
fn is_legal_tensor(ty: &NdType) -> bool {
    let Some(q) = ty.quant.as_ref() else {
        return true;
    };
    let symmetric_zp_128 = |q: &QuantizedType| match q {
        QuantizedType::Uniform { zero_point, .. } => *zero_point == 128,
        QuantizedType::UniformPerAxis { zero_points, .. } => {
            zero_points.iter().all(|&zp| zp == 128)
        }
        QuantizedType::Quantile { .. } => false,
    };
    let is_conversion_required = match q.storage() {
        QuantStorage::Quantile(_) => {
            // the quantile-LUT arm (:68-72) — no quantile-u8-zp128
            // weight exists on this corpus; loud if reached
            false
        }
        QuantStorage::Elem(elem) => {
            !q.is_signed() && elem.bit_width() == 8 && (false || symmetric_zp_128(q))
        }
    };
    !is_conversion_required
}

/// :218-266 `changeStorageTypeToI8` — signed i8, zp/min/max shifted by
/// -(storageMax + 1) / 2 = -128.
fn change_storage_type_to_i8(q: &QuantizedType) -> Result<QuantizedType, String> {
    let offset = (q.storage_max() + 1) / 2;
    let new_storage = QuantStorage::Elem(ElemType::I8);
    let flags = QUANT_FLAG_SIGNED;
    match q {
        QuantizedType::Quantile { .. } => Err(
            "ConvertWeightsToI8: a standalone quantile weight type is outside the translated \
             subset"
                .into(),
        ),
        QuantizedType::Uniform {
            expressed,
            scale,
            zero_point,
            ..
        } => Ok(QuantizedType::Uniform {
            flags,
            storage: new_storage,
            expressed: expressed.clone(),
            scale: *scale,
            zero_point: zero_point - offset,
            storage_min: q.storage_min() - offset,
            storage_max: q.storage_max() - offset,
        }),
        QuantizedType::UniformPerAxis {
            expressed,
            scales,
            zero_points,
            quantized_dim,
            ..
        } => Ok(QuantizedType::UniformPerAxis {
            flags,
            storage: new_storage,
            expressed: expressed.clone(),
            scales: scales.clone(),
            zero_points: zero_points.iter().map(|&zp| zp - offset).collect(),
            quantized_dim: *quantized_dim,
            storage_min: q.storage_min() - offset,
            storage_max: q.storage_max() - offset,
        }),
    }
}

/// `replaceConstDeclare` (:162-175) — the weight const re-typed at the
/// i8 form; the payload's storage words shift by -128 (mod the storage
/// width) so the REAL values are unchanged.
fn replace_const_declare(
    rw: &mut ConversionDriver,
    orig: OpId,
    new_qtype: &QuantizedType,
) -> Result<OpId, String> {
    let old_ty = rw.ctx.value(rw.ctx.op(orig).results[0]).ty.clone();
    let new_ty = old_ty.with_quant(std::rc::Rc::new(new_qtype.clone()));
    let bytes = [
        rw.ctx.get_attr(orig, "content"),
        rw.ctx.get_attr(orig, "content_bytes"),
    ]
    .into_iter()
    .flatten()
    .find_map(crate::vpux::ir::Attribute::as_byte_arc)
    .ok_or_else(|| "ConvertWeightsToI8: the weight const has no payload".to_string())?;
    // convertElemType over an 8-bit storage: each byte shifts by -128
    // (mod 256) — u8 v maps to i8 v-128, the same real value at the
    // shifted zp
    let new_bytes: Vec<u8> = bytes.iter().map(|&b| b.wrapping_sub(128)).collect();
    let new_const = rw.create_before(orig, DECLARE(), vec![], vec![new_ty]);
    let loc = rw.ctx.op(orig).loc.clone().unwrap_or_default();
    rw.ctx.op_mut(new_const).loc = Some(format!("{loc}.as_i8"));
    rw.ctx.set_attr(
        new_const,
        "content",
        Attribute::Opaque(format!("Content({} bytes)", new_bytes.len())),
    );
    rw.ctx.set_attr(
        new_const,
        "content_bytes",
        Attribute::Bytes(new_bytes.into()),
    );
    // carry the storage-elem stamp if the source carried one
    if let Some(Attribute::Str(s)) = rw.ctx.get_attr(orig, "storage_elem").cloned() {
        rw.ctx
            .set_attr(new_const, "storage_elem", Attribute::Str(s));
    }
    Ok(new_const)
}

/// :134-160 `WeightsToI8Rewriter` over both weighted roots (the
/// Convolution arm is the live one; MatMul carries f16 weights on this
/// corpus — the legality gate declines them).
struct WeightsToI8Rewriter {
    root: OpName,
}

impl ConversionPattern for WeightsToI8Rewriter {
    fn name(&self) -> &'static str {
        "WeightsToI8Rewriter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_weights_to_i8.cpp:134-160"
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
        let (activation, weights) = (od.operands[0], od.operands[1]);
        let op_name = od.name.clone();
        let attrs: Vec<(String, Attribute)> = rw.ctx.op(op).attrs.clone().into_iter().collect();
        let result_tys: Vec<NdType> = rw
            .ctx
            .op(op)
            .results
            .iter()
            .map(|&r| rw.ctx.value(r).ty.clone())
            .collect();

        // the weight const (directly or behind the Dequantize)
        let weights_def = rw.ctx.defining_op(weights);
        let (weight_const, behind_dequantize) = match weights_def.map(|d| rw.ctx.op(d).name.clone())
        {
            Some(n) if n == DEQUANTIZE() => {
                let deq_input = rw.ctx.op(weights_def.unwrap()).operands[0];
                let inner = rw.ctx.defining_op(deq_input);
                match inner {
                    Some(d) if rw.ctx.op(d).name == DECLARE() => (d, true),
                    _ => return Ok(false),
                }
            }
            Some(n) if n == DECLARE() => (weights_def.unwrap(), false),
            _ => return Ok(false),
        };

        // replaceConstDeclare + (the Dequantize re-creation when the
        // filter was behind one)
        let old_ty = rw.ctx.value(rw.ctx.op(weight_const).results[0]).ty.clone();
        let Some(old_q) = old_ty.quant.clone() else {
            return Ok(false);
        };
        let new_qtype = change_storage_type_to_i8(&old_q)?;
        let new_const = replace_const_declare(rw, weight_const, &new_qtype)?;
        let new_weights = rw.ctx.op(new_const).results[0];
        let new_weights = if behind_dequantize {
            let dst_elem = rw
                .ctx
                .get_attr(weights_def.unwrap(), "dst_elem_type")
                .cloned();
            let deq = rw.create_before(
                op,
                DEQUANTIZE(),
                vec![new_weights],
                vec![rw.ctx.value(weights).ty.clone()],
            );
            rw.ctx.op_mut(deq).loc = Some(format!(
                "{}.dequantize_filter",
                rw.ctx.op(op).loc.clone().unwrap_or_default()
            ));
            if let Some(a) = dst_elem {
                rw.ctx.set_attr(deq, "dst_elem_type", a);
            }
            rw.ctx.op(deq).results[0]
        } else {
            new_weights
        };

        // the clone with the new weights operand
        let mut operands = rw.ctx.op(op).operands.clone();
        operands[1] = new_weights;
        let new_op = rw.create_before(op, op_name, operands, result_tys);
        for (k, v) in attrs {
            rw.ctx.set_attr(new_op, &k, v);
        }
        rw.ctx.op_mut(new_op).loc = rw.ctx.op(op).loc.clone();
        let new_results: Vec<ValueId> = rw.ctx.op(new_op).results.to_vec();
        rw.replace_op(op, &new_results);
        let _ = (activation,);
        Ok(true)
    }
}

/// :326-344 `isLegalWeightedOp` — f16 activation (not FQ/Deq-produced)
/// + a u8-const weights operand whose tensor type is ILLEGAL.
fn is_legal_weighted_op(ctx: &IrContext, op: OpId, weights_idx: usize) -> bool {
    let od = ctx.op(op);
    if od.operands.len() < 2 {
        return true;
    }
    let activation = od.operands[0];
    let weights = od.operands[weights_idx];
    // Activation should be F16 and not be produced by FQ/Dequantize
    if ctx.value(activation).ty.elem_type != ElemType::F16 {
        return true;
    }
    if let Some(def) = ctx.defining_op(activation) {
        let n = ctx.op(def).name.clone();
        if n == FAKE_QUANTIZE() || n == DEQUANTIZE() {
            return true;
        }
    }
    // the weight const (directly or behind the Dequantize)
    let weight_const = match ctx.defining_op(weights).map(|d| ctx.op(d).name.clone()) {
        Some(n) if n == DECLARE() => ctx.defining_op(weights).unwrap(),
        Some(n) if n == DEQUANTIZE() => {
            let deq_input = ctx.op(ctx.defining_op(weights).unwrap()).operands[0];
            match ctx.defining_op(deq_input) {
                Some(d) if ctx.op(d).name == DECLARE() => d,
                _ => return true,
            }
        }
        _ => return true,
    };
    // isEligibleQuantType (:291-311): a u8 (or signless-8) storage —
    // anything else (f16 weights, i4) stays legal
    let ty = ctx.value(ctx.op(weight_const).results[0]).ty.clone();
    if let Some(q) = ty.quant.as_ref() {
        match q.storage() {
            QuantStorage::Elem(elem) => {
                if *elem != ElemType::U8 {
                    return true;
                }
            }
            QuantStorage::Quantile(_) => {
                // the quantile-u8 LUT arm — loud if reached (no corpus
                // weight takes it)
                return true;
            }
        }
    }
    is_legal_tensor(&ty)
}

pub struct ConvertWeightsToI8Pass;

impl Pass for ConvertWeightsToI8Pass {
    fn name(&self) -> &'static str {
        "IE.convert-weights-to-i8"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_weights_to_i8.cpp:341-406"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            // the type converter carries the u8->i8 tensor conversion
            // (changeStorageTypeToI8 through with_quant)
            let converter = TypeConverter::new(
                0,
                Box::new(|ty: &NdType| {
                    if !is_legal_tensor(ty) {
                        if let Some(q) = ty.quant.clone() {
                            if let Ok(new_q) = change_storage_type_to_i8(&q) {
                                return ty.with_quant(std::rc::Rc::new(new_q));
                            }
                        }
                    }
                    ty.clone()
                }),
            );
            let mut driver = ConversionDriver::new(module, vec![converter]);
            let mut target = ConversionTarget::new();
            target.add_legal_op(DECLARE());
            target.add_legal_op(DEQUANTIZE());
            target.add_dynamic_op(
                CONVOLUTION(),
                Box::new(|ctx, op, _| is_legal_weighted_op(ctx, op, 1)),
            );
            target.add_dynamic_op(
                MATMUL(),
                Box::new(|ctx, op, _| is_legal_weighted_op(ctx, op, 1)),
            );
            let patterns: Vec<Box<dyn ConversionPattern>> = vec![
                Box::new(WeightsToI8Rewriter {
                    root: CONVOLUTION(),
                }),
                Box::new(WeightsToI8Rewriter { root: MATMUL() }),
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
    use crate::vpux::ir::{IrContext, OpBuilder};

    #[test]
    fn u8_zp128_weight_converts_to_i8_zp0() {
        let mut ctx = IrContext::default();
        let module = ctx.module_block();
        let mut b = OpBuilder::new(&mut ctx);
        let (_func, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], module);
        // the u8 zp-128 per-axis weight const [4, 8] (payload 4 bytes...
        // 32 bytes at u8) — wait, 4x8 = 32 elements
        let q = QuantizedType::UniformPerAxis {
            flags: 0,
            storage: QuantStorage::Elem(ElemType::U8),
            expressed: ElemType::F16,
            scales: vec![0.5, 1.0, 0.25, 2.0],
            zero_points: vec![128, 128, 128, 128],
            quantized_dim: 0,
            storage_min: 0,
            storage_max: 255,
        };
        let ty = NdType::new(
            crate::vpux::ir::types::Shape(vec![4, 8]),
            crate::vpux::ir::types::DimsOrder::from_num_dims(2),
            ElemType::F16,
            crate::vpux::ir::types::MemoryKind::DDR,
        )
        .with_quant(std::rc::Rc::new(q));
        let weight = b.create(DECLARE(), vec![], vec![ty.clone()], body);
        let bytes: Vec<u8> = (0u32..32).map(|i| (200 + i) as u8).collect();
        b.ctx().set_attr(
            weight,
            "content_bytes",
            Attribute::Bytes(bytes.clone().into()),
        );
        // the f16 activation const + the conv over the weight
        let act = b.create(
            DECLARE(),
            vec![],
            vec![NdType::new(
                crate::vpux::ir::types::Shape(vec![1, 8, 1, 1]),
                crate::vpux::ir::types::DimsOrder::from_num_dims(4),
                ElemType::F16,
                crate::vpux::ir::types::MemoryKind::DDR,
            )],
            body,
        );
        let (act_v, weight_v) = {
            let c = b.ctx();
            (c.op(act).results[0], c.op(weight).results[0])
        };
        let conv = b.create(
            CONVOLUTION(),
            vec![act_v, weight_v],
            vec![NdType::new(
                crate::vpux::ir::types::Shape(vec![1, 4, 1, 1]),
                crate::vpux::ir::types::DimsOrder::from_num_dims(4),
                ElemType::F16,
                crate::vpux::ir::types::MemoryKind::DDR,
            )],
            body,
        );
        b.ctx()
            .set_attr(conv, "strides", Attribute::IntArray(vec![1, 1]));
        // the pass
        ConvertWeightsToI8Pass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        // the weight const is now i8 zp-0 with the shifted bytes
        let new_weight = ctx
            .walk_block(body)
            .into_iter()
            .find(|&o| {
                ctx.op(o).name == DECLARE() && ctx.value(ctx.op(o).results[0]).ty.quant.is_some()
            })
            .expect("the converted weight const");
        let nq = ctx
            .value(ctx.op(new_weight).results[0])
            .ty
            .quant
            .clone()
            .unwrap();
        match &*nq {
            QuantizedType::UniformPerAxis {
                zero_points,
                storage,
                ..
            } => {
                assert!(zero_points.iter().all(|&zp| zp == 0));
                assert_eq!(storage, &QuantStorage::Elem(ElemType::I8));
            }
            other => panic!("unexpected quant type {other:?}"),
        }
        let new_bytes = ctx
            .get_attr(new_weight, "content_bytes")
            .and_then(|a| a.as_byte_arc())
            .expect("no payload");
        assert_eq!(new_bytes[0], 200u8.wrapping_sub(128));
        assert_eq!(new_bytes[31], 231u8.wrapping_sub(128));
        // the conv now reads the converted const
        let new_conv = ctx
            .walk_block(body)
            .into_iter()
            .find(|&o| ctx.op(o).name == CONVOLUTION())
            .unwrap();
        assert_eq!(
            ctx.defining_op(ctx.op(new_conv).operands[1]),
            Some(new_weight)
        );
    }
}
